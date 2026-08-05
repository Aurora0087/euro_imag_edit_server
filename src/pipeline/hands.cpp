#include "pipeline/hands.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry/2d.hpp>  // boxPoints, getPerspectiveTransform, convexHull (OpenCV 5)
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Reimplementation of MediaPipe Hands' geometry, verified line-for-line
// against the MediaPipe framework source (mediapipe/modules/palm_detection,
// mediapipe/modules/hand_landmark, mediapipe/calculators/{tensor,util}) since
// small errors here (anchor layout, rotation sign, ROI transform) would
// silently misalign the hand mask rather than crash. Key parameters and
// their source of truth:
//  - SSD anchors: palm_detection_cpu.pbtxt (num_layers=4, strides
//    [8,16,16,16], fixed_anchor_size -> anchors reduce to (x,y) positions
//    only, no scale/aspect math needed).
//  - Box/keypoint decode: tflite_tensors_to_detections_calculator.cc,
//    reverse_output_order=true branch.
//  - NMS: non_max_suppression_calculator.cc, WEIGHTED algorithm,
//    IoU > 0.3.
//  - ROI rotation: detections_to_rects_calculator.cc ComputeRotation()
//    (keypoints 0 and 2, target angle 90 deg).
//  - ROI expand/shift: rect_transformation_calculator.cc
//    TransformNormalizedRect() (scale 2.6, shift_y -0.5, square_long).
//  - Crop/warp to tensor: image_to_tensor_converter_opencv.cc (PadRoi +
//    cv::boxPoints + cv::getPerspectiveTransform + cv::warpPerspective).
//  - Landmark decode/projection: hand_landmark_cpu.pbtxt +
//    landmark_projection_calculator.cc (NORM_RECT path).

namespace pipeline {

namespace {

constexpr int kPalmInputSize = 192;
constexpr int kLandmarkInputSize = 224;
constexpr int kNumAnchors = 2016;
constexpr float kPalmScoreThresh = 0.3f;      // Hands(min_detection_confidence=0.3)
constexpr float kPalmNmsIouThresh = 0.3f;      // min_suppression_threshold
constexpr float kHandPresenceThresh = 0.5f;    // ThresholdingCalculator default
constexpr float kRoiScale = 2.6f;              // RectTransformationCalculatorOptions
constexpr float kRoiShiftY = -0.5f;
constexpr int kMaxHands = 2;                    // Hands(max_num_hands=2)

struct Anchor {
  float xCenter, yCenter;
};

// palm_detection_cpu.pbtxt SsdAnchorsCalculatorOptions: strides [8,16,16,16]
// group into two effective grids (stride 8 alone, and the three stride-16
// layers merged). fixed_anchor_size=true means every anchor's w/h collapses
// to 1.0, so only position + per-cell repeat count matter.
std::vector<Anchor> generateAnchors() {
  std::vector<Anchor> anchors;
  anchors.reserve(kNumAnchors);

  auto addGrid = [&](int gridSize, int anchorsPerCell) {
    for (int y = 0; y < gridSize; ++y) {
      for (int x = 0; x < gridSize; ++x) {
        float xc = (x + 0.5f) / gridSize;
        float yc = (y + 0.5f) / gridSize;
        for (int k = 0; k < anchorsPerCell; ++k) {
          anchors.push_back({xc, yc});
        }
      }
    }
  };
  addGrid(24, 2);  // stride 8 layer: 24*24*2 = 1152
  addGrid(12, 6);  // three stride-16 layers merged: 12*12*6 = 864
  return anchors;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float normalizeRadians(float angle) {
  return angle - 2.0f * static_cast<float>(M_PI) *
                     std::floor((angle + static_cast<float>(M_PI)) / (2.0f * static_cast<float>(M_PI)));
}

struct NormRect {
  float cx, cy, w, h, rotation = 0.0f;
};

struct PalmDetection {
  float score;
  float xmin, ymin, width, height;  // normalized, full-image space
  std::array<cv::Point2f, 7> keypoints;  // normalized, full-image space
};

// Mirrors image_to_tensor_utils.cc PadRoi(): widens whichever of the ROI's
// pixel-space width/height is short so its aspect ratio matches the square
// output tensor, centered (letterboxing achieved by padding the *source*
// sample rect, not the destination). Returns the padding fractions for
// DetectionLetterboxRemovalCalculator-equivalent un-letterboxing.
cv::Vec4f padRoiToSquare(float* wPx, float* hPx) {
  float roiAspect = *hPx / *wPx;  // height/width
  constexpr float kTensorAspect = 1.0f;  // square output
  float padLeft = 0, padTop = 0, padRight = 0, padBottom = 0;
  if (kTensorAspect > roiAspect) {
    *hPx = *wPx * kTensorAspect;
    float vPad = (1.0f - roiAspect / kTensorAspect) / 2.0f;
    padTop = padBottom = vPad;
  } else {
    *wPx = *hPx / kTensorAspect;
    float hPad = (1.0f - kTensorAspect / roiAspect) / 2.0f;
    padLeft = padRight = hPad;
  }
  return {padLeft, padTop, padRight, padBottom};
}

// Exact port of image_to_tensor_converter_opencv.cc's Convert(): builds the
// rotated source rect, maps its 4 corners onto the destination square via a
// perspective transform. Border mode matches each graph's configured
// default (BORDER_ZERO for the palm detector's full-image letterbox,
// BORDER_REPLICATE -- OpenCV's BorderMode default -- for the hand ROI crop).
cv::Mat warpRoiToTensor(const cv::Mat& src, NormRect roi, int outSize,
                        cv::BorderTypes borderMode, cv::Vec4f* outPadding) {
  float cxPx = roi.cx * src.cols;
  float cyPx = roi.cy * src.rows;
  float wPx = roi.w * src.cols;
  float hPx = roi.h * src.rows;

  cv::Vec4f padding = padRoiToSquare(&wPx, &hPx);
  if (outPadding) *outPadding = padding;

  cv::RotatedRect rotatedRect(cv::Point2f(cxPx, cyPx), cv::Size2f(wPx, hPx),
                              roi.rotation * 180.0f / static_cast<float>(M_PI));
  cv::Mat srcPointsMat;
  cv::boxPoints(rotatedRect, srcPointsMat);

  std::vector<cv::Point2f> srcPoints(4);
  for (int i = 0; i < 4; ++i) {
    srcPoints[i] = cv::Point2f(srcPointsMat.at<float>(i, 0), srcPointsMat.at<float>(i, 1));
  }
  float d = static_cast<float>(outSize);
  std::vector<cv::Point2f> dstPoints = {{0.0f, d}, {0.0f, 0.0f}, {d, 0.0f}, {d, d}};

  cv::Mat proj = cv::getPerspectiveTransform(srcPoints, dstPoints);
  cv::Mat warped;
  cv::warpPerspective(src, warped, proj, cv::Size(outSize, outSize), cv::INTER_LINEAR, borderMode);
  return warped;
}

// bgr -> float32 RGB tensor in NHWC layout, normalized pixel/255 to [0,1]
// (output_tensor_float_range { min:0 max:1 } in both graphs' pbtxt).
std::vector<float> toNhwcFloatRgb(const cv::Mat& bgr) {
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  cv::Mat rgbF;
  rgb.convertTo(rgbF, CV_32FC3, 1.0 / 255.0);

  std::vector<float> data(static_cast<size_t>(rgbF.rows) * rgbF.cols * 3);
  for (int y = 0; y < rgbF.rows; ++y) {
    const cv::Vec3f* row = rgbF.ptr<cv::Vec3f>(y);
    float* out = data.data() + static_cast<size_t>(y) * rgbF.cols * 3;
    for (int x = 0; x < rgbF.cols; ++x) {
      out[x * 3 + 0] = row[x][0];
      out[x * 3 + 1] = row[x][1];
      out[x * 3 + 2] = row[x][2];
    }
  }
  return data;
}

// TransformNormalizedRect (rect_transformation_calculator.cc): expand the
// tight palm box into a rect likely to cover the whole hand, in the rotated
// frame, aspect-corrected by the *original* image's width/height.
NormRect transformPalmRectToHandRoi(NormRect rect, int srcW, int srcH) {
  float c = std::cos(rect.rotation);
  float s = std::sin(rect.rotation);

  float xShift = (srcW * rect.w * 0.0f * c - srcH * rect.h * kRoiShiftY * s) / srcW;
  float yShift = (srcW * rect.w * 0.0f * s + srcH * rect.h * kRoiShiftY * c) / srcH;
  rect.cx += xShift;
  rect.cy += yShift;

  float longSidePx = std::max(rect.w * srcW, rect.h * srcH);
  rect.w = longSidePx / srcW;
  rect.h = longSidePx / srcH;

  rect.w *= kRoiScale;
  rect.h *= kRoiScale;
  return rect;
}

}  // namespace

struct HandRemover::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "hands"};
  Ort::SessionOptions sessionOptions;
  // mutable: Ort::Session::Run() isn't const-qualified even though invoking
  // the model doesn't change HandRemover's logical state.
  mutable Ort::Session palmSession{nullptr};
  mutable Ort::Session landmarkSession{nullptr};
  std::vector<Anchor> anchors = generateAnchors();

  std::string palmInputName, palmBoxesName, palmScoresName;
  std::string landmarkInputName, landmarkCoordsName, landmarkPresenceName;

  Impl(const std::string& palmModelPath, const std::string& landmarkModelPath)
      : palmSession(env, palmModelPath.c_str(), sessionOptions),
        landmarkSession(env, landmarkModelPath.c_str(), sessionOptions) {
    Ort::AllocatorWithDefaultOptions allocator;

    palmInputName = palmSession.GetInputNameAllocated(0, allocator).get();
    // Converted palm_detection_full.onnx outputs, verified via onnx.checker:
    // Identity [1,2016,18] (boxes+keypoints), Identity_1 [1,2016,1] (scores).
    palmBoxesName = palmSession.GetOutputNameAllocated(0, allocator).get();
    palmScoresName = palmSession.GetOutputNameAllocated(1, allocator).get();

    landmarkInputName = landmarkSession.GetInputNameAllocated(0, allocator).get();
    // Converted hand_landmark_full.onnx outputs: Identity [1,63] (landmarks),
    // Identity_1 [1,1] (hand presence). Identity_2/Identity_3 (handedness,
    // world landmarks) are unused.
    landmarkCoordsName = landmarkSession.GetOutputNameAllocated(0, allocator).get();
    landmarkPresenceName = landmarkSession.GetOutputNameAllocated(1, allocator).get();
  }

  std::vector<PalmDetection> detectPalms(const cv::Mat& bgr) const {
    cv::Vec4f padding;
    cv::Mat tensorImg = warpRoiToTensor(
        bgr, NormRect{0.5f, 0.5f, 1.0f, 1.0f, 0.0f}, kPalmInputSize, cv::BORDER_CONSTANT, &padding);

    std::vector<float> inputData = toNhwcFloatRgb(tensorImg);
    std::array<int64_t, 4> inputShape{1, kPalmInputSize, kPalmInputSize, 3};

    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, inputData.data(), inputData.size(), inputShape.data(), inputShape.size());

    const char* inputNames[] = {palmInputName.c_str()};
    const char* outputNames[] = {palmBoxesName.c_str(), palmScoresName.c_str()};
    auto outputs =
        palmSession.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 2);

    const float* rawBoxes = outputs[0].GetTensorData<float>();  // [2016,18]
    const float* rawScores = outputs[1].GetTensorData<float>();  // [2016,1]

    std::vector<PalmDetection> candidates;
    float left = padding[0], top = padding[1], right = padding[2], bottom = padding[3];
    float leftRight = left + right, topBottom = top + bottom;

    for (int i = 0; i < kNumAnchors; ++i) {
      float rawScore = std::clamp(rawScores[i], -100.0f, 100.0f);
      float score = sigmoid(rawScore);
      if (score < kPalmScoreThresh) continue;

      const float* box = rawBoxes + static_cast<size_t>(i) * 18;
      const Anchor& anchor = anchors[i];

      // reverse_output_order=true: raw layout is [x,y,w,h] then 7*(x,y).
      // anchor.w == anchor.h == 1.0 always (fixed_anchor_size), so the
      // decode formula's `* anchor.w` / `* anchor.h` factors drop out.
      float xCenter = box[0] / kPalmInputSize + anchor.xCenter;
      float yCenter = box[1] / kPalmInputSize + anchor.yCenter;
      float w = box[2] / kPalmInputSize;
      float h = box[3] / kPalmInputSize;

      float xmin = xCenter - w / 2.0f;
      float ymin = yCenter - h / 2.0f;

      PalmDetection det;
      det.score = score;
      for (int k = 0; k < 7; ++k) {
        float kx = box[4 + k * 2] / kPalmInputSize + anchor.xCenter;
        float ky = box[4 + k * 2 + 1] / kPalmInputSize + anchor.yCenter;
        // DetectionLetterboxRemovalCalculator: map padded-square space back
        // to the original (un-padded) image's normalized space.
        det.keypoints[k] = cv::Point2f((kx - left) / (1.0f - leftRight), (ky - top) / (1.0f - topBottom));
      }
      det.xmin = (xmin - left) / (1.0f - leftRight);
      det.ymin = (ymin - top) / (1.0f - topBottom);
      det.width = w / (1.0f - leftRight);
      det.height = h / (1.0f - topBottom);
      candidates.push_back(det);
    }

    return weightedNms(candidates);
  }

  // NonMaxSuppressionCalculator, algorithm=WEIGHTED, overlap_type=IOU.
  static std::vector<PalmDetection> weightedNms(std::vector<PalmDetection> dets) {
    std::sort(dets.begin(), dets.end(),
              [](const PalmDetection& a, const PalmDetection& b) { return a.score > b.score; });

    auto iou = [](const PalmDetection& a, const PalmDetection& b) {
      float ax2 = a.xmin + a.width, ay2 = a.ymin + a.height;
      float bx2 = b.xmin + b.width, by2 = b.ymin + b.height;
      float ix1 = std::max(a.xmin, b.xmin), iy1 = std::max(a.ymin, b.ymin);
      float ix2 = std::min(ax2, bx2), iy2 = std::min(ay2, by2);
      float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
      float interArea = iw * ih;
      if (interArea <= 0.0f) return 0.0f;
      float unionArea = a.width * a.height + b.width * b.height - interArea;
      return unionArea > 0.0f ? interArea / unionArea : 0.0f;
    };

    std::vector<PalmDetection> output;
    std::vector<bool> used(dets.size(), false);

    for (size_t i = 0; i < dets.size(); ++i) {
      if (used[i]) continue;
      std::vector<size_t> cluster{i};
      used[i] = true;
      for (size_t j = i + 1; j < dets.size(); ++j) {
        if (!used[j] && iou(dets[i], dets[j]) > kPalmNmsIouThresh) {
          cluster.push_back(j);
          used[j] = true;
        }
      }

      PalmDetection weighted{};
      float totalScore = 0.0f;
      for (size_t idx : cluster) totalScore += dets[idx].score;
      for (size_t idx : cluster) {
        float w = dets[idx].score;
        weighted.xmin += dets[idx].xmin * w;
        weighted.ymin += dets[idx].ymin * w;
        weighted.width += dets[idx].width * w;
        weighted.height += dets[idx].height * w;
        for (int k = 0; k < 7; ++k) {
          weighted.keypoints[k].x += dets[idx].keypoints[k].x * w;
          weighted.keypoints[k].y += dets[idx].keypoints[k].y * w;
        }
      }
      weighted.xmin /= totalScore;
      weighted.ymin /= totalScore;
      weighted.width /= totalScore;
      weighted.height /= totalScore;
      for (int k = 0; k < 7; ++k) {
        weighted.keypoints[k].x /= totalScore;
        weighted.keypoints[k].y /= totalScore;
      }
      weighted.score = dets[i].score;  // representative score for ranking
      output.push_back(weighted);

      if (output.size() >= kMaxHands) break;
    }
    return output;
  }

  // Returns 21 landmark points in original-image pixel space, or empty if
  // no hand is present at this ROI.
  std::vector<cv::Point2f> detectLandmarks(const cv::Mat& bgr, const NormRect& roi) const {
    cv::Mat tensorImg = warpRoiToTensor(bgr, roi, kLandmarkInputSize, cv::BORDER_REPLICATE, nullptr);

    std::vector<float> inputData = toNhwcFloatRgb(tensorImg);
    std::array<int64_t, 4> inputShape{1, kLandmarkInputSize, kLandmarkInputSize, 3};

    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, inputData.data(), inputData.size(), inputShape.data(), inputShape.size());

    const char* inputNames[] = {landmarkInputName.c_str()};
    const char* outputNames[] = {landmarkCoordsName.c_str(), landmarkPresenceName.c_str()};
    auto outputs =
        landmarkSession.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 2);

    float presence = outputs[1].GetTensorData<float>()[0];  // no sigmoid: proto default NONE
    if (presence < kHandPresenceThresh) return {};

    const float* coords = outputs[0].GetTensorData<float>();  // [21,3] flattened, pixel units of 224 tensor

    std::vector<cv::Point2f> points;
    points.reserve(21);
    float c = std::cos(roi.rotation), s = std::sin(roi.rotation);
    for (int i = 0; i < 21; ++i) {
      float lx = coords[i * 3 + 0] / kLandmarkInputSize;  // normalized [0,1] within the square crop
      float ly = coords[i * 3 + 1] / kLandmarkInputSize;
      // Letterbox removal is a no-op here: the ROI is always square
      // (square_long applied upstream) matching the square 224 tensor, so
      // PadRoi never pads (confirmed: roiAspect == tensorAspect == 1).

      // LandmarkProjectionCalculator (NORM_RECT path): recenter, rotate,
      // scale by ROI size, translate by ROI center.
      float x = lx - 0.5f;
      float y = ly - 0.5f;
      float px = c * x - s * y;
      float py = s * x + c * y;
      float normX = px * roi.w + roi.cx;
      float normY = py * roi.h + roi.cy;
      points.emplace_back(normX * bgr.cols, normY * bgr.rows);
    }
    return points;
  }
};

HandRemover::HandRemover(const std::string& palmModelPath, const std::string& landmarkModelPath)
    : impl_(new Impl(palmModelPath, landmarkModelPath)) {}

HandRemover::~HandRemover() { delete impl_; }

cv::Mat HandRemover::removeHands(const cv::Mat& bgra) const {
  try {
    CV_Assert(bgra.channels() == 4);
    std::vector<cv::Mat> channels;
    cv::split(bgra, channels);
    cv::Mat bgr;
    cv::merge(std::vector<cv::Mat>{channels[0], channels[1], channels[2]}, bgr);

    int srcW = bgr.cols, srcH = bgr.rows;
    auto palms = impl_->detectPalms(bgr);
    if (palms.empty()) return bgra;

    cv::Mat handMask = cv::Mat::zeros(bgr.size(), CV_8UC1);
    bool anyHand = false;

    for (const auto& palm : palms) {
      NormRect rect{palm.xmin + palm.width / 2.0f, palm.ymin + palm.height / 2.0f, palm.width,
                    palm.height, 0.0f};

      // ComputeRotation (detections_to_rects_calculator.cc): pixel-space
      // angle between wrist (keypoint 0) and middle-finger MCP (keypoint 2).
      float x0 = palm.keypoints[0].x * srcW, y0 = palm.keypoints[0].y * srcH;
      float x2 = palm.keypoints[2].x * srcW, y2 = palm.keypoints[2].y * srcH;
      rect.rotation = normalizeRadians(static_cast<float>(M_PI) / 2.0f - std::atan2(-(y2 - y0), x2 - x0));

      NormRect handRoi = transformPalmRectToHandRoi(rect, srcW, srcH);
      std::vector<cv::Point2f> landmarks = impl_->detectLandmarks(bgr, handRoi);
      if (landmarks.empty()) continue;

      anyHand = true;
      std::vector<cv::Point> pts;
      pts.reserve(landmarks.size());
      for (const auto& p : landmarks) {
        pts.emplace_back(static_cast<int>(std::round(p.x)), static_cast<int>(std::round(p.y)));
      }
      std::vector<cv::Point> hull;
      cv::convexHull(pts, hull);
      cv::fillConvexPoly(handMask, hull, cv::Scalar(255));
    }

    if (!anyHand) return bgra;

    cv::Mat kernel = cv::Mat::ones(30, 30, CV_8UC1);
    cv::Mat dilated;
    cv::dilate(handMask, dilated, kernel, cv::Point(-1, -1), 1);

    // Only the alpha channel is zeroed; RGB is kept unchanged, matching
    // Python's `rgba[hand_mask > 0, 3] = 0`.
    cv::Mat alpha = channels[3].clone();
    alpha.setTo(cv::Scalar(0), dilated);

    cv::Mat result;
    cv::merge(std::vector<cv::Mat>{channels[0], channels[1], channels[2], alpha}, result);
    return result;
  } catch (const std::exception&) {
    // Mirrors the Python implementation's broad try/except: fall back
    // silently to the input image on any detection failure.
    return bgra;
  }
}

}  // namespace pipeline
