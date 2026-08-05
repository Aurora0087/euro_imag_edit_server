#include "pipeline/background.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>
#include <array>
#include <vector>

namespace pipeline {

namespace {
constexpr int kModelSize = 1024;
// mean=(0.485,0.456,0.406), std=(1,1,1) for R,G,B — exact values used by
// rembg's isnet-general-use session (rembg/sessions/dis_general_use.py),
// NOT the standard ImageNet std.
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
}  // namespace

struct BackgroundRemover::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "isnet"};
  Ort::SessionOptions sessionOptions;
  // mutable: Ort::Session::Run() isn't const-qualified even though invoking
  // the model doesn't change BackgroundRemover's logical state.
  mutable Ort::Session session{nullptr};
  std::string inputName;
  std::string outputName;

  explicit Impl(const std::string& modelPath)
      : session(env, modelPath.c_str(), sessionOptions) {
    Ort::AllocatorWithDefaultOptions allocator;
    inputName = session.GetInputNameAllocated(0, allocator).get();
    outputName = session.GetOutputNameAllocated(0, allocator).get();
  }
};

BackgroundRemover::BackgroundRemover(const std::string& modelPath)
    : impl_(new Impl(modelPath)) {}

BackgroundRemover::~BackgroundRemover() { delete impl_; }

cv::Mat BackgroundRemover::removeBackground(const cv::Mat& bgr) const {
  CV_Assert(bgr.channels() == 3);

  // Mirrors rembg BaseSession.normalize(): resize -> RGB -> divide by the
  // array's own max value (not a fixed 255) -> per-channel mean subtract.
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(kModelSize, kModelSize), 0, 0, cv::INTER_LANCZOS4);
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

  cv::Mat rgbF;
  rgb.convertTo(rgbF, CV_32FC3);
  double maxVal = 0.0;
  cv::minMaxLoc(rgbF.reshape(1), nullptr, &maxVal);
  if (maxVal <= 0.0) maxVal = 1.0;

  std::vector<float> inputData(static_cast<size_t>(3) * kModelSize * kModelSize);
  for (int y = 0; y < kModelSize; ++y) {
    const cv::Vec3f* row = rgbF.ptr<cv::Vec3f>(y);
    for (int x = 0; x < kModelSize; ++x) {
      for (int c = 0; c < 3; ++c) {
        float v = static_cast<float>(row[x][c] / maxVal) - kMean[c];
        inputData[static_cast<size_t>(c) * kModelSize * kModelSize + y * kModelSize + x] = v;
      }
    }
  }

  std::array<int64_t, 4> inputShape{1, 3, kModelSize, kModelSize};
  Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
      memInfo, inputData.data(), inputData.size(), inputShape.data(), inputShape.size());

  const char* inputNames[] = {impl_->inputName.c_str()};
  const char* outputNames[] = {impl_->outputName.c_str()};

  auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1,
                                     outputNames, 1);

  const float* outData = outputs[0].GetTensorData<float>();
  auto outShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  int outH = static_cast<int>(outShape[outShape.size() - 2]);
  int outW = static_cast<int>(outShape[outShape.size() - 1]);

  // ort_outs[0][:, 0, :, :] in the Python session — first channel only.
  cv::Mat pred(outH, outW, CV_32FC1, const_cast<float*>(outData));

  double mn = 0.0, mx = 0.0;
  cv::minMaxLoc(pred, &mn, &mx);
  double range = mx - mn;
  if (range <= 0.0) range = 1.0;

  // mask8 = ((pred - mn) / range) * 255, expressed as convertTo's scale+shift
  // so it materializes directly into a Mat instead of a lazy MatExpr.
  cv::Mat mask8;
  pred.convertTo(mask8, CV_8UC1, 255.0 / range, -mn * 255.0 / range);

  cv::Mat maskResized;
  cv::resize(mask8, maskResized, bgr.size(), 0, 0, cv::INTER_LANCZOS4);

  std::vector<cv::Mat> bgrChannels;
  cv::split(bgr, bgrChannels);
  bgrChannels.push_back(maskResized);

  cv::Mat result;
  cv::merge(bgrChannels, result);
  return result;
}

}  // namespace pipeline
