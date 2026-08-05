#include "pipeline/crop_composite.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/geometry/2d.hpp>  // boundingRect (moved out of imgproc.hpp in OpenCV 5)
#include <algorithm>
#include <cmath>
#include <vector>

namespace pipeline {

cv::Mat cropToProduct(const cv::Mat& bgra, double paddingPct) {
  CV_Assert(bgra.channels() == 4);

  std::vector<cv::Mat> channels;
  cv::split(bgra, channels);
  const cv::Mat& alpha = channels[3];

  std::vector<cv::Point> nonZero;
  cv::findNonZero(alpha, nonZero);
  if (nonZero.empty()) return bgra;

  cv::Rect bbox = cv::boundingRect(nonZero);

  int w = bgra.cols, h = bgra.rows;
  int padX = static_cast<int>(bbox.width * paddingPct);
  int padY = static_cast<int>(bbox.height * paddingPct);

  int left = std::max(0, bbox.x - padX);
  int top = std::max(0, bbox.y - padY);
  int right = std::min(w, bbox.x + bbox.width + padX);
  int bottom = std::min(h, bbox.y + bbox.height + padY);

  return bgra(cv::Rect(left, top, right - left, bottom - top)).clone();
}

cv::Mat placeOnWhite(const cv::Mat& product, cv::Size canvasSize, double fillPct) {
  cv::Mat canvas(canvasSize, CV_8UC3, cv::Scalar(255, 255, 255));

  int maxW = static_cast<int>(canvasSize.width * fillPct);
  int maxH = static_cast<int>(canvasSize.height * fillPct);

  int srcW = product.cols, srcH = product.rows;
  double scale = std::min(static_cast<double>(maxW) / srcW,
                           static_cast<double>(maxH) / srcH);
  scale = std::min(scale, 1.0);  // PIL's thumbnail() never upscales

  int thumbW = std::max(1, static_cast<int>(std::lround(srcW * scale)));
  int thumbH = std::max(1, static_cast<int>(std::lround(srcH * scale)));

  cv::Mat thumb;
  if (scale < 1.0) {
    cv::resize(product, thumb, cv::Size(thumbW, thumbH), 0, 0, cv::INTER_LANCZOS4);
  } else {
    thumb = product;
    thumbW = srcW;
    thumbH = srcH;
  }

  int ox = (canvasSize.width - thumbW) / 2;
  int oy = (canvasSize.height - thumbH) / 2;
  cv::Rect roiRect(ox, oy, thumbW, thumbH);
  cv::Mat roi = canvas(roiRect);

  if (thumb.channels() == 4) {
    std::vector<cv::Mat> ch;
    cv::split(thumb, ch);
    cv::Mat bgr;
    cv::merge(std::vector<cv::Mat>{ch[0], ch[1], ch[2]}, bgr);

    cv::Mat alphaF;
    ch[3].convertTo(alphaF, CV_32FC1, 1.0 / 255.0);
    cv::Mat alpha3;
    cv::cvtColor(alphaF, alpha3, cv::COLOR_GRAY2BGR);

    cv::Mat bgrF, roiF;
    bgr.convertTo(bgrF, CV_32FC3);
    roi.convertTo(roiF, CV_32FC3);

    cv::Mat blended = bgrF.mul(alpha3) + roiF.mul(cv::Scalar(1.0, 1.0, 1.0) - alpha3);
    blended.convertTo(roi, CV_8UC3);
  } else {
    thumb.copyTo(roi);
  }

  return canvas;
}

}  // namespace pipeline
