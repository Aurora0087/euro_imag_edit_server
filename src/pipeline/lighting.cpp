#include "pipeline/lighting.hpp"

#include <opencv2/imgproc.hpp>
#include <vector>

namespace pipeline {

namespace {
constexpr double kLowLightThreshold = 80.0;
}

bool isLowLight(const cv::Mat& bgr) {
  cv::Mat lab;
  cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
  return cv::mean(lab)[0] < kLowLightThreshold;
}

cv::Mat fixLighting(const cv::Mat& bgr) {
  cv::Mat lab;
  cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);

  std::vector<cv::Mat> channels;
  cv::split(lab, channels);

  cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
  cv::Mat lEnhanced;
  clahe->apply(channels[0], lEnhanced);
  channels[0] = lEnhanced;

  cv::Mat enhancedLab;
  cv::merge(channels, enhancedLab);

  cv::Mat result;
  cv::cvtColor(enhancedLab, result, cv::COLOR_Lab2BGR);
  return result;
}

}  // namespace pipeline
