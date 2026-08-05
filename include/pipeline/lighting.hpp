#pragma once

#include <opencv2/core.hpp>

namespace pipeline {

// Mirrors server/app/pipeline/lighting.py exactly: same CLAHE params, same
// L-channel mean threshold. Mat must be 8-bit BGR (OpenCV's native decode order).
bool isLowLight(const cv::Mat& bgr);
cv::Mat fixLighting(const cv::Mat& bgr);

}  // namespace pipeline
