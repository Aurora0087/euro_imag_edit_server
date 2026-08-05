#pragma once

#include <opencv2/core.hpp>
#include <string>

namespace pipeline {

// Loads the isnet-general-use ONNX model once and reuses the session.
// modelPath must point at isnet-general-use.onnx (see models/README.md).
class BackgroundRemover {
 public:
  explicit BackgroundRemover(const std::string& modelPath);
  ~BackgroundRemover();

  // bgr: 3-channel 8-bit input. Returns 4-channel BGRA with the predicted
  // alpha matte applied (background pixels keep their original color with
  // alpha=0, matching rembg's behavior).
  cv::Mat removeBackground(const cv::Mat& bgr) const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace pipeline
