#pragma once

#include <opencv2/core.hpp>
#include <string>

namespace pipeline {

// Reimplements MediaPipe Hands (palm_detection_full + hand_landmark_full,
// via ONNX ports of the original .tflite models) without the MediaPipe
// framework/Bazel dependency. See server/app/pipeline/background.py's
// remove_hands() for the Python reference this mirrors.
class HandRemover {
 public:
  HandRemover(const std::string& palmModelPath, const std::string& landmarkModelPath);
  ~HandRemover();

  // bgra: 4-channel BGRA. Detects up to 2 hands and zeros their (dilated)
  // convex-hull region in the alpha channel. Returns the input unchanged if
  // no hands are found or detection fails for any reason (matches the
  // Python's broad try/except fallback).
  cv::Mat removeHands(const cv::Mat& bgra) const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace pipeline
