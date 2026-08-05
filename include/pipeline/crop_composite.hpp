#pragma once

#include <opencv2/core.hpp>

namespace pipeline {

// Mirrors server/app/pipeline/crop_composite.py.
// bgra: 4-channel BGRA image. Crops to the bounding box of non-zero alpha,
// padded by paddingPct of the bbox's own width/height. Returns the input
// unchanged if fully transparent.
cv::Mat cropToProduct(const cv::Mat& bgra, double paddingPct = 0.01);

// product: BGR or BGRA. Composites onto a white canvasSize BGR canvas,
// downscaled (never upscaled) to fit within fillPct of the canvas, centered,
// alpha-blended if the input has an alpha channel.
cv::Mat placeOnWhite(const cv::Mat& product, cv::Size canvasSize = {1000, 1000},
                      double fillPct = 0.97);

}  // namespace pipeline
