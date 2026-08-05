#pragma once

#include "pipeline/background.hpp"
#include "pipeline/hands.hpp"
#include "storage/s3.hpp"

namespace api {

// Registers POST /api/process and GET /api/images/{id}/{kind}, mirroring
// server/app/api/process.py. References must outlive the Drogon app.
void registerProcessRoutes(const pipeline::BackgroundRemover& bgRemover,
                            const pipeline::HandRemover& handRemover,
                            const storage::S3Storage& storage);

}  // namespace api
