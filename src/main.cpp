#include <aws/core/Aws.h>
#include <drogon/drogon.h>
#include <json/json.h>

#include <cstdlib>
#include <string>

#include "api/process.hpp"
#include "pipeline/background.hpp"
#include "pipeline/hands.hpp"
#include "storage/s3.hpp"

namespace {
std::string envOr(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return v ? std::string(v) : fallback;
}

// Must match _MAX_BYTES in api/process.cpp — otherwise Drogon's own default
// (1 MB) rejects large uploads with a 413 before our handler ever sees them.
constexpr size_t kMaxRequestBodyBytes = 20 * 1024 * 1024;
}  // namespace

int main() {
  Aws::SDKOptions awsOptions;
  Aws::InitAPI(awsOptions);

  std::string modelsDir = envOr("MODELS_DIR", "/app/models");
  pipeline::BackgroundRemover bgRemover(modelsDir + "/isnet-general-use.onnx");
  pipeline::HandRemover handRemover(modelsDir + "/palm_detection_full.onnx",
                                     modelsDir + "/hand_landmark_full.onnx");

  storage::S3Storage storage;
  storage.ensureBucket();

  drogon::app().setClientMaxBodySize(kMaxRequestBodyBytes);
  drogon::app().setClientMaxMemoryBodySize(kMaxRequestBodyBytes);

  drogon::app().registerHandler(
      "/health",
      [](const drogon::HttpRequestPtr&,
         std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
        Json::Value body;
        body["status"] = "ok";
        callback(drogon::HttpResponse::newHttpJsonResponse(body));
      },
      {drogon::Get});

  api::registerProcessRoutes(bgRemover, handRemover, storage);

  int port = std::stoi(envOr("PORT", "8000"));
  LOG_INFO << "Starting server on port " << port;
  drogon::app().addListener("0.0.0.0", port).setThreadNum(1).run();

  Aws::ShutdownAPI(awsOptions);
  return 0;
}
