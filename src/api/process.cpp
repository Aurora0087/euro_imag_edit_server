#include "api/process.hpp"

#include <drogon/drogon.h>
#include <opencv2/imgcodecs.hpp>
#include <json/json.h>

#include "pipeline/crop_composite.hpp"
#include "pipeline/lighting.hpp"

namespace api {

namespace {
constexpr size_t kMaxBytes = 20 * 1024 * 1024;
constexpr double kAutoDeleteAfterSeconds = 30 * 60;

drogon::HttpResponsePtr jsonError(drogon::HttpStatusCode code, const std::string& detail) {
  Json::Value body;
  body["detail"] = detail;
  auto resp = drogon::HttpResponse::newHttpJsonResponse(body);
  resp->setStatusCode(code);
  return resp;
}

void addCors(const drogon::HttpResponsePtr& resp) {
  resp->addHeader("Access-Control-Allow-Origin", "*");
  resp->addHeader("Access-Control-Allow-Methods", "*");
  resp->addHeader("Access-Control-Allow-Headers", "*");
}

}  // namespace

void registerProcessRoutes(const pipeline::BackgroundRemover& bgRemover,
                            const pipeline::HandRemover& handRemover,
                            const storage::S3Storage& storage) {
  drogon::app().registerHandler(
      "/api/process",
      [&bgRemover, &handRemover, &storage](
          const drogon::HttpRequestPtr& req,
          std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
        drogon::MultiPartParser fileParser;
        if (fileParser.parse(req) != 0 || fileParser.getFiles().empty()) {
          auto resp = jsonError(drogon::k400BadRequest, "No file provided");
          addCors(resp);
          callback(resp);
          return;
        }

        const auto& file = fileParser.getFiles()[0];
        std::string_view content = file.fileContent();
        if (content.size() > kMaxBytes) {
          auto resp = jsonError(drogon::k413RequestEntityTooLarge, "File too large — max 20 MB");
          addCors(resp);
          callback(resp);
          return;
        }

        cv::Mat raw(1, static_cast<int>(content.size()), CV_8UC1,
                    const_cast<char*>(content.data()));
        cv::Mat image = cv::imdecode(raw, cv::IMREAD_COLOR);
        if (image.empty()) {
          auto resp = jsonError(drogon::k400BadRequest, "Could not decode image");
          addCors(resp);
          callback(resp);
          return;
        }

        if (pipeline::isLowLight(image)) {
          image = pipeline::fixLighting(image);
        }

        cv::Mat noBg = bgRemover.removeBackground(image);
        cv::Mat clean = handRemover.removeHands(noBg);
        cv::Mat cropped = pipeline::cropToProduct(clean);
        cv::Mat final = pipeline::placeOnWhite(cropped);

        std::vector<uchar> encoded;
        cv::imencode(".jpg", final, encoded, {cv::IMWRITE_JPEG_QUALITY, 95});

        std::string imageId = drogon::utils::getUuid();
        std::string originalBytes(content.data(), content.size());
        std::string processedBytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());

        try {
          storage.upload("original/" + imageId + ".jpg", originalBytes, "image/jpeg");
          storage.upload("processed/" + imageId + ".jpg", processedBytes, "image/jpeg");
        } catch (const std::exception& e) {
          auto resp = jsonError(drogon::k502BadGateway, e.what());
          addCors(resp);
          callback(resp);
          return;
        }

        drogon::app().getLoop()->runAfter(kAutoDeleteAfterSeconds, [&storage, imageId]() {
          storage.remove({"original/" + imageId + ".jpg", "processed/" + imageId + ".jpg"});
          LOG_INFO << "Auto-deleted images for job " << imageId << " after 30 min";
        });

        Json::Value body;
        body["id"] = imageId;
        body["original_url"] = "/api/images/" + imageId + "/original";
        body["processed_url"] = "/api/images/" + imageId + "/processed";

        auto resp = drogon::HttpResponse::newHttpJsonResponse(body);
        addCors(resp);
        callback(resp);
      },
      {drogon::Post});

  drogon::app().registerHandler(
      "/api/images/{1}/{2}",
      [&storage](const drogon::HttpRequestPtr& req,
                 std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                 std::string imageId, std::string kind) {
        if (kind != "original" && kind != "processed") {
          auto resp = drogon::HttpResponse::newHttpResponse();
          resp->setStatusCode(drogon::k404NotFound);
          addCors(resp);
          callback(resp);
          return;
        }

        auto result = storage.download(kind + "/" + imageId + ".jpg");
        if (!result) {
          auto resp = jsonError(drogon::k404NotFound, "Image not found or already deleted");
          addCors(resp);
          callback(resp);
          return;
        }

        auto resp = drogon::HttpResponse::newHttpResponse();
        resp->setBody(std::move(result->first));
        resp->setContentTypeString(result->second);
        addCors(resp);
        callback(resp);
      },
      {drogon::Get});
}

}  // namespace api
