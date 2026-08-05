#include "storage/s3.hpp"

#include <aws/core/auth/AWSCredentials.h>
#include <aws/core/utils/memory/stl/AWSStringStream.h>
#include <aws/s3/S3Client.h>
#include <aws/s3/S3ClientConfiguration.h>
#include <aws/s3/model/DeleteObjectsRequest.h>
#include <aws/s3/model/GetObjectRequest.h>
#include <aws/s3/model/HeadBucketRequest.h>
#include <aws/s3/model/ObjectIdentifier.h>
#include <aws/s3/model/PutObjectRequest.h>

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace storage {

namespace {
std::string envOr(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return v ? std::string(v) : fallback;
}
}  // namespace

struct S3Storage::Impl {
  Aws::S3::S3Client client;
  std::string bucket;

  Impl()
      : client(makeCredentials(), nullptr, makeClientConfig()),
        bucket(envOr("S3_BUCKET", "product-images")) {}

  static Aws::Auth::AWSCredentials makeCredentials() {
    return Aws::Auth::AWSCredentials(envOr("AWS_ACCESS_KEY_ID", ""),
                                      envOr("AWS_SECRET_ACCESS_KEY", ""));
  }

  static Aws::S3::S3ClientConfiguration makeClientConfig() {
    Aws::S3::S3ClientConfiguration config;
    config.region = envOr("AWS_REGION", "us-east-1");
    // Optional: point at an S3-compatible endpoint (e.g. MinIO) for local
    // testing. Unset in production, where real AWS S3 is used directly.
    std::string endpoint = envOr("S3_ENDPOINT_URL", "");
    if (!endpoint.empty()) {
      config.endpointOverride = endpoint;
      config.useVirtualAddressing = false;
    }
    return config;
  }
};

S3Storage::S3Storage() : impl_(new Impl()) {}
S3Storage::~S3Storage() { delete impl_; }

void S3Storage::ensureBucket() const {
  Aws::S3::Model::HeadBucketRequest req;
  req.SetBucket(impl_->bucket);
  auto outcome = impl_->client.HeadBucket(req);
  if (!outcome.IsSuccess()) {
    throw std::runtime_error("S3 bucket '" + impl_->bucket +
                              "' does not exist or is inaccessible: " +
                              outcome.GetError().GetMessage());
  }
}

void S3Storage::upload(const std::string& objectName, const std::string& data,
                        const std::string& contentType) const {
  Aws::S3::Model::PutObjectRequest req;
  req.SetBucket(impl_->bucket);
  req.SetKey(objectName);
  req.SetContentType(contentType);
  req.SetContentLength(static_cast<long long>(data.size()));

  auto body = Aws::MakeShared<Aws::StringStream>("S3UploadBody", data);
  req.SetBody(body);

  auto outcome = impl_->client.PutObject(req);
  if (!outcome.IsSuccess()) {
    throw std::runtime_error("S3 upload failed for '" + objectName + "': " +
                              outcome.GetError().GetMessage());
  }
}

void S3Storage::remove(const std::vector<std::string>& objectNames) const {
  if (objectNames.empty()) return;

  Aws::S3::Model::Delete deleteObj;
  for (const auto& name : objectNames) {
    Aws::S3::Model::ObjectIdentifier id;
    id.SetKey(name);
    deleteObj.AddObjects(id);
  }
  deleteObj.SetQuiet(true);

  Aws::S3::Model::DeleteObjectsRequest req;
  req.SetBucket(impl_->bucket);
  req.SetDelete(deleteObj);
  impl_->client.DeleteObjects(req);
}

std::optional<std::pair<std::string, std::string>> S3Storage::download(
    const std::string& objectName) const {
  Aws::S3::Model::GetObjectRequest req;
  req.SetBucket(impl_->bucket);
  req.SetKey(objectName);

  auto outcome = impl_->client.GetObject(req);
  if (!outcome.IsSuccess()) {
    auto errType = outcome.GetError().GetErrorType();
    if (errType == Aws::S3::S3Errors::NO_SUCH_KEY || errType == Aws::S3::S3Errors::RESOURCE_NOT_FOUND) {
      return std::nullopt;
    }
    throw std::runtime_error("S3 download failed for '" + objectName + "': " +
                              outcome.GetError().GetMessage());
  }

  auto& result = outcome.GetResult();
  std::string contentType = result.GetContentType();
  if (contentType.empty()) contentType = "image/jpeg";

  std::ostringstream oss;
  oss << result.GetBody().rdbuf();
  return std::make_pair(oss.str(), contentType);
}

}  // namespace storage
