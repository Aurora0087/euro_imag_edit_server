#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace storage {

// Mirrors server/app/storage/s3.py's S3Storage. Requires Aws::InitAPI() to
// have been called before construction and Aws::ShutdownAPI() after the
// last instance is destroyed (done once in main()).
class S3Storage {
 public:
  S3Storage();
  ~S3Storage();

  // Throws std::runtime_error if the bucket doesn't exist.
  void ensureBucket() const;

  void upload(const std::string& objectName, const std::string& data,
              const std::string& contentType) const;

  void remove(const std::vector<std::string>& objectNames) const;

  // Returns (body, contentType), or std::nullopt if the object is missing.
  std::optional<std::pair<std::string, std::string>> download(const std::string& objectName) const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace storage
