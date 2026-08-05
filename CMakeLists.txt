cmake_minimum_required(VERSION 3.20)
project(auto_image_edit_api LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Drogon REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(AWSSDK REQUIRED COMPONENTS s3)

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS /usr/include /usr/local/include
  PATH_SUFFIXES onnxruntime)
find_library(ONNXRUNTIME_LIB onnxruntime
  PATHS /usr/lib /usr/local/lib)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR "onnxruntime not found (looked for onnxruntime_cxx_api.h and libonnxruntime)")
endif()

add_library(pipeline
  src/pipeline/lighting.cpp
  src/pipeline/crop_composite.cpp
  src/pipeline/background.cpp
  src/pipeline/hands.cpp
)
target_include_directories(pipeline PUBLIC include PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(pipeline PUBLIC ${OpenCV_LIBS} PRIVATE ${ONNXRUNTIME_LIB})

add_library(storage
  src/storage/s3.cpp
)
target_include_directories(storage PUBLIC include)
target_link_libraries(storage PUBLIC ${AWSSDK_LINK_LIBRARIES})

add_executable(server
  src/main.cpp
  src/api/process.cpp
)
target_include_directories(server PRIVATE include)
target_link_libraries(server PRIVATE Drogon::Drogon pipeline storage)
