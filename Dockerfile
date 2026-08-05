FROM archlinux:latest AS builder

RUN pacman -Syu --noconfirm --needed \
    base-devel git cmake pkgconf \
    openssl zlib jsoncpp util-linux-libs c-ares sqlite \
    opencv onnxruntime-cpu \
    aws-sdk-cpp aws-sdk-cpp-s3 aws-sdk-cpp-core \
    && pacman -Scc --noconfirm

# Drogon isn't in the official Arch repos; build it from source (its own
# AUR PKGBUILD refuses to run as root, which a Docker build always is).
RUN git clone --depth 1 --recurse-submodules https://github.com/drogon/drogon.git /tmp/drogon || \
    git clone --depth 1 --recurse-submodules https://github.com/drogonframework/drogon.git /tmp/drogon
RUN cmake -S /tmp/drogon -B /tmp/drogon/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_ORM=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_CTL=OFF \
    && cmake --build /tmp/drogon/build -j"$(nproc)" \
    && cmake --install /tmp/drogon/build \
    && rm -rf /tmp/drogon

WORKDIR /app
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j"$(nproc)"

FROM archlinux:latest

RUN pacman -Syu --noconfirm --needed \
    curl \
    openssl zlib jsoncpp util-linux-libs c-ares sqlite \
    opencv onnxruntime-cpu \
    aws-sdk-cpp aws-sdk-cpp-s3 aws-sdk-cpp-core \
    && pacman -Scc --noconfirm

COPY --from=builder /usr/local/lib/libdrogon* /usr/local/lib/
COPY --from=builder /usr/local/lib/libtrantor* /usr/local/lib/
RUN ldconfig

WORKDIR /app
COPY --from=builder /app/build/server ./server
COPY models ./models

# isnet-general-use.onnx (~170MB) isn't committed to the repo — it exceeds
# GitHub's file size limit — so fetch it from rembg's own release assets at
# build time instead (same model, same source rembg itself downloads from).
RUN curl -fL -o models/isnet-general-use.onnx \
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx \
    && echo "fc16ebd8b0c10d971d3513d564d01e29  models/isnet-general-use.onnx" | md5sum -c -

ENV MODELS_DIR=/app/models
EXPOSE 8000
ENV PORT=8000

CMD ["./server"]
