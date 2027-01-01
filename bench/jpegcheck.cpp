// Usage: jpegcheck <directory>. Compare CUDA reconstruction with the RGB decoder before resizing.
#include "pil.h"
#include "prep.cuh"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
  uint8_t* data = nullptr;
  explicit Buffer(size_t size) { check(cudaMalloc(&data, size)); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
}  // namespace

int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  if (argc != 2) {
    std::fprintf(stderr, "usage: jpegcheck <directory>\n");
    return 2;
  }
  int count = 0, skipped = 0, rgb = 0;
  for (const auto& file : fs::directory_iterator(argv[1])) {
    if (!file.is_regular_file()) continue;
    std::ifstream f(file.path(), std::ios::binary);
    std::vector<uint8_t> src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<uint8_t> ref, decoded;
    int w = 0, h = 0, rw = 0, rh = 0, pitch = 0;
    const bool expected = pil::decode_jpeg(src.data(), src.size(), [&](size_t n) {
      ref.resize(n);
      return ref.data();
    }, rw, rh);
    const bool ok = pil::decode_jpeg(src.data(), src.size(), [&](size_t n) {
      decoded.resize(n);
      return decoded.data();
    }, w, h, {}, &pitch);
    if (expected != ok || (ok && (w != rw || h != rh))) {
      std::fprintf(stderr, "decoder status or size mismatch: %s\n", file.path().string().c_str());
      return 1;
    }
    if (!ok) { ++skipped; continue; }
    if (pitch) {
      Buffer input(decoded.size()), output(ref.size());
      check(cudaMemcpy(input.data, decoded.data(), decoded.size(), cudaMemcpyHostToDevice));
      prep::jpeg420_rgb(input.data, output.data, w, h, pitch, nullptr);
      check(cudaGetLastError());
      decoded.resize(ref.size());
      check(cudaMemcpy(decoded.data(), output.data, ref.size(), cudaMemcpyDeviceToHost));
      ++count;
    } else {
      ++rgb;
    }
    if (ref != decoded) {
      const auto diff = std::mismatch(ref.begin(), ref.end(), decoded.begin(), decoded.end());
      std::fprintf(stderr, "RGB mismatch: %s at byte %zu\n", file.path().string().c_str(),
                   static_cast<size_t>(diff.first - ref.begin()));
      return 1;
    }
  }
  std::printf("Identical RGB: %d CUDA 4:2:0, %d RGB fallback; %d rejected by both decoders\n", count, rgb, skipped);
  return count ? 0 : 2;
}
