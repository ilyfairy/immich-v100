// croptest: GPU recognition-crop resize (prep::resize_crops) vs cv::resize INTER_LINEAR on random sizes, including
// exact 2x downscales (OpenCV's INTER_AREA fast path), equal sizes, upscales and rotated crops.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <opencv2/imgproc.hpp>
#include <random>
#include <vector>

#include "prep.cuh"

int main() {
  std::mt19937 rng(7);
  int fails = 0, cases = 0;
  for (int it = 0; it < 3000; ++it) {
    int w, h, rw;
    int kind = it % 6;
    if (kind == 0) { rw = 1 + rng() % 600; w = 2 * rw; h = 96; }            // exact 2x: INTER_AREA fast
    else if (kind == 1) { rw = 1 + rng() % 600; w = rw; h = 48; }           // same size
    else if (kind == 2) { w = 4 + rng() % 300; h = 4 + rng() % 40; rw = 1 + rng() % 1200; }  // upscale height
    else { w = 4 + rng() % 1500; h = 4 + rng() % 200; rw = 1 + rng() % 2048; }
    bool upright = kind == 5;
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3);
    for (auto& v : img) v = static_cast<uint8_t>(rng());
    // reference: crop == image (identity perspective), rotate, cv::resize, normalize
    cv::Mat m(h, w, CV_8UC3, img.data()), src = m;
    if (upright) cv::rotate(m, src, cv::ROTATE_90_COUNTERCLOCKWISE);
    int sw = src.cols, sh = src.rows, bw = rw + static_cast<int>(rng() % 5);
    cv::Mat rs;
    cv::resize(src, rs, cv::Size(rw, 48));
    std::vector<float> ref(static_cast<size_t>(3) * 48 * bw, 0.f), got(ref.size());
    const float kScale = static_cast<float>(1.0 / 127.5);
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < 48; ++y)
        for (int x = 0; x < rw; ++x) {
          float v = static_cast<float>(rs.ptr<uint8_t>(y)[x * 3 + (2 - c)]) * kScale;
          ref[(static_cast<size_t>(c) * 48 + y) * bw + x] = v - 1.0f;
        }
    prep::CropBox b{};
    double a[8] = {1, 0, 0, 0, 1, 0, 0, 0};
    std::memcpy(b.a, a, sizeof(a));
    b.cw = w; b.ch = h; b.upright = upright; b.rw = rw; b.bw = bw; b.tab = 0;
    std::vector<int> tab(3 * rw + 3 * 48);
    prep::resize_tables(sw, sh, rw, 48, &b.area2, tab.data());
    uint8_t *dimg, *dcrop; prep::CropBox* db; int* dt; float* dout;
    cudaMalloc(&dimg, img.size()); cudaMalloc(&dcrop, img.size()); cudaMalloc(&db, sizeof(b)); cudaMalloc(&dt, tab.size() * 4);
    cudaMalloc(&dout, ref.size() * 4);
    cudaMemcpy(dimg, img.data(), img.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db, &b, sizeof(b), cudaMemcpyHostToDevice);
    cudaMemcpy(dt, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dout, 0, ref.size() * 4);
    prep::perspective_crops(dimg, w, h, db, 1, static_cast<long long>(w) * h, dcrop, nullptr);
    prep::resize_crops(dcrop, db, dt, 1, static_cast<long long>(rw) * 48, dout, nullptr);
    cudaMemcpy(got.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dimg); cudaFree(dcrop); cudaFree(db); cudaFree(dt); cudaFree(dout);
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) bad += std::memcmp(&ref[i], &got[i], 4) != 0;
    ++cases;
    if (bad) {
      if (++fails <= 10) std::printf("FAIL kind %d: %dx%d%s -> %dx48 (area2 %d): %zu values differ\n", kind, w, h, upright ? " rot" : "", rw, b.area2, bad);
    }
  }
  std::printf("%d cases, %d failed\n", cases, fails);
  return fails != 0;
}
