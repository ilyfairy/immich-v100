// ocr <models_dir> <out.json> <image_dir_or_files...> [--res N] [--repeat N] [--engine 1|2] [--fp16|--fp16-det|--fp16-rec]
// Runs the end-to-end pipeline on every image (first pass warms up all shapes), then times `repeat` more passes.
// --engine 1: the FP32 reference engine; --fp16*: FP16 detection and / or recognition (not bit-exact).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "ocr.h"
#include <opencv2/core.hpp>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--cvinfo") { std::printf("%s\n", cv::getBuildInformation().c_str()); return 0; }
  if (argc < 4) {
    std::fprintf(stderr, "usage: ocr <models_dir> <out.json> <dir|files...> [--res N] [--repeat N] [--engine 1|2] [--fp16|--fp16-det|--fp16-rec]\n");
    return 2;
  }
  iv100::OcrOptions opt;
  int repeat = 1;
  std::vector<fs::path> files;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--res" && i + 1 < argc) opt.max_resolution = std::stoi(argv[++i]);
    else if (a == "--repeat" && i + 1 < argc) repeat = std::max(1, std::stoi(argv[++i]));
    else if (a == "--engine" && i + 1 < argc) opt.engine = std::stoi(argv[++i]);
    else if (a == "--fp16") opt.fp16_det = opt.fp16_rec = true;
    else if (a == "--fp16-det") opt.fp16_det = true;
    else if (a == "--fp16-rec") opt.fp16_rec = true;
    else if (fs::is_directory(a)) {
      for (auto& e : fs::directory_iterator(a)) {
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(e.path());
      }
    } else files.emplace_back(a);
  }
  std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
    auto sa = a.stem().string(), sb = b.stem().string();
    return sa.size() != sb.size() ? sa.size() < sb.size() : sa < sb;
  });
  if (files.empty()) {
    std::fprintf(stderr, "ocr: no images (.jpg, .jpeg, .png)\n");
    return 2;
  }
  try {
    std::vector<std::vector<uint8_t>> data;
    for (auto& f : files) {
      std::ifstream in(f, std::ios::binary);
      data.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    iv100::Ocr ocr(argv[1], opt);
    auto run = [&](size_t i) {  // an image the pipeline refuses (e.g. a CMYK JPEG) stops the run, naming the file
      try {
        return ocr.run_encoded(data[i]);
      } catch (const std::exception& e) {
        throw std::runtime_error(files[i].string() + ": " + e.what());
      }
    };
    auto t0 = std::chrono::steady_clock::now();
    std::vector<iv100::OcrResult> results;
    for (size_t i = 0; i < data.size(); ++i) results.push_back(run(i));  // warm-up: creates every engine shape
    double warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<double> per_image;
    double sums[7] = {};
    for (int r = 0; r < repeat; ++r)
      for (size_t i = 0; i < data.size(); ++i) {
        auto t = std::chrono::steady_clock::now();
        results[i] = run(i);
        per_image.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        auto& x = results[i];
        double v[7] = {x.t_decode, x.t_det_pre, x.t_det, x.t_det_post, x.t_rec_pre, x.t_rec, x.t_rec_post};
        for (int k = 0; k < 7; ++k) sums[k] += v[k];
      }
    std::vector<double> sorted = per_image;
    std::sort(sorted.begin(), sorted.end());
    double n = static_cast<double>(per_image.size());
    double mean = 0;
    for (double v : per_image) mean += v;
    mean /= n;
    std::printf("%zu images x %d: median %.1f ms, mean %.1f ms (warm-up pass %.0f ms)\n", data.size(), repeat, sorted[sorted.size() / 2], mean, warm);
    const char* names[7] = {"decode", "det_pre", "det", "det_post", "rec_pre", "rec", "rec_post"};
    std::printf("  stage means:");
    for (int k = 0; k < 7; ++k) std::printf(" %s %.1f", names[k], sums[k] / n);
    std::printf(" ms\n");
    nlohmann::json out;
    out["max_resolution"] = opt.max_resolution;
    out["median_ms"] = sorted[sorted.size() / 2];
    out["mean_ms"] = mean;
    for (size_t i = 0; i < files.size(); ++i) {
      auto& r = results[i];
      nlohmann::json j;
      j["size"] = {r.width, r.height};
      j["det_boxes"] = nlohmann::json::array();
      for (auto& q : r.det_boxes) j["det_boxes"].push_back({{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}});
      j["det_scores"] = r.det_scores;
      j["texts"] = r.texts;
      j["text_scores"] = r.text_scores;
      j["boxes"] = nlohmann::json::array();  // box of every kept text line
      for (auto& q : r.boxes) j["boxes"].push_back({{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}});
      out["images"][files[i].filename().string()] = j;
    }
    const fs::path dst = argv[2];
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path());
    std::ofstream f(dst, std::ios::binary);
    f << out.dump(1);
    if (!f.flush()) throw std::runtime_error("cannot write " + dst.string());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
