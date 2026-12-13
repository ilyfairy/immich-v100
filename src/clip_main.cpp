// clip <models_dir> <image dir> <out_prefix> [--repeat N]
// CLIP visual embeddings of every JPEG and PNG in the directory (sorted by name): <out_prefix>.npy [n, 1152] float32,
// <out_prefix>.txt (file names), <out_prefix>_in0.npy (preprocessed input of the first image, NHWC), timings.
// Images the GPU path does not handle (left to Immich ML by the service) keep an all-zero row.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "clip.h"
#include "npy.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: clip <models_dir> <image dir> <out_prefix> [--repeat N]\n");
    return 2;
  }
  int repeat = 1;
  for (int i = 4; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--repeat") repeat = std::stoi(argv[i + 1]);
  try {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(argv[2])) {
      std::string x = e.path().extension().string();
      std::transform(x.begin(), x.end(), x.begin(), ::tolower);
      if (x == ".jpg" || x == ".jpeg" || x == ".png") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) { return a.filename().string() < b.filename().string(); });
    if (const fs::path dir = fs::path(argv[3]).parent_path(); !dir.empty()) fs::create_directories(dir);
    auto t0 = std::chrono::steady_clock::now();
    iv100::Clip clip(argv[1]);
    std::printf("load %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    std::vector<float> emb(files.size() * iv100::Clip::kDim);
    std::vector<double> tm;
    double sd = 0, sp = 0, sm = 0;
    int skipped = 0, fallbacks = 0;
    for (int r = 0; r < repeat; ++r) {
      for (size_t i = 0; i < files.size(); ++i) {
        std::ifstream f(files[i], std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        iv100::ClipTimes t;
        auto a = std::chrono::steady_clock::now();
        bool ok = clip.run_encoded(data.data(), data.size(), emb.data() + i * iv100::Clip::kDim, &t);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        if (!ok) { ++skipped; continue; }
        fallbacks += clip.tc_fallback();
        if (r == 0 && i == 0) {
          std::vector<float> in(static_cast<size_t>(iv100::Clip::kSize) * iv100::Clip::kSize * 3);
          clip.last_input(in.data());
          npy::save(std::string(argv[3]) + "_in0.npy", "<f4", {iv100::Clip::kSize, iv100::Clip::kSize, 3}, in.data(), in.size() * 4);
        }
        if (r == 0 && i == 0 && repeat > 1) continue;  // first image of a timed run: warm-up
        tm.push_back(ms);
        sd += t.decode; sp += t.pre; sm += t.model;
      }
    }
    npy::save(std::string(argv[3]) + ".npy", "<f4", {static_cast<int64_t>(files.size()), iv100::Clip::kDim}, emb.data(), emb.size() * 4);
    std::ofstream names(std::string(argv[3]) + ".txt");
    for (auto& p : files) names << p.filename().string() << "\n";
    if (!names.flush()) throw std::runtime_error(std::string("cannot write ") + argv[3] + ".txt");
    std::sort(tm.begin(), tm.end());
    const double n = static_cast<double>(tm.size());
    if (!tm.empty())
      std::printf("%zu images x %d: median %.1f ms, mean %.1f ms (decode %.1f, pre %.1f, model %.1f); %d not handled, %d fp32 fallbacks\n",
                  files.size(), repeat, tm[tm.size() / 2], (sd + sp + sm) / n, sd / n, sp / n, sm / n, skipped, fallbacks);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
