// face <models_dir> <image dir> <out.json> [--min-score S] [--repeat N] [--no-rec]
// Face detection + recognition of every JPEG and PNG in the directory (sorted by name), written in the format of
// tools/face_reference.py: {"images": {name: {"faces": [{"box", "score", "landmarks", "embedding"}], "width", "height"}}},
// plus timings.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "face.h"
#include "nlohmann/json.hpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: face <models_dir> <image dir> <out.json> [--min-score S] [--repeat N] [--no-rec]\n");
    return 2;
  }
  int repeat = 1;
  float min_score = 0.7f;
  bool rec = true;
  for (int i = 4; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--repeat" && i + 1 < argc) repeat = std::stoi(argv[++i]);
    else if (a == "--min-score" && i + 1 < argc) min_score = std::stof(argv[++i]);
    else if (a == "--no-rec") rec = false;
  }
  try {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(argv[2])) {
      std::string x = e.path().extension().string();
      std::transform(x.begin(), x.end(), x.begin(), ::tolower);
      if (x == ".jpg" || x == ".jpeg" || x == ".png") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) { return a.filename().string() < b.filename().string(); });
    auto t0 = std::chrono::steady_clock::now();
    iv100::Face face(argv[1]);
    std::printf("load %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    nlohmann::json out;
    out["model"] = "antelopev2";
    out["min_score"] = min_score;
    out["images"] = nlohmann::json::object();
    std::vector<double> tm;
    double s[5] = {0, 0, 0, 0, 0};
    int skipped = 0, fallbacks = 0, nfaces = 0;
    for (int r = 0; r < repeat; ++r) {
      for (size_t i = 0; i < files.size(); ++i) {
        std::ifstream f(files[i], std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        iv100::FaceTimes t;
        std::vector<iv100::FaceResult> faces;
        int w = 0, h = 0;
        auto a = std::chrono::steady_clock::now();
        bool ok = face.run_encoded(data.data(), data.size(), min_score, rec, faces, &w, &h, &t);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        if (!ok) { ++skipped; continue; }
        fallbacks += face.tc_fallback();
        if (r == 0) {
          nlohmann::json fj = nlohmann::json::array();
          for (auto& x : faces) {
            fj.push_back({{"box", std::vector<float>(x.box, x.box + 4)}, {"score", x.score},
                          {"landmarks", std::vector<float>(x.landmarks, x.landmarks + 10)}, {"embedding", x.embedding}});
          }
          nfaces += static_cast<int>(faces.size());
          out["images"][files[i].filename().string()] = {{"faces", fj}, {"width", w}, {"height", h}};
        }
        if (r == 0 && i == 0 && repeat > 1) continue;  // warm-up
        tm.push_back(ms);
        s[0] += t.decode; s[1] += t.pre; s[2] += t.det; s[3] += t.post; s[4] += t.rec;
      }
    }
    const fs::path dst = argv[3];
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path());
    std::ofstream of(dst, std::ios::binary);
    of << out.dump();
    if (!of.flush()) throw std::runtime_error("cannot write " + dst.string());
    std::sort(tm.begin(), tm.end());
    const double n = static_cast<double>(tm.size());
    if (!tm.empty())
      std::printf("%zu images x %d (%d faces): median %.1f ms, mean %.1f ms (decode %.1f, pre %.1f, det %.1f, post %.2f, rec %.1f); %d not handled, %d fp32 fallbacks\n",
                  files.size(), repeat, nfaces, tm[tm.size() / 2], (s[0] + s[1] + s[2] + s[3] + s[4]) / n, s[0] / n, s[1] / n, s[2] / n, s[3] / n, s[4] / n,
                  skipped, fallbacks);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
