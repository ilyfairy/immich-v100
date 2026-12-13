// check <models_dir> <model> <input.npy> <out_dir> [--all] [--iters N] [--v2 [--fp16] [--tc] [--gemm] [--splitk] [--argmax] [--profile]]
// Runs one engine on one input (<model>.json / .bin in models_dir), writes the outputs (and with --all every node
// output) as .npy plus manifest.txt, and reports the average run time. Default: the FP32 reference engine (v1).
// --v2: the optimized engine, with --fp16 (FP16 activations), --tc (tensor-core convolutions), --gemm (tensor-core
// linear layers), --splitk (split-K), --argmax (fused softmax-argmax: the output is not written), --profile (per-step
// times).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "engine.h"
#include "engine2.h"
#include "npy.h"

namespace fs = std::filesystem;

static std::string sanitize(std::string s) {
  for (auto& c : s)
    if (!isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') c = '_';
  return s;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: check <models_dir> <model> <input.npy> <out_dir> [--all] [--iters N] [--v2 [--fp16] [--tc] [--gemm] [--splitk] "
                         "[--argmax] [--profile]]\n");
    return 2;
  }
  std::string models = argv[1], name = argv[2], input = argv[3], outdir = argv[4];
  bool all = false, v2 = false, prof = false, fp16 = false, tc = false, argmax = false, gemm = false, splitk = false;
  int iters = 1;
  try {
  for (int i = 5; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--all") all = true;
    else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::stoi(argv[++i]));
    else if (a == "--v2") v2 = true;
    else if (a == "--profile") prof = true;
    else if (a == "--fp16") fp16 = true;
    else if (a == "--tc") tc = true;
    else if (a == "--argmax") argmax = true;
    else if (a == "--gemm") gemm = true;
    else if (a == "--splitk") splitk = true;
  }
    auto x = npy::load(input);
    if (x.dtype != "<f4") throw std::runtime_error("input must be float32");
    std::unique_ptr<iv100::IEngine> engp;
    if (v2) engp = std::make_unique<iv100::Engine2>(models + "/" + name + ".json", models + "/" + name + ".bin", fp16);
    else engp = std::make_unique<iv100::Engine>(models + "/" + name + ".json", models + "/" + name + ".bin");
    if (v2 && tc) static_cast<iv100::Engine2&>(*engp).set_tc(true);
    if (v2 && argmax) static_cast<iv100::Engine2&>(*engp).set_fused_argmax(true);
    if (v2 && gemm) static_cast<iv100::Engine2&>(*engp).set_gemm_tc(true);
    if (v2 && splitk) static_cast<iv100::Engine2&>(*engp).set_split_k(true);
    iv100::IEngine& eng = *engp;
    auto t0 = std::chrono::steady_clock::now();
    eng.prepare(x.shape, all);
    auto t1 = std::chrono::steady_clock::now();
    const float* data = reinterpret_cast<const float*>(x.data.data());
    eng.run(data);  // warm-up (cuDNN/cuBLAS lazy init)
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) eng.run(data);
    auto t3 = std::chrono::steady_clock::now();
    double prep = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double run = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
    if (prof && v2) std::printf("%s", static_cast<iv100::Engine2&>(eng).profile(data).c_str());
    std::printf("%s input %s: prepare %.1f ms, run %.2f ms (avg of %d), device buffers %.1f MB\n", name.c_str(), input.c_str(),
                prep, run, iters, eng.device_bytes() / 1e6);
    fs::create_directories(outdir);
    std::ofstream man(outdir + "/manifest.txt");
    std::vector<std::string> names;
    if (all)
      for (auto& v : eng.node_outputs())
        if (v.device) names.push_back(v.name);
    if (!argmax)
      for (auto& o : eng.outputs()) names.push_back(o);
    std::vector<float> buf;
    for (auto& n : names) {
      auto shape = eng.fetch(n, buf);
      std::string file = sanitize(n) + ".npy";
      npy::save(outdir + "/" + file, "<f4", shape, buf.data(), buf.size() * sizeof(float));
      man << n << "\t" << file << "\n";
    }
    std::printf("wrote %zu tensors to %s\n", names.size(), outdir.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
