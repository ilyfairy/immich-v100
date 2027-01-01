// Engine v2: FP16 + NHWC + fused pointwise programs + LayerNorm fusion + cuDNN measured algorithms + CUDA Graph.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine.h"  // ValueInfo

namespace iv100 {

// Growable device memory with a stable base address (CUDA virtual memory management: one reserved address range,
// physical memory mapped onto its end on demand). Engines that never run at the same time - same stream - share one
// arena, so their plans overlap instead of adding up, and growing it never moves memory a captured graph points to.
class DeviceArena {
 public:
  explicit DeviceArena(size_t reserve_bytes = 8ull << 30);
  ~DeviceArena();
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
  static bool supported();  // the device supports virtual memory management
  char* base() const { return reinterpret_cast<char*>(base_); }
  void ensure(size_t bytes);  // map physical memory so that [base, base + bytes) is usable

 private:
  unsigned long long base_ = 0;
  size_t reserved_ = 0, mapped_ = 0, gran_ = 0;
  int device_ = 0;
  std::vector<unsigned long long> handles_;
};

class Engine2 : public IEngine {
 public:
  // fp16 = true: FP16 activations/weights (tensor cores); false: FP32 throughout (matches the FP32 reference)
  Engine2(const std::string& graph_json, const std::string& weights_bin, bool fp16 = false);
  ~Engine2();
  Engine2(const Engine2&) = delete;
  Engine2& operator=(const Engine2&) = delete;

  // Before prepare(): place this engine's activations, workspaces and cuBLAS workspace in `arena` and run on `stream`
  // (not owned). Every engine sharing the arena must use the same stream, so their runs never overlap. dnn / blas:
  // cudnnHandle_t / cublasHandle_t bound to `stream`, shared by those engines (not owned; a cuBLAS handle costs
  // 8 MB, a cuDNN handle 1.6 MB of device memory) - each engine points the cuBLAS workspace at its own arena slice
  // before capturing its graph.
  void share(std::shared_ptr<DeviceArena> arena, cudaStream_t stream, void* dnn = nullptr, void* blas = nullptr);
  // Builds the plan for one input shape. Once per engine (another shape: another engine; engines of the same files
  // share the parsed graph and the device weights). If it throws, the engine cannot be used.
  void prepare(const std::vector<int64_t>& input_shape, bool keep_all = false) override;
  void run(const float* host_input, bool sync = true) override;  // host fp32 NCHW input
  // Copy a value to host as fp32 in logical (NCHW) order.
  std::vector<int64_t> fetch(const std::string& name, std::vector<float>& out) const override;
  float* device(const std::string& name) const override;  // only for fp32 plain values (e.g. the recognition softmax)
  const std::vector<std::string>& outputs() const override;
  std::vector<ValueInfo> node_outputs() const override;
  std::vector<int64_t> shape(const std::string& name) const;
  size_t device_bytes() const override;
  cudaStream_t stream() const override;
  std::string mem_summary() const;  // device memory of this engine's plan (MB per category)
  // When enabled before prepare(): a final Softmax that is a graph output is replaced by a fused argmax; its output
  // is not materialized and argmax_idx()/argmax_prob() hold one (index, probability) per row instead.
  void set_fused_argmax(bool on);
  // Before prepare(): run only the part of the graph from value `input` (empty: the graph input; fed like it - NHWC
  // through input_ptr() + run_device() for a 4-D value) to value `output` (empty: the graph outputs).
  void set_subgraph(const std::string& input, const std::string& output);
  // Before prepare(): recognition padding skip. Rows of the input are zero beyond their content and only the first
  // Wc (= input width) columns are given; spatial means (SE) are taken over every image's virtual full width Wv
  // (<= max_wv) as if the columns from S on were shifted right by Wv - Wc with copies of column S in between, in the
  // summation order of the full-width tensor. (S, Wv) per image in input pixels: write padskip_params() (device
  // [batch][2] ints, stream-ordered before run_device()); the default is the identity (S = Wv = Wc).
  void set_padding_skip(int max_wv);
  int* padskip_params() const;
  // After prepare(): every spatial convolution runs on a kernel whose per-element result does not depend on the width
  // (tc2 / cg / depthwise, not cuDNN), so the padding skip reproduces the full-width results bit for bit.
  bool padskip_exact() const;
  // Before prepare(): tuning keys of spatial convolutions as if the input width were w, so a padding-skip engine with
  // one virtual width gets the kernel choices of the full-width engine (and its results).
  void set_tune_width(int w);
  // Before prepare(): tensor-core layers with few output tiles may split K across blocks (partial sums reduced in a
  // fixed order, then the epilogue): faster for small maps / batch 1, but the summation order (and so the last bits of
  // results) depends on the per-shape choice. Off by default (OCR keeps its bit-exact results).
  void set_split_k(bool on);
  // Linear layers (MatMul of an activation [.., K] by a weight [K, N]) on the tensor-core GEMM with fused epilogues
  // (bias, activation, residual add) instead of cuBLAS FP32. Before prepare().
  // parallel selects packed SigLIP tiles for overlapping inference streams.
  void set_gemm_tc(bool on, bool parallel = false);
  // Before prepare(): tiers 0-3 match cg::Tc2Config::prec. Tier 4 packs linear and attention inputs in FP16.
  // Use nonzero tiers only for models validated with them (the CLIP visual encoder).
  void set_gemm_prec(int prec);
  // After prepare(): free the fp32 device copies of weights this plan only reads through their tensor-core split
  // (shared model data; a later plan that needs them reads them back from the weights file). Returns bytes freed.
  // Not while another engine of the same model is inside prepare().
  size_t release_split_weights();
  // Before prepare(), FP32 engines only: allow the FP32-accurate tensor-core kernels (cg::tc2_*) per layer.
  void set_tc(bool on);
  // Before prepare(): device int the tensor-core kernels set on fp16-range overflow (shared by several engines);
  // without it the engine allocates its own (see take_overflow()).
  void set_overflow_flag(int* dev_flag);
  const int* argmax_idx() const;
  const float* argmax_prob() const;
  // Device input path: write the input directly into input_ptr() (NHWC, fp16 if input_half()), then run_device().
  void* input_ptr() const;
  bool input_half() const;
  void run_device(bool sync = true);
  // Device fp32 NCHW input (converted into the engine input on the engine stream), then run_device().
  void run_device_input(const float* dev_nchw, bool sync = true);
  // True (and cleared) if a tensor-core kernel saw an input outside the fp16 range since the last call (syncs).
  bool take_overflow();
  // Raw device access to any value: pointer, dtype and NHWC flag.
  const void* raw(const std::string& name, bool* half, bool* nhwc) const;
  // Time every step separately (after prepare); returns a report of the slowest steps and per-op totals.
  std::string profile(const float* host_input, int iters = 5);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace iv100
