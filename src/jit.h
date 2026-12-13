// NVRTC JIT for fused pointwise programs: one specialized kernel per distinct program (process-wide cache).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <string>

#include "kernels2.cuh"

namespace jit {

// Compile `src` with NVRTC (sm_70, C++17) or fetch it from the memory / disk cache, and return kernel `entry`.
CUfunction kernel(const std::string& src, const char* entry);
// Returns a kernel for p (p.fast must be true): signature (in0..in{nin-1}, out, int n, int inner, long long plane).
CUfunction pointwise_kernel(const k2::Pointwise& p);
// Also keep compiled cubins in `dir` across processes (created if missing).
void set_cache_dir(const std::string& dir);
void launch_pointwise(CUfunction f, const k2::Pointwise& p, cudaStream_t s);

}  // namespace jit
