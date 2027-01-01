// Fused self-attention on tensor cores (3xFP16, FP32-accurate) for the CLIP vision transformer.
#pragma once
#include <cuda_runtime.h>

namespace k2 {

bool attention_tc_supported(int head_dim);
// One image: qkv [T, 3 * H * D] (q | k | v, each head-major, fp32) -> out [T, H * D], out = softmax(q k'^T) v per head,
// with k' = k * qs * ks and V^T pre-split by attn_split_k (row stride kp) / attn_split_vt (row stride tp).
// The key range is split over `splits` blocks per query tile (more warps in flight; 0 = chosen from the occupancy),
// combined by a merge kernel through ws (attention_tc_workspace bytes).
size_t attention_tc_workspace(int splits, int T, int H, int D);
void attention_tc(const float* qkv, const void* ks, const void* vt, float* out, void* ws, int splits, int T, int H, int D, int kp, int tp,
                  cudaStream_t s);
// SigLIP D=72: contiguous FP16 input [T,3,H,72] and output [T,H,72]. No K/V temporary.
void attention_packed(const void* qkv, void* out, void* ws, int splits, int T, int H, float scale, int* flag, cudaStream_t s);

}  // namespace k2
