#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

struct Exl3LinearGpu {
    const uint16_t* trellis = nullptr;  // [K/16, N/16, 16 * bpw] on GPU
    const __half* suh = nullptr;        // [K] FP16 on GPU
    const __half* svh = nullptr;        // [N] FP16 on GPU
    int K = 0;                          // divisible by 128
    int N = 0;                          // divisible by 128
    int bpw = 0;                        // 2, 3, 4, 6, or 8
};

// Reconstruct full [K, N] FP16 weight matrix from EXL3 mcg trellis (for parity testing).
void exl3_reconstruct_mcg(
    const uint16_t* d_trellis,
    __half* d_out,
    int K,
    int N,
    int bpw,
    hipStream_t stream = nullptr);

// 128-point normalized Walsh-Hadamard Transform across rows of [M, D] (D % 128 == 0).
// If pre_scale != nullptr:  y = WHT_128(x * pre_scale)
// If post_scale != nullptr: y = WHT_128(x) * post_scale
void wht_128_fp16(
    const __half* d_in,
    __half* d_out,
    const __half* d_pre_scale,
    const __half* d_post_scale,
    int M,
    int D,
    hipStream_t stream = nullptr);

// Full EXL3 linear projection for decode (M in [1..8]):
//   Y = WHT_128( WHT_128(X * suh) @ W_trellis ) * svh
// Requires d_x_rot scratch buffer of size [M * K] __half, and d_partial scratch
// of size [M * 16 * N] float (only used when K_SPLITS > 1).
void exl3_gemv_forward(
    const Exl3LinearGpu& w,
    const __half* d_x,          // [M, K] FP16
    __half* d_y,                // [M, N] FP16
    __half* d_x_rot,            // [M, K] FP16 scratch
    float* d_partial,           // [M, max_splits, N] FP32 scratch (may be nullptr if N >= 8192)
    int M,
    hipStream_t stream = nullptr);

// Raw EXL3 GEMV in rotated space (no input/output WHT, useful for microbenchmarking raw BW
// or when WHT is shared across 8 MoE experts).
void exl3_gemv_raw(
    const uint16_t* d_trellis,
    const __half* d_x_rot,      // [M, K] FP16
    __half* d_y_rot,            // [M, N] FP16 (or nullptr if fused output WHT)
    const __half* d_svh,        // [N] FP16 if fuse_out_wht == true, else nullptr
    float* d_partial,           // [M, max_splits, N] FP32 scratch
    int M,
    int K,
    int N,
    int bpw,
    bool fuse_out_wht,
    hipStream_t stream = nullptr);

}  // namespace qwen4
