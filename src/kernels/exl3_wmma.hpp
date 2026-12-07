#pragma once

#include "kernels/exl3_gemv.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

// RDNA 4 (gfx1201) Native WMMA Prefill GEMM for EXL3 (mcg codebook, 2/3/4/6/8 bpw):
//   Computes Y_rot = X_rot @ W_trellis  where X_rot is [M, K], W_trellis is [K, N], Y_rot is [M, N].
//   Supports arbitrary M >= 1 (dispatches 1-Wave32 16x16 WMMA for M <= 32 or N % 64 != 0,
//   and 4-Wave32 64x64 WMMA for M > 32 with boundary predication when M % 64 != 0).
//   Requires K % 16 == 0, N % 16 == 0.
void exl3_wmma_gemm_raw(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    int M,
    int K,
    int N,
    int bpw,
    hipStream_t stream = nullptr);

// Full EXL3 Prefill Linear Layer (supports arbitrary M >= 1, K % 128 == 0, N % 128 == 0):
//   Y = WHT_128( WHT_128(X * suh) @ W_trellis ) * svh
void exl3_wmma_forward(
    const Exl3LinearGpu& w,
    const __half* d_x,        // [M, K] FP16
    __half* d_y,              // [M, N] FP16
    __half* d_x_rot,          // [M, K] FP16 scratch
    __half* d_y_rot,          // [M, N] FP16 scratch
    int M,
    hipStream_t stream = nullptr);

}  // namespace qwen4
