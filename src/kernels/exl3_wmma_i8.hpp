#pragma once

#include "kernels/exl3_gemv.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

// ============================================================================
// EXL3 -> INT8 prefill path (RDNA 4 int8 WMMA, v_wmma_i32_16x16x16_iu8).
//
// The EXL3 mul1 codebook decodes every weight to a fixed value set in
// [-3.453125, 3.347656] (rms 1.0), independent of bpw.  Weights are decoded
// once per GEMM call into a fragment-order int8 plane (scratch), activations
// are quantized per row, and the GEMM runs at the int8 WMMA rate with a
// single int32 accumulator per tile.  Weight quant scale is a global constant
// (WA_SCALE = 127 / 3.453125); activation scale is per row.
// ============================================================================

inline constexpr float kExl3I8WeightScale = 127.0f / 3.453125f;
inline constexpr float kExl3I8WeightScaleInv = 3.453125f / 127.0f;

// True when exl3_i8_forward can handle this linear layer at the given M.
bool exl3_i8_supported(const Exl3LinearGpu& w, int M);

// Workspace sizes (bytes) for a given M/K/N.
//   plane: N * K bytes (int8 fragment-order weights)
//   q:     M * K bytes (int8 activations)
//   s:     M * 4 bytes (float per-row activation scales)
inline size_t exl3_i8_plane_bytes(const Exl3LinearGpu& w) {
    return static_cast<size_t>(w.K) * static_cast<size_t>(w.N);
}

// Decode trellis weights [K, N] (mul1 3/4/5/6 bpw) into the int8 fragment plane.
void exl3_i8_decode_plane(const uint16_t* d_trellis, int8_t* d_plane, int K, int N, int bpw,
                          hipStream_t stream = nullptr);

// Quantize [M, K] fp16 activations to per-row int8 + fp32 scales.
void exl3_i8_quant_act(const __half* d_x, int8_t* d_q, float* d_s, int M, int K,
                       hipStream_t stream = nullptr);

// Reserved: direct GEMM on a pre-decoded plane (used by MoE / tests).
void exl3_i8_gemm_plane(const int8_t* d_plane, const int8_t* d_q, const float* d_s, __half* d_y,
                        int M, int K, int N, hipStream_t stream = nullptr);

// Full EXL3 prefill linear layer with the int8 WMMA path:
//   Y = WHT_128( Q(WHT_128(X * suh)) @ Q(W_trellis) ) * svh
void exl3_i8_forward(const Exl3LinearGpu& w, const __half* d_x, __half* d_y, __half* d_x_rot,
                     __half* d_y_rot, int M, int8_t* ws_plane, int8_t* ws_q, float* ws_s,
                     hipStream_t stream = nullptr);

}  // namespace qwen4
