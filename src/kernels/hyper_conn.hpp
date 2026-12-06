#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

// Row-wise RMSNorm: out[m, d] = (in[m, d] / sqrt(mean(in[m]^2) + eps)) * weight[d]
// Supports arbitrary D up to 4096 (multiples of 4).
void rmsnorm_fp16(
    const __half* d_in,       // [M, D]
    const __half* d_weight,   // [D]
    __half* d_out,            // [M, D]
    int M,
    int D,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

// Interleaved Partial M-RoPE for Qwen4 full attention (head_dim=256, partial_rotary_factor=0.25 -> 64 dims).
// Applies in-place to Q [M, num_q_heads, head_dim] and K [M, num_kv_heads, head_dim].
// pos_ids: [M, 3] (temporal, height, width positions; for text all 3 equal token_pos).
void mrope_interleaved_partial_fp16(
    __half* d_q,              // [M, num_q_heads, head_dim]
    __half* d_k,              // [M, num_kv_heads, head_dim]
    const int32_t* d_pos_ids, // [M, 3]
    int M,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,             // 256
    int rotary_dim,           // 64
    float rope_theta = 10000000.0f,
    hipStream_t stream = nullptr);

// Hyper-Connections (hc_count = 4):
// Mix 4 residual streams H [M, 4, D] with per-token mixing weights alpha [M, 4]
// into a single sublayer input x_in [M, D]:
//   x_in[m, d] = sum_{c=0..3} alpha[m, c] * H[m, c, d]
void hyper_conn_mix_in_fp16(
    const __half* d_streams,  // [M, 4, D]
    const float* d_alpha,     // [M, 4]
    __half* d_out,            // [M, D]
    int M,
    int D,
    hipStream_t stream = nullptr);

// Inject sublayer output y [M, D] back into the 4 residual streams H [M, 4, D]
// using learned block_inject_weight beta [4] (or [M, 4] dynamic):
//   H[m, c, d] += beta[c] * y[m, d]
void hyper_conn_inject_out_fp16(
    __half* d_streams,        // [M, 4, D] (in-place)
    const __half* d_sub_out,  // [M, D]
    const __half* d_beta,     // [4]
    int M,
    int D,
    hipStream_t stream = nullptr);

}  // namespace qwen4
