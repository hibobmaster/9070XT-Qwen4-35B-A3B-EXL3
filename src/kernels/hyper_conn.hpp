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

// Fused Dynamic Hyper-Connections (hc_count = 4):
// Given 4 residual streams H [M, 4, D] (FP16), per-token dynamic mixing weights
// alpha [M, 4] (FP32), and 4x4 residual transition matrix H_res [M, 4, 4] (FP32):
//   x_in[m, d]     = sum_{c=0..3} alpha[m, c] * H_old[m, c, d]
//   H_new[m, r, d] = sum_{c=0..3} H_res[m, r, c] * H_old[m, c, d]   (in-place)
// Executes in a single fused pass over H (loads H once into registers, zero scratch).
void hyper_conn_dynamic_mix_fp16(
    __half* d_streams,        // [M, 4, D] (updated in-place)
    const float* d_alpha,     // [M, 4]
    const float* d_H_res,     // [M, 4, 4]
    __half* d_x_in,           // [M, D]
    int M,
    int D,
    hipStream_t stream = nullptr);

// Layer-1 PLE / Engram gated causal depthwise conv1d fusion operator matching Qwen4 layers.1.ple.*:
// For each token m in [0..M-1] sequentially:
//   1. Q_norm = RMSNorm(query[m], norm_query_w, eps)
//   2. K_norm = RMSNorm(key[m],   norm_key_w,   eps)
//   3. gate   = sigmoid(dot(Q_norm, K_norm) / sqrt(D))
//   4. u      = gate * value[m]
//   5. c_out  = causal_depthwise_conv1d_k4(u, conv_weight, conv_state)  (updates conv_state [D, 3] in-place)
//   6. out[m] = SiLU(RMSNorm(c_out, norm_conv_w, eps))
void ple_gate_conv_fuse_fp16(
    const __half* d_query,         // [M, D] hidden state query
    const __half* d_key,           // [M, D] key_proj(engram)
    const __half* d_value,         // [M, D] value_proj(engram)
    const __half* d_norm_query_w,  // [D]    layers.1.ple.norm_query.weight
    const __half* d_norm_key_w,    // [D]    layers.1.ple.norm_key.weight
    const __half* d_norm_conv_w,   // [D]    layers.1.ple.norm_conv.weight
    const __half* d_conv_weight,   // [D, 4] layers.1.ple.conv1d.weight
    __half* d_conv_state,          // [D, 3] causal conv1d state (updated in-place)
    __half* d_out,                 // [M, D] residual delta output
    int M,
    int D,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

// Broadcast [M, D] tensor across `num_streams` copies -> [M, num_streams, D] (e.g. PLE shared value_proj -> 4 HC streams).
void broadcast_streams_fp16(
    const __half* d_in,       // [M, D]
    __half* d_out,            // [M, num_streams, D]
    int M,
    int num_streams,
    int D,
    hipStream_t stream = nullptr);

// In-place FP16 residual add (FP32 accumulation): d_dst[i] += d_src[i] for i in [0..N-1].
void residual_add_fp16(
    __half* d_dst,            // [N] (updated in-place)
    const __half* d_src,      // [N]
    int N,
    hipStream_t stream = nullptr);

}  // namespace qwen4
