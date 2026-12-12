#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

struct DeltaNetUpdate;

// Exact Qwen4-35B-A3B Gated DeltaNet geometry:
//   num_k_heads = 16, k_head_dim = 128 (Q=2048, K=2048)
//   num_v_heads = 32, v_head_dim = 128 (V=4096, Z=4096)
//   conv_dim = 2048 + 2048 + 4096 = 8192, conv_kernel = 4
//   FP32 recurrent state S: [32, 128, 128] = 2 MiB per layer
struct DeltaNetConfig {
    int num_k_heads = 16;
    int num_v_heads = 32;
    int head_dim = 128;
    int conv_kernel = 4;
    float rms_eps = 1e-6f;
    bool output_gate_sigmoid = true;  // Qwen4 config.json: "output_gate_type": "sigmoid"
};

// Causal depthwise conv1d (kernel=4) + SiLU on qkv [conv_dim], updating conv_state [conv_dim, 3].
void deltanet_conv1d_silu_step(
    const __half* d_qkv_in,      // [conv_dim]
    const __half* d_conv_weight, // [conv_dim, 4]
    __half* d_conv_state,        // [conv_dim, 3] (updated in-place)
    __half* d_qkv_out,           // [conv_dim]
    int conv_dim,
    hipStream_t stream = nullptr);

// Single-pass FP32 Gated DeltaNet recurrent state update + per-head RMSNorm + SiLU(z) gate.
//   q: [16, 128], k: [16, 128], v: [32, 128], z: [32, 128]
//   a: [32], b: [32], A_log: [32] (FP32), dt_bias: [32] (FP32), norm_w: [128] (FP16)
//   state: [32, 128, 128] (FP32, updated in-place)
//   out: [32, 128] (FP16)
void deltanet_recurrent_decode_step(
    const __half* d_q,
    const __half* d_k,
    const __half* d_v,
    const __half* d_z,
    const __half* d_a,
    const __half* d_b,
    const float* d_A_log,
    const float* d_dt_bias,
    const __half* d_norm_w,
    float* d_state,
    __half* d_out,
    const DeltaNetConfig& cfg,
    hipStream_t stream = nullptr);

// Batched M-token (M in 1..4) causal depthwise conv1d + SiLU (updates conv_state in place).
void deltanet_conv1d_silu_batch(
    const __half* d_qkv_in,      // [M, conv_dim]
    const __half* d_conv_weight, // [conv_dim, 4]
    __half* d_conv_state,        // [conv_dim, 3]
    __half* d_qkv_out,           // [M, conv_dim]
    int M,
    int conv_dim,
    hipStream_t stream = nullptr);

// Fused per-token DeltaNet a/b scalar projection (M in 1..4, K=2048, num_v_heads=32):
//   a_out[m, h] = dot(x_norm[m], in_proj_a_w[h])
//   b_out[m, h] = dot(x_norm[m], in_proj_b_w[h])
// Uses RDNA 4 (gfx1201) native v_dot2_f32_f16 (Wave32, 1 warp per head per proj, single launch).
void deltanet_proj_ab_fp16(
    const __half* d_x_norm,       // [M, K]
    const __half* d_in_proj_a_w,  // [num_v_heads, K]
    const __half* d_in_proj_b_w,  // [num_v_heads, K]
    __half* d_a_out,              // [M, num_v_heads]
    __half* d_b_out,              // [M, num_v_heads]
    int M,
    int K,
    int num_v_heads,
    hipStream_t stream = nullptr);

// Single-pass FP32 Gated DeltaNet recurrent state update for M sequential tokens (M in 1..4):
// Loads the 2 MiB FP32 state ONCE into registers, applies all M updates in registers,
// and stores back ONCE (4x less state bandwidth during MTP M=4 verification!).
void deltanet_recurrent_decode_batch(
    const __half* d_qkv_conv,    // [M, 8192] (Q:0..2047, K:2048..4095, V:4096..8191)
    const __half* d_z,           // [M, 4096]
    const __half* d_a,           // [M, num_v_heads] (per-token a[m * 32 + hv])
    const __half* d_b,           // [M, num_v_heads] (per-token b[m * 32 + hv])
    const float* d_A_log,        // [32]
    const float* d_dt_bias,      // [32]
    const __half* d_norm_w,      // [128]
    float* d_state,              // [32, 128, 128] FP32
    __half* d_out,               // [M, 4096]
    int M,
    const DeltaNetConfig& cfg,
    hipStream_t stream = nullptr,
    float* d_qk_norm_scratch = nullptr,  // optional [M * num_k_heads * 256] FP32 for M > 4 parallel prefill
    float* d_o_scratch = nullptr,        // optional [M * num_v_heads * 128] FP32 for M > 4 parallel prefill
    float* d_ab_scratch = nullptr,       // optional [M * num_v_heads * 2]   FP32 for M > 4 parallel prefill
    DeltaNetUpdate* d_updates = nullptr); // optional [3, 32] for partial speculative commits

}  // namespace qwen4
