#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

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

}  // namespace qwen4
