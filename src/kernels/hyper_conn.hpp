#pragma once

#include "kernels/lora.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

struct QsaStepMeta;
struct SamplingStepMeta;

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

// ============================================================================
// Exact Qwen4-35B-A3B Forward Operators (matching modeling_qwen4_moe.py)
// ============================================================================

// Centered RMSNorm: out[m, d] = (in[m, d] / sqrt(mean(in[m]^2) + eps)) * (1.0 + weight[d])
// Matches Qwen4MoeTextRMSNorm (shared weight across rows, e.g. q_norm/k_norm [256]).
void rmsnorm_centered_fp16(
    const __half* d_in,       // [M, D]
    const __half* d_weight,   // [D]
    __half* d_out,            // [M, D]
    int M,
    int D,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

// Grouped Centered RMSNorm: normalizes each group of `group_size` independently with per-group weight:
//   out[m, g, d] = (in[m, g, d] / sqrt(mean(in[m, g]^2) + eps)) * (1.0 + weight[g, d])
// Matches Qwen4MoeTextRMSNorm(8192, group_size=2048) for hc_norm & ple.norm_{key,query,conv}.
void rmsnorm_centered_grouped_fp16(
    const __half* d_in,       // [M, num_groups * group_size]
    const __half* d_weight,   // [num_groups * group_size]
    __half* d_out,            // [M, num_groups * group_size]
    int M,
    int num_groups,
    int group_size,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

// In-place scaled SiLU: x[i] = silu(x[i] * scale) (used for F.silu(down(h_norm) / hc_count)).
void silu_scale_inplace_fp16(
    __half* d_x,              // [N] (updated in-place)
    int N,
    float scale,
    hipStream_t stream = nullptr);

// Qwen4MoeTextGatedResidual input mix:
//   out[m, d] = (1/4) * sum_{c=0..3} (sigmoid(mix_logits[m, c, d]) * hc_normed[m, c, d])
void hc_gated_mix_mean_fp16(
    const __half* d_hc_normed,   // [M, 4, D]
    const __half* d_mix_logits,  // [M, 4, D]
    __half* d_out,               // [M, D]
    int M,
    int D,
    hipStream_t stream = nullptr);

// Qwen4MoeTextGatedResidual block_inject_weight projection (supports arbitrary M >= 1):
//   inject_w[m, c] = 2.0 * sigmoid(dot(hc_normed[m], block_inject_w[c]) / 4.0)
void hc_block_inject_proj_fp16(
    const __half* d_hc_normed,      // [M, hc_dim] (hc_dim = 8192)
    const __half* d_block_inject_w, // [4, hc_dim]
    float* d_inject_w,              // [M, 4] FP32
    int M,
    int hc_dim,
    hipStream_t stream = nullptr);

// Fused Qwen4 Hyper-Connection Grouped Centered RMSNorm + Block Inject Weight Projection (M in 1..256):
//   1. d_hc_normed[m, g, d] = (d_streams[m, g, d] / rms(d_streams[m, g])) * (1.0 + d_hc_norm_w[g, d])
//   2. d_inject_w[m, c]     = 2.0 * sigmoid(dot(d_hc_normed[m], d_block_inject_w[c]) / 4.0)
// Collapses rmsnorm_centered_grouped_fp16 + hc_block_inject_proj_fp16 into ONE launch!
void hc_norm_and_inject_proj_fp16(
    const __half* d_streams,        // [M, 4, 2048]
    const __half* d_hc_norm_w,      // [4, 2048]
    const __half* d_block_inject_w, // [4, 8192]
    __half* d_hc_normed,            // [M, 4, 2048]
    float* d_inject_w,              // [M, 4] FP32
    int M,
    int D,                          // 2048
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

// Fused Qwen4MoeTextGatedResidual inject + next layer's Grouped Centered RMSNorm + Block Inject Projection:
// Eliminates 78 kernel launches + 78 d_streams_ round-trips per 40-layer forward pass (decode AND prefill).
void hc_inject_add_norm_proj_fp16(
    __half* d_streams,              // [M, 4, D] (updated in-place)
    __half* d_sub_out,              // [M, D]
    const __half* d_hc_norm_w,      // [4, D]
    const __half* d_block_inject_w, // [4, 4*D]
    __half* d_hc_normed,            // [M, 4, D]
    float* d_inject_w,              // [M, 4] FP32 (read prev, overwrite with next!)
    int M,
    int D,                          // 2048
    float eps = 1e-6f,
    hipStream_t stream = nullptr,
    const OutputEditGpu& edit = {});  // LoRA edit of d_sub_out, applied on the fly

// Qwen4MoeTextGatedResidual stream injection with per-token dynamic weights [M, 4]:
//   streams[m, c, d] += sub_out[m, d] * inject_w[m, c]
void hc_inject_add_dynamic_fp16(
    __half* d_streams,        // [M, 4, D] (updated in-place)
    const __half* d_sub_out,  // [M, D]
    const float* d_inject_w,  // [M, 4] FP32
    int M,
    int D,
    hipStream_t stream = nullptr);

// Dense FP16 GEMV/GEMM (M in 1..4): y[m, n] = dot(x[m], W[n]), W is [N, K] row-major.
// Used for final BF16/FP16 model.language_model.hyper_connection_mixer.{down,up} and EXL3 v3 FP16 HC/PLE.
void dense_gemv_fp16(
    const __half* d_x,        // [M, K]
    const __half* d_w,        // [N, K]
    __half* d_y,              // [M, N]
    int M,
    int K,
    int N,
    hipStream_t stream = nullptr);

// Fused FP16 Hyper-Connection Up-Projection + Scaled SiLU + Gated Stream Mix (M in [1..4]):
//   1. mid_act = silu(d_hc_mid * inv_hc_count)
//   2. mix_logits = mid_act @ d_w_up^T   ([M, 4, 2048], d_w_up is [8192, 256] FP16)
//   3. d_x_norm[m, d] = (1/4) * sum_{c=0..3} sigmoid(mix_logits[m, c, d]) * d_hc_normed[m, c, d]
void dense_hc_up_silu_gated_mix_fp16(
    const __half* d_w_up,     // [8192, 256] FP16
    const __half* d_hc_mid,   // [M, 256] FP16
    const __half* d_hc_normed,// [M, 4, 2048] FP16
    __half* d_x_norm,         // [M, 2048] FP16
    float inv_hc_count,       // 0.25f
    int M,
    hipStream_t stream = nullptr);

// On-GPU load-time per-row symmetric INT8 quantization (stored as signed int8 bit pattern):
// Quantizes W [N, K] FP16 -> d_q [N, K] uint8_t (int8 in [-127, 127]) + d_scales [N] float (K % 8 == 0).
void quantize_fp16_to_u8_per_row(
    const __half* d_w_fp16,   // [N, K] FP16
    uint8_t* d_q,             // [N, K] signed int8 bit pattern ([-127, 127])
    float* d_scales,          // [N] FP32
    int N,
    int K,
    hipStream_t stream = nullptr);

// Per-row INT8 Dense GEMV/WMMA: y[m, n] = scales[n] * dot(x[m], int8(q[n])).
// Supports both decode (M in 1..4, 128-bit coalesced split-K=4) and prefill (M > 4, native gfx12 WMMA).
void dense_gemv_u8(
    const __half* d_x,        // [M, K] FP16
    const uint8_t* d_q,       // [N, K] signed int8 bit pattern
    const float* d_scales,    // [N] FP32
    __half* d_y,              // [M, N] FP16
    int M,
    int K,
    int N,
    hipStream_t stream = nullptr);

// Required scratch bytes (256B aligned) for dense_gemm_i8_origami_silu_scale.
size_t dense_gemm_i8_origami_scratch_bytes(int M, int K, int N);

// Pre-initialize hipBLASLt handle outside HIP Graph capture (safe to call repeatedly).
void warmup_dense_gemm_i8_origami();

// ROCm 10.2 hipBLASLt 1.5.0 INT8 TN Origami GEMM (W8A8) with optional fused SiLU(x * silu_scale):
//   1. Dynamic per-row symmetric INT8 quantization of d_x [M, K] -> int8 + row_scales[M]
//   2. hipBLASLt INT8 TN Origami matmul (I8 x I8 -> I32, HIPBLAS_COMPUTE_32I, HIP-Graph capturable)
//   3. Fused INT32 -> FP16 dequantization (+ optional silu(val * silu_scale))
// Returns true if executed via hipBLASLt Origami; returns false if caller should fall back.
bool dense_gemm_i8_origami_silu_scale(
    const __half* d_x,        // [M, K] FP16
    const uint8_t* d_q,       // [N, K] signed int8 bit pattern from quantize_fp16_to_u8_per_row
    const float* d_w_scales,  // [N] FP32
    __half* d_y,              // [M, N] FP16
    int M,
    int K,
    int N,
    void* d_scratch,          // >= dense_gemm_i8_origami_scratch_bytes(M, K, N)
    size_t scratch_bytes,
    bool apply_silu_scale = false,
    float silu_scale = 0.25f,
    hipStream_t stream = nullptr);

// Fused Per-Row INT8 Hyper-Connection Up-Projection (K=256, N=8192) + Scaled SiLU + Gated Stream Mix.
void dense_hc_up_u8_silu_gated_mix_fp16(
    const uint8_t* d_q_up,    // [8192, 256] uint8 (offset-128)
    const float* d_scales_up, // [8192] FP32
    const __half* d_hc_mid,   // [M, 256] FP16
    const __half* d_hc_normed,// [M, 4, 2048] FP16
    __half* d_x_norm,         // [M, 2048] FP16
    float inv_hc_count,       // 0.25f
    int M,
    hipStream_t stream = nullptr);

// Qwen4 MTP stream add-broadcast:
//   d_streams[m, s, d] += d_emb_fc[m, d]   for all m in [0..M-1], s in [0..num_streams-1], d in [0..D-1]
void mtp_add_broadcast_streams_fp16(
    __half* d_streams,        // [M, num_streams, D] (updated in-place)
    const __half* d_emb_fc,   // [M, D]
    int M,
    int num_streams,
    int D,
    hipStream_t stream = nullptr);

// Full Attention Q+Gate de-interleave: splits q_raw [M, num_heads, 2 * head_dim] into
// q [M, num_heads, head_dim] and gate [M, num_heads, head_dim].
void qsa_split_q_gate_fp16(
    const __half* d_q_raw,    // [M, num_heads, 2 * head_dim]
    __half* d_q,              // [M, num_heads, head_dim]
    __half* d_gate,           // [M, num_heads, head_dim]
    int M,
    int num_heads,
    int head_dim,
    hipStream_t stream = nullptr);

// Full Attention output gate: attn_out[i] *= sigmoid(gate[i]) in-place.
void qsa_apply_sigmoid_gate_fp16(
    __half* d_attn_out,       // [N] (updated in-place)
    const __half* d_gate,     // [N]
    int N,
    hipStream_t stream = nullptr);

// Exact Qwen4MoeTextPLELayer fusion (modeling_qwen4_moe.py:978-990):
// Updates d_streams [M, hc_count, D] in-place (`streams += ple_out`) and dilated-3 conv_state
// [hc_count * D, 9] in-place! Uses centered (1+w) grouped RMSNorms, signed-sqrt scalar gate per
// stream, dilation=3 depthwise causal conv1d (kernel=4), SiLU, and gated_value residual.
void ple_qwen4_fuse_fp16(
    __half* d_streams,             // [M, hc_count, D] (read as query, updated in-place += ple_out)
    const __half* d_key,           // [M, hc_count, D] key_proj(engram)
    const __half* d_value,         // [M, D]           value_proj(engram) (shared across streams)
    const __half* d_norm_query_w,  // [hc_count, D]
    const __half* d_norm_key_w,    // [hc_count, D]
    const __half* d_norm_conv_w,   // [hc_count, D]
    const __half* d_conv_weight,   // [hc_count * D, 4]
    __half* d_conv_state,          // [hc_count * D, 9] dilated-3 state (updated in-place)
    int M,
    int hc_count,
    int D,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

// Native RDNA 4 GPU decoder for ExLlamaV3 exl3_ngram_trellis (K = 4 or 8 bits, mul1, dim=128):
// Decodes M * num_heads packed rows (each 1 + 8 * bits uint16: word[0]=fp16 scale, then the 128-symbol ring)
// directly into [M, num_heads * 128] FP16 with optional per-head FP16 bias.
void engram_decode_mul1_fp16(
    const uint16_t* d_packed_rows, // [M * num_heads, 1 + 8 * bits] uint16_t
    int bits,                      // 4 or 8
    const __half* d_head_bias,     // [num_heads, 128] FP16 (or nullptr)
    __half* d_out_fp16,            // [M, num_heads * 128] FP16
    int M,
    int num_heads,                 // 16
    hipStream_t stream = nullptr);

// Zero-sync GPU gather + BF16->FP16 conversion from mapped host pinned embed_tokens table.
void embed_gather_bf16_to_fp16_gpu(
    const uint16_t* d_embed_bf16,  // [vocab_size, D] mapped pinned host table
    const int32_t* d_tok_id,       // [1] device token ID
    int vocab_size,
    int D,
    __half* d_out_fp16,            // [D]
    hipStream_t stream = nullptr);

// Advance GPU QsaStepMeta, 3D pos_ids, and SamplingStepMeta transient cand_tokens between
// chained MTP draft steps inside a single fused HIP Graph.
void mtp_chain_prep_next_step_gpu(
    QsaStepMeta* d_step_meta,
    int32_t* d_pos_ids,            // [3]
    SamplingStepMeta* d_samp_meta,
    const int32_t* d_prev_tok,     // [1]
    int next_j,
    int block_budget,
    hipStream_t stream = nullptr);

}  // namespace qwen4
