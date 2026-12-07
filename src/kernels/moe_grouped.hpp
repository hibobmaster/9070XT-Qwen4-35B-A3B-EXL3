#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

// Contiguous per-layer MoE EXL3 weight descriptor for Qwen4-35B-A3B:
//   - 256 routed experts packed contiguously by expert_id:
//       gate_proj: 2 bpw, [256, K/16, I/16, 16*2]
//       up_proj:   2 bpw, [256, K/16, I/16, 16*2]
//       down_proj: 4 bpw (or 3 bpw for MTP), [256, I/16, K/16, 16*down_bpw]
//   - 1 shared expert at 6 bpw (gate/up/down)
//   - router_weight: [256, K] FP16
//   - shared_gate_weight: [K] FP16 (sigmoid(dot(x, w)))
struct MoeLayerExl3Gpu {
    // Router & shared gate
    const __half* router_weight = nullptr;       // [num_experts, K]
    const __half* shared_gate_weight = nullptr;  // [K]

    // Contiguous routed expert slabs (indexed by expert_id * stride)
    const uint16_t* gate_trellis = nullptr;
    const __half* gate_suh = nullptr;            // [num_experts, K]
    const __half* gate_svh = nullptr;            // [num_experts, I]

    const uint16_t* up_trellis = nullptr;
    const __half* up_suh = nullptr;              // [num_experts, K]
    const __half* up_svh = nullptr;              // [num_experts, I]

    const uint16_t* down_trellis = nullptr;
    const __half* down_suh = nullptr;            // [num_experts, I]
    const __half* down_svh = nullptr;            // [num_experts, K]

    // Shared expert (6 bpw)
    const uint16_t* shared_gate_trellis = nullptr;
    const __half* shared_gate_suh = nullptr;     // [K]
    const __half* shared_gate_svh = nullptr;     // [I]

    const uint16_t* shared_up_trellis = nullptr;
    const __half* shared_up_suh = nullptr;       // [K]
    const __half* shared_up_svh = nullptr;       // [I]

    const uint16_t* shared_down_trellis = nullptr;
    const __half* shared_down_suh = nullptr;     // [I]
    const __half* shared_down_svh = nullptr;     // [K]

    int K = 2048;
    int I = 512;
    int num_experts = 256;
    int top_k = 8;
    int gate_bpw = 2;                            // 2, 3, or 4 (per-layer dynamic EXL3 bpw)
    int up_bpw = 2;                              // 2, 3, or 4 (matches gate_bpw)
    int down_bpw = 4;                            // 2, 3, or 4 (per-layer dynamic EXL3 bpw)
};

// Scratch workspace for decode MoE (tiny: ~80 KiB, stays 100% in L2 / Infinity Cache).
struct MoeDecodeScratch {
    float* router_logits = nullptr;    // [M, 256] FP32 (1 KiB, L2 resident)
    int32_t* topk_ids = nullptr;       // [M, 8]
    float* topk_weights = nullptr;     // [M, 8]
    float* shared_gate = nullptr;      // [M]
    __half* inter_rot = nullptr;       // [M, 9, I] (post-SiLU, pre-rotated for down_proj)
    float* down_partials = nullptr;    // [M, 9, K] FP32 (72 KiB, 100% L2 resident)
};

// Fused decode MoE (M=1 fast path):
void moe_decode_exl3_forward(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,                 // [K] FP16
    __half* d_y,                       // [K] FP16
    MoeDecodeScratch& scratch,
    hipStream_t stream = nullptr);

// Batched decode MoE for M in [1..4] (MTP speculative verification):
//   d_x: [M, K], d_y: [M, K]; scratch buffers sized for M tokens.
void moe_decode_exl3_batch(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,                 // [M, K] FP16
    __half* d_y,                       // [M, K] FP16
    MoeDecodeScratch& scratch,
    int M,
    hipStream_t stream = nullptr);

}  // namespace qwen4
