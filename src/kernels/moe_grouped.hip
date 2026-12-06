#include "kernels/moe_grouped.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <cfloat>
#include <stdexcept>

namespace qwen4 {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ void wht_128_wave32_f4(
    float& v0, float& v1, float& v2, float& v3, int lane_id)
{
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float p0 = __shfl_xor(h0, stride, 32);
        float p1 = __shfl_xor(h1, stride, 32);
        float p2 = __shfl_xor(h2, stride, 32);
        float p3 = __shfl_xor(h3, stride, 32);
        float sign = (lane_id & stride) ? -1.0f : 1.0f;
        h0 = sign * h0 + p0;
        h1 = sign * h1 + p1;
        h2 = sign * h2 + p2;
        h3 = sign * h3 + p3;
    }
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// Kernel 1A: Parallel Router GEMV (2048 -> 256) + Shared Gate
// Grid: 32 workgroups (8 Wave32s each = 256 Wave32s total -> 1 Wave32 per expert!)
// Saturates RX 9070 XT GDDR6 bandwidth on the 1.05 MB router matrix (~4 us vs ~80 us!).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_router_gemv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ router_w,
    const __half* __restrict__ shared_gate_w,
    float* __restrict__ router_logits,
    float* __restrict__ out_shared_gate,
    int K,
    int num_experts)
{
    const int m = blockIdx.y;
    const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const __half* xm = x + static_cast<size_t>(m) * K;

    if (warp_global < num_experts) {
        const __half* w_row = router_w + static_cast<size_t>(warp_global) * K;
        float acc = 0.0f;
        for (int k = lane * 4; k < K; k += 128) {
            const __half2* x2 = reinterpret_cast<const __half2*>(xm + k);
            const __half2* w2 = reinterpret_cast<const __half2*>(w_row + k);
            acc = fdot2_h2(x2[0], w2[0], acc);
            acc = fdot2_h2(x2[1], w2[1], acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 0) router_logits[static_cast<size_t>(m) * num_experts + warp_global] = acc;
    } else if (warp_global == num_experts) {
        float sg = 0.0f;
        for (int k = lane * 4; k < K; k += 128) {
            const __half2* x2 = reinterpret_cast<const __half2*>(xm + k);
            const __half2* w2 = reinterpret_cast<const __half2*>(shared_gate_w + k);
            sg = fdot2_h2(x2[0], w2[0], sg);
            sg = fdot2_h2(x2[1], w2[1], sg);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sg += __shfl_xor(sg, off, 32);
        if (lane == 0) out_shared_gate[m] = 1.0f / (1.0f + expf(-sg));
    }
}

// Kernel 1B: Softmax + Top-8 Selection over 256 logits (1 Wave32 per token m)
__global__ __launch_bounds__(32)
void moe_topk8_softmax_kernel(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int num_experts)
{
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    const float* logits_m = router_logits + static_cast<size_t>(m) * num_experts;
    int32_t* ids_m = out_ids + static_cast<size_t>(m) * 8;
    float* w_m = out_weights + static_cast<size_t>(m) * 8;

    float vals[8];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = i * 32 + lane;
        vals[i] = (e < num_experts) ? logits_m[e] : -FLT_MAX;
        local_max = fmaxf(local_max, vals[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = expf(vals[i] - local_max);
        local_sum += vals[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
    const float inv_sum = 1.0f / local_sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    float top_sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int best_e = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (vals[i] > best_v) {
                best_v = vals[i];
                best_e = i * 32 + lane;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int oe = __shfl_xor(best_e, off, 32);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            ids_m[k] = best_e;
            w_m[k] = best_v;
        }
        top_sum += best_v;
        if ((best_e & 31) == lane) {
            vals[best_e >> 5] = -1.0f;
        }
    }
    if (lane < 8) {
        w_m[lane] /= (top_sum + 1e-12f);
    }
}

// ============================================================================
// Kernel 2: Fused 9-Slot (8 Routed 2-bpw + 1 Shared 6-bpw) Gate + Up + SiLU
//           + Fused Down-Proj Input suh + WHT-128
// Grid: (I / 128 = 4, 9 slots) = 36 workgroups (256 threads = 8 Wave32s each).
// Each workgroup computes 128 output cols of BOTH gate_proj & up_proj, applies
// output WHT-128 + svh for gate and up in LDS, computes SiLU(gate)*up, and
// immediately applies down_proj's suh + WHT-128 before writing to L2 scratch!
// ============================================================================
template <int BITS>
__device__ __forceinline__ void accumulate_gate_up_slot(
    const uint32_t* __restrict__ gate_trellis_u32,
    const uint32_t* __restrict__ up_trellis_u32,
    const __half* __restrict__ s_x_gate_rot,
    const __half* __restrict__ s_x_up_rot,
    int K,
    int I,
    int nb,
    int lane_id,
    float& g_lo, float& g_hi,
    float& u_lo, float& u_hi)
{
    constexpr int kTileU32 = BITS * 8;
    const int tiles_k = K >> 4;
    const int tiles_n = I >> 4;
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int r_in_tile = (lane_id & 3) << 1;

    const uint32_t* g_ptr = gate_trellis_u32 + static_cast<size_t>(nb) * kTileU32;
    const uint32_t* u_ptr = up_trellis_u32   + static_cast<size_t>(nb) * kTileU32;

    g_lo = 0.0f; g_hi = 0.0f;
    u_lo = 0.0f; u_hi = 0.0f;

    #pragma unroll 2
    for (int kb = 0; kb < tiles_k; ++kb) {
        const int k_base = (kb << 4) + r_in_tile;
        // Gate (RDNA 4 native fdot2)
        {
            __half2 f00, f01, f10, f11;
            dq8_mcg_tile<BITS>(g_ptr, lane_id, f00, f01, f10, f11);
            g_ptr += k_stride_u32;
            const __half2 x0 = *reinterpret_cast<const __half2*>(s_x_gate_rot + k_base);
            const __half2 x1 = *reinterpret_cast<const __half2*>(s_x_gate_rot + k_base + 8);
            g_lo = fdot2_h2(x0, f00, g_lo);
            g_lo = fdot2_h2(x1, f01, g_lo);
            g_hi = fdot2_h2(x0, f10, g_hi);
            g_hi = fdot2_h2(x1, f11, g_hi);
        }
        // Up (RDNA 4 native fdot2)
        {
            __half2 f00, f01, f10, f11;
            dq8_mcg_tile<BITS>(u_ptr, lane_id, f00, f01, f10, f11);
            u_ptr += k_stride_u32;
            const __half2 x0 = *reinterpret_cast<const __half2*>(s_x_up_rot + k_base);
            const __half2 x1 = *reinterpret_cast<const __half2*>(s_x_up_rot + k_base + 8);
            u_lo = fdot2_h2(x0, f00, u_lo);
            u_lo = fdot2_h2(x1, f01, u_lo);
            u_hi = fdot2_h2(x0, f10, u_hi);
            u_hi = fdot2_h2(x1, f11, u_hi);
        }
    }

    g_lo += __shfl_xor(g_lo, 1, 32); g_lo += __shfl_xor(g_lo, 2, 32);
    g_hi += __shfl_xor(g_hi, 1, 32); g_hi += __shfl_xor(g_hi, 2, 32);
    u_lo += __shfl_xor(u_lo, 1, 32); u_lo += __shfl_xor(u_lo, 2, 32);
    u_hi += __shfl_xor(u_hi, 1, 32); u_hi += __shfl_xor(u_hi, 2, 32);
}

__global__ __launch_bounds__(256)
void moe_gate_up_silu_exl3_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ x_batch,
    const int32_t* __restrict__ topk_ids_batch,
    __half* __restrict__ inter_rot_batch)  // [M, 9, I]
{
    const int m = blockIdx.z;
    const int slot = blockIdx.y;        // 0..7 routed, 8 shared
    const int n_chunk = blockIdx.x;     // 0..(I/128 - 1)
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K = layer.K;
    const int I = layer.I;

    const __half* x = x_batch + static_cast<size_t>(m) * K;
    const int32_t* topk_ids = topk_ids_batch + static_cast<size_t>(m) * layer.top_k;
    __half* inter_rot = inter_rot_batch + static_cast<size_t>(m) * (layer.top_k + 1) * I;

    const bool is_shared = (slot == layer.top_k);
    const int eid = is_shared ? 0 : topk_ids[slot];

    const size_t routed_gu_u16_stride = static_cast<size_t>(K / 16) * (I / 16) * 16 * 2;
    const uint32_t* gate_t = reinterpret_cast<const uint32_t*>(
        is_shared ? layer.shared_gate_trellis : (layer.gate_trellis + eid * routed_gu_u16_stride));
    const uint32_t* up_t = reinterpret_cast<const uint32_t*>(
        is_shared ? layer.shared_up_trellis : (layer.up_trellis + eid * routed_gu_u16_stride));

    const __half* g_suh = is_shared ? layer.shared_gate_suh : (layer.gate_suh + static_cast<size_t>(eid) * K);
    const __half* u_suh = is_shared ? layer.shared_up_suh   : (layer.up_suh   + static_cast<size_t>(eid) * K);
    const __half* g_svh = is_shared ? layer.shared_gate_svh : (layer.gate_svh + static_cast<size_t>(eid) * I);
    const __half* u_svh = is_shared ? layer.shared_up_svh   : (layer.up_svh   + static_cast<size_t>(eid) * I);
    const __half* d_suh = is_shared ? layer.shared_down_suh : (layer.down_suh + static_cast<size_t>(eid) * I);

    // Stage WHT_128(x * gate_suh) and WHT_128(x * up_suh) into LDS (8 KiB total).
    __shared__ __half s_xg[2048];
    __shared__ __half s_xu[2048];
    const int num_k_chunks = K >> 7;
    for (int ch = warp_id; ch < num_k_chunks; ch += 8) {
        const int base = (ch << 7) + (lane_id << 2);
        const __half2* x2 = reinterpret_cast<const __half2*>(x + base);
        const __half2 x01 = x2[0], x23 = x2[1];
        // Gate rotated input
        {
            const __half2* s2 = reinterpret_cast<const __half2*>(g_suh + base);
            __half2 a01 = __hmul2(x01, s2[0]), a23 = __hmul2(x23, s2[1]);
            float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
            float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            __half2* dst = reinterpret_cast<__half2*>(s_xg + base);
            dst[0] = __floats2half2_rn(v0, v1);
            dst[1] = __floats2half2_rn(v2, v3);
        }
        // Up rotated input
        {
            const __half2* s2 = reinterpret_cast<const __half2*>(u_suh + base);
            __half2 a01 = __hmul2(x01, s2[0]), a23 = __hmul2(x23, s2[1]);
            float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
            float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            __half2* dst = reinterpret_cast<__half2*>(s_xu + base);
            dst[0] = __floats2half2_rn(v0, v1);
            dst[1] = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    const int nb = (n_chunk << 3) + warp_id;
    float g_lo, g_hi, u_lo, u_hi;
    if (is_shared) {
        accumulate_gate_up_slot<6>(gate_t, up_t, s_xg, s_xu, K, I, nb, lane_id, g_lo, g_hi, u_lo, u_hi);
    } else {
        accumulate_gate_up_slot<2>(gate_t, up_t, s_xg, s_xu, K, I, nb, lane_id, g_lo, g_hi, u_lo, u_hi);
    }

    __shared__ float s_gate[128];
    __shared__ float s_up[128];
    if ((lane_id & 3) == 0) {
        const int local_col = warp_id * 16 + (lane_id >> 2);
        s_gate[local_col]     = g_lo;
        s_gate[local_col + 8] = g_hi;
        s_up[local_col]       = u_lo;
        s_up[local_col + 8]   = u_hi;
    }
    __syncthreads();

    // Warp 0 fuses: output WHT-128 + svh for gate & up -> SiLU(gate)*up -> down_suh + WHT-128!
    if (warp_id == 0) {
        const int c4 = lane_id << 2;
        const int global_col = (n_chunk << 7) + c4;

        float gv0 = s_gate[c4 + 0], gv1 = s_gate[c4 + 1], gv2 = s_gate[c4 + 2], gv3 = s_gate[c4 + 3];
        wht_128_wave32_f4(gv0, gv1, gv2, gv3, lane_id);
        gv0 *= __half2float(g_svh[global_col + 0]);
        gv1 *= __half2float(g_svh[global_col + 1]);
        gv2 *= __half2float(g_svh[global_col + 2]);
        gv3 *= __half2float(g_svh[global_col + 3]);

        float uv0 = s_up[c4 + 0], uv1 = s_up[c4 + 1], uv2 = s_up[c4 + 2], uv3 = s_up[c4 + 3];
        wht_128_wave32_f4(uv0, uv1, uv2, uv3, lane_id);
        uv0 *= __half2float(u_svh[global_col + 0]);
        uv1 *= __half2float(u_svh[global_col + 1]);
        uv2 *= __half2float(u_svh[global_col + 2]);
        uv3 *= __half2float(u_svh[global_col + 3]);

        // SiLU(gate) * up, then pre-multiply down_suh and WHT-128 for down_proj!
        float m0 = silu_f32(gv0) * uv0 * __half2float(d_suh[global_col + 0]);
        float m1 = silu_f32(gv1) * uv1 * __half2float(d_suh[global_col + 1]);
        float m2 = silu_f32(gv2) * uv2 * __half2float(d_suh[global_col + 2]);
        float m3 = silu_f32(gv3) * uv3 * __half2float(d_suh[global_col + 3]);
        wht_128_wave32_f4(m0, m1, m2, m3, lane_id);

        __half2* dst = reinterpret_cast<__half2*>(inter_rot + static_cast<size_t>(slot) * I + global_col);
        dst[0] = __floats2half2_rn(m0, m1);
        dst[1] = __floats2half2_rn(m2, m3);
    }
}

// ============================================================================
// Kernel 3: Fused 9-Slot Down-Proj + Weighted Reduction -> y[K]
// Grid: (K / 128 = 16) workgroups, 256 threads (8 Wave32s) each.
// Each workgroup loops over all 9 slots (8 routed + 1 shared), computes 128
// output cols, applies per-slot output WHT-128 + svh + router weight, and
// accumulates into a single FP32 output accumulator!
// ============================================================================
template <int BITS>
__device__ __forceinline__ void eval_down_slot(
    const uint32_t* __restrict__ trellis_u32,
    const __half* __restrict__ x_rot,
    int I,
    int K,
    int nb,
    int lane_id,
    float& acc_lo,
    float& acc_hi)
{
    constexpr int kTileU32 = BITS * 8;
    const int tiles_k = I >> 4;
    const int tiles_n = K >> 4;
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int r_in_tile = (lane_id & 3) << 1;

    const uint32_t* ptr = trellis_u32 + static_cast<size_t>(nb) * kTileU32;
    acc_lo = 0.0f;
    acc_hi = 0.0f;

    #pragma unroll 2
    for (int kb = 0; kb < tiles_k; ++kb) {
        __half2 f00, f01, f10, f11;
        dq8_mcg_tile<BITS>(ptr, lane_id, f00, f01, f10, f11);
        ptr += k_stride_u32;

        const int k_base = (kb << 4) + r_in_tile;
        const __half2 x0 = *reinterpret_cast<const __half2*>(x_rot + k_base);
        const __half2 x1 = *reinterpret_cast<const __half2*>(x_rot + k_base + 8);
        acc_lo = fdot2_h2(x0, f00, acc_lo);
        acc_lo = fdot2_h2(x1, f01, acc_lo);
        acc_hi = fdot2_h2(x0, f10, acc_hi);
        acc_hi = fdot2_h2(x1, f11, acc_hi);
    }

    acc_lo += __shfl_xor(acc_lo, 1, 32); acc_lo += __shfl_xor(acc_lo, 2, 32);
    acc_hi += __shfl_xor(acc_hi, 1, 32); acc_hi += __shfl_xor(acc_hi, 2, 32);
}

// Parallel 9-Slot Down-Proj (144 workgroups = 16 N-chunks x 9 slots)
// Saturates all 64 CUs on RX 9070 XT! Writes weighted slot outputs into a tiny
// 72 KiB L2-resident FP32 buffer [9, K].
template <int DOWN_BPW>
__global__ __launch_bounds__(256)
void moe_down_slots_exl3_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ inter_rot_batch,   // [M, 9, I]
    const int32_t* __restrict__ topk_ids_batch,   // [M, 8]
    const float* __restrict__ topk_weights_batch, // [M, 8]
    const float* __restrict__ shared_gate_batch,  // [M]
    float* __restrict__ down_partials_batch)      // [M, 9, K]
{
    const int m = blockIdx.z;
    const int n_chunk = blockIdx.x;
    const int slot = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K = layer.K;
    const int I = layer.I;
    const int nb = (n_chunk << 3) + warp_id;

    const __half* inter_rot = inter_rot_batch + static_cast<size_t>(m) * (layer.top_k + 1) * I;
    const int32_t* topk_ids = topk_ids_batch + static_cast<size_t>(m) * layer.top_k;
    const float* topk_weights = topk_weights_batch + static_cast<size_t>(m) * layer.top_k;
    const float* shared_gate = shared_gate_batch + m;
    float* down_partials = down_partials_batch + static_cast<size_t>(m) * (layer.top_k + 1) * K;

    const bool is_shared = (slot == layer.top_k);
    const int eid = is_shared ? 0 : topk_ids[slot];
    const float w_scale = is_shared ? shared_gate[0] : topk_weights[slot];

    const size_t routed_down_u16_stride =
        static_cast<size_t>(I / 16) * (K / 16) * 16 * DOWN_BPW;
    const uint32_t* d_t = reinterpret_cast<const uint32_t*>(
        is_shared ? layer.shared_down_trellis : (layer.down_trellis + eid * routed_down_u16_stride));
    const __half* d_svh = is_shared ? layer.shared_down_svh : (layer.down_svh + static_cast<size_t>(eid) * K);
    const __half* x_slot = inter_rot + static_cast<size_t>(slot) * I;

    float acc_lo, acc_hi;
    if (is_shared) {
        eval_down_slot<6>(d_t, x_slot, I, K, nb, lane_id, acc_lo, acc_hi);
    } else {
        eval_down_slot<DOWN_BPW>(d_t, x_slot, I, K, nb, lane_id, acc_lo, acc_hi);
    }

    __shared__ float s_slot_out[128];
    if ((lane_id & 3) == 0) {
        const int local_col = warp_id * 16 + (lane_id >> 2);
        s_slot_out[local_col]     = acc_lo;
        s_slot_out[local_col + 8] = acc_hi;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int c4 = lane_id << 2;
        const int global_col = (n_chunk << 7) + c4;
        float v0 = s_slot_out[c4 + 0];
        float v1 = s_slot_out[c4 + 1];
        float v2 = s_slot_out[c4 + 2];
        float v3 = s_slot_out[c4 + 3];
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

        float4* dst4 = reinterpret_cast<float4*>(
            down_partials + static_cast<size_t>(slot) * K + global_col);
        dst4[0] = make_float4(
            v0 * __half2float(d_svh[global_col + 0]) * w_scale,
            v1 * __half2float(d_svh[global_col + 1]) * w_scale,
            v2 * __half2float(d_svh[global_col + 2]) * w_scale,
            v3 * __half2float(d_svh[global_col + 3]) * w_scale);
    }
}

__global__ __launch_bounds__(256)
void moe_reduce_partials_kernel(
    const float* __restrict__ down_partials_batch,
    __half* __restrict__ y_out_batch,
    int K,
    int num_slots)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= K) return;
    const float* dp = down_partials_batch + static_cast<size_t>(m) * num_slots * K;
    float s0 = 0.0f, s1 = 0.0f;
    for (int s = 0; s < num_slots; ++s) {
        s0 += dp[static_cast<size_t>(s) * K + idx];
        s1 += dp[static_cast<size_t>(s) * K + idx + 1];
    }
    *reinterpret_cast<__half2*>(y_out_batch + static_cast<size_t>(m) * K + idx) = __floats2half2_rn(s0, s1);
}

}  // namespace

// ============================================================================
// Batched Shared Expert (6 bpw) for M in [1..4]:
// Reads shared_gate (0.75 MB) + shared_up (0.75 MB) + shared_down (0.75 MB)
// ONCE from GDDR6 and multiplies by all M tokens in registers (4x less BW!).
// ============================================================================
template <int M_BATCH>
__global__ __launch_bounds__(256)
void moe_shared_gate_up_batch_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ x_batch,        // [M_BATCH, K]
    __half* __restrict__ inter_rot_batch)      // [M_BATCH, 9, I] -> writes slot 8!
{
    const int n_chunk = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K = layer.K;
    const int I = layer.I;
    const int nb = (n_chunk << 3) + warp_id;

    // Stage WHT_128(x_m * shared_suh) for all M_BATCH tokens into LDS (16 KiB for M=4)
    __shared__ __half s_xg[M_BATCH][2048];
    __shared__ __half s_xu[M_BATCH][2048];
    const int num_k_chunks = K >> 7;
    for (int m = 0; m < M_BATCH; ++m) {
        const __half* xm = x_batch + static_cast<size_t>(m) * K;
        for (int ch = warp_id; ch < num_k_chunks; ch += 8) {
            const int base = (ch << 7) + (lane_id << 2);
            const __half2* x2 = reinterpret_cast<const __half2*>(xm + base);
            const __half2 x01 = x2[0], x23 = x2[1];
            {
                const __half2* s2 = reinterpret_cast<const __half2*>(layer.shared_gate_suh + base);
                __half2 a01 = __hmul2(x01, s2[0]), a23 = __hmul2(x23, s2[1]);
                float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
                float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
                wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
                __half2* dst = reinterpret_cast<__half2*>(s_xg[m] + base);
                dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
            }
            {
                const __half2* s2 = reinterpret_cast<const __half2*>(layer.shared_up_suh + base);
                __half2 a01 = __hmul2(x01, s2[0]), a23 = __hmul2(x23, s2[1]);
                float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
                float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
                wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
                __half2* dst = reinterpret_cast<__half2*>(s_xu[m] + base);
                dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
            }
        }
    }
    __syncthreads();

    constexpr int kTileU32 = 6 * 8;
    const int tiles_k = K >> 4;
    const int tiles_n = I >> 4;
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int r_in_tile = (lane_id & 3) << 1;

    const uint32_t* g_ptr = reinterpret_cast<const uint32_t*>(layer.shared_gate_trellis) + static_cast<size_t>(nb) * kTileU32;
    const uint32_t* u_ptr = reinterpret_cast<const uint32_t*>(layer.shared_up_trellis)   + static_cast<size_t>(nb) * kTileU32;

    float g_lo[M_BATCH], g_hi[M_BATCH], u_lo[M_BATCH], u_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) { g_lo[m] = g_hi[m] = u_lo[m] = u_hi[m] = 0.f; }

    #pragma unroll 2
    for (int kb = 0; kb < tiles_k; ++kb) {
        const int k_base = (kb << 4) + r_in_tile;
        __half2 fg00, fg01, fg10, fg11;
        dq8_mcg_tile<6>(g_ptr, lane_id, fg00, fg01, fg10, fg11);
        g_ptr += k_stride_u32;
        __half2 fu00, fu01, fu10, fu11;
        dq8_mcg_tile<6>(u_ptr, lane_id, fu00, fu01, fu10, fu11);
        u_ptr += k_stride_u32;

        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const __half2 xg0 = *reinterpret_cast<const __half2*>(s_xg[m] + k_base);
            const __half2 xg1 = *reinterpret_cast<const __half2*>(s_xg[m] + k_base + 8);
            g_lo[m] = fdot2_h2(xg0, fg00, g_lo[m]); g_lo[m] = fdot2_h2(xg1, fg01, g_lo[m]);
            g_hi[m] = fdot2_h2(xg0, fg10, g_hi[m]); g_hi[m] = fdot2_h2(xg1, fg11, g_hi[m]);

            const __half2 xu0 = *reinterpret_cast<const __half2*>(s_xu[m] + k_base);
            const __half2 xu1 = *reinterpret_cast<const __half2*>(s_xu[m] + k_base + 8);
            u_lo[m] = fdot2_h2(xu0, fu00, u_lo[m]); u_lo[m] = fdot2_h2(xu1, fu01, u_lo[m]);
            u_hi[m] = fdot2_h2(xu0, fu10, u_hi[m]); u_hi[m] = fdot2_h2(xu1, fu11, u_hi[m]);
        }
    }

    __shared__ float s_g[M_BATCH][128];
    __shared__ float s_u[M_BATCH][128];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        g_lo[m] += __shfl_xor(g_lo[m], 1, 32); g_lo[m] += __shfl_xor(g_lo[m], 2, 32);
        g_hi[m] += __shfl_xor(g_hi[m], 1, 32); g_hi[m] += __shfl_xor(g_hi[m], 2, 32);
        u_lo[m] += __shfl_xor(u_lo[m], 1, 32); u_lo[m] += __shfl_xor(u_lo[m], 2, 32);
        u_hi[m] += __shfl_xor(u_hi[m], 1, 32); u_hi[m] += __shfl_xor(u_hi[m], 2, 32);
        if ((lane_id & 3) == 0) {
            const int lc = warp_id * 16 + (lane_id >> 2);
            s_g[m][lc] = g_lo[m]; s_g[m][lc + 8] = g_hi[m];
            s_u[m][lc] = u_lo[m]; s_u[m][lc + 8] = u_hi[m];
        }
    }
    __syncthreads();

    if (warp_id < M_BATCH) {
        const int m = warp_id;
        const int c4 = lane_id << 2;
        const int gcol = (n_chunk << 7) + c4;
        float gv0 = s_g[m][c4], gv1 = s_g[m][c4+1], gv2 = s_g[m][c4+2], gv3 = s_g[m][c4+3];
        wht_128_wave32_f4(gv0, gv1, gv2, gv3, lane_id);
        gv0 *= __half2float(layer.shared_gate_svh[gcol]);   gv1 *= __half2float(layer.shared_gate_svh[gcol+1]);
        gv2 *= __half2float(layer.shared_gate_svh[gcol+2]); gv3 *= __half2float(layer.shared_gate_svh[gcol+3]);

        float uv0 = s_u[m][c4], uv1 = s_u[m][c4+1], uv2 = s_u[m][c4+2], uv3 = s_u[m][c4+3];
        wht_128_wave32_f4(uv0, uv1, uv2, uv3, lane_id);
        uv0 *= __half2float(layer.shared_up_svh[gcol]);   uv1 *= __half2float(layer.shared_up_svh[gcol+1]);
        uv2 *= __half2float(layer.shared_up_svh[gcol+2]); uv3 *= __half2float(layer.shared_up_svh[gcol+3]);

        float m0 = silu_f32(gv0) * uv0 * __half2float(layer.shared_down_suh[gcol]);
        float m1 = silu_f32(gv1) * uv1 * __half2float(layer.shared_down_suh[gcol+1]);
        float m2 = silu_f32(gv2) * uv2 * __half2float(layer.shared_down_suh[gcol+2]);
        float m3 = silu_f32(gv3) * uv3 * __half2float(layer.shared_down_suh[gcol+3]);
        wht_128_wave32_f4(m0, m1, m2, m3, lane_id);

        __half2* dst = reinterpret_cast<__half2*>(
            inter_rot_batch + (static_cast<size_t>(m) * (layer.top_k + 1) + layer.top_k) * I + gcol);
        dst[0] = __floats2half2_rn(m0, m1);
        dst[1] = __floats2half2_rn(m2, m3);
    }
}

template <int M_BATCH>
__global__ __launch_bounds__(256)
void moe_shared_down_batch_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ inter_rot_batch,
    const float* __restrict__ shared_gate_batch,
    float* __restrict__ down_partials_batch)
{
    const int n_chunk = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K = layer.K;
    const int I = layer.I;
    const int nb = (n_chunk << 3) + warp_id;

    constexpr int kTileU32 = 6 * 8;
    const int tiles_k = I >> 4;
    const int tiles_n = K >> 4;
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int r_in_tile = (lane_id & 3) << 1;

    const uint32_t* ptr = reinterpret_cast<const uint32_t*>(layer.shared_down_trellis) + static_cast<size_t>(nb) * kTileU32;
    float acc_lo[M_BATCH], acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) { acc_lo[m] = acc_hi[m] = 0.f; }

    #pragma unroll 2
    for (int kb = 0; kb < tiles_k; ++kb) {
        __half2 f00, f01, f10, f11;
        dq8_mcg_tile<6>(ptr, lane_id, f00, f01, f10, f11);
        ptr += k_stride_u32;
        const int k_base = (kb << 4) + r_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const __half* xs = inter_rot_batch +
                (static_cast<size_t>(m) * (layer.top_k + 1) + layer.top_k) * I + k_base;
            const __half2 x0 = *reinterpret_cast<const __half2*>(xs);
            const __half2 x1 = *reinterpret_cast<const __half2*>(xs + 8);
            acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]); acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
            acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]); acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
        }
    }

    __shared__ float s_out[M_BATCH][128];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] += __shfl_xor(acc_lo[m], 1, 32); acc_lo[m] += __shfl_xor(acc_lo[m], 2, 32);
        acc_hi[m] += __shfl_xor(acc_hi[m], 1, 32); acc_hi[m] += __shfl_xor(acc_hi[m], 2, 32);
        if ((lane_id & 3) == 0) {
            const int lc = warp_id * 16 + (lane_id >> 2);
            s_out[m][lc] = acc_lo[m]; s_out[m][lc + 8] = acc_hi[m];
        }
    }
    __syncthreads();

    if (warp_id < M_BATCH) {
        const int m = warp_id;
        const int c4 = lane_id << 2;
        const int gcol = (n_chunk << 7) + c4;
        float v0 = s_out[m][c4], v1 = s_out[m][c4+1], v2 = s_out[m][c4+2], v3 = s_out[m][c4+3];
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        const float ws = shared_gate_batch[m];
        float4* dst4 = reinterpret_cast<float4*>(
            down_partials_batch + (static_cast<size_t>(m) * (layer.top_k + 1) + layer.top_k) * K + gcol);
        dst4[0] = make_float4(
            v0 * __half2float(layer.shared_down_svh[gcol])   * ws,
            v1 * __half2float(layer.shared_down_svh[gcol+1]) * ws,
            v2 * __half2float(layer.shared_down_svh[gcol+2]) * ws,
            v3 * __half2float(layer.shared_down_svh[gcol+3]) * ws);
    }
}

void moe_decode_exl3_batch(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,
    __half* d_y,
    MoeDecodeScratch& scratch,
    int M,
    hipStream_t stream)
{
    const int router_blocks = (layer.num_experts + 1 + 7) >> 3;
    moe_router_gemv_kernel<<<dim3(router_blocks, M), dim3(256), 0, stream>>>(
        d_x, layer.router_weight, layer.shared_gate_weight,
        scratch.router_logits, scratch.shared_gate,
        layer.K, layer.num_experts);

    moe_topk8_softmax_kernel<<<dim3(M), dim3(32), 0, stream>>>(
        scratch.router_logits, scratch.topk_ids, scratch.topk_weights, layer.num_experts);

    if (M == 4) {
        // Deduplicate 6-bpw shared expert across all 4 tokens (reads 2.25 MB ONCE instead of 4x!)
        moe_gate_up_silu_exl3_kernel<<<dim3(layer.I >> 7, layer.top_k, 4), dim3(256), 0, stream>>>(
            layer, d_x, scratch.topk_ids, scratch.inter_rot);
        moe_shared_gate_up_batch_kernel<4><<<dim3(layer.I >> 7), dim3(256), 0, stream>>>(
            layer, d_x, scratch.inter_rot);

        if (layer.down_bpw == 4) {
            moe_down_slots_exl3_kernel<4><<<dim3(layer.K >> 7, layer.top_k, 4), dim3(256), 0, stream>>>(
                layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials);
        } else {
            moe_down_slots_exl3_kernel<3><<<dim3(layer.K >> 7, layer.top_k, 4), dim3(256), 0, stream>>>(
                layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials);
        }
        moe_shared_down_batch_kernel<4><<<dim3(layer.K >> 7), dim3(256), 0, stream>>>(
            layer, scratch.inter_rot, scratch.shared_gate, scratch.down_partials);
    } else {
        moe_gate_up_silu_exl3_kernel<<<dim3(layer.I >> 7, layer.top_k + 1, M), dim3(256), 0, stream>>>(
            layer, d_x, scratch.topk_ids, scratch.inter_rot);

        if (layer.down_bpw == 4) {
            moe_down_slots_exl3_kernel<4><<<dim3(layer.K >> 7, layer.top_k + 1, M), dim3(256), 0, stream>>>(
                layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials);
        } else if (layer.down_bpw == 3) {
            moe_down_slots_exl3_kernel<3><<<dim3(layer.K >> 7, layer.top_k + 1, M), dim3(256), 0, stream>>>(
                layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials);
        } else {
            throw std::invalid_argument("moe_decode_exl3_batch: down_bpw must be 3 or 4");
        }
    }

    moe_reduce_partials_kernel<<<dim3(((layer.K / 2) + 255) / 256, M), dim3(256), 0, stream>>>(
        scratch.down_partials, d_y, layer.K, layer.top_k + 1);
    HIP_CHECK(hipGetLastError());
}

void moe_decode_exl3_forward(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,
    __half* d_y,
    MoeDecodeScratch& scratch,
    hipStream_t stream)
{
    moe_decode_exl3_batch(layer, d_x, d_y, scratch, 1, stream);
}

}  // namespace qwen4
