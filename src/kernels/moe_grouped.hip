#include "kernels/moe_grouped.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace qwen4 {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kLog2E      = 1.44269504088896340736f;

// Per-bank completion counters in device BSS (zero-initialized, self-resetting by last WG).
// 100% HIP-Graph safe: every counter starts at 0 and is reset to 0 before the kernel exits.
constexpr int kCounterBanks = 16;
__device__ uint32_t g_router_done[kCounterBanks];
__device__ uint32_t g_shared_gu_done[kCounterBanks][4];     // 4 I-chunks for shared gate+up in K1
__device__ uint32_t g_routed_gu_done[kCounterBanks][4 * 8 * 2];  // max M=4, 8 slots, 2 half_n
__device__ uint32_t g_down_done[kCounterBanks][4 * 16];     // max M=4, 16 K-chunks

__device__ __forceinline__ int ptr_bank(const void* p) {
    return static_cast<int>((reinterpret_cast<uintptr_t>(p) >> 10) & (kCounterBanks - 1));
}

__device__ __forceinline__ float load_l2_f32(const float* p) {
    return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float2 load_l2_f2(const float* p) {
    uint64_t u = __hip_atomic_load(
        reinterpret_cast<uint64_t*>(const_cast<float*>(p)),
        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return *reinterpret_cast<const float2*>(&u);
}

// LDS-only workgroup barrier on gfx1201: avoids unnecessary global_inv (L1D flush).
__device__ __forceinline__ void moe_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile(
        "s_wait_dscnt 0\n\t"
        "s_barrier_signal -1\n\t"
        "s_barrier_wait -1"
        ::: "memory");
#else
    __syncthreads();
#endif
}

// Promote wave-uniform pointer into SGPR pair on AMDGPU so trellis loads use SGPR base + 32-bit offset.
__device__ __forceinline__ const uint32_t* readfirstlane_u32_ptr(const uint32_t* p) {
    uintptr_t v = reinterpret_cast<uintptr_t>(p);
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return reinterpret_cast<const uint32_t*>(
        static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
}

// ============================================================================
// Zero-LDS Wave32 register-file butterfly helpers for gfx1201 (RDNA 4)
// ============================================================================
__device__ __forceinline__ float lane_xor1_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float lane_xor2_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float lane_xor4_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float lane_xor8_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false));
}
__device__ __forceinline__ float lane_xor16_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ int lane_xor1_i32(int v) {
    return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, true);
}
__device__ __forceinline__ int lane_xor2_i32(int v) {
    return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, true);
}
__device__ __forceinline__ int lane_xor4_i32(int v) {
    return __builtin_amdgcn_permlane16(v, v, 0x32107654u, 0xBA98FEDCu, false, false);
}
__device__ __forceinline__ int lane_xor8_i32(int v) {
    return __builtin_amdgcn_permlane16(v, v, 0xFEDCBA98u, 0x76543210u, false, false);
}
__device__ __forceinline__ int lane_xor16_i32(int v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    v += lane_xor1_f32(v);
    v += lane_xor2_f32(v);
    v += lane_xor4_f32(v);
    v += lane_xor8_f32(v);
    v += lane_xor16_f32(v);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, lane_xor1_f32(v));
    v = fmaxf(v, lane_xor2_f32(v));
    v = fmaxf(v, lane_xor4_f32(v));
    v = fmaxf(v, lane_xor8_f32(v));
    v = fmaxf(v, lane_xor16_f32(v));
    return v;
}

__device__ __forceinline__ float quad_sum_f32(float v) {
    v += lane_xor1_f32(v);
    v += lane_xor2_f32(v);
    return v;
}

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

    {
        float p0 = lane_xor1_f32(h0), p1 = lane_xor1_f32(h1), p2 = lane_xor1_f32(h2), p3 = lane_xor1_f32(h3);
        float sign = (lane_id & 1) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = lane_xor2_f32(h0), p1 = lane_xor2_f32(h1), p2 = lane_xor2_f32(h2), p3 = lane_xor2_f32(h3);
        float sign = (lane_id & 2) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = lane_xor4_f32(h0), p1 = lane_xor4_f32(h1), p2 = lane_xor4_f32(h2), p3 = lane_xor4_f32(h3);
        float sign = (lane_id & 4) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = lane_xor8_f32(h0), p1 = lane_xor8_f32(h1), p2 = lane_xor8_f32(h2), p3 = lane_xor8_f32(h3);
        float sign = (lane_id & 8) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = lane_xor16_f32(h0), p1 = lane_xor16_f32(h1), p2 = lane_xor16_f32(h2), p3 = lane_xor16_f32(h3);
        float sign = (lane_id & 16) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }

    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + exp2f(-x * kLog2E));
}

// ============================================================================
// KERNEL 1 (OVERLAPPED SUPER-KERNEL):
//   - WGs 0..31  (32 WGs): Router GEMV + Shared Gate + Optional Zero K2 Scratch -> Softmax Top-8
//   - WGs 32..63 (32 WGs): Shared Expert 6-bpw Gate+Up (Split-K=4, dedup across M, ZERO atomicAdd!)
//                          + Inline SiLU/WHT Epilogue -> writes inter_rot[m, top_k, 0..511]!
//   Because the Shared Expert has ZERO dependency on router top-8, running all 32 Shared Gate+Up
//   WGs concurrently with Router + Top-8 hides Shared Gate+Up behind Top-8's serial tail and
//   keeps K2 a pure, low-VGPR 2-bpw Routed kernel!
//   Scratch partition inside down_partials [M, 9*2048 = 18,432 floats/token]:
//     - WGs 0..31 (if ZERO_K2_BUF): zero [0 .. 8,191] (8 routed slots x 2 proj x 512)
//     - WGs 32..63 (Shared Gate+Up SK=4): write [8,192 .. 12,287] (4,096 floats, 100% disjoint!)
// ============================================================================
template <int M_BATCH, bool ZERO_K2_BUF>
__global__ __launch_bounds__(256)
void moe_router_and_shared_gu_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ x_batch,
    float* __restrict__ router_logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    float* __restrict__ down_partials_batch,
    __half* __restrict__ inter_rot_batch)
{
    const int wg = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int K = layer.K;  // 2048
    const int I = layer.I;  // 512
    const int num_experts = layer.num_experts;
    const int router_wgs = (num_experts + 7) >> 3;  // 32
    const int num_slots = layer.top_k + 1;          // 9
    const size_t dp_tok_stride = static_cast<size_t>(num_slots) * K;

    __shared__ int s_is_last;

    if (wg < router_wgs) {
        // ---- WGs 0..31: Router GEMV + Shared Gate + Zero K2 Routed Scratch + Top-8 ----
        const int warp_global = wg * 8 + warp_id;

        if constexpr (ZERO_K2_BUF) {
            // Zero [0 .. 8,191] of each token's down_partials slice (8,192 floats = 2,048 float4/token)
            const int f4_per_tok = (layer.top_k * 2 * I) >> 2;  // 2048
            const int gtid = wg * 256 + tid;                     // 0..8191
            const int stride_t = router_wgs * 256;               // 8192
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float4* dp4 = reinterpret_cast<float4*>(
                    down_partials_batch + static_cast<size_t>(m) * dp_tok_stride);
                for (int i = gtid; i < f4_per_tok; i += stride_t) {
                    dp4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }

        __shared__ uint4 s_x[M_BATCH][256];  // 4-16 KiB
        const int k_u4 = K >> 3;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* xm4 = reinterpret_cast<const uint4*>(x_batch + static_cast<size_t>(m) * K);
            for (int i = tid; i < k_u4; i += 256) {
                s_x[m][i] = xm4[i];
            }
        }
        moe_lds_barrier();

        if (warp_global < num_experts) {
            const uint4* w4 = reinterpret_cast<const uint4*>(
                layer.router_weight + static_cast<size_t>(warp_global) * K);
            float acc[M_BATCH];
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

            #pragma unroll 4
            for (int i = lane; i < k_u4; i += 32) {
                const uint4 wv = w4[i];
                const __half2 w0 = *reinterpret_cast<const __half2*>(&wv.x);
                const __half2 w1 = *reinterpret_cast<const __half2*>(&wv.y);
                const __half2 w2 = *reinterpret_cast<const __half2*>(&wv.z);
                const __half2 w3 = *reinterpret_cast<const __half2*>(&wv.w);

                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const uint4 xv = s_x[m][i];
                    float a = acc[m];
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.x), w0, a);
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.y), w1, a);
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.z), w2, a);
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.w), w3, a);
                    acc[m] = a;
                }
            }

            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float sum = warp_sum_f32(acc[m]);
                if (lane == 0) router_logits[static_cast<size_t>(m) * num_experts + warp_global] = sum;
            }
        }

        if (warp_global == 0) {
            const uint4* sg4 = reinterpret_cast<const uint4*>(layer.shared_gate_weight);
            float sg[M_BATCH];
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) sg[m] = 0.0f;

            #pragma unroll 4
            for (int i = lane; i < k_u4; i += 32) {
                const uint4 wv = sg4[i];
                const __half2 w0 = *reinterpret_cast<const __half2*>(&wv.x);
                const __half2 w1 = *reinterpret_cast<const __half2*>(&wv.y);
                const __half2 w2 = *reinterpret_cast<const __half2*>(&wv.z);
                const __half2 w3 = *reinterpret_cast<const __half2*>(&wv.w);
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const uint4 xv = s_x[m][i];
                    float a = sg[m];
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.x), w0, a);
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.y), w1, a);
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.z), w2, a);
                    a = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.w), w3, a);
                    sg[m] = a;
                }
            }
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float sum = warp_sum_f32(sg[m]);
                if (lane == 0) out_shared_gate[m] = 1.0f / (1.0f + exp2f(-sum * kLog2E));
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence();
            const int bank = ptr_bank(router_logits);
            const uint32_t done = __hip_atomic_fetch_add(
                &g_router_done[bank], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(router_wgs)) {
                __hip_atomic_store(&g_router_done[bank], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ float s_logits[M_BATCH][256];
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                s_logits[m][tid] = (tid < num_experts)
                    ? load_l2_f32(router_logits + static_cast<size_t>(m) * num_experts + tid)
                    : -FLT_MAX;
            }
            moe_lds_barrier();

            if (warp_id < M_BATCH) {
                const int m = warp_id;
                int32_t* ids_m = out_ids + static_cast<size_t>(m) * 8;
                float* w_m = out_weights + static_cast<size_t>(m) * 8;

                float vals[8];
                float local_max = -FLT_MAX;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = s_logits[m][i * 32 + lane];
                    local_max = fmaxf(local_max, vals[i]);
                }
                local_max = warp_max_f32(local_max);

                float local_sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = exp2f((vals[i] - local_max) * kLog2E);
                    local_sum += vals[i];
                }
                local_sum = warp_sum_f32(local_sum);
                const float inv_sum = 1.0f / local_sum;
                #pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

                auto argmax_step = [](float& bv, int& be, float ov, int oe) {
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                };

                float top_sum = 0.0f;
                #pragma unroll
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
                    argmax_step(best_v, best_e, lane_xor1_f32(best_v),  lane_xor1_i32(best_e));
                    argmax_step(best_v, best_e, lane_xor2_f32(best_v),  lane_xor2_i32(best_e));
                    argmax_step(best_v, best_e, lane_xor4_f32(best_v),  lane_xor4_i32(best_e));
                    argmax_step(best_v, best_e, lane_xor8_f32(best_v),  lane_xor8_i32(best_e));
                    argmax_step(best_v, best_e, lane_xor16_f32(best_v), lane_xor16_i32(best_e));

                    if (lane == 0) {
                        ids_m[k] = best_e;
                        w_m[k] = best_v;
                    }
                    top_sum += best_v;
                    if ((best_e & 31) == lane) vals[best_e >> 5] = -1.0f;
                }
                if (lane < 8) w_m[lane] /= (top_sum + 1e-12f);
            }
        }
    } else {
        // ---- WGs 32..63: Shared Expert 6-bpw Gate+Up (SK=4, 128 cols/WG, dedup across M, ZERO atomic!) ----
        const int swg     = wg - router_wgs;  // 0..31
        const int sk      = swg & 3;          // 0..3
        const int is_up   = (swg >> 2) & 1;   // 0=gate, 1=up
        const int n_chunk = swg >> 3;         // 0..3
        const int nb      = (n_chunk << 3) + warp_id;

        constexpr int k_per_split = 2048 >> 2;  // 512
        const int k_start     = sk * k_per_split;
        constexpr int chunks_128  = 4;

        const __half* suh = is_up ? layer.shared_up_suh : layer.shared_gate_suh;
        const uint32_t* t_base = reinterpret_cast<const uint32_t*>(
            is_up ? layer.shared_up_trellis : layer.shared_gate_trellis);

        __shared__ __half s_x[M_BATCH][512];  // 1-4 KiB
        constexpr int total_ch = M_BATCH * chunks_128;
        for (int idx = warp_id; idx < total_ch; idx += 8) {
            const int m  = idx >> 2;
            const int ch = idx & 3;
            const int g_base = k_start + (ch << 7) + (lane << 2);
            const int l_base = (ch << 7) + (lane << 2);
            const __half2* x2 = reinterpret_cast<const __half2*>(x_batch + static_cast<size_t>(m) * 2048 + g_base);
            const __half2* s2 = reinterpret_cast<const __half2*>(suh + g_base);
            const __half2 a01 = __hmul2(x2[0], s2[0]);
            const __half2 a23 = __hmul2(x2[1], s2[1]);
            float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
            float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane);
            __half2* dst = reinterpret_cast<__half2*>(s_x[m] + l_base);
            dst[0] = __floats2half2_rn(v0, v1);
            dst[1] = __floats2half2_rn(v2, v3);
        }
        moe_lds_barrier();

        constexpr int kTileU32 = 6 * 8;
        constexpr int tiles_n = 512 >> 4;            // 32
        const int kb_begin = k_start >> 4;
        constexpr int tiles_k_split = 512 >> 4;      // 32 tiles
        constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const int r_in_tile = (lane & 3) << 1;

        const uint32_t* ptr = readfirstlane_u32_ptr(
            t_base + (static_cast<size_t>(kb_begin) * tiles_n + nb) * kTileU32);
        float acc_lo[M_BATCH], acc_hi[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

        TrellisRaw<6> raw_cur = load_trellis_raw<6>(ptr, lane);
        ptr += k_stride_u32;
        #pragma unroll 4
        for (int kb = 0; kb < tiles_k_split - 1; ++kb) {
            TrellisRaw<6> raw_nxt = load_trellis_raw<6>(ptr, lane);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<6>(raw_cur, lane, f00, f01, f10, f11);
            raw_cur = raw_nxt;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const __half* sx_m = s_x[m] + r_in_tile;
                const __half2 x0 = *reinterpret_cast<const __half2*>(sx_m + (kb << 4));
                const __half2 x1 = *reinterpret_cast<const __half2*>(sx_m + (kb << 4) + 8);
                acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]);
                acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
                acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]);
                acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
            }
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<6>(raw_cur, lane, f00, f01, f10, f11);
            constexpr int k_last = (tiles_k_split - 1) << 4;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const __half* sx_m = s_x[m] + r_in_tile;
                const __half2 x0 = *reinterpret_cast<const __half2*>(sx_m + k_last);
                const __half2 x1 = *reinterpret_cast<const __half2*>(sx_m + k_last + 8);
                acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]);
                acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
                acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]);
                acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
            }
        }

        // Write into disjoint region [8192 .. 12287] of each token's down_partials slice!
        const int col = (n_chunk << 7) + warp_id * 16 + (lane >> 2);
        const size_t sh_base = static_cast<size_t>(layer.top_k * 2) * I;  // 8192
        const size_t slot_off = sh_base + static_cast<size_t>(is_up * 4 + sk) * I + col;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float lo = quad_sum_f32(acc_lo[m]), hi = quad_sum_f32(acc_hi[m]);
            if ((lane & 3) == 0) {
                float* dst = down_partials_batch + static_cast<size_t>(m) * dp_tok_stride + slot_off;
                dst[0] = lo;
                dst[8] = hi;
            }
        }

        __syncthreads();
        if (tid == 0) {
            __threadfence();
            const int bank = ptr_bank(down_partials_batch);
            const uint32_t done = __hip_atomic_fetch_add(
                &g_shared_gu_done[bank][n_chunk], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == 8u) {
                __hip_atomic_store(&g_shared_gu_done[bank][n_chunk], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last && warp_id < M_BATCH) {
            const int m = warp_id;
            const int gcol = (n_chunk << 7) + (lane << 2);
            const float* dp_m = down_partials_batch + static_cast<size_t>(m) * dp_tok_stride + sh_base + gcol;
            const float* su_m = dp_m + static_cast<size_t>(4) * I;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float2 ga = load_l2_f2(dp_m + static_cast<size_t>(s) * I);
                float2 gb = load_l2_f2(dp_m + static_cast<size_t>(s) * I + 2);
                float2 ua = load_l2_f2(su_m + static_cast<size_t>(s) * I);
                float2 ub = load_l2_f2(su_m + static_cast<size_t>(s) * I + 2);
                g0 += ga.x; g1 += ga.y; g2 += gb.x; g3 += gb.y;
                u0 += ua.x; u1 += ua.y; u2 += ub.x; u3 += ub.y;
            }
            wht_128_wave32_f4(g0, g1, g2, g3, lane);
            wht_128_wave32_f4(u0, u1, u2, u3, lane);

            const uint2 gs_u2 = *reinterpret_cast<const uint2*>(layer.shared_gate_svh + gcol);
            const uint2 us_u2 = *reinterpret_cast<const uint2*>(layer.shared_up_svh   + gcol);
            const uint2 ds_u2 = *reinterpret_cast<const uint2*>(layer.shared_down_suh + gcol);
            const float2 gs01 = __half22float2(*reinterpret_cast<const __half2*>(&gs_u2.x));
            const float2 gs23 = __half22float2(*reinterpret_cast<const __half2*>(&gs_u2.y));
            const float2 us01 = __half22float2(*reinterpret_cast<const __half2*>(&us_u2.x));
            const float2 us23 = __half22float2(*reinterpret_cast<const __half2*>(&us_u2.y));
            const float2 ds01 = __half22float2(*reinterpret_cast<const __half2*>(&ds_u2.x));
            const float2 ds23 = __half22float2(*reinterpret_cast<const __half2*>(&ds_u2.y));

            float m0 = silu_f32(g0 * gs01.x) * (u0 * us01.x) * ds01.x;
            float m1 = silu_f32(g1 * gs01.y) * (u1 * us01.y) * ds01.y;
            float m2 = silu_f32(g2 * gs23.x) * (u2 * us23.x) * ds23.x;
            float m3 = silu_f32(g3 * gs23.y) * (u3 * us23.y) * ds23.y;
            wht_128_wave32_f4(m0, m1, m2, m3, lane);

            __half2* dst = reinterpret_cast<__half2*>(
                inter_rot_batch + (static_cast<size_t>(m) * num_slots + layer.top_k) * I + gcol);
            dst[0] = __floats2half2_rn(m0, m1);
            dst[1] = __floats2half2_rn(m2, m3);
        }
    }
}

// ============================================================================
// KERNEL 2 (PURE ROUTED 2-BPW FOR ALL M=1..4, ZERO atomicAdd!):
//   - Block: 512 threads (16 Wave32s = 2 intra-block K-halves x 8 waves)
//   - Each wave owns 2 N-tiles -> 256 cols/WG (half_n = 0 or 1), 2x LDS x-reuse & 2x ILP!
//   - Inter-block Split-K = 2 x Intra-block Split-K = 2 -> effective Split-K = 4 (only 32 K-tiles/wave!)
//   - Exact 16,384 floats/token fit in down_partials -> ZERO atomicAdd, ZERO scratch zeroing!
//   - Last WG for each (m, slot, half_n) runs 2 warps (256 cols) of WHT+svh+SiLU+d_suh+WHT inline!
// ============================================================================
template <int GU_BPW>
__global__ __launch_bounds__(512)
void moe_routed_gate_up_sk2_512t_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ x_batch,
    const int32_t* __restrict__ topk_ids_batch,
    float* __restrict__ partial_buf_batch,
    __half* __restrict__ inter_rot_batch)
{
    const int wg = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;       // 0..15
    const int sub_k   = warp_id >> 3;   // 0 or 1 (intra-block K-half!)
    const int w_n     = warp_id & 7;    // 0..7 (owns N-tiles half_n*16 + w_n and +8)
    const int lane_id = tid & 31;
    constexpr int K = 2048;
    constexpr int I = 512;
    constexpr int TOPK = 8;
    constexpr int num_slots = 9;
    constexpr size_t dp_tok_stride = static_cast<size_t>(num_slots) * K;
    const int bank = ptr_bank(partial_buf_batch);

    const int sk     = wg & 1;
    const int is_up  = (wg >> 1) & 1;
    const int half_n = (wg >> 2) & 1;
    const int sm     = wg >> 3;
    const int slot   = sm & 7;
    const int m      = sm >> 3;

    const __half* xm = x_batch + static_cast<size_t>(m) * K;
    const int eid = topk_ids_batch[static_cast<size_t>(m) * TOPK + slot];

    constexpr int k_per_split = K >> 1; // 1024
    const int k_start     = sk * k_per_split;

    const size_t routed_gu_u16_stride = static_cast<size_t>(K / 16) * (I / 16) * 16 * GU_BPW;
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(
        is_up ? (layer.up_trellis + eid * routed_gu_u16_stride)
              : (layer.gate_trellis + eid * routed_gu_u16_stride));
    const __half* suh = is_up ? (layer.up_suh + static_cast<size_t>(eid) * K)
                              : (layer.gate_suh + static_cast<size_t>(eid) * K);

    // Stage WHT_128(x[k_start..+1024] * suh) into s_x[1024] (2 KiB) using warps 0..7 in 1 step!
    __shared__ __half s_x[1024];
    if (warp_id < 8) {
        const int g_base = k_start + (warp_id << 7) + (lane_id << 2);
        const int l_base = (warp_id << 7) + (lane_id << 2);
        const __half2* x2 = reinterpret_cast<const __half2*>(xm + g_base);
        const __half2* s2 = reinterpret_cast<const __half2*>(suh + g_base);
        const __half2 a01 = __hmul2(x2[0], s2[0]);
        const __half2 a23 = __hmul2(x2[1], s2[1]);
        float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
        float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        __half2* dst = reinterpret_cast<__half2*>(s_x + l_base);
        dst[0] = __floats2half2_rn(v0, v1);
        dst[1] = __floats2half2_rn(v2, v3);
    }
    moe_lds_barrier();

    constexpr int kTileU32 = GU_BPW * 8;
    constexpr int tiles_n = 512 >> 4;             // 32
    constexpr int tiles_k_half = 1024 >> 5;       // 32 tiles per intra-block K-half!
    const int kb_begin = (k_start >> 4) + sub_k * tiles_k_half;
    const int r_in_tile = (lane_id & 3) << 1;
    const __half* s_x_half = s_x + sub_k * 512 + r_in_tile;
    constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;

    const int nb0 = half_n * 16 + w_n;
    const uint32_t* ptr0 = readfirstlane_u32_ptr(
        t_base + (static_cast<size_t>(kb_begin) * tiles_n + nb0) * kTileU32);
    const uint32_t* ptr1 = readfirstlane_u32_ptr(ptr0 + 8 * kTileU32);

    float acc0_lo = 0.0f, acc0_hi = 0.0f, acc1_lo = 0.0f, acc1_hi = 0.0f;

    TrellisRaw<GU_BPW> raw0_cur = load_trellis_raw<GU_BPW>(ptr0, lane_id);
    TrellisRaw<GU_BPW> raw1_cur = load_trellis_raw<GU_BPW>(ptr1, lane_id);
    ptr0 += k_stride_u32;
    ptr1 += k_stride_u32;

    #pragma unroll 4
    for (int kb = 0; kb < tiles_k_half - 1; ++kb) {
        TrellisRaw<GU_BPW> raw0_nxt = load_trellis_raw<GU_BPW>(ptr0, lane_id);
        TrellisRaw<GU_BPW> raw1_nxt = load_trellis_raw<GU_BPW>(ptr1, lane_id);
        ptr0 += k_stride_u32;
        ptr1 += k_stride_u32;

        __half2 f00, f01, f10, f11, g00, g01, g10, g11;
        decode_trellis_raw<GU_BPW>(raw0_cur, lane_id, f00, f01, f10, f11);
        decode_trellis_raw<GU_BPW>(raw1_cur, lane_id, g00, g01, g10, g11);
        raw0_cur = raw0_nxt;
        raw1_cur = raw1_nxt;

        const __half2 x0 = *reinterpret_cast<const __half2*>(s_x_half + (kb << 4));
        const __half2 x1 = *reinterpret_cast<const __half2*>(s_x_half + (kb << 4) + 8);
        acc0_lo = fdot2_h2(x0, f00, acc0_lo);
        acc0_lo = fdot2_h2(x1, f01, acc0_lo);
        acc0_hi = fdot2_h2(x0, f10, acc0_hi);
        acc0_hi = fdot2_h2(x1, f11, acc0_hi);
        acc1_lo = fdot2_h2(x0, g00, acc1_lo);
        acc1_lo = fdot2_h2(x1, g01, acc1_lo);
        acc1_hi = fdot2_h2(x0, g10, acc1_hi);
        acc1_hi = fdot2_h2(x1, g11, acc1_hi);
    }
    {
        __half2 f00, f01, f10, f11, g00, g01, g10, g11;
        decode_trellis_raw<GU_BPW>(raw0_cur, lane_id, f00, f01, f10, f11);
        decode_trellis_raw<GU_BPW>(raw1_cur, lane_id, g00, g01, g10, g11);
        const __half2 x0 = *reinterpret_cast<const __half2*>(s_x_half + ((tiles_k_half - 1) << 4));
        const __half2 x1 = *reinterpret_cast<const __half2*>(s_x_half + ((tiles_k_half - 1) << 4) + 8);
        acc0_lo = fdot2_h2(x0, f00, acc0_lo);
        acc0_lo = fdot2_h2(x1, f01, acc0_lo);
        acc0_hi = fdot2_h2(x0, f10, acc0_hi);
        acc0_hi = fdot2_h2(x1, f11, acc0_hi);
        acc1_lo = fdot2_h2(x0, g00, acc1_lo);
        acc1_lo = fdot2_h2(x1, g01, acc1_lo);
        acc1_hi = fdot2_h2(x0, g10, acc1_hi);
        acc1_hi = fdot2_h2(x1, g11, acc1_hi);
    }

    acc0_lo = quad_sum_f32(acc0_lo);
    acc0_hi = quad_sum_f32(acc0_hi);
    acc1_lo = quad_sum_f32(acc1_lo);
    acc1_hi = quad_sum_f32(acc1_hi);

    // Reduce the 2 intra-block K-halves in LDS (1 KiB) -> ZERO atomicAdd!
    __shared__ float s_half[256];
    const int lcol0 = w_n * 16 + (lane_id >> 2);
    const int lcol1 = (w_n + 8) * 16 + (lane_id >> 2);
    if (sub_k == 1 && (lane_id & 3) == 0) {
        s_half[lcol0]     = acc0_lo;
        s_half[lcol0 + 8] = acc0_hi;
        s_half[lcol1]     = acc1_lo;
        s_half[lcol1 + 8] = acc1_hi;
    }
    moe_lds_barrier();

    if (sub_k == 0 && (lane_id & 3) == 0) {
        const int col0 = half_n * 256 + lcol0;
        const int col1 = half_n * 256 + lcol1;
        float* dst = partial_buf_batch + static_cast<size_t>(m) * dp_tok_stride +
                     static_cast<size_t>(slot * 4 + is_up * 2 + sk) * I;
        dst[col0]     = acc0_lo + s_half[lcol0];
        dst[col0 + 8] = acc0_hi + s_half[lcol0 + 8];
        dst[col1]     = acc1_lo + s_half[lcol1];
        dst[col1 + 8] = acc1_hi + s_half[lcol1 + 8];
    }

    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const int ctr_idx = (m * layer.top_k + slot) * 2 + half_n;
        const uint32_t done = __hip_atomic_fetch_add(
            &g_routed_gu_done[bank][ctr_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == 4u) {
            __hip_atomic_store(&g_routed_gu_done[bank][ctr_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last && warp_id < 2) {
        const int n_chunk = (half_n << 1) + warp_id;
        const int gcol = (n_chunk << 7) + (lane_id << 2);
        const float* dp_m = partial_buf_batch + static_cast<size_t>(m) * dp_tok_stride;
        const float* rg0 = dp_m + static_cast<size_t>(slot * 4 + 0) * I + gcol;
        const float* rg1 = dp_m + static_cast<size_t>(slot * 4 + 1) * I + gcol;
        const float* ru0 = dp_m + static_cast<size_t>(slot * 4 + 2) * I + gcol;
        const float* ru1 = dp_m + static_cast<size_t>(slot * 4 + 3) * I + gcol;

        float2 ga0 = load_l2_f2(rg0), gb0 = load_l2_f2(rg0 + 2);
        float2 ga1 = load_l2_f2(rg1), gb1 = load_l2_f2(rg1 + 2);
        float2 ua0 = load_l2_f2(ru0), ub0 = load_l2_f2(ru0 + 2);
        float2 ua1 = load_l2_f2(ru1), ub1 = load_l2_f2(ru1 + 2);

        float g0 = ga0.x + ga1.x, g1 = ga0.y + ga1.y, g2 = gb0.x + gb1.x, g3 = gb0.y + gb1.y;
        float u0 = ua0.x + ua1.x, u1 = ua0.y + ua1.y, u2 = ub0.x + ub1.x, u3 = ub0.y + ub1.y;
        wht_128_wave32_f4(g0, g1, g2, g3, lane_id);
        wht_128_wave32_f4(u0, u1, u2, u3, lane_id);

        const __half* g_svh = layer.gate_svh + static_cast<size_t>(eid) * I;
        const __half* u_svh = layer.up_svh   + static_cast<size_t>(eid) * I;
        const __half* d_suh = layer.down_suh + static_cast<size_t>(eid) * I;
        const uint2 gs_u2 = *reinterpret_cast<const uint2*>(g_svh + gcol);
        const uint2 us_u2 = *reinterpret_cast<const uint2*>(u_svh + gcol);
        const uint2 ds_u2 = *reinterpret_cast<const uint2*>(d_suh + gcol);
        const float2 gs01 = __half22float2(*reinterpret_cast<const __half2*>(&gs_u2.x));
        const float2 gs23 = __half22float2(*reinterpret_cast<const __half2*>(&gs_u2.y));
        const float2 us01 = __half22float2(*reinterpret_cast<const __half2*>(&us_u2.x));
        const float2 us23 = __half22float2(*reinterpret_cast<const __half2*>(&us_u2.y));
        const float2 ds01 = __half22float2(*reinterpret_cast<const __half2*>(&ds_u2.x));
        const float2 ds23 = __half22float2(*reinterpret_cast<const __half2*>(&ds_u2.y));

        float m0 = silu_f32(g0 * gs01.x) * (u0 * us01.x) * ds01.x;
        float m1 = silu_f32(g1 * gs01.y) * (u1 * us01.y) * ds01.y;
        float m2 = silu_f32(g2 * gs23.x) * (u2 * us23.x) * ds23.x;
        float m3 = silu_f32(g3 * gs23.y) * (u3 * us23.y) * ds23.y;
        wht_128_wave32_f4(m0, m1, m2, m3, lane_id);

        __half2* dst = reinterpret_cast<__half2*>(
            inter_rot_batch + (static_cast<size_t>(m) * num_slots + slot) * I + gcol);
        dst[0] = __floats2half2_rn(m0, m1);
        dst[1] = __floats2half2_rn(m2, m3);
    }
}

// ============================================================================
// KERNEL 3 (FUSED): Unified Down-Proj (Shared-FIRST + Routed) + Inline float2 L2 Reduction -> d_y!
// ============================================================================
template <int DOWN_BPW, int M_BATCH>
__global__ __launch_bounds__(256)
void moe_down_reduce_fused_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ inter_rot_batch,
    const int32_t* __restrict__ topk_ids_batch,
    const float* __restrict__ topk_weights_batch,
    const float* __restrict__ shared_gate_batch,
    float* __restrict__ down_partials_batch,
    __half* __restrict__ y_out_batch)
{
    const int wg = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr int K = 2048;
    constexpr int I = 512;
    constexpr int n_chunks = K >> 7;    // 16
    constexpr int num_slots = 9;
    const int bank = ptr_bank(down_partials_batch);

    if (wg < n_chunks) {
        const int n_chunk = wg;
        const int nb = (n_chunk << 3) + warp_id;

        __shared__ __half s_x[M_BATCH][512];
        const int i_u4 = I >> 3;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                inter_rot_batch + (static_cast<size_t>(m) * num_slots + layer.top_k) * I);
            uint4* dst4 = reinterpret_cast<uint4*>(s_x[m]);
            if (tid < i_u4) dst4[tid] = src4[tid];
        }
        moe_lds_barrier();

        constexpr int kTileU32 = 6 * 8;
        constexpr int tiles_k = 512 >> 4;            // 32
        constexpr int tiles_n = 2048 >> 4;           // 128
        constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const int r_in_tile = (lane_id & 3) << 1;

        const uint32_t* ptr = readfirstlane_u32_ptr(
            reinterpret_cast<const uint32_t*>(layer.shared_down_trellis) +
            static_cast<size_t>(nb) * kTileU32);

        float acc_lo[M_BATCH], acc_hi[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

        TrellisRaw<6> raw_cur = load_trellis_raw<6>(ptr, lane_id);
        ptr += k_stride_u32;
        #pragma unroll 4
        for (int kb = 0; kb < tiles_k - 1; ++kb) {
            TrellisRaw<6> raw_nxt = load_trellis_raw<6>(ptr, lane_id);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<6>(raw_cur, lane_id, f00, f01, f10, f11);
            raw_cur = raw_nxt;
            const int k_base = (kb << 4) + r_in_tile;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const __half2 x0 = *reinterpret_cast<const __half2*>(s_x[m] + k_base);
                const __half2 x1 = *reinterpret_cast<const __half2*>(s_x[m] + k_base + 8);
                acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]);
                acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
                acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]);
                acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
            }
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<6>(raw_cur, lane_id, f00, f01, f10, f11);
            constexpr int k_last = (tiles_k - 1) << 4;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const __half2 x0 = *reinterpret_cast<const __half2*>(s_x[m] + k_last + r_in_tile);
                const __half2 x1 = *reinterpret_cast<const __half2*>(s_x[m] + k_last + r_in_tile + 8);
                acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]);
                acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
                acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]);
                acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
            }
        }

        __shared__ float s_out[M_BATCH][128];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float lo = quad_sum_f32(acc_lo[m]);
            float hi = quad_sum_f32(acc_hi[m]);
            if ((lane_id & 3) == 0) {
                const int lc = warp_id * 16 + (lane_id >> 2);
                s_out[m][lc]     = lo;
                s_out[m][lc + 8] = hi;
            }
        }
        moe_lds_barrier();

        if (warp_id < M_BATCH) {
            const int m = warp_id;
            const int c4 = lane_id << 2;
            const int gcol = (n_chunk << 7) + c4;
            float v0 = s_out[m][c4 + 0], v1 = s_out[m][c4 + 1], v2 = s_out[m][c4 + 2], v3 = s_out[m][c4 + 3];
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

            const float ws = shared_gate_batch[m];
            const uint2 sv_u2 = *reinterpret_cast<const uint2*>(layer.shared_down_svh + gcol);
            const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_u2.x));
            const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_u2.y));

            float4* dst4 = reinterpret_cast<float4*>(
                down_partials_batch + (static_cast<size_t>(m) * num_slots + layer.top_k) * K + gcol);
            dst4[0] = make_float4(v0 * sv01.x * ws, v1 * sv01.y * ws, v2 * sv23.x * ws, v3 * sv23.y * ws);

            __threadfence();
            int is_last_m = 0;
            if (lane_id == 0) {
                const int ctr_idx = m * n_chunks + n_chunk;
                const uint32_t done = __hip_atomic_fetch_add(
                    &g_down_done[bank][ctr_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                if (done == static_cast<uint32_t>(num_slots)) {
                    __hip_atomic_store(&g_down_done[bank][ctr_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    is_last_m = 1;
                }
            }
            if (__shfl(is_last_m, 0, 32)) {
                const float* dp_m = down_partials_batch + static_cast<size_t>(m) * num_slots * K + gcol;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                #pragma unroll
                for (int s = 0; s < 9; ++s) {
                    const float* sp = dp_m + static_cast<size_t>(s) * K;
                    float2 a = load_l2_f2(sp);
                    float2 b = load_l2_f2(sp + 2);
                    s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
                }
                __half2* y2 = reinterpret_cast<__half2*>(y_out_batch + static_cast<size_t>(m) * K + gcol);
                y2[0] = __floats2half2_rn(s0, s1);
                y2[1] = __floats2half2_rn(s2, s3);
            }
        }
    } else {
        const int rwg     = wg - n_chunks;
        const int n_chunk = rwg & 15;
        const int sm      = rwg >> 4;
        const int slot    = sm & 7;
        const int m       = sm >> 3;
        const int nb      = (n_chunk << 3) + warp_id;

        const int eid = topk_ids_batch[static_cast<size_t>(m) * 8 + slot];
        const float w_scale = topk_weights_batch[static_cast<size_t>(m) * 8 + slot];

        __shared__ __half s_x[512];
        constexpr int i_u4 = I >> 3;
        if (tid < i_u4) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                inter_rot_batch + (static_cast<size_t>(m) * num_slots + slot) * I);
            reinterpret_cast<uint4*>(s_x)[tid] = src4[tid];
        }
        moe_lds_barrier();

        constexpr int kTileU32 = DOWN_BPW * 8;
        constexpr int tiles_k = 512 >> 4;            // 32
        constexpr int tiles_n = 2048 >> 4;           // 128
        constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const int r_in_tile = (lane_id & 3) << 1;
        const __half* s_x_ptr = s_x + r_in_tile;

        constexpr size_t routed_down_u16_stride = static_cast<size_t>(tiles_k) * tiles_n * 16 * DOWN_BPW;
        const uint32_t* ptr = readfirstlane_u32_ptr(
            reinterpret_cast<const uint32_t*>(layer.down_trellis + eid * routed_down_u16_stride) +
            static_cast<size_t>(nb) * kTileU32);

        float acc_lo = 0.0f, acc_hi = 0.0f;
        TrellisRaw<DOWN_BPW> raw_cur = load_trellis_raw<DOWN_BPW>(ptr, lane_id);
        ptr += k_stride_u32;
        #pragma unroll 8
        for (int kb = 0; kb < tiles_k - 1; ++kb) {
            TrellisRaw<DOWN_BPW> raw_nxt = load_trellis_raw<DOWN_BPW>(ptr, lane_id);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<DOWN_BPW>(raw_cur, lane_id, f00, f01, f10, f11);
            raw_cur = raw_nxt;
            const __half2 x0 = *reinterpret_cast<const __half2*>(s_x_ptr + (kb << 4));
            const __half2 x1 = *reinterpret_cast<const __half2*>(s_x_ptr + (kb << 4) + 8);
            acc_lo = fdot2_h2(x0, f00, acc_lo);
            acc_lo = fdot2_h2(x1, f01, acc_lo);
            acc_hi = fdot2_h2(x0, f10, acc_hi);
            acc_hi = fdot2_h2(x1, f11, acc_hi);
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<DOWN_BPW>(raw_cur, lane_id, f00, f01, f10, f11);
            constexpr int k_last = (tiles_k - 1) << 4;
            const __half2 x0 = *reinterpret_cast<const __half2*>(s_x_ptr + k_last);
            const __half2 x1 = *reinterpret_cast<const __half2*>(s_x_ptr + k_last + 8);
            acc_lo = fdot2_h2(x0, f00, acc_lo);
            acc_lo = fdot2_h2(x1, f01, acc_lo);
            acc_hi = fdot2_h2(x0, f10, acc_hi);
            acc_hi = fdot2_h2(x1, f11, acc_hi);
        }

        acc_lo = quad_sum_f32(acc_lo);
        acc_hi = quad_sum_f32(acc_hi);

        __shared__ float s_slot_out[128];
        if ((lane_id & 3) == 0) {
            const int lc = warp_id * 16 + (lane_id >> 2);
            s_slot_out[lc]     = acc_lo;
            s_slot_out[lc + 8] = acc_hi;
        }
        moe_lds_barrier();

        if (warp_id == 0) {
            const int c4 = lane_id << 2;
            const int gcol = (n_chunk << 7) + c4;
            float v0 = s_slot_out[c4 + 0], v1 = s_slot_out[c4 + 1], v2 = s_slot_out[c4 + 2], v3 = s_slot_out[c4 + 3];
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

            const __half* d_svh = layer.down_svh + static_cast<size_t>(eid) * K;
            const uint2 sv_u2 = *reinterpret_cast<const uint2*>(d_svh + gcol);
            const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_u2.x));
            const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_u2.y));

            float4* dst4 = reinterpret_cast<float4*>(
                down_partials_batch + (static_cast<size_t>(m) * num_slots + slot) * K + gcol);
            dst4[0] = make_float4(v0 * sv01.x * w_scale, v1 * sv01.y * w_scale,
                                  v2 * sv23.x * w_scale, v3 * sv23.y * w_scale);

            __threadfence();
            int is_last_m = 0;
            if (lane_id == 0) {
                const int ctr_idx = m * n_chunks + n_chunk;
                const uint32_t done = __hip_atomic_fetch_add(
                    &g_down_done[bank][ctr_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                if (done == static_cast<uint32_t>(num_slots)) {
                    __hip_atomic_store(&g_down_done[bank][ctr_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    is_last_m = 1;
                }
            }
            if (__shfl(is_last_m, 0, 32)) {
                const float* dp_m = down_partials_batch + static_cast<size_t>(m) * num_slots * K + gcol;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                #pragma unroll
                for (int s = 0; s < 9; ++s) {
                    const float* sp = dp_m + static_cast<size_t>(s) * K;
                    float2 a = load_l2_f2(sp);
                    float2 b = load_l2_f2(sp + 2);
                    s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
                }
                __half2* y2 = reinterpret_cast<__half2*>(y_out_batch + static_cast<size_t>(m) * K + gcol);
                y2[0] = __floats2half2_rn(s0, s1);
                y2[1] = __floats2half2_rn(s2, s3);
            }
        }
    }
}

// ============================================================================
// Generic fallback kernels for non-standard shapes (K != 2048, I != 512, top_k != 8, or M > 4)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_router_gemv_generic_kernel(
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
    const int k_u4 = K >> 3;

    if (warp_global < num_experts) {
        const uint4* w4 = reinterpret_cast<const uint4*>(router_w + static_cast<size_t>(warp_global) * K);
        const uint4* x4 = reinterpret_cast<const uint4*>(xm);
        float acc = 0.0f;
        for (int i = lane; i < k_u4; i += 32) {
            const uint4 xv = x4[i], wv = w4[i];
            acc = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.x), *reinterpret_cast<const __half2*>(&wv.x), acc);
            acc = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.y), *reinterpret_cast<const __half2*>(&wv.y), acc);
            acc = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.z), *reinterpret_cast<const __half2*>(&wv.z), acc);
            acc = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.w), *reinterpret_cast<const __half2*>(&wv.w), acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) router_logits[static_cast<size_t>(m) * num_experts + warp_global] = acc;
    } else if (warp_global == num_experts) {
        const uint4* w4 = reinterpret_cast<const uint4*>(shared_gate_w);
        const uint4* x4 = reinterpret_cast<const uint4*>(xm);
        float sg = 0.0f;
        for (int i = lane; i < k_u4; i += 32) {
            const uint4 xv = x4[i], wv = w4[i];
            sg = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.x), *reinterpret_cast<const __half2*>(&wv.x), sg);
            sg = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.y), *reinterpret_cast<const __half2*>(&wv.y), sg);
            sg = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.z), *reinterpret_cast<const __half2*>(&wv.z), sg);
            sg = fdot2_h2(*reinterpret_cast<const __half2*>(&xv.w), *reinterpret_cast<const __half2*>(&wv.w), sg);
        }
        sg = warp_sum_f32(sg);
        if (lane == 0) out_shared_gate[m] = 1.0f / (1.0f + expf(-sg));
    }
}

__global__ __launch_bounds__(32)
void moe_topk8_softmax_generic_kernel(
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
    local_max = warp_max_f32(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = expf(vals[i] - local_max);
        local_sum += vals[i];
    }
    local_sum = warp_sum_f32(local_sum);
    const float inv_sum = 1.0f / local_sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    auto argmax_step = [](float& bv, int& be, float ov, int oe) {
        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    };

    float top_sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int best_e = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_e = i * 32 + lane; }
        }
        argmax_step(best_v, best_e, lane_xor1_f32(best_v),  lane_xor1_i32(best_e));
        argmax_step(best_v, best_e, lane_xor2_f32(best_v),  lane_xor2_i32(best_e));
        argmax_step(best_v, best_e, lane_xor4_f32(best_v),  lane_xor4_i32(best_e));
        argmax_step(best_v, best_e, lane_xor8_f32(best_v),  lane_xor8_i32(best_e));
        argmax_step(best_v, best_e, lane_xor16_f32(best_v), lane_xor16_i32(best_e));
        if (lane == 0) { ids_m[k] = best_e; w_m[k] = best_v; }
        top_sum += best_v;
        if ((best_e & 31) == lane) vals[best_e >> 5] = -1.0f;
    }
    if (lane < 8) w_m[lane] /= (top_sum + 1e-12f);
}

template <int BITS>
__device__ __forceinline__ void accumulate_gate_up_slot_generic(
    const uint32_t* __restrict__ gate_trellis_u32,
    const uint32_t* __restrict__ up_trellis_u32,
    const __half* __restrict__ s_x_gate_rot,
    const __half* __restrict__ s_x_up_rot,
    int K, int I, int nb, int lane_id,
    float& g_lo, float& g_hi, float& u_lo, float& u_hi)
{
    constexpr int kTileU32 = BITS * 8;
    const int tiles_k = K >> 4;
    const int tiles_n = I >> 4;
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int r_in_tile = (lane_id & 3) << 1;

    const uint32_t* g_ptr = gate_trellis_u32 + static_cast<size_t>(nb) * kTileU32;
    const uint32_t* u_ptr = up_trellis_u32   + static_cast<size_t>(nb) * kTileU32;
    g_lo = g_hi = u_lo = u_hi = 0.0f;

    for (int kb = 0; kb < tiles_k; ++kb) {
        const int k_base = (kb << 4) + r_in_tile;
        __half2 f00, f01, f10, f11;
        dq8_mcg_tile<BITS>(g_ptr, lane_id, f00, f01, f10, f11);
        g_ptr += k_stride_u32;
        const __half2 gx0 = *reinterpret_cast<const __half2*>(s_x_gate_rot + k_base);
        const __half2 gx1 = *reinterpret_cast<const __half2*>(s_x_gate_rot + k_base + 8);
        g_lo = fdot2_h2(gx0, f00, g_lo); g_lo = fdot2_h2(gx1, f01, g_lo);
        g_hi = fdot2_h2(gx0, f10, g_hi); g_hi = fdot2_h2(gx1, f11, g_hi);

        dq8_mcg_tile<BITS>(u_ptr, lane_id, f00, f01, f10, f11);
        u_ptr += k_stride_u32;
        const __half2 ux0 = *reinterpret_cast<const __half2*>(s_x_up_rot + k_base);
        const __half2 ux1 = *reinterpret_cast<const __half2*>(s_x_up_rot + k_base + 8);
        u_lo = fdot2_h2(ux0, f00, u_lo); u_lo = fdot2_h2(ux1, f01, u_lo);
        u_hi = fdot2_h2(ux0, f10, u_hi); u_hi = fdot2_h2(ux1, f11, u_hi);
    }
    g_lo = quad_sum_f32(g_lo); g_hi = quad_sum_f32(g_hi);
    u_lo = quad_sum_f32(u_lo); u_hi = quad_sum_f32(u_hi);
}

__global__ __launch_bounds__(256)
void moe_gate_up_silu_generic_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ x_batch,
    const int32_t* __restrict__ topk_ids_batch,
    __half* __restrict__ inter_rot_batch)
{
    const int m = blockIdx.z;
    const int slot = blockIdx.y;
    const int n_chunk = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K = layer.K, I = layer.I;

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

    __shared__ __half s_xg[2048];
    __shared__ __half s_xu[2048];
    const int num_k_chunks = K >> 7;
    for (int ch = warp_id; ch < num_k_chunks; ch += 8) {
        const int base = (ch << 7) + (lane_id << 2);
        const __half2* x2 = reinterpret_cast<const __half2*>(x + base);
        const __half2 x01 = x2[0], x23 = x2[1];
        {
            const __half2* s2 = reinterpret_cast<const __half2*>(g_suh + base);
            __half2 a01 = __hmul2(x01, s2[0]), a23 = __hmul2(x23, s2[1]);
            float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
            float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            __half2* dst = reinterpret_cast<__half2*>(s_xg + base);
            dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
        }
        {
            const __half2* s2 = reinterpret_cast<const __half2*>(u_suh + base);
            __half2 a01 = __hmul2(x01, s2[0]), a23 = __hmul2(x23, s2[1]);
            float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
            float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            __half2* dst = reinterpret_cast<__half2*>(s_xu + base);
            dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    const int nb = (n_chunk << 3) + warp_id;
    float g_lo, g_hi, u_lo, u_hi;
    if (is_shared) {
        accumulate_gate_up_slot_generic<6>(gate_t, up_t, s_xg, s_xu, K, I, nb, lane_id, g_lo, g_hi, u_lo, u_hi);
    } else {
        accumulate_gate_up_slot_generic<2>(gate_t, up_t, s_xg, s_xu, K, I, nb, lane_id, g_lo, g_hi, u_lo, u_hi);
    }

    __shared__ float s_gate[128], s_up[128];
    if ((lane_id & 3) == 0) {
        const int lc = warp_id * 16 + (lane_id >> 2);
        s_gate[lc] = g_lo; s_gate[lc + 8] = g_hi;
        s_up[lc]   = u_lo; s_up[lc + 8]   = u_hi;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int c4 = lane_id << 2;
        const int gcol = (n_chunk << 7) + c4;
        float gv0 = s_gate[c4], gv1 = s_gate[c4+1], gv2 = s_gate[c4+2], gv3 = s_gate[c4+3];
        wht_128_wave32_f4(gv0, gv1, gv2, gv3, lane_id);
        gv0 *= __half2float(g_svh[gcol]);   gv1 *= __half2float(g_svh[gcol+1]);
        gv2 *= __half2float(g_svh[gcol+2]); gv3 *= __half2float(g_svh[gcol+3]);

        float uv0 = s_up[c4], uv1 = s_up[c4+1], uv2 = s_up[c4+2], uv3 = s_up[c4+3];
        wht_128_wave32_f4(uv0, uv1, uv2, uv3, lane_id);
        uv0 *= __half2float(u_svh[gcol]);   uv1 *= __half2float(u_svh[gcol+1]);
        uv2 *= __half2float(u_svh[gcol+2]); uv3 *= __half2float(u_svh[gcol+3]);

        float m0 = silu_f32(gv0) * uv0 * __half2float(d_suh[gcol]);
        float m1 = silu_f32(gv1) * uv1 * __half2float(d_suh[gcol+1]);
        float m2 = silu_f32(gv2) * uv2 * __half2float(d_suh[gcol+2]);
        float m3 = silu_f32(gv3) * uv3 * __half2float(d_suh[gcol+3]);
        wht_128_wave32_f4(m0, m1, m2, m3, lane_id);

        __half2* dst = reinterpret_cast<__half2*>(inter_rot + static_cast<size_t>(slot) * I + gcol);
        dst[0] = __floats2half2_rn(m0, m1); dst[1] = __floats2half2_rn(m2, m3);
    }
}

template <int DOWN_BPW>
__global__ __launch_bounds__(256)
void moe_down_slots_generic_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ inter_rot_batch,
    const int32_t* __restrict__ topk_ids_batch,
    const float* __restrict__ topk_weights_batch,
    const float* __restrict__ shared_gate_batch,
    float* __restrict__ down_partials_batch)
{
    const int m = blockIdx.z;
    const int n_chunk = blockIdx.x;
    const int slot = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int K = layer.K, I = layer.I;
    const int nb = (n_chunk << 3) + warp_id;

    const __half* inter_rot = inter_rot_batch + static_cast<size_t>(m) * (layer.top_k + 1) * I;
    const bool is_shared = (slot == layer.top_k);
    const int eid = is_shared ? 0 : topk_ids_batch[static_cast<size_t>(m) * layer.top_k + slot];
    const float w_scale = is_shared ? shared_gate_batch[m]
                                    : topk_weights_batch[static_cast<size_t>(m) * layer.top_k + slot];

    const size_t routed_down_u16_stride = static_cast<size_t>(I / 16) * (K / 16) * 16 * DOWN_BPW;
    const uint32_t* d_t = reinterpret_cast<const uint32_t*>(
        is_shared ? layer.shared_down_trellis : (layer.down_trellis + eid * routed_down_u16_stride));
    const __half* d_svh = is_shared ? layer.shared_down_svh : (layer.down_svh + static_cast<size_t>(eid) * K);
    const __half* x_slot = inter_rot + static_cast<size_t>(slot) * I;

    const int tiles_k = I >> 4;
    const int tiles_n = K >> 4;
    const int r_in_tile = (lane_id & 3) << 1;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    if (is_shared) {
        constexpr int kTileU32 = 6 * 8;
        const size_t ks = static_cast<size_t>(tiles_n) * kTileU32;
        const uint32_t* ptr = d_t + static_cast<size_t>(nb) * kTileU32;
        for (int kb = 0; kb < tiles_k; ++kb) {
            __half2 f00, f01, f10, f11;
            dq8_mcg_tile<6>(ptr, lane_id, f00, f01, f10, f11);
            ptr += ks;
            const int kb16 = (kb << 4) + r_in_tile;
            const __half2 x0 = *reinterpret_cast<const __half2*>(x_slot + kb16);
            const __half2 x1 = *reinterpret_cast<const __half2*>(x_slot + kb16 + 8);
            acc_lo = fdot2_h2(x0, f00, acc_lo); acc_lo = fdot2_h2(x1, f01, acc_lo);
            acc_hi = fdot2_h2(x0, f10, acc_hi); acc_hi = fdot2_h2(x1, f11, acc_hi);
        }
    } else {
        constexpr int kTileU32 = DOWN_BPW * 8;
        const size_t ks = static_cast<size_t>(tiles_n) * kTileU32;
        const uint32_t* ptr = d_t + static_cast<size_t>(nb) * kTileU32;
        for (int kb = 0; kb < tiles_k; ++kb) {
            __half2 f00, f01, f10, f11;
            dq8_mcg_tile<DOWN_BPW>(ptr, lane_id, f00, f01, f10, f11);
            ptr += ks;
            const int kb16 = (kb << 4) + r_in_tile;
            const __half2 x0 = *reinterpret_cast<const __half2*>(x_slot + kb16);
            const __half2 x1 = *reinterpret_cast<const __half2*>(x_slot + kb16 + 8);
            acc_lo = fdot2_h2(x0, f00, acc_lo); acc_lo = fdot2_h2(x1, f01, acc_lo);
            acc_hi = fdot2_h2(x0, f10, acc_hi); acc_hi = fdot2_h2(x1, f11, acc_hi);
        }
    }

    acc_lo = quad_sum_f32(acc_lo);
    acc_hi = quad_sum_f32(acc_hi);

    __shared__ float s_slot_out[128];
    if ((lane_id & 3) == 0) {
        const int lc = warp_id * 16 + (lane_id >> 2);
        s_slot_out[lc] = acc_lo; s_slot_out[lc + 8] = acc_hi;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int c4 = lane_id << 2;
        const int gcol = (n_chunk << 7) + c4;
        float v0 = s_slot_out[c4], v1 = s_slot_out[c4+1], v2 = s_slot_out[c4+2], v3 = s_slot_out[c4+3];
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        float4* dst4 = reinterpret_cast<float4*>(
            down_partials_batch + (static_cast<size_t>(m) * (layer.top_k + 1) + slot) * K + gcol);
        dst4[0] = make_float4(v0 * __half2float(d_svh[gcol])   * w_scale,
                              v1 * __half2float(d_svh[gcol+1]) * w_scale,
                              v2 * __half2float(d_svh[gcol+2]) * w_scale,
                              v3 * __half2float(d_svh[gcol+3]) * w_scale);
    }
}

__global__ __launch_bounds__(64)
void moe_reduce_partials_generic_kernel(
    const float* __restrict__ down_partials_batch,
    __half* __restrict__ y_out_batch,
    int K,
    int num_slots)
{
    const int m = blockIdx.y;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int k_f4 = K >> 2;
    if (idx4 >= k_f4) return;
    const float4* dp4 = reinterpret_cast<const float4*>(
        down_partials_batch + static_cast<size_t>(m) * num_slots * K) + idx4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int s = 0; s < num_slots; ++s) {
        const float4 v = dp4[static_cast<size_t>(s) * k_f4];
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    __half2 h01 = __floats2half2_rn(s0, s1);
    __half2 h23 = __floats2half2_rn(s2, s3);
    uint2 out_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23));
    reinterpret_cast<uint2*>(y_out_batch + static_cast<size_t>(m) * K)[idx4] = out_u2;
}

}  // namespace

void moe_decode_exl3_batch(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,
    __half* d_y,
    MoeDecodeScratch& scratch,
    int M,
    hipStream_t stream)
{
    if (M <= 0) return;
    if (layer.down_bpw < 2 || layer.down_bpw > 4) {
        throw std::invalid_argument("moe_decode_exl3_batch: down_bpw must be 2, 3, or 4");
    }
    if (layer.gate_bpw < 2 || layer.gate_bpw > 4 || layer.up_bpw != layer.gate_bpw) {
        throw std::invalid_argument("moe_decode_exl3_batch: gate_bpw/up_bpw must match in {2,3,4}");
    }

    const bool fast_qwen4 =
        (M >= 1 && M <= 4) &&
        (layer.top_k == 8) &&
        (layer.K == 2048) &&
        (layer.I == 512) &&
        (layer.num_experts <= 256);

    if (fast_qwen4) {
        const int router_wgs = (layer.num_experts + 7) >> 3;  // 32 WGs
        const int k1_wgs = router_wgs + 32;                   // 32 Router + 32 Shared Gate+Up (SK=4) = 64 WGs!
        const int n_chunks_k = layer.K >> 7;                  // 16
        const int dn_wgs = n_chunks_k + M * layer.top_k * n_chunks_k;

        auto launch_fast = [&]<int MB>() {
            // K1: Router + Top-8 + Overlapped Shared 6-bpw Gate+Up (ZERO atomicAdd, ZERO scratch zero!)
            moe_router_and_shared_gu_kernel<MB, false><<<dim3(k1_wgs), dim3(256), 0, stream>>>(
                layer, d_x, scratch.router_logits, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials, scratch.inter_rot);

            // K2: Pure Routed {2,3,4}-bpw Gate+Up (512 threads = 2x intra-block SK x 2x inter-block SK = SK4)
            const int gu_wgs = MB * layer.top_k * 8;
            if (layer.gate_bpw == 2) {
                moe_routed_gate_up_sk2_512t_kernel<2><<<dim3(gu_wgs), dim3(512), 0, stream>>>(
                    layer, d_x, scratch.topk_ids, scratch.down_partials, scratch.inter_rot);
            } else if (layer.gate_bpw == 3) {
                moe_routed_gate_up_sk2_512t_kernel<3><<<dim3(gu_wgs), dim3(512), 0, stream>>>(
                    layer, d_x, scratch.topk_ids, scratch.down_partials, scratch.inter_rot);
            } else {
                moe_routed_gate_up_sk2_512t_kernel<4><<<dim3(gu_wgs), dim3(512), 0, stream>>>(
                    layer, d_x, scratch.topk_ids, scratch.down_partials, scratch.inter_rot);
            }

            // K3: Unified Shared+Routed Down-Proj + Inline float2 L2 Reduction -> d_y
            if (layer.down_bpw == 4) {
                moe_down_reduce_fused_kernel<4, MB><<<dim3(dn_wgs), dim3(256), 0, stream>>>(
                    layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                    scratch.shared_gate, scratch.down_partials, d_y);
            } else if (layer.down_bpw == 3) {
                moe_down_reduce_fused_kernel<3, MB><<<dim3(dn_wgs), dim3(256), 0, stream>>>(
                    layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                    scratch.shared_gate, scratch.down_partials, d_y);
            } else {
                moe_down_reduce_fused_kernel<2, MB><<<dim3(dn_wgs), dim3(256), 0, stream>>>(
                    layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                    scratch.shared_gate, scratch.down_partials, d_y);
            }
        };

        switch (M) {
            case 1: launch_fast.template operator()<1>(); break;
            case 2: launch_fast.template operator()<2>(); break;
            case 3: launch_fast.template operator()<3>(); break;
            case 4: launch_fast.template operator()<4>(); break;
        }
    } else {
        const int router_blocks = (layer.num_experts + 1 + 7) >> 3;
        moe_router_gemv_generic_kernel<<<dim3(router_blocks, M), dim3(256), 0, stream>>>(
            d_x, layer.router_weight, layer.shared_gate_weight,
            scratch.router_logits, scratch.shared_gate, layer.K, layer.num_experts);
        moe_topk8_softmax_generic_kernel<<<dim3(M), dim3(32), 0, stream>>>(
            scratch.router_logits, scratch.topk_ids, scratch.topk_weights, layer.num_experts);
        moe_gate_up_silu_generic_kernel<<<dim3(layer.I >> 7, layer.top_k + 1, M), dim3(256), 0, stream>>>(
            layer, d_x, scratch.topk_ids, scratch.inter_rot);
        if (layer.down_bpw == 4) {
            moe_down_slots_generic_kernel<4><<<dim3(layer.K >> 7, layer.top_k + 1, M), dim3(256), 0, stream>>>(
                layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials);
        } else {
            moe_down_slots_generic_kernel<3><<<dim3(layer.K >> 7, layer.top_k + 1, M), dim3(256), 0, stream>>>(
                layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                scratch.shared_gate, scratch.down_partials);
        }
        const int k_f4 = layer.K >> 2;
        moe_reduce_partials_generic_kernel<<<dim3((k_f4 + 63) >> 6, M), dim3(64), 0, stream>>>(
            scratch.down_partials, d_y, layer.K, layer.top_k + 1);
    }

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
