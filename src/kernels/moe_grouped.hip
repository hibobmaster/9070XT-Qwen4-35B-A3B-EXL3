#include "kernels/moe_grouped.hpp"
#include "core/qprof.hpp"
#include "kernels/wave_wmma.cuh"
#include "kernels/exl3_wmma.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_i8_common.cuh"
#include "kernels/exl3_wmma_i8.hpp"
#include "core/hip_utils.hpp"

#include <algorithm>
#include <cstdlib>
#include <type_traits>
#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace qwen4 {

namespace {

using namespace i8w;

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kLog2E      = 1.44269504088896340736f;

// Per-bank completion counters in device BSS (zero-initialized, self-resetting by last WG).
// 100% HIP-Graph safe: every counter starts at 0 and is reset to 0 before the kernel exits.
constexpr int kCounterBanks = 16;
__device__ uint32_t g_router_done[kCounterBanks];
__device__ uint32_t g_shared_gu_done[kCounterBanks][4];     // 4 I-chunks for shared gate+up in K1
__device__ uint32_t g_routed_gu_done[kCounterBanks][4 * 8 * 2];  // max M=4, 8 slots, 2 half_n
__device__ uint32_t g_down_done[kCounterBanks][4 * 16];     // max M=4, 16 K-chunks

// Compact per-bank deduplicated routed expert table for M=2..4 decode (388 bytes, L2-resident).
// Populated by K1's last router WG and consumed by K2 & K3; 100% HIP-Graph safe.
struct MoeDedupEntry {
    int32_t eid;        // routed expert ID [0..255]
    uint32_t tok_mask;  // bit m set iff token m routed to eid
    uint32_t slot_pack; // byte m = top-k slot index [0..7] for token m
};
struct MoeDedupTable {
    int32_t num_unique;
    MoeDedupEntry entries[32];  // max M=4 * 8 = 32
};
__device__ MoeDedupTable g_moe_dedup[kCounterBanks];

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
template <int M_BATCH, bool ZERO_K2_BUF, int SHARED_BPW, int CB>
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
            __shared__ int32_t s_flat_eid[32];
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
                        if constexpr (M_BATCH >= 2) {
                            s_flat_eid[m * 8 + k] = best_e;
                        }
                    }
                    top_sum += best_v;
                    if ((best_e & 31) == lane) vals[best_e >> 5] = -1.0f;
                }
                if (lane < 8) w_m[lane] /= (top_sum + 1e-12f);
            }

            if constexpr (M_BATCH >= 2) {
                moe_lds_barrier();
                if (warp_id == 0) {
                    constexpr int kTotalAssign = M_BATCH * 8;
                    const int my_eid = (lane < kTotalAssign) ? s_flat_eid[lane] : -1;
                    bool is_first = (lane < kTotalAssign);
                    uint32_t tok_mask = 0u;
                    uint32_t slot_pack = 0u;
                    if (lane < kTotalAssign) {
                        #pragma unroll
                        for (int j = 0; j < kTotalAssign; ++j) {
                            if (s_flat_eid[j] == my_eid) {
                                if (j < lane) is_first = false;
                                const int tm = j >> 3;
                                const int ts = j & 7;
                                tok_mask |= (1u << tm);
                                slot_pack |= (static_cast<uint32_t>(ts) << (tm * 8));
                            }
                        }
                    }
                    const uint32_t first_mask = static_cast<uint32_t>(__ballot(is_first));
                    const uint32_t lower_mask = static_cast<uint32_t>((1ULL << lane) - 1ULL);
                    const int u_idx = __popc(first_mask & lower_mask);
                    const int num_u = __popc(first_mask);
                    const int dp_bank = ptr_bank(down_partials_batch);
                    if (is_first) {
                        g_moe_dedup[dp_bank].entries[u_idx] = MoeDedupEntry{my_eid, tok_mask, slot_pack};
                    }
                    if (lane == 0) {
                        g_moe_dedup[dp_bank].num_unique = num_u;
                    }
                }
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

        constexpr int kTileU32 = exl3_tile_u32(SHARED_BPW);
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

        TrellisRaw<SHARED_BPW> raw_cur = load_trellis_raw<SHARED_BPW>(ptr, lane);
        ptr += k_stride_u32;
        #pragma unroll 4
        for (int kb = 0; kb < tiles_k_split - 1; ++kb) {
            TrellisRaw<SHARED_BPW> raw_nxt = load_trellis_raw<SHARED_BPW>(ptr, lane);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<SHARED_BPW, CB>(raw_cur, lane, f00, f01, f10, f11);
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
            decode_trellis_raw<SHARED_BPW, CB>(raw_cur, lane, f00, f01, f10, f11);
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
template <int GU_BPW, int CB>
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

    const size_t routed_gu_u16_stride = static_cast<size_t>(K / 16) * (I / 16) * exl3_tile_u16(GU_BPW);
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

    constexpr int kTileU32 = exl3_tile_u32(GU_BPW);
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

    constexpr int kRoutedGuUnroll = (GU_BPW == kExl3Bpw2_5) ? 4 : 2;
    #pragma unroll kRoutedGuUnroll
    for (int kb = 0; kb < tiles_k_half - 1; ++kb) {
        TrellisRaw<GU_BPW> raw0_nxt = load_trellis_raw<GU_BPW>(ptr0, lane_id);
        TrellisRaw<GU_BPW> raw1_nxt = load_trellis_raw<GU_BPW>(ptr1, lane_id);
        ptr0 += k_stride_u32;
        ptr1 += k_stride_u32;

        __half2 f00, f01, f10, f11, g00, g01, g10, g11;
        decode_trellis_raw<GU_BPW, CB>(raw0_cur, lane_id, f00, f01, f10, f11);
        decode_trellis_raw<GU_BPW, CB>(raw1_cur, lane_id, g00, g01, g10, g11);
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
        decode_trellis_raw<GU_BPW, CB>(raw0_cur, lane_id, f00, f01, f10, f11);
        decode_trellis_raw<GU_BPW, CB>(raw1_cur, lane_id, g00, g01, g10, g11);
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
template <int DOWN_BPW, int SHARED_BPW, int CB, int M_BATCH>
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

        constexpr int kTileU32 = exl3_tile_u32(SHARED_BPW);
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

        TrellisRaw<SHARED_BPW> raw_cur = load_trellis_raw<SHARED_BPW>(ptr, lane_id);
        ptr += k_stride_u32;
        #pragma unroll 4
        for (int kb = 0; kb < tiles_k - 1; ++kb) {
            TrellisRaw<SHARED_BPW> raw_nxt = load_trellis_raw<SHARED_BPW>(ptr, lane_id);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<SHARED_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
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
            decode_trellis_raw<SHARED_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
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

        constexpr int kTileU32 = exl3_tile_u32(DOWN_BPW);
        constexpr int tiles_k = 512 >> 4;            // 32
        constexpr int tiles_n = 2048 >> 4;           // 128
        constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const int r_in_tile = (lane_id & 3) << 1;
        const __half* s_x_ptr = s_x + r_in_tile;

        constexpr size_t routed_down_u16_stride = static_cast<size_t>(tiles_k) * tiles_n * exl3_tile_u16(DOWN_BPW);
        const uint32_t* ptr = readfirstlane_u32_ptr(
            reinterpret_cast<const uint32_t*>(layer.down_trellis + eid * routed_down_u16_stride) +
            static_cast<size_t>(nb) * kTileU32);

        float acc_lo = 0.0f, acc_hi = 0.0f;
        TrellisRaw<DOWN_BPW> raw_cur = load_trellis_raw<DOWN_BPW>(ptr, lane_id);
        ptr += k_stride_u32;
        #pragma unroll 4
        for (int kb = 0; kb < tiles_k - 1; ++kb) {
            TrellisRaw<DOWN_BPW> raw_nxt = load_trellis_raw<DOWN_BPW>(ptr, lane_id);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<DOWN_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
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
            decode_trellis_raw<DOWN_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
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
// KERNEL 2 DEDUP (M=2..4): Deduplicated Routed Gate+Up (1 trellis decode -> 1..M tokens!)
//   Fixed HIP-Graph-safe grid: M_BATCH * 8 * 8 WGs. WGs with u >= num_unique exit immediately.
//   Each unique expert loads/decodes its EXL3 trellis ONCE and accumulates across all cnt tokens
//   that selected it, writing identical inter_rot[(m*9 + slot)*I] layout as the non-dedup kernel.
// ============================================================================
template <int GU_BPW, int CB, int M_BATCH>
__global__ __launch_bounds__(512)
void moe_routed_gate_up_dedup_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ x_batch,
    float* __restrict__ partial_buf_batch,
    __half* __restrict__ inter_rot_batch)
{
    const int wg = blockIdx.x;
    const int bank = ptr_bank(partial_buf_batch);
    const int u = wg >> 3;
    const int num_u = g_moe_dedup[bank].num_unique;
    if (u >= num_u) return;

    const MoeDedupEntry entry = g_moe_dedup[bank].entries[u];
    const int eid = entry.eid;
    const uint32_t tok_mask = entry.tok_mask;
    const uint32_t slot_pack = entry.slot_pack;

    uint32_t act_m_pack = 0u;
    uint32_t act_slot_pack = 0u;
    int cnt = 0;
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        if (tok_mask & (1u << m)) {
            act_m_pack |= static_cast<uint32_t>(m) << (cnt * 8);
            act_slot_pack |= ((slot_pack >> (m * 8)) & 0xFFu) << (cnt * 8);
            ++cnt;
        }
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;       // 0..15
    const int sub_k   = warp_id >> 3;   // 0 or 1 (intra-block K-half)
    const int w_n     = warp_id & 7;    // 0..7
    const int lane_id = tid & 31;
    constexpr int K = 2048;
    constexpr int I = 512;
    constexpr int num_slots = 9;
    constexpr size_t dp_tok_stride = static_cast<size_t>(num_slots) * K;

    const int sk     = wg & 1;
    const int is_up  = (wg >> 1) & 1;
    const int half_n = (wg >> 2) & 1;

    constexpr int k_per_split = K >> 1; // 1024
    const int k_start = sk * k_per_split;

    const size_t routed_gu_u16_stride = static_cast<size_t>(K / 16) * (I / 16) * exl3_tile_u16(GU_BPW);
    const uint32_t* t_base = reinterpret_cast<const uint32_t*>(
        is_up ? (layer.up_trellis + eid * routed_gu_u16_stride)
              : (layer.gate_trellis + eid * routed_gu_u16_stride));
    const __half* suh = is_up ? (layer.up_suh + static_cast<size_t>(eid) * K)
                              : (layer.gate_suh + static_cast<size_t>(eid) * K);

    // Stage WHT_128(x[act_m[t]] * suh) into s_x[t][1024] using all 16 warps (2 tokens in parallel)
    __shared__ __half s_x[M_BATCH][1024];
    {
        const int g_base = k_start + (w_n << 7) + (lane_id << 2);
        const int l_base = (w_n << 7) + (lane_id << 2);
        const __half2* s2 = reinterpret_cast<const __half2*>(suh + g_base);
        const __half2 sv0 = s2[0];
        const __half2 sv1 = s2[1];
        for (int t = sub_k; t < cnt; t += 2) {
            const int m = static_cast<int>((act_m_pack >> (t * 8)) & 0xFFu);
            const __half2* x2 = reinterpret_cast<const __half2*>(
                x_batch + static_cast<size_t>(m) * K + g_base);
            const __half2 a01 = __hmul2(x2[0], sv0);
            const __half2 a23 = __hmul2(x2[1], sv1);
            float v0 = __half2float(__low2half(a01)), v1 = __half2float(__high2half(a01));
            float v2 = __half2float(__low2half(a23)), v3 = __half2float(__high2half(a23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            __half2* dst = reinterpret_cast<__half2*>(s_x[t] + l_base);
            dst[0] = __floats2half2_rn(v0, v1);
            dst[1] = __floats2half2_rn(v2, v3);
        }
    }
    moe_lds_barrier();

    constexpr int kTileU32 = exl3_tile_u32(GU_BPW);
    constexpr int tiles_n = 512 >> 4;             // 32
    constexpr int tiles_k_half = 1024 >> 5;       // 32 tiles per intra-block K-half
    const int kb_begin = (k_start >> 4) + sub_k * tiles_k_half;
    const int r_in_tile = (lane_id & 3) << 1;
    const int sx_half_off = sub_k * 512 + r_in_tile;
    constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;

    const int nb0 = half_n * 16 + w_n;
    const uint32_t* ptr0 = readfirstlane_u32_ptr(
        t_base + (static_cast<size_t>(kb_begin) * tiles_n + nb0) * kTileU32);
    const uint32_t* ptr1 = readfirstlane_u32_ptr(ptr0 + 8 * kTileU32);

    float acc0_lo[M_BATCH], acc0_hi[M_BATCH], acc1_lo[M_BATCH], acc1_hi[M_BATCH];
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) {
        acc0_lo[t] = 0.0f; acc0_hi[t] = 0.0f;
        acc1_lo[t] = 0.0f; acc1_hi[t] = 0.0f;
    }

    // Most experts occur just once in a verification batch. Hoist the
    // token-count check out of the inner weight decode in that case.
    auto project = [&]<int Rows>() {
        TrellisRaw<GU_BPW> raw0_cur = load_trellis_raw<GU_BPW>(ptr0, lane_id);
        TrellisRaw<GU_BPW> raw1_cur = load_trellis_raw<GU_BPW>(ptr1, lane_id);
        ptr0 += k_stride_u32;
        ptr1 += k_stride_u32;

        constexpr int kRoutedGuUnroll = (GU_BPW == kExl3Bpw2_5) ? 4 : 2;
        #pragma unroll kRoutedGuUnroll
        for (int kb = 0; kb < tiles_k_half - 1; ++kb) {
            TrellisRaw<GU_BPW> raw0_nxt = load_trellis_raw<GU_BPW>(ptr0, lane_id);
            TrellisRaw<GU_BPW> raw1_nxt = load_trellis_raw<GU_BPW>(ptr1, lane_id);
            ptr0 += k_stride_u32;
            ptr1 += k_stride_u32;

            __half2 f00, f01, f10, f11, g00, g01, g10, g11;
            decode_trellis_raw<GU_BPW, CB>(raw0_cur, lane_id, f00, f01, f10, f11);
            decode_trellis_raw<GU_BPW, CB>(raw1_cur, lane_id, g00, g01, g10, g11);
            raw0_cur = raw0_nxt;
            raw1_cur = raw1_nxt;

            const int k_off = sx_half_off + (kb << 4);
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                if (Rows == 1 || t < cnt) {
                    const __half2 x0 = *reinterpret_cast<const __half2*>(s_x[t] + k_off);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(s_x[t] + k_off + 8);
                    acc0_lo[t] = fdot2_h2(x0, f00, acc0_lo[t]);
                    acc0_lo[t] = fdot2_h2(x1, f01, acc0_lo[t]);
                    acc0_hi[t] = fdot2_h2(x0, f10, acc0_hi[t]);
                    acc0_hi[t] = fdot2_h2(x1, f11, acc0_hi[t]);
                    acc1_lo[t] = fdot2_h2(x0, g00, acc1_lo[t]);
                    acc1_lo[t] = fdot2_h2(x1, g01, acc1_lo[t]);
                    acc1_hi[t] = fdot2_h2(x0, g10, acc1_hi[t]);
                    acc1_hi[t] = fdot2_h2(x1, g11, acc1_hi[t]);
                }
            }
        }
        {
            __half2 f00, f01, f10, f11, g00, g01, g10, g11;
            decode_trellis_raw<GU_BPW, CB>(raw0_cur, lane_id, f00, f01, f10, f11);
            decode_trellis_raw<GU_BPW, CB>(raw1_cur, lane_id, g00, g01, g10, g11);
            const int k_off = sx_half_off + ((tiles_k_half - 1) << 4);
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                if (Rows == 1 || t < cnt) {
                    const __half2 x0 = *reinterpret_cast<const __half2*>(s_x[t] + k_off);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(s_x[t] + k_off + 8);
                    acc0_lo[t] = fdot2_h2(x0, f00, acc0_lo[t]);
                    acc0_lo[t] = fdot2_h2(x1, f01, acc0_lo[t]);
                    acc0_hi[t] = fdot2_h2(x0, f10, acc0_hi[t]);
                    acc0_hi[t] = fdot2_h2(x1, f11, acc0_hi[t]);
                    acc1_lo[t] = fdot2_h2(x0, g00, acc1_lo[t]);
                    acc1_lo[t] = fdot2_h2(x1, g01, acc1_lo[t]);
                    acc1_hi[t] = fdot2_h2(x0, g10, acc1_hi[t]);
                    acc1_hi[t] = fdot2_h2(x1, g11, acc1_hi[t]);
                }
            }
        }
    };
    if (cnt == 1) project.template operator()<1>();
    else project.template operator()<M_BATCH>();

    __shared__ float s_half[M_BATCH][256];
    const int lcol0 = w_n * 16 + (lane_id >> 2);
    const int lcol1 = (w_n + 8) * 16 + (lane_id >> 2);
    #pragma unroll
    for (int t = 0; t < M_BATCH; ++t) {
        if (t < cnt) {
            acc0_lo[t] = quad_sum_f32(acc0_lo[t]);
            acc0_hi[t] = quad_sum_f32(acc0_hi[t]);
            acc1_lo[t] = quad_sum_f32(acc1_lo[t]);
            acc1_hi[t] = quad_sum_f32(acc1_hi[t]);
            if (sub_k == 1 && (lane_id & 3) == 0) {
                s_half[t][lcol0]     = acc0_lo[t];
                s_half[t][lcol0 + 8] = acc0_hi[t];
                s_half[t][lcol1]     = acc1_lo[t];
                s_half[t][lcol1 + 8] = acc1_hi[t];
            }
        }
    }
    moe_lds_barrier();

    if (sub_k == 0 && (lane_id & 3) == 0) {
        const int col0 = half_n * 256 + lcol0;
        const int col1 = half_n * 256 + lcol1;
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            if (t < cnt) {
                const int m    = static_cast<int>((act_m_pack >> (t * 8)) & 0xFFu);
                const int slot = static_cast<int>((act_slot_pack >> (t * 8)) & 0xFFu);
                float* dst = partial_buf_batch + static_cast<size_t>(m) * dp_tok_stride +
                             static_cast<size_t>(slot * 4 + is_up * 2 + sk) * I;
                dst[col0]     = acc0_lo[t] + s_half[t][lcol0];
                dst[col0 + 8] = acc0_hi[t] + s_half[t][lcol0 + 8];
                dst[col1]     = acc1_lo[t] + s_half[t][lcol1];
                dst[col1 + 8] = acc1_hi[t] + s_half[t][lcol1 + 8];
            }
        }
    }

    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const int ctr_idx = u * 2 + half_n;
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

    if (s_is_last && warp_id < cnt * 2) {
        const int t = warp_id >> 1;
        const int w_sub = warp_id & 1;
        const int m = static_cast<int>((act_m_pack >> (t * 8)) & 0xFFu);
        const int slot = static_cast<int>((act_slot_pack >> (t * 8)) & 0xFFu);
        const int n_chunk = (half_n << 1) + w_sub;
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
// KERNEL 3 DEDUP (M=2..4): Unified Shared + Deduplicated Routed Down-Proj + L2 Reduction -> d_y!
// ============================================================================
template <int DOWN_BPW, int SHARED_BPW, int CB, int M_BATCH>
__global__ __launch_bounds__(256)
void moe_down_reduce_dedup_kernel(
    MoeLayerExl3Gpu layer,
    const __half* __restrict__ inter_rot_batch,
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
        const int grp = tid >> 6;  // 0..3
        const int idx = tid & 63;  // 0..63 (64 uint4 = 512 halfs)
        if (grp < M_BATCH) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                inter_rot_batch + (static_cast<size_t>(grp) * num_slots + layer.top_k) * I);
            reinterpret_cast<uint4*>(s_x[grp])[idx] = src4[idx];
        }
        moe_lds_barrier();

        constexpr int kTileU32 = exl3_tile_u32(SHARED_BPW);
        constexpr int tiles_k = 512 >> 4;
        constexpr int tiles_n = 2048 >> 4;
        constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const int r_in_tile = (lane_id & 3) << 1;

        const uint32_t* ptr = readfirstlane_u32_ptr(
            reinterpret_cast<const uint32_t*>(layer.shared_down_trellis) +
            static_cast<size_t>(nb) * kTileU32);

        float acc_lo[M_BATCH], acc_hi[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

        TrellisRaw<SHARED_BPW> raw_cur = load_trellis_raw<SHARED_BPW>(ptr, lane_id);
        ptr += k_stride_u32;
        #pragma unroll 4
        for (int kb = 0; kb < tiles_k - 1; ++kb) {
            TrellisRaw<SHARED_BPW> raw_nxt = load_trellis_raw<SHARED_BPW>(ptr, lane_id);
            ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<SHARED_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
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
            decode_trellis_raw<SHARED_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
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
        const int u       = rwg >> 4;
        const int num_u   = g_moe_dedup[bank].num_unique;
        if (u >= num_u) return;

        const MoeDedupEntry entry = g_moe_dedup[bank].entries[u];
        const int eid = entry.eid;
        const uint32_t tok_mask = entry.tok_mask;
        const uint32_t slot_pack = entry.slot_pack;

        uint32_t act_m_pack = 0u;
        uint32_t act_slot_pack = 0u;
        int cnt = 0;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            if (tok_mask & (1u << m)) {
                act_m_pack |= static_cast<uint32_t>(m) << (cnt * 8);
                act_slot_pack |= ((slot_pack >> (m * 8)) & 0xFFu) << (cnt * 8);
                ++cnt;
            }
        }

        const int nb = (n_chunk << 3) + warp_id;

        __shared__ __half s_x[M_BATCH][512];
        const int grp = tid >> 6;  // 0..3
        const int idx = tid & 63;  // 0..63
        if (grp < cnt) {
            const int m    = static_cast<int>((act_m_pack >> (grp * 8)) & 0xFFu);
            const int slot = static_cast<int>((act_slot_pack >> (grp * 8)) & 0xFFu);
            const uint4* src4 = reinterpret_cast<const uint4*>(
                inter_rot_batch + (static_cast<size_t>(m) * num_slots + slot) * I);
            reinterpret_cast<uint4*>(s_x[grp])[idx] = src4[idx];
        }
        moe_lds_barrier();

        constexpr int kTileU32 = exl3_tile_u32(DOWN_BPW);
        constexpr int tiles_k = 512 >> 4;
        constexpr int tiles_n = 2048 >> 4;
        constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const int r_in_tile = (lane_id & 3) << 1;

        constexpr size_t routed_down_u16_stride = static_cast<size_t>(tiles_k) * tiles_n * exl3_tile_u16(DOWN_BPW);
        const uint32_t* ptr = readfirstlane_u32_ptr(
            reinterpret_cast<const uint32_t*>(layer.down_trellis + eid * routed_down_u16_stride) +
            static_cast<size_t>(nb) * kTileU32);

        float acc_lo[M_BATCH], acc_hi[M_BATCH];
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) { acc_lo[t] = 0.0f; acc_hi[t] = 0.0f; }

        auto project = [&]<int Rows>() {
            TrellisRaw<DOWN_BPW> raw_cur = load_trellis_raw<DOWN_BPW>(ptr, lane_id);
            ptr += k_stride_u32;
            #pragma unroll 4
            for (int kb = 0; kb < tiles_k - 1; ++kb) {
                TrellisRaw<DOWN_BPW> raw_nxt = load_trellis_raw<DOWN_BPW>(ptr, lane_id);
                ptr += k_stride_u32;
                __half2 f00, f01, f10, f11;
                decode_trellis_raw<DOWN_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
                raw_cur = raw_nxt;
                const int k_base = (kb << 4) + r_in_tile;
                #pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    if (Rows == 1 || t < cnt) {
                        const __half2 x0 = *reinterpret_cast<const __half2*>(s_x[t] + k_base);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(s_x[t] + k_base + 8);
                        acc_lo[t] = fdot2_h2(x0, f00, acc_lo[t]);
                        acc_lo[t] = fdot2_h2(x1, f01, acc_lo[t]);
                        acc_hi[t] = fdot2_h2(x0, f10, acc_hi[t]);
                        acc_hi[t] = fdot2_h2(x1, f11, acc_hi[t]);
                    }
                }
            }
            {
                __half2 f00, f01, f10, f11;
                decode_trellis_raw<DOWN_BPW, CB>(raw_cur, lane_id, f00, f01, f10, f11);
                const int k_last = ((tiles_k - 1) << 4) + r_in_tile;
                #pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    if (Rows == 1 || t < cnt) {
                        const __half2 x0 = *reinterpret_cast<const __half2*>(s_x[t] + k_last);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(s_x[t] + k_last + 8);
                        acc_lo[t] = fdot2_h2(x0, f00, acc_lo[t]);
                        acc_lo[t] = fdot2_h2(x1, f01, acc_lo[t]);
                        acc_hi[t] = fdot2_h2(x0, f10, acc_hi[t]);
                        acc_hi[t] = fdot2_h2(x1, f11, acc_hi[t]);
                    }
                }
            }
        };
        if (cnt == 1) project.template operator()<1>();
        else project.template operator()<M_BATCH>();

        __shared__ float s_out[M_BATCH][128];
        #pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            if (t < cnt) {
                float lo = quad_sum_f32(acc_lo[t]);
                float hi = quad_sum_f32(acc_hi[t]);
                if ((lane_id & 3) == 0) {
                    const int lc = warp_id * 16 + (lane_id >> 2);
                    s_out[t][lc]     = lo;
                    s_out[t][lc + 8] = hi;
                }
            }
        }
        moe_lds_barrier();

        if (warp_id < cnt) {
            const int t    = warp_id;
            const int m    = static_cast<int>((act_m_pack >> (t * 8)) & 0xFFu);
            const int slot = static_cast<int>((act_slot_pack >> (t * 8)) & 0xFFu);
            const float w_scale = topk_weights_batch[static_cast<size_t>(m) * 8 + slot];

            const int c4 = lane_id << 2;
            const int gcol = (n_chunk << 7) + c4;
            float v0 = s_out[t][c4 + 0], v1 = s_out[t][c4 + 1], v2 = s_out[t][c4 + 2], v3 = s_out[t][c4 + 3];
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
        constexpr int kTileU32 = exl3_tile_u32(DOWN_BPW);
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

// ============================================================================
// Expert-Grouped RDNA 4 (gfx1201) Native WMMA Prefill MoE Kernels
// ============================================================================
using moe_fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using moe_fp32x8 = float __attribute__((ext_vector_type(8)));

__global__ __launch_bounds__(256)
void moe_prefill_router_gemm_kernel(
    const __half* __restrict__ x_batch,           // [M, K]
    const __half* __restrict__ router_w,          // [256, K]
    const __half* __restrict__ shared_gate_w,     // [K]
    float* __restrict__ router_logits,            // [M, 256]
    float* __restrict__ shared_gate,              // [M]
    int32_t* __restrict__ expert_counts,          // [256]
    int M,
    int K,
    int num_experts)
{
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int e = blockIdx.x * 8 + warp_id;
    const int m_base = blockIdx.y * 4;

    if (blockIdx.x == 0 && blockIdx.y == 0 && tid < 256) {
        expert_counts[tid] = 0;
    }

    const int k_u4 = K >> 3;
    if (e < num_experts) {
        const uint4* w4 = reinterpret_cast<const uint4*>(router_w + static_cast<size_t>(e) * K);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = lane; i < k_u4; i += 32) {
            const uint4 wv = w4[i];
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m_base + m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(
                        x_batch + static_cast<size_t>(m_base + m) * K)[i];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                    acc[m] = fdot2_h2(x2[0], w2[0], acc[m]);
                    acc[m] = fdot2_h2(x2[1], w2[1], acc[m]);
                    acc[m] = fdot2_h2(x2[2], w2[2], acc[m]);
                    acc[m] = fdot2_h2(x2[3], w2[3], acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m_base + m < M) {
                float sum = warp_sum_f32(acc[m]);
                if (lane == 0) {
                    router_logits[static_cast<size_t>(m_base + m) * num_experts + e] = sum;
                }
            }
        }
    }

    if (blockIdx.x == 0 && warp_id == 0) {
        const uint4* sg4 = reinterpret_cast<const uint4*>(shared_gate_w);
        float sg[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = lane; i < k_u4; i += 32) {
            const uint4 wv = sg4[i];
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m_base + m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(
                        x_batch + static_cast<size_t>(m_base + m) * K)[i];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                    sg[m] = fdot2_h2(x2[0], w2[0], sg[m]);
                    sg[m] = fdot2_h2(x2[1], w2[1], sg[m]);
                    sg[m] = fdot2_h2(x2[2], w2[2], sg[m]);
                    sg[m] = fdot2_h2(x2[3], w2[3], sg[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m_base + m < M) {
                float sum = warp_sum_f32(sg[m]);
                if (lane == 0) {
                    shared_gate[m_base + m] = 1.0f / (1.0f + exp2f(-sum * kLog2E));
                }
            }
        }
    }
}

// Each wave computes a 16x16 router tile and one shared gate on the
// 256-expert model. Smaller expert counts distribute the same 16 gates.
__global__ __launch_bounds__(32)
void moe_prefill_router_gemm_wmma_kernel(
    const __half* __restrict__ x_batch,
    const __half* __restrict__ router_w,
    const __half* __restrict__ shared_gate_w,
    float* __restrict__ router_logits,
    float* __restrict__ shared_gate,
    int32_t* __restrict__ expert_counts,
    int M,
    int num_experts)
{
    constexpr int K = 2048;
    const int lane = threadIdx.x;
    const int wave = blockIdx.y * gridDim.x + blockIdx.x;
    for (int e = wave * 32 + lane; e < 256; e += gridDim.x * gridDim.y * 32) {
        expert_counts[e] = 0;
    }

    wave_wmma_project<K, 1>(x_batch, M,
        [&](int n, int k) { return *reinterpret_cast<const uint4*>(router_w + n * K + k); },
        [&](int m, int n, float value) { router_logits[m * num_experts + n] = value; });

    const int m0 = blockIdx.y * 16;
    for (int m = m0 + blockIdx.x; m < min(m0 + 16, M); m += gridDim.x) {
        float sg = 0.0f;
        #pragma unroll
        for (int i = lane; i < K / 8; i += 32) {
            const uint4 wv = reinterpret_cast<const uint4*>(shared_gate_w)[i];
            const uint4 xv = reinterpret_cast<const uint4*>(x_batch + m * K)[i];
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) sg = fdot2_h2(x2[j], w2[j], sg);
        }
        const float sum = warp_sum_f32(sg);
        if (lane == 0) shared_gate[m] = 1.0f / (1.0f + exp2f(-sum * kLog2E));
    }
}

__global__ __launch_bounds__(32)
void moe_prefill_topk8_count_kernel(
    const float* __restrict__ router_logits,      // [M, 256]
    int32_t* __restrict__ topk_ids,               // [M, 8]
    float* __restrict__ topk_weights,             // [M, 8]
    int32_t* __restrict__ expert_counts,          // [256]
    int num_experts)
{
    const int m = blockIdx.x;
    const int lane = threadIdx.x;                 // 0..31
    const float* row = router_logits + static_cast<size_t>(m) * num_experts;

    float vals[8];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        vals[i] = (idx < num_experts) ? row[idx] : -FLT_MAX;
        local_max = fmaxf(local_max, vals[i]);
    }
    local_max = warp_max_f32(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = (vals[i] > -1e30f) ? exp2f((vals[i] - local_max) * kLog2E) : 0.0f;
        local_sum += vals[i];
    }
    local_sum = warp_sum_f32(local_sum);
    const float inv_sum = 1.0f / (local_sum + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    auto argmax_step = [](float& bv, int& be, float ov, int oe) {
        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    };

    int32_t* ids_m = topk_ids + static_cast<size_t>(m) * 8;
    float* w_m = topk_weights + static_cast<size_t>(m) * 8;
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
            atomicAdd(&expert_counts[best_e], 1);
        }
        top_sum += best_v;
        if ((best_e & 31) == lane) vals[best_e >> 5] = -1.0f;
    }
    if (lane < 8) {
        w_m[lane] /= (top_sum + 1e-12f);
    }
}

// Single-block (256 threads) LDS prefix-sum tile builder & token-expert assignment sorter
__global__ __launch_bounds__(256)
void moe_prefill_build_tiles_kernel(
    const int32_t* __restrict__ expert_counts,    // [256]
    const int32_t* __restrict__ topk_ids,         // [M * 8]
    MoeExpertTile* __restrict__ tiles,            // [<= 384]
    int32_t* __restrict__ out_num_tiles,          // [1]
    int32_t* __restrict__ sorted_tok_slot,        // [M * 8]
    int32_t* __restrict__ inv_pos,                // [M * 8]
    int total_assign, int tile_rows)
{
    const int tid = threadIdx.x;                  // 0..255
    const int cnt = expert_counts[tid];
    const int n_tiles = (cnt + tile_rows - 1) / tile_rows;

    __shared__ int s_row_off[256];
    __shared__ int s_tile_off[256];
    __shared__ int s_write_pos[256];
    s_row_off[tid] = cnt;
    s_tile_off[tid] = n_tiles;
    __syncthreads();

    // Inclusive Hillis-Steele scan in LDS over 256 entries
    #pragma unroll
    for (int d = 1; d < 256; d <<= 1) {
        int r_add = (tid >= d) ? s_row_off[tid - d] : 0;
        int t_add = (tid >= d) ? s_tile_off[tid - d] : 0;
        __syncthreads();
        s_row_off[tid] += r_add;
        s_tile_off[tid] += t_add;
        __syncthreads();
    }

    const int row_start = s_row_off[tid] - cnt;
    const int tile_start = s_tile_off[tid] - n_tiles;
    s_write_pos[tid] = row_start;
    if (tid == 255) {
        *out_num_tiles = s_tile_off[255];
    }
    for (int t = 0; t < n_tiles; ++t) {
        const int off = t * tile_rows;
        tiles[tile_start + t] = {tid, row_start + off, min(tile_rows, cnt - off), 0};
    }
    __syncthreads();

    for (int idx = tid; idx < total_assign; idx += 256) {
        const int eid = topk_ids[idx];
        const int dst = atomicAdd(&s_write_pos[eid], 1);
        sorted_tok_slot[dst] = idx;
        inv_pos[idx] = dst;
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_gather_wht_gu_kernel(
    const __half* __restrict__ d_x,               // [M, 2048]
    const int32_t* __restrict__ sorted_tok_slot,  // [M * 8]
    const int32_t* __restrict__ topk_ids,         // [M * 8]
    const __half* __restrict__ gate_suh,          // [256, 2048]
    const __half* __restrict__ up_suh,            // [256, 2048]
    __half* __restrict__ sorted_gate_in,          // [M * 8, 2048]
    __half* __restrict__ sorted_up_in)            // [M * 8, 2048]
{
    constexpr int K = 2048;
    const int half_k = blockIdx.x;                // 0 or 1 (each covers 8*128 = 1024 dims)
    const int srow = blockIdx.y;                  // 0 .. M*8 - 1
    const int warp_id = threadIdx.x >> 5;         // 0..7
    const int lane = threadIdx.x & 31;            // 0..31

    const int idx = sorted_tok_slot[srow];
    const int m = idx >> 3;
    const int eid = topk_ids[idx];
    const int col = half_k * 1024 + warp_id * 128 + (lane << 2);

    const __half2* x2  = reinterpret_cast<const __half2*>(d_x + static_cast<size_t>(m) * K + col);
    const __half2* gs2 = reinterpret_cast<const __half2*>(gate_suh + static_cast<size_t>(eid) * K + col);
    const __half2* us2 = reinterpret_cast<const __half2*>(up_suh   + static_cast<size_t>(eid) * K + col);

    const __half2 x01 = x2[0];
    const __half2 x23 = x2[1];

    {
        const __half2 g01 = __hmul2(x01, gs2[0]);
        const __half2 g23 = __hmul2(x23, gs2[1]);
        float v0 = __half2float(__low2half(g01)), v1 = __half2float(__high2half(g01));
        float v2 = __half2float(__low2half(g23)), v3 = __half2float(__high2half(g23));
        wht_128_wave32_f4(v0, v1, v2, v3, lane);
        __half2* dst = reinterpret_cast<__half2*>(sorted_gate_in + static_cast<size_t>(srow) * K + col);
        dst[0] = __floats2half2_rn(v0, v1);
        dst[1] = __floats2half2_rn(v2, v3);
    }
    {
        const __half2 u01 = __hmul2(x01, us2[0]);
        const __half2 u23 = __hmul2(x23, us2[1]);
        float v0 = __half2float(__low2half(u01)), v1 = __half2float(__high2half(u01));
        float v2 = __half2float(__low2half(u23)), v3 = __half2float(__high2half(u23));
        wht_128_wave32_f4(v0, v1, v2, v3, lane);
        __half2* dst = reinterpret_cast<__half2*>(sorted_up_in + static_cast<size_t>(srow) * K + col);
        dst[0] = __floats2half2_rn(v0, v1);
        dst[1] = __floats2half2_rn(v2, v3);
    }
}

// Each wave reuses its decoded weights across up to four 16-row fragments.
// K is 2048 (gate/up) or 512 (down), always a whole number of 32-column steps.
template <int BITS, int CB, bool IS_GATE_UP, int ROWS>
__global__ __launch_bounds__(128)
void moe_grouped_wmma_kernel(
    const MoeExpertTile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    const uint16_t* __restrict__ trellis_0,
    const uint16_t* __restrict__ trellis_1,
    const __half* __restrict__ x_rot_0,
    const __half* __restrict__ x_rot_1,
    __half* __restrict__ y_rot_0,
    __half* __restrict__ y_rot_1,
    int K,
    int N)
{
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    const MoeExpertTile tile = tiles[tile_idx];
    const int eid = tile.expert_id;
    const int start_row = tile.start_idx;
    const int cnt = tile.count;

    const bool use_1 = IS_GATE_UP && (blockIdx.z != 0);
    const uint16_t* trellis_base = use_1 ? trellis_1 : trellis_0;
    const __half* x_rot = use_1 ? x_rot_1 : x_rot_0;
    __half* y_rot = use_1 ? y_rot_1 : y_rot_0;

    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid = threadIdx.x;                  // 0..127
    const int lane = tid & 31;                    // 0..31
    const int warp = tid >> 5;                    // 0..3
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    const size_t expert_u16_stride = static_cast<size_t>(tiles_k) * tiles_n * exl3_tile_u16(BITS);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(
        trellis_base + static_cast<size_t>(eid) * expert_u16_stride);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(nb_warp) * kTileU32;

    __shared__ uint32_t s_A[2][ROWS][12];
    __shared__ uint32_t s_B[2][64][12];

    moe_fp32x8 acc[ROWS / 16] = {};

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int r_pair  = lane & 3;
    const int col_off = warp * 16 + (lane >> 2);
    const int n_col   = warp * 16 + lane_lo;

    auto store_b = [&](int slot, __half2 f00, __half2 f01, __half2 f10, __half2 f11) {
        s_B[slot][col_off    ][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f00);
        s_B[slot][col_off    ][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f01);
        s_B[slot][col_off + 8][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f10);
        s_B[slot][col_off + 8][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f11);
    };

    // At 64 rows, two lanes per row each stage both halves of the
    // K=32 tile. Smaller tiles assign one half per group of lanes.
    const int a_row = tid / (128 / ROWS);
    const int a_sub = (tid / (64 / ROWS)) & 1;
    const bool a_valid = (a_row < cnt);

    TrellisRaw<BITS> raw_cur0 = load_trellis_raw<BITS>(b_ptr, lane);
    TrellisRaw<BITS> raw_cur1 = load_trellis_raw<BITS>(b_ptr + k_stride_u32, lane);
    b_ptr += 2 * k_stride_u32;
    for (int kb = 0; kb < tiles_k; kb += 2) {
        TrellisRaw<BITS> raw_nxt0{}, raw_nxt1{};
        if (kb + 2 < tiles_k) {
            raw_nxt0 = load_trellis_raw<BITS>(b_ptr, lane);
            raw_nxt1 = load_trellis_raw<BITS>(b_ptr + k_stride_u32, lane);
            b_ptr += 2 * k_stride_u32;
        }
        using Pack = std::conditional_t<ROWS == 16, uint2, uint4>;
        constexpr int elems = sizeof(Pack) / sizeof(__half);
        const int offset = (tid % (16 / elems)) * elems;
        #pragma unroll
        for (int half = 0; half < (ROWS == 64 ? 2 : 1); ++half) {
            const int slot = ROWS == 64 ? half : a_sub;
            const int k_base = (kb << 4) + (slot << 4) + offset;
            Pack v{};
            if (a_valid) {
                v = *reinterpret_cast<const Pack*>(x_rot + static_cast<size_t>(start_row + a_row) * K + k_base);
            }
            *reinterpret_cast<Pack*>(&s_A[slot][a_row][offset / 2]) = v;
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur0, lane, f00, f01, f10, f11);
            store_b(0, f00, f01, f10, f11);
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur1, lane, f00, f01, f10, f11);
            store_b(1, f00, f01, f10, f11);
        }
        raw_cur0 = raw_nxt0;
        raw_cur1 = raw_nxt1;
        moe_lds_barrier();
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_B[s][n_col][lane_hi * 4]);
            const moe_fp16x8 b_frag = *reinterpret_cast<const moe_fp16x8*>(&bv);
            #pragma unroll
            for (int r = 0; r < ROWS / 16; ++r) {
                const uint4 av = *reinterpret_cast<const uint4*>(&s_A[s][r * 16 + lane_lo][lane_hi * 4]);
                const moe_fp16x8 a_frag = *reinterpret_cast<const moe_fp16x8*>(&av);
                acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc[r]);
            }
        }
        moe_lds_barrier();
    }
    const int out_n = bn + warp * 16 + lane_lo;
    #pragma unroll
    for (int i = 0; i < ROWS / 16; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = i * 16 + lane_hi * 8 + e;
            if (r < cnt) {
                y_rot[static_cast<size_t>(start_row + r) * N + out_n] = __float2half_rn(acc[i][e]);
            }
        }
    }
}

// 8-warp Wave32 (256-thread) grouped MoE prefill tile: 128 N columns per block,
// dynamically skips inactive 16-row M tiles (so split/partial expert runs do not pay
// full ROWS WMMA work). Halves activation re-reads vs the 64-column tile.
template <int BITS, int CB, bool IS_GATE_UP, int ROWS>
__global__ __launch_bounds__(256)
void moe_grouped_wmma128_kernel(
    const MoeExpertTile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    const uint16_t* __restrict__ trellis_0,
    const uint16_t* __restrict__ trellis_1,
    const __half* __restrict__ x_rot_0,
    const __half* __restrict__ x_rot_1,
    __half* __restrict__ y_rot_0,
    __half* __restrict__ y_rot_1,
    int K,
    int N)
{
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    const MoeExpertTile tile = tiles[tile_idx];
    const int eid = __builtin_amdgcn_readfirstlane(tile.expert_id);
    const int start_row = __builtin_amdgcn_readfirstlane(tile.start_idx);
    const int cnt = __builtin_amdgcn_readfirstlane(tile.count);

    const bool use_1 = IS_GATE_UP && (blockIdx.z != 0);
    const uint16_t* trellis_base = use_1 ? trellis_1 : trellis_0;
    const __half* x_rot = use_1 ? x_rot_1 : x_rot_0;
    __half* y_rot = use_1 ? y_rot_1 : y_rot_0;

    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid = threadIdx.x;                  // 0..255
    const int lane = tid & 31;                    // 0..31
    const int warp = tid >> 5;                    // 0..7 (each owns 16 N columns)
    const int bn = blockIdx.x * 128;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;
    const int ntiles = __builtin_amdgcn_readfirstlane((cnt + 15) >> 4);  // active 16-row M tiles

    const size_t expert_u16_stride = static_cast<size_t>(tiles_k) * tiles_n * exl3_tile_u16(BITS);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(
        trellis_base + static_cast<size_t>(eid) * expert_u16_stride);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(nb_warp) * kTileU32;

    __shared__ uint32_t s_A[2][ROWS][12];
    __shared__ uint32_t s_B[2][128][12];

    moe_fp32x8 acc[ROWS / 16] = {};

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int r_pair  = lane & 3;
    const int col_off = warp * 16 + (lane >> 2);
    const int n_col   = warp * 16 + lane_lo;

    auto store_b = [&](int slot, __half2 f00, __half2 f01, __half2 f10, __half2 f11) {
        s_B[slot][col_off    ][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f00);
        s_B[slot][col_off    ][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f01);
        s_B[slot][col_off + 8][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f10);
        s_B[slot][col_off + 8][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f11);
    };

    // 4 threads per row: two K16 halves x two 16B halves of each row. With 256
    // threads this covers 64 rows per pass; ROWS=96 takes two passes.
    const int a_q    = tid & 3;
    const int a_slot = a_q >> 1;
    const int a_sub  = a_q & 1;
    const int a_row_stride = blockDim.x >> 2;

    TrellisRaw<BITS> raw_cur0 = load_trellis_raw<BITS>(b_ptr, lane);
    TrellisRaw<BITS> raw_cur1 = load_trellis_raw<BITS>(b_ptr + k_stride_u32, lane);
    b_ptr += 2 * k_stride_u32;
    for (int kb = 0; kb < tiles_k; kb += 2) {
        TrellisRaw<BITS> raw_nxt0{}, raw_nxt1{};
        if (kb + 2 < tiles_k) {
            raw_nxt0 = load_trellis_raw<BITS>(b_ptr, lane);
            raw_nxt1 = load_trellis_raw<BITS>(b_ptr + k_stride_u32, lane);
            b_ptr += 2 * k_stride_u32;
        }
        for (int a_row = tid >> 2; a_row < ROWS; a_row += a_row_stride) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (a_row < cnt) {
                v = *reinterpret_cast<const uint4*>(
                    x_rot + static_cast<size_t>(start_row + a_row) * K + (kb << 4) + a_q * 8);
            }
            *reinterpret_cast<uint4*>(&s_A[a_slot][a_row][a_sub * 4]) = v;
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur0, lane, f00, f01, f10, f11);
            store_b(0, f00, f01, f10, f11);
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur1, lane, f00, f01, f10, f11);
            store_b(1, f00, f01, f10, f11);
        }
        raw_cur0 = raw_nxt0;
        raw_cur1 = raw_nxt1;
        moe_lds_barrier();
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_B[s][n_col][lane_hi * 4]);
            const moe_fp16x8 b_frag = *reinterpret_cast<const moe_fp16x8*>(&bv);
            #pragma unroll
            for (int r = 0; r < ROWS / 16; ++r) {
                if (r < ntiles) {
                    const uint4 av = *reinterpret_cast<const uint4*>(&s_A[s][r * 16 + lane_lo][lane_hi * 4]);
                    const moe_fp16x8 a_frag = *reinterpret_cast<const moe_fp16x8*>(&av);
                    acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc[r]);
                }
            }
        }
        moe_lds_barrier();
    }
    const int out_n = bn + warp * 16 + lane_lo;
    #pragma unroll
    for (int i = 0; i < ROWS / 16; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = i * 16 + lane_hi * 8 + e;
            if (r < cnt) {
                y_rot[static_cast<size_t>(start_row + r) * N + out_n] = __float2half_rn(acc[i][e]);
            }
        }
    }
}

// ============================================================================
// INT8 WMMA MoE prefill path (EXL3 mul1 routed experts; shared expert uses the
// dense EXL3 int8 path).  Routed gate/up inputs and the post-SiLU down input
// are quantized per row directly at their producer (gather+WHT and silu+WHT),
// so no fp16 intermediate round-trip is needed.
// ============================================================================

__global__ __launch_bounds__(512)
void moe_prefill_gather_wht_gu_i8_kernel(
    const __half* __restrict__ d_x,               // [M, 2048]
    const int32_t* __restrict__ sorted_tok_slot,  // [M * 8]
    const int32_t* __restrict__ topk_ids,         // [M * 8]
    const __half* __restrict__ gate_suh,          // [256, 2048]
    const __half* __restrict__ up_suh,            // [256, 2048]
    int8_t* __restrict__ sorted_gate_q,           // [M * 8, 2048]
    int8_t* __restrict__ sorted_up_q,             // [M * 8, 2048]
    float* __restrict__ sx_gate,                  // [M * 8]
    float* __restrict__ sx_up)                    // [M * 8]
{
    constexpr int K = 2048;
    const int srow = blockIdx.x;
    const int warp = threadIdx.x >> 5;            // 0..15
    const int lane = threadIdx.x & 31;
    const int col = warp * 128 + (lane << 2);
    const int idx = sorted_tok_slot[srow];
    const int m = idx >> 3;
    const int eid = topk_ids[idx];

    const __half2* x2 = reinterpret_cast<const __half2*>(d_x + static_cast<size_t>(m) * K + col);
    const __half2* gs2 = reinterpret_cast<const __half2*>(gate_suh + static_cast<size_t>(eid) * K + col);
    const __half2* us2 = reinterpret_cast<const __half2*>(up_suh + static_cast<size_t>(eid) * K + col);
    const __half2 x01 = x2[0], x23 = x2[1];

    float g0, g1, g2, g3;
    {
        const __half2 a = __hmul2(x01, gs2[0]), b = __hmul2(x23, gs2[1]);
        g0 = __half2float(__low2half(a)); g1 = __half2float(__high2half(a));
        g2 = __half2float(__low2half(b)); g3 = __half2float(__high2half(b));
        wht_128_wave32_f4(g0, g1, g2, g3, lane);
    }
    float u0, u1, u2, u3;
    {
        const __half2 a = __hmul2(x01, us2[0]), b = __hmul2(x23, us2[1]);
        u0 = __half2float(__low2half(a)); u1 = __half2float(__high2half(a));
        u2 = __half2float(__low2half(b)); u3 = __half2float(__high2half(b));
        wht_128_wave32_f4(u0, u1, u2, u3, lane);
    }
    float gm = fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(g2), fabsf(g3)));
    float um = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
    gm = warp_max_f32(gm);
    um = warp_max_f32(um);
    __shared__ float s_m[32];
    __shared__ float s_scale[2];
    if (lane == 0) { s_m[warp] = gm; s_m[16 + warp] = um; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = s_m[threadIdx.x];
        v = fmaxf(v, __shfl_xor(v, 8, 32));
        v = fmaxf(v, __shfl_xor(v, 4, 32));
        v = fmaxf(v, __shfl_xor(v, 2, 32));
        v = fmaxf(v, __shfl_xor(v, 1, 32));
        if (lane == 0) {
            const float sc = fmaxf(v / 127.0f, 1e-12f);
            s_scale[0] = sc;
            sx_gate[srow] = sc;
        } else if (lane == 16) {
            const float sc = fmaxf(v / 127.0f, 1e-12f);
            s_scale[1] = sc;
            sx_up[srow] = sc;
        }
    }
    __syncthreads();
    auto pack4 = [](float a, float b, float c, float d, float inv) -> uint32_t {
        const int q0 = max(-127, min(127, __float2int_rn(a * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(b * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(c * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(d * inv)));
        return (static_cast<uint32_t>(q0) & 0xffu) |
               ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xffu) << 24);
    };
    *reinterpret_cast<uint32_t*>(sorted_gate_q + static_cast<size_t>(srow) * K + col) =
        pack4(g0, g1, g2, g3, 1.0f / s_scale[0]);
    *reinterpret_cast<uint32_t*>(sorted_up_q + static_cast<size_t>(srow) * K + col) =
        pack4(u0, u1, u2, u3, 1.0f / s_scale[1]);
}

__global__ __launch_bounds__(128)
void moe_prefill_silu_wht_inter_i8_kernel(
    const __half* __restrict__ sorted_gate_out,   // [M * 8, 512]
    const __half* __restrict__ sorted_up_out,     // [M * 8, 512]
    const int32_t* __restrict__ sorted_tok_slot,  // [M * 8]
    const int32_t* __restrict__ topk_ids,         // [M * 8]
    const __half* __restrict__ gate_svh,          // [256, 512]
    const __half* __restrict__ up_svh,            // [256, 512]
    const __half* __restrict__ down_suh,          // [256, 512]
    int8_t* __restrict__ sorted_inter_q,          // [M * 8, 512]
    float* __restrict__ sx_inter)                 // [M * 8]
{
    constexpr int I = 512;
    const int srow = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;         // 0..3
    const int lane = threadIdx.x & 31;            // 0..31
    const int col = warp_id * 128 + (lane << 2);
    const int eid = topk_ids[sorted_tok_slot[srow]];

    const __half2* gr2 = reinterpret_cast<const __half2*>(sorted_gate_out + static_cast<size_t>(srow) * I + col);
    const __half2* ur2 = reinterpret_cast<const __half2*>(sorted_up_out   + static_cast<size_t>(srow) * I + col);
    const float2 gr01 = __half22float2(gr2[0]), gr23 = __half22float2(gr2[1]);
    const float2 ur01 = __half22float2(ur2[0]), ur23 = __half22float2(ur2[1]);

    float g0 = gr01.x, g1 = gr01.y, g2 = gr23.x, g3 = gr23.y;
    float u0 = ur01.x, u1 = ur01.y, u2 = ur23.x, u3 = ur23.y;
    wht_128_wave32_f4(g0, g1, g2, g3, lane);
    wht_128_wave32_f4(u0, u1, u2, u3, lane);

    const size_t e_off = static_cast<size_t>(eid) * I + col;
    const float2 gs01 = __half22float2(reinterpret_cast<const __half2*>(gate_svh + e_off)[0]);
    const float2 gs23 = __half22float2(reinterpret_cast<const __half2*>(gate_svh + e_off)[1]);
    const float2 us01 = __half22float2(reinterpret_cast<const __half2*>(up_svh   + e_off)[0]);
    const float2 us23 = __half22float2(reinterpret_cast<const __half2*>(up_svh   + e_off)[1]);
    const float2 ds01 = __half22float2(reinterpret_cast<const __half2*>(down_suh + e_off)[0]);
    const float2 ds23 = __half22float2(reinterpret_cast<const __half2*>(down_suh + e_off)[1]);

    float m0 = silu_f32(g0 * gs01.x) * (u0 * us01.x) * ds01.x;
    float m1 = silu_f32(g1 * gs01.y) * (u1 * us01.y) * ds01.y;
    float m2 = silu_f32(g2 * gs23.x) * (u2 * us23.x) * ds23.x;
    float m3 = silu_f32(g3 * gs23.y) * (u3 * us23.y) * ds23.y;
    wht_128_wave32_f4(m0, m1, m2, m3, lane);

    float am = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
    am = warp_max_f32(am);
    __shared__ float s_scale[4];
    if (lane == 0) s_scale[warp_id] = am;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float v = fmaxf(fmaxf(s_scale[0], s_scale[1]), fmaxf(s_scale[2], s_scale[3]));
        const float sc = fmaxf(v / 127.0f, 1e-12f);
        s_scale[0] = sc;
        sx_inter[srow] = sc;
    }
    __syncthreads();
    const float inv = 1.0f / s_scale[0];
    const int q0 = max(-127, min(127, __float2int_rn(m0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(m1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(m2 * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(m3 * inv)));
    const uint32_t packed = (static_cast<uint32_t>(q0) & 0xffu) |
                            ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
                            ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
                            ((static_cast<uint32_t>(q3) & 0xffu) << 24);
    *reinterpret_cast<uint32_t*>(sorted_inter_q + static_cast<size_t>(srow) * I + col) = packed;
}

// Expert-grouped int8 WMMA GEMM: 8 warps, each warp owns one 16-row N tile
// (128 N rows per block), decodes its weight tile through a per-warp LDS
// transpose into fragment order (K64 units), and runs WMMA against up to
// ROWS/16 sorted token tiles (activation fragments read from global/L2).
// Geometry is compile-time: gate/up K=2048,N=512; down K=512,N=2048.
template <int BITS, int ROWS, bool IS_GATE_UP>
__global__ __launch_bounds__(256)
void moe_grouped_i8_kernel(
    const MoeExpertTile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    const uint16_t* __restrict__ trellis_0,
    const uint16_t* __restrict__ trellis_1,
    const int8_t* __restrict__ qx_0,
    const int8_t* __restrict__ qx_1,
    const float* __restrict__ sx_0,
    const float* __restrict__ sx_1,
    __half* __restrict__ y_rot_0,
    __half* __restrict__ y_rot_1,
    int K,
    int N)
{
    constexpr int KST = IS_GATE_UP ? 2048 : 512;
    constexpr int NST = IS_GATE_UP ? 512 : 2048;
    constexpr int NT = ROWS / 16;
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    constexpr int tiles_k = KST / 16;
    constexpr int tiles_n = NST / 16;
    constexpr uint32_t k_stride_u32 = static_cast<uint32_t>(tiles_n) * kTileU32;
    constexpr int nk64 = KST / 64;
    constexpr size_t expert_u16_stride = static_cast<size_t>(tiles_k) * tiles_n * exl3_tile_u16(BITS);
    (void)K; (void)N;

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;
    const MoeExpertTile tile = tiles[tile_idx];
    const int eid = __builtin_amdgcn_readfirstlane(tile.expert_id);
    const int start_row = __builtin_amdgcn_readfirstlane(tile.start_idx);
    const int cnt = __builtin_amdgcn_readfirstlane(tile.count);
    const int ntiles = __builtin_amdgcn_readfirstlane((cnt + 15) >> 4);

    const bool use_1 = IS_GATE_UP && (blockIdx.z != 0);
    const uint16_t* trellis_base = use_1 ? trellis_1 : trellis_0;
    const int8_t* qx = use_1 ? qx_1 : qx_0;
    const float* sx = use_1 ? sx_1 : sx_0;
    __half* y_rot = use_1 ? y_rot_1 : y_rot_0;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bn = blockIdx.x * 128;
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(
        trellis_base + static_cast<size_t>(eid) * expert_u16_stride);
    const int nb_warp = (bn >> 4) + warp;
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(nb_warp) * kTileU32;

    __shared__ __align__(16) int8_t s_w[8][16 * 64];
    int8_t* lw = &s_w[warp][0];
    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    // Per-token-tile activation row byte offsets (int32, < 32 MiB) and output offsets.
    int off_j[NT];
    int yoff_j[NT];
    const int n_base = bn + warp * 16 + lane_hi * 8;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int m_local = j * 16 + lane_lo;
        const int row = start_row + (m_local < cnt ? m_local : (cnt - 1));
        off_j[j] = row * KST + lane_hi * 8;
        yoff_j[j] = row * NST + n_base;
    }

    i8v acc[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j] = i8v{0, 0, 0, 0, 0, 0, 0, 0};

    TrellisRaw<BITS> raw_cur[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) raw_cur[t] = load_trellis_raw<BITS>(b_ptr + t * k_stride_u32, lane);
    for (int ku = 0; ku < nk64; ++ku) {
        TrellisRaw<BITS> raw_nxt[4];
        if (ku + 1 < nk64) {
            const uint32_t* tpn = b_ptr + static_cast<size_t>(ku + 1) * (4u * k_stride_u32);
#pragma unroll
            for (int t = 0; t < 4; ++t) raw_nxt[t] = load_trellis_raw<BITS>(tpn + t * k_stride_u32, lane);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint16_t p00, p01, p10, p11;
            decode_trellis_i8<BITS>(raw_cur[t], lane, p00, p01, p10, p11);
            const int koff = t * 16;
            *reinterpret_cast<uint16_t*>(lw + c0 * 64 + koff + r0) = p00;
            *reinterpret_cast<uint16_t*>(lw + c0 * 64 + koff + r0 + 8) = p01;
            *reinterpret_cast<uint16_t*>(lw + (c0 + 8) * 64 + koff + r0) = p10;
            *reinterpret_cast<uint16_t*>(lw + (c0 + 8) * 64 + koff + r0 + 8) = p11;
        }
        __syncwarp();
        i2v af[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint2 v = *reinterpret_cast<const uint2*>(lw + lane_lo * 64 + lane_hi * 8 + ks * 16);
            af[ks][0] = static_cast<int>(v.x);
            af[ks][1] = static_cast<int>(v.y);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j < ntiles) {
                const int8_t* xr = qx + (off_j[j] + ku * 64);
                const uint2 b0 = *reinterpret_cast<const uint2*>(xr);
                const uint2 b1 = *reinterpret_cast<const uint2*>(xr + 16);
                const uint2 b2 = *reinterpret_cast<const uint2*>(xr + 32);
                const uint2 b3 = *reinterpret_cast<const uint2*>(xr + 48);
                const uint2 bv[4] = {b0, b1, b2, b3};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    i2v bf;
                    bf[0] = static_cast<int>(bv[ks].x);
                    bf[1] = static_cast<int>(bv[ks].y);
                    acc[j] = mma_i8(af[ks], bf, acc[j]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) raw_cur[t] = raw_nxt[t];
        __syncwarp();
    }

    const float inv_w = kExl3I8WeightScaleInv;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (j < ntiles) {
            const int m_local = j * 16 + lane_lo;
            if (m_local < cnt) {
                const int row = start_row + m_local;
                const float sc = sx[row] * inv_w;
                const i8v a8 = acc[j];
                float v[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) v[t] = static_cast<float>(a8[t]) * sc;
                uint4 out;
                __half2* h2 = reinterpret_cast<__half2*>(&out);
                h2[0] = __floats2half2_rn(v[0], v[1]);
                h2[1] = __floats2half2_rn(v[2], v[3]);
                h2[2] = __floats2half2_rn(v[4], v[5]);
                h2[3] = __floats2half2_rn(v[6], v[7]);
                *reinterpret_cast<uint4*>(y_rot + yoff_j[j]) = out;
            }
        }
    }
}

__global__ __launch_bounds__(128)
void moe_prefill_silu_wht_inter_kernel(
    const __half* __restrict__ sorted_gate_out,   // [M * 8, 512]
    const __half* __restrict__ sorted_up_out,     // [M * 8, 512]
    const int32_t* __restrict__ sorted_tok_slot,  // [M * 8]
    const int32_t* __restrict__ topk_ids,         // [M * 8]
    const __half* __restrict__ gate_svh,          // [256, 512]
    const __half* __restrict__ up_svh,            // [256, 512]
    const __half* __restrict__ down_suh,          // [256, 512]
    __half* __restrict__ sorted_inter_rot)        // [M * 8, 512]
{
    constexpr int I = 512;
    const int srow = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;         // 0..3
    const int lane = threadIdx.x & 31;            // 0..31
    const int col = warp_id * 128 + (lane << 2);
    const int eid = topk_ids[sorted_tok_slot[srow]];

    const __half2* gr2 = reinterpret_cast<const __half2*>(sorted_gate_out + static_cast<size_t>(srow) * I + col);
    const __half2* ur2 = reinterpret_cast<const __half2*>(sorted_up_out   + static_cast<size_t>(srow) * I + col);
    const float2 gr01 = __half22float2(gr2[0]), gr23 = __half22float2(gr2[1]);
    const float2 ur01 = __half22float2(ur2[0]), ur23 = __half22float2(ur2[1]);

    float g0 = gr01.x, g1 = gr01.y, g2 = gr23.x, g3 = gr23.y;
    float u0 = ur01.x, u1 = ur01.y, u2 = ur23.x, u3 = ur23.y;
    wht_128_wave32_f4(g0, g1, g2, g3, lane);
    wht_128_wave32_f4(u0, u1, u2, u3, lane);

    const size_t e_off = static_cast<size_t>(eid) * I + col;
    const float2 gs01 = __half22float2(reinterpret_cast<const __half2*>(gate_svh + e_off)[0]);
    const float2 gs23 = __half22float2(reinterpret_cast<const __half2*>(gate_svh + e_off)[1]);
    const float2 us01 = __half22float2(reinterpret_cast<const __half2*>(up_svh   + e_off)[0]);
    const float2 us23 = __half22float2(reinterpret_cast<const __half2*>(up_svh   + e_off)[1]);
    const float2 ds01 = __half22float2(reinterpret_cast<const __half2*>(down_suh + e_off)[0]);
    const float2 ds23 = __half22float2(reinterpret_cast<const __half2*>(down_suh + e_off)[1]);

    float m0 = silu_f32(g0 * gs01.x) * (u0 * us01.x) * ds01.x;
    float m1 = silu_f32(g1 * gs01.y) * (u1 * us01.y) * ds01.y;
    float m2 = silu_f32(g2 * gs23.x) * (u2 * us23.x) * ds23.x;
    float m3 = silu_f32(g3 * gs23.y) * (u3 * us23.y) * ds23.y;
    wht_128_wave32_f4(m0, m1, m2, m3, lane);

    __half2* dst = reinterpret_cast<__half2*>(sorted_inter_rot + static_cast<size_t>(srow) * I + col);
    dst[0] = __floats2half2_rn(m0, m1);
    dst[1] = __floats2half2_rn(m2, m3);
}

__global__ __launch_bounds__(256)
void moe_prefill_shared_silu_mul_kernel(
    __half* __restrict__ gate_io,                 // [M, I] (overwritten with silu(gate) * up)
    const __half* __restrict__ up_in,             // [M, I]
    int total_elems)
{
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= total_elems) return;
    const float2 g = __half22float2(*reinterpret_cast<const __half2*>(gate_io + idx));
    const float2 u = __half22float2(*reinterpret_cast<const __half2*>(up_in   + idx));
    *reinterpret_cast<__half2*>(gate_io + idx) =
        __floats2half2_rn(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
}

__global__ __launch_bounds__(32)
void moe_prefill_final_reduce_wht_kernel(
    const __half* __restrict__ sorted_down_rot,   // [M * 8, 2048]
    const int32_t* __restrict__ inv_pos,          // [M, 8]
    const int32_t* __restrict__ topk_ids,         // [M, 8]
    const float* __restrict__ topk_weights,       // [M, 8]
    const __half* __restrict__ down_svh,          // [256, 2048]
    const __half* __restrict__ shared_down_out,   // [M, 2048]
    const float* __restrict__ shared_gate,        // [M]
    __half* __restrict__ y_out)                   // [M, 2048]
{
    constexpr int K = 2048;
    const int chunk = blockIdx.x;                 // 0..15
    const int m = blockIdx.y;                     // 0..M-1
    const int lane = threadIdx.x;                 // 0..31
    const int col = chunk * 128 + (lane << 2);

    const float sg = shared_gate[m];
    const __half2* sh2 = reinterpret_cast<const __half2*>(shared_down_out + static_cast<size_t>(m) * K + col);
    const float2 sh01 = __half22float2(sh2[0]);
    const float2 sh23 = __half22float2(sh2[1]);

    float acc0 = sg * sh01.x;
    float acc1 = sg * sh01.y;
    float acc2 = sg * sh23.x;
    float acc3 = sg * sh23.y;

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int idx = m * 8 + slot;
        const int srow = inv_pos[idx];
        const int eid  = topk_ids[idx];
        const float w  = topk_weights[idx];

        const __half2* dr2 = reinterpret_cast<const __half2*>(sorted_down_rot + static_cast<size_t>(srow) * K + col);
        const float2 dr01 = __half22float2(dr2[0]);
        const float2 dr23 = __half22float2(dr2[1]);
        float v0 = dr01.x, v1 = dr01.y, v2 = dr23.x, v3 = dr23.y;
        wht_128_wave32_f4(v0, v1, v2, v3, lane);

        const __half2* sv2 = reinterpret_cast<const __half2*>(down_svh + static_cast<size_t>(eid) * K + col);
        const float2 sv01 = __half22float2(sv2[0]);
        const float2 sv23 = __half22float2(sv2[1]);
        acc0 = fmaf(v0 * sv01.x, w, acc0);
        acc1 = fmaf(v1 * sv01.y, w, acc1);
        acc2 = fmaf(v2 * sv23.x, w, acc2);
        acc3 = fmaf(v3 * sv23.y, w, acc3);
    }

    __half2* out2 = reinterpret_cast<__half2*>(y_out + static_cast<size_t>(m) * K + col);
    out2[0] = __floats2half2_rn(acc0, acc1);
    out2[1] = __floats2half2_rn(acc2, acc3);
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
    auto valid_routed = [](int b) { return b == 2 || b == kExl3Bpw2_5 || b == 3 || b == 4; };
    auto valid_shared = [](int b) { return b == 4 || b == 5 || b == 6; };
    if (!valid_routed(layer.down_bpw)) {
        throw std::invalid_argument("moe_decode_exl3_batch: down_bpw must be 2, 2.5 (25), 3, or 4");
    }
    if (!valid_routed(layer.gate_bpw) || layer.up_bpw != layer.gate_bpw) {
        throw std::invalid_argument("moe_decode_exl3_batch: gate_bpw/up_bpw must match in {2,25,3,4}");
    }
    if (!valid_shared(layer.shared_bpw)) {
        throw std::invalid_argument("moe_decode_exl3_batch: shared_bpw must be 4, 5, or 6");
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

        auto launch_fast_cb = [&]<int MB, int CB>() {
            const int gu_wgs = MB * layer.top_k * 8;
            auto launch_k1 = [&]<int SH_B>() {
                moe_router_and_shared_gu_kernel<MB, false, SH_B, CB><<<dim3(k1_wgs), dim3(256), 0, stream>>>(
                    layer, d_x, scratch.router_logits, scratch.topk_ids, scratch.topk_weights,
                    scratch.shared_gate, scratch.down_partials, scratch.inter_rot);
            };
            auto launch_k2 = [&]<int GU_B>() {
                if constexpr (MB == 1) {
                    moe_routed_gate_up_sk2_512t_kernel<GU_B, CB><<<dim3(gu_wgs), dim3(512), 0, stream>>>(
                        layer, d_x, scratch.topk_ids, scratch.down_partials, scratch.inter_rot);
                } else {
                    moe_routed_gate_up_dedup_kernel<GU_B, CB, MB><<<dim3(gu_wgs), dim3(512), 0, stream>>>(
                        layer, d_x, scratch.down_partials, scratch.inter_rot);
                }
            };
            auto launch_k3 = [&]<int DOWN_B, int SH_B>() {
                if constexpr (MB == 1) {
                    moe_down_reduce_fused_kernel<DOWN_B, SH_B, CB, 1><<<dim3(dn_wgs), dim3(256), 0, stream>>>(
                        layer, scratch.inter_rot, scratch.topk_ids, scratch.topk_weights,
                        scratch.shared_gate, scratch.down_partials, d_y);
                } else {
                    moe_down_reduce_dedup_kernel<DOWN_B, SH_B, CB, MB><<<dim3(dn_wgs), dim3(256), 0, stream>>>(
                        layer, scratch.inter_rot, scratch.topk_weights,
                        scratch.shared_gate, scratch.down_partials, d_y);
                }
            };

            if constexpr (CB == 1) {
                if (layer.shared_bpw == 5 && layer.gate_bpw == kExl3Bpw2_5 && layer.down_bpw == kExl3Bpw2_5) {
                    launch_k1.template operator()<5>();
                    launch_k2.template operator()<kExl3Bpw2_5>();
                    launch_k3.template operator()<kExl3Bpw2_5, 5>();
                } else if (layer.shared_bpw == 5 && layer.gate_bpw == 3 && layer.down_bpw == 3) {
                    launch_k1.template operator()<5>();
                    launch_k2.template operator()<3>();
                    launch_k3.template operator()<3, 5>();
                } else if (layer.shared_bpw == 4 && layer.gate_bpw == 4 && layer.down_bpw == 4) {
                    launch_k1.template operator()<4>();
                    launch_k2.template operator()<4>();
                    launch_k3.template operator()<4, 4>();
                } else {
                    throw std::invalid_argument("moe_decode_exl3_batch: unsupported mul1 (shared, gate, down) bpw combo");
                }
            } else {
                if (layer.shared_bpw != 6) {
                    throw std::invalid_argument("moe_decode_exl3_batch: mcg expects shared_bpw == 6");
                }
                launch_k1.template operator()<6>();
                if (layer.gate_bpw == 2) launch_k2.template operator()<2>();
                else if (layer.gate_bpw == 3) launch_k2.template operator()<3>();
                else if (layer.gate_bpw == 4) launch_k2.template operator()<4>();
                else throw std::invalid_argument("moe_decode_exl3_batch: unsupported mcg gate_bpw");

                if (layer.down_bpw == 2) launch_k3.template operator()<2, 6>();
                else if (layer.down_bpw == 3) launch_k3.template operator()<3, 6>();
                else if (layer.down_bpw == 4) launch_k3.template operator()<4, 6>();
                else throw std::invalid_argument("moe_decode_exl3_batch: unsupported mcg down_bpw");
            }
        };

        auto launch_fast = [&]<int MB>() {
            if (layer.codebook == Exl3Codebook::Mul1) {
                launch_fast_cb.template operator()<MB, 1>();
            } else {
                launch_fast_cb.template operator()<MB, 0>();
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

void moe_prefill_wmma_exl3(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,
    __half* d_y,
    MoePrefillScratch& scratch,
    int M,
    hipStream_t stream)
{
    if (M <= 0) return;
    if (M > MoePrefillScratch::kMaxPrefillM) {
        throw std::invalid_argument("moe_prefill_wmma_exl3: M exceeds kMaxPrefillM");
    }
    if (layer.K != 2048 || layer.I != 512 || layer.top_k != 8 || layer.num_experts > 256) {
        throw std::invalid_argument("moe_prefill_wmma_exl3: expected Qwen4 MoE geometry (K=2048, I=512, top_k=8)");
    }

    const int total_assign = M * 8;
    // Large chunks reuse the dequantized weights across four fragments.
    // On shorter prompts padding sparsely selected experts to 64 costs more.
    static const bool force_old_moe_early = std::getenv("QWEN4_MOE_OLD") != nullptr;
    const int tile_rows = force_old_moe_early ? (M >= 896 ? 64 : (M >= 256 ? 32 : 16))
                                              : (M >= 1700 ? 96 : (M >= 896 ? 64 : (M >= 256 ? 32 : 16)));

    // 1. Batched Router GEMM + Shared Gate + Top-8 Softmax + LDS Expert Grouping
    {
    QProfScope p_router("moe_router", stream);
    if (M >= 16 && (layer.K & 15) == 0 && (layer.num_experts & 15) == 0) {
        moe_prefill_router_gemm_wmma_kernel<<<dim3(layer.num_experts / 16, (M + 15) / 16), 32, 0, stream>>>(
            d_x, layer.router_weight, layer.shared_gate_weight,
            scratch.router_logits, scratch.shared_gate, scratch.expert_counts,
            M, layer.num_experts);
    } else {
        moe_prefill_router_gemm_kernel<<<dim3(32, (M + 3) / 4), dim3(256), 0, stream>>>(
            d_x, layer.router_weight, layer.shared_gate_weight,
            scratch.router_logits, scratch.shared_gate, scratch.expert_counts,
            M, layer.K, layer.num_experts);
    }
    moe_prefill_topk8_count_kernel<<<dim3(M), dim3(32), 0, stream>>>(
        scratch.router_logits, scratch.topk_ids, scratch.topk_weights,
        scratch.expert_counts, layer.num_experts);

    moe_prefill_build_tiles_kernel<<<dim3(1), dim3(256), 0, stream>>>(
        scratch.expert_counts, scratch.topk_ids, scratch.tiles, scratch.num_tiles,
        scratch.sorted_tok_slot, scratch.inv_pos, total_assign, tile_rows);

    }

    // 2. Shared Expert ({4,5,6} bpw) via Native gfx1201 WMMA
    {
    QProfScope p_shared("moe_shared", stream);
    Exl3LinearGpu sh_gate{layer.shared_gate_trellis, layer.shared_gate_suh, layer.shared_gate_svh, layer.K, layer.I, layer.shared_bpw, layer.codebook};
    Exl3LinearGpu sh_up  {layer.shared_up_trellis,   layer.shared_up_suh,   layer.shared_up_svh,   layer.K, layer.I, layer.shared_bpw, layer.codebook};
    Exl3LinearGpu sh_down{layer.shared_down_trellis, layer.shared_down_suh, layer.shared_down_svh, layer.I, layer.K, layer.shared_bpw, layer.codebook};

    auto shared_proj = [&](const Exl3LinearGpu& w, const __half* x, __half* y) {
        if (scratch.i8_plane != nullptr && scratch.i8_q != nullptr && scratch.i8_s != nullptr &&
            exl3_i8_supported(w, M) && exl3_i8_plane_bytes(w) <= scratch.i8_plane_bytes &&
            static_cast<size_t>(M) * static_cast<size_t>(w.K) <= scratch.i8_q_bytes) {
            exl3_i8_forward(w, x, y, scratch.shared_x_rot, scratch.shared_y_rot, M,
                            scratch.i8_plane, scratch.i8_q, scratch.i8_s, stream);
        } else {
            exl3_wmma_forward(w, x, y, scratch.shared_x_rot, scratch.shared_y_rot, M, stream);
        }
    };
    shared_proj(sh_gate, d_x, scratch.shared_gate_out);
    shared_proj(sh_up,   d_x, scratch.shared_up_out);
    const int sh_elems = M * layer.I;
    moe_prefill_shared_silu_mul_kernel<<<dim3(((sh_elems / 2) + 255) / 256), dim3(256), 0, stream>>>(
        scratch.shared_gate_out, scratch.shared_up_out, sh_elems);
    shared_proj(sh_down, scratch.shared_gate_out, scratch.shared_down_out);
    }

    // 3. Expert-Grouped Routed Gate + Up + Down via Native gfx1201 WMMA
    const int active_experts = std::min(total_assign, layer.num_experts);
    const int max_tiles = active_experts + (total_assign - active_experts) / tile_rows;
    __half* sorted_down_rot = scratch.sorted_buf_a;
    __half* sorted_inter_rot = scratch.sorted_buf_b;

    static const bool moe_i8_disabled = (std::getenv("QWEN4_MOE_I8") != nullptr) &&
                                        (std::atoi(std::getenv("QWEN4_MOE_I8")) == 0);
    auto i8_bpw_ok = [](int b) { return b == 3 || b == 4 || b == 5 || b == 6; };
    const bool moe_i8 = !moe_i8_disabled && layer.codebook == Exl3Codebook::Mul1 &&
                        (layer.gate_bpw == layer.up_bpw) && i8_bpw_ok(layer.gate_bpw) &&
                        i8_bpw_ok(layer.down_bpw) && (layer.K % 128 == 0) && (layer.I % 128 == 0) &&
                        scratch.sorted_q_a != nullptr && scratch.sorted_q_b != nullptr &&
                        scratch.sorted_q_inter != nullptr && scratch.sx_a != nullptr &&
                        scratch.sx_b != nullptr && scratch.sx_inter != nullptr;

    if (moe_i8) {
        int8_t* const qa = scratch.sorted_q_a;
        int8_t* const qb = scratch.sorted_q_b;
        int8_t* const qi = scratch.sorted_q_inter;
        {
            QProfScope p_gather("moe_gather", stream);
            moe_prefill_gather_wht_gu_i8_kernel<<<dim3(total_assign), dim3(512), 0, stream>>>(
                d_x, scratch.sorted_tok_slot, scratch.topk_ids, layer.gate_suh, layer.up_suh,
                qa, qb, scratch.sx_a, scratch.sx_b);
        }
        auto launch_gu = [&]<int Rows>() {
            const dim3 grid(layer.I / 128, max_tiles, 2);
            switch (layer.gate_bpw) {
                case 3: moe_grouped_i8_kernel<3, Rows, true><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.gate_trellis, layer.up_trellis,
                            qa, qb, scratch.sx_a, scratch.sx_b,
                            scratch.sorted_gate_out, scratch.sorted_up_out, layer.K, layer.I); break;
                case 4: moe_grouped_i8_kernel<4, Rows, true><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.gate_trellis, layer.up_trellis,
                            qa, qb, scratch.sx_a, scratch.sx_b,
                            scratch.sorted_gate_out, scratch.sorted_up_out, layer.K, layer.I); break;
                case 5: moe_grouped_i8_kernel<5, Rows, true><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.gate_trellis, layer.up_trellis,
                            qa, qb, scratch.sx_a, scratch.sx_b,
                            scratch.sorted_gate_out, scratch.sorted_up_out, layer.K, layer.I); break;
                default: moe_grouped_i8_kernel<6, Rows, true><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.gate_trellis, layer.up_trellis,
                            qa, qb, scratch.sx_a, scratch.sx_b,
                            scratch.sorted_gate_out, scratch.sorted_up_out, layer.K, layer.I); break;
            }
        };
        auto launch_dn = [&]<int Rows>() {
            const dim3 grid(layer.K / 128, max_tiles, 1);
            switch (layer.down_bpw) {
                case 3: moe_grouped_i8_kernel<3, Rows, false><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.down_trellis, nullptr,
                            qi, nullptr, scratch.sx_inter, nullptr,
                            sorted_down_rot, nullptr, layer.I, layer.K); break;
                case 4: moe_grouped_i8_kernel<4, Rows, false><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.down_trellis, nullptr,
                            qi, nullptr, scratch.sx_inter, nullptr,
                            sorted_down_rot, nullptr, layer.I, layer.K); break;
                case 5: moe_grouped_i8_kernel<5, Rows, false><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.down_trellis, nullptr,
                            qi, nullptr, scratch.sx_inter, nullptr,
                            sorted_down_rot, nullptr, layer.I, layer.K); break;
                default: moe_grouped_i8_kernel<6, Rows, false><<<grid, dim3(256), 0, stream>>>(
                            scratch.tiles, scratch.num_tiles, layer.down_trellis, nullptr,
                            qi, nullptr, scratch.sx_inter, nullptr,
                            sorted_down_rot, nullptr, layer.I, layer.K); break;
            }
        };
        auto rows_dispatch = [&]<typename Fn>(Fn&& fn) {
            if (tile_rows == 96) fn.template operator()<96>();
            else if (tile_rows == 64) fn.template operator()<64>();
            else if (tile_rows == 32) fn.template operator()<32>();
            else fn.template operator()<16>();
        };
        {
            QProfScope p_gu("moe_routed_gu", stream);
            rows_dispatch(launch_gu);
        }
        {
            QProfScope p_silu("moe_silu_wht", stream);
            moe_prefill_silu_wht_inter_i8_kernel<<<dim3(total_assign), dim3(128), 0, stream>>>(
                scratch.sorted_gate_out, scratch.sorted_up_out, scratch.sorted_tok_slot, scratch.topk_ids,
                layer.gate_svh, layer.up_svh, layer.down_suh, qi, scratch.sx_inter);
        }
        {
            QProfScope p_dn("moe_routed_down", stream);
            rows_dispatch(launch_dn);
        }
        (void)sorted_inter_rot;
    } else {
        __half* sorted_gate_in = scratch.sorted_buf_a;
        __half* sorted_up_in   = scratch.sorted_buf_b;
        {
            QProfScope p_gather("moe_gather", stream);
            moe_prefill_gather_wht_gu_kernel<<<dim3(2, total_assign), dim3(256), 0, stream>>>(
                d_x, scratch.sorted_tok_slot, scratch.topk_ids,
                layer.gate_suh, layer.up_suh, sorted_gate_in, sorted_up_in);
        }
        auto launch = [&]<int Rows, bool GateUp>(int bpw) {
            const int k = GateUp ? layer.K : layer.I;
            const int n = GateUp ? layer.I : layer.K;
            static const bool force_old_moe = std::getenv("QWEN4_MOE_OLD") != nullptr;
            const bool wide_n = (n & 127) == 0 && !force_old_moe;
            const dim3 grid(wide_n ? (n / 128) : (n / 64), max_tiles, GateUp ? 2 : 1);
            auto project = [&]<int Bits, int CB>() {
                if (wide_n) {
                    moe_grouped_wmma128_kernel<Bits, CB, GateUp, Rows><<<grid, 256, 0, stream>>>(
                        scratch.tiles, scratch.num_tiles,
                        GateUp ? layer.gate_trellis : layer.down_trellis, GateUp ? layer.up_trellis : nullptr,
                        GateUp ? sorted_gate_in : sorted_inter_rot, GateUp ? sorted_up_in : nullptr,
                        GateUp ? scratch.sorted_gate_out : sorted_down_rot, GateUp ? scratch.sorted_up_out : nullptr,
                        k, n);
                } else {
                    moe_grouped_wmma_kernel<Bits, CB, GateUp, Rows><<<grid, 128, 0, stream>>>(
                        scratch.tiles, scratch.num_tiles,
                        GateUp ? layer.gate_trellis : layer.down_trellis, GateUp ? layer.up_trellis : nullptr,
                        GateUp ? sorted_gate_in : sorted_inter_rot, GateUp ? sorted_up_in : nullptr,
                        GateUp ? scratch.sorted_gate_out : sorted_down_rot, GateUp ? scratch.sorted_up_out : nullptr,
                        k, n);
                }
            };
            if (layer.codebook == Exl3Codebook::Mul1) {
                if (bpw == kExl3Bpw2_5) project.template operator()<kExl3Bpw2_5, 1>();
                else if (bpw == 3) project.template operator()<3, 1>();
                else if (bpw == 4) project.template operator()<4, 1>();
                else throw std::invalid_argument("moe_prefill_wmma_exl3: unsupported mul1 bpw");
            } else {
                if (bpw == 2) project.template operator()<2, 0>();
                else if (bpw == 3) project.template operator()<3, 0>();
                else if (bpw == 4) project.template operator()<4, 0>();
                else throw std::invalid_argument("moe_prefill_wmma_exl3: unsupported mcg bpw");
            }
        };
        auto dispatch = [&]<bool GateUp>(int bpw) {
            if (tile_rows == 96) launch.template operator()<96, GateUp>(bpw);
            else if (tile_rows == 64) launch.template operator()<64, GateUp>(bpw);
            else if (tile_rows == 32) launch.template operator()<32, GateUp>(bpw);
            else launch.template operator()<16, GateUp>(bpw);
        };
        {
            QProfScope p_gu("moe_routed_gu", stream);
            dispatch.template operator()<true>(layer.gate_bpw);
        }
        {
            QProfScope p_silu("moe_silu_wht", stream);
            moe_prefill_silu_wht_inter_kernel<<<dim3(total_assign), dim3(128), 0, stream>>>(
                scratch.sorted_gate_out, scratch.sorted_up_out, scratch.sorted_tok_slot, scratch.topk_ids,
                layer.gate_svh, layer.up_svh, layer.down_suh, sorted_inter_rot);
        }
        {
            QProfScope p_dn("moe_routed_down", stream);
            dispatch.template operator()<false>(layer.down_bpw);
        }
    }

    {
    QProfScope p_red("moe_reduce", stream);
    moe_prefill_final_reduce_wht_kernel<<<dim3(16, M), dim3(32), 0, stream>>>(
        sorted_down_rot, scratch.inv_pos, scratch.topk_ids, scratch.topk_weights,
        layer.down_svh, scratch.shared_down_out, scratch.shared_gate, d_y);
    }

    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
