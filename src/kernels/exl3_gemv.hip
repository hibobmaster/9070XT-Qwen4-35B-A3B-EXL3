#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace qwen4 {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr int kMaxLdsXBytes = 32768;  // 32 KiB max staged x_rot in LDS (fits K<=4096, M<=4)
constexpr int kGemvCounterBanks = 64;
constexpr int kHcUpBanks = 16;
__device__ uint32_t g_gemv_sk_done[kGemvCounterBanks][64];
__device__ float    g_hc_up_pair[kHcUpBanks][2][4][2048];
__device__ uint32_t g_hc_up_done[kHcUpBanks][16];

__device__ __forceinline__ int gemv_ptr_bank(const void* p) {
    uintptr_t u = reinterpret_cast<uintptr_t>(p);
    return static_cast<int>(((u >> 12) ^ (u >> 18)) & (kGemvCounterBanks - 1));
}

__device__ __forceinline__ float2 gemv_load_l2_f2(const float* p) {
    uint64_t u = __hip_atomic_load(
        reinterpret_cast<uint64_t*>(const_cast<float*>(p)),
        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return *reinterpret_cast<const float2*>(&u);
}

// LDS-only workgroup barrier on gfx1201: avoids unnecessary global_inv (L1D flush)
// when synchronizing purely shared-memory (LDS) producer/consumer phases.
__device__ __forceinline__ void lds_barrier() {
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

// Zero-LDS Wave32 register-file butterfly helpers for gfx1201 (RDNA 4):
//   off=1,2: 1-cycle DPP quad_perm (0xB1, 0x4E)
//   off=4,8: 2-cycle v_permlane16_b32
//   off=16:  2-cycle v_permlanex16_b32
__device__ __forceinline__ float gemv_lane_xor1_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float gemv_lane_xor2_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float gemv_lane_xor4_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float gemv_lane_xor8_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false));
}
__device__ __forceinline__ float gemv_lane_xor16_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xFEDCBA98u, false, false));
}
__device__ __forceinline__ float gemv_quad_sum_f32(float v) {
    v += gemv_lane_xor1_f32(v);
    v += gemv_lane_xor2_f32(v);
    return v;
}

// Wave32 32-element Walsh-Hadamard butterfly on 4 floats per lane (= 128 elements total).
__device__ __forceinline__ void wht_32_f4(
    float& h0, float& h1, float& h2, float& h3, int lane_id)
{
    {
        float p0 = gemv_lane_xor1_f32(h0), p1 = gemv_lane_xor1_f32(h1);
        float p2 = gemv_lane_xor1_f32(h2), p3 = gemv_lane_xor1_f32(h3);
        float sign = (lane_id & 1) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = gemv_lane_xor2_f32(h0), p1 = gemv_lane_xor2_f32(h1);
        float p2 = gemv_lane_xor2_f32(h2), p3 = gemv_lane_xor2_f32(h3);
        float sign = (lane_id & 2) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = gemv_lane_xor4_f32(h0), p1 = gemv_lane_xor4_f32(h1);
        float p2 = gemv_lane_xor4_f32(h2), p3 = gemv_lane_xor4_f32(h3);
        float sign = (lane_id & 4) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = gemv_lane_xor8_f32(h0), p1 = gemv_lane_xor8_f32(h1);
        float p2 = gemv_lane_xor8_f32(h2), p3 = gemv_lane_xor8_f32(h3);
        float sign = (lane_id & 8) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
    {
        float p0 = gemv_lane_xor16_f32(h0), p1 = gemv_lane_xor16_f32(h1);
        float p2 = gemv_lane_xor16_f32(h2), p3 = gemv_lane_xor16_f32(h3);
        float sign = (lane_id & 16) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, p0); h1 = fmaf(sign, h1, p1); h2 = fmaf(sign, h2, p2); h3 = fmaf(sign, h3, p3);
    }
}

// 4-element + 32-element = 128-element normalized WHT across one Wave32.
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
    wht_32_f4(h0, h1, h2, h3, lane_id);
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

// ============================================================================
// 1. Standalone WHT-128 Kernel (with optional pre_scale / post_scale)
// ============================================================================
template <bool PRE_SCALE, bool POST_SCALE>
__global__ __launch_bounds__(256)
void wht_128_kernel(
    const __half* __restrict__ in,
    __half* __restrict__ out,
    const __half* __restrict__ pre_scale,
    const __half* __restrict__ post_scale,
    int M,
    int D)
{
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int chunk = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int chunks_per_row = D >> 7;
    if (chunk >= chunks_per_row) return;
    const int row = blockIdx.y;
    if (row >= M) return;

    const int base = row * D + (chunk << 7) + (lane_id << 2);
    const int scale_base = (chunk << 7) + (lane_id << 2);

    const __half2* in2 = reinterpret_cast<const __half2*>(in + base);
    __half2 x01 = in2[0];
    __half2 x23 = in2[1];

    if constexpr (PRE_SCALE) {
        const __half2* s2 = reinterpret_cast<const __half2*>(pre_scale + scale_base);
        x01 = __hmul2(x01, s2[0]);
        x23 = __hmul2(x23, s2[1]);
    }

    float v0 = __half2float(__low2half(x01));
    float v1 = __half2float(__high2half(x01));
    float v2 = __half2float(__low2half(x23));
    float v3 = __half2float(__high2half(x23));

    wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

    __half2 y01 = __floats2half2_rn(v0, v1);
    __half2 y23 = __floats2half2_rn(v2, v3);

    if constexpr (POST_SCALE) {
        const __half2* s2 = reinterpret_cast<const __half2*>(post_scale + scale_base);
        y01 = __hmul2(y01, s2[0]);
        y23 = __hmul2(y23, s2[1]);
    }

    __half2* out2 = reinterpret_cast<__half2*>(out + base);
    out2[0] = y01;
    out2[1] = y23;
}

// ============================================================================
// 2. EXL3 Reconstruct Kernel (for bit-exact parity testing)
// ============================================================================
template <int BITS, int CB>
__global__ __launch_bounds__(256)
void reconstruct_mcg_kernel(
    const uint16_t* __restrict__ trellis,
    __half* __restrict__ out,
    int K,
    int N)
{
    const int lane_id = threadIdx.x & 31;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int kb = blockIdx.y;
    const int nb = blockIdx.x * 8 + warp_id;
    const int tiles_n = N >> 4;
    if (nb >= tiles_n) return;

    const uint32_t* tile_ptr = reinterpret_cast<const uint32_t*>(
        trellis + (static_cast<size_t>(kb) * tiles_n + nb) * exl3_tile_u16(BITS));

    __half2 f00, f01, f10, f11;
    dq8_tile<BITS, CB>(tile_ptr, lane_id, f00, f01, f10, f11);

    const int r0 = kb * 16 + ((lane_id & 3) << 1);
    const int c0 = nb * 16 + (lane_id >> 2);

    out[static_cast<size_t>(r0 + 0) * N + c0]     = __low2half(f00);
    out[static_cast<size_t>(r0 + 1) * N + c0]     = __high2half(f00);
    out[static_cast<size_t>(r0 + 8) * N + c0]     = __low2half(f01);
    out[static_cast<size_t>(r0 + 9) * N + c0]     = __high2half(f01);
    out[static_cast<size_t>(r0 + 0) * N + c0 + 8] = __low2half(f10);
    out[static_cast<size_t>(r0 + 1) * N + c0 + 8] = __high2half(f10);
    out[static_cast<size_t>(r0 + 8) * N + c0 + 8] = __low2half(f11);
    out[static_cast<size_t>(r0 + 9) * N + c0 + 8] = __high2half(f11);
}

// ============================================================================
// Helpers: Stage X (optionally fused with suh + WHT-128) into bank-conflict-free LDS
// Layout in LDS: uint2 s_x_u2[tiles_k_slice][4][M_BATCH]
//   s_x_u2[(t * 4 + r_pair) * M_BATCH + m] = { x_rot[m, t*16 + r_pair*2 + 0..1],
//                                              x_rot[m, t*16 + r_pair*2 + 8..9] }
// ============================================================================
template <int M_BATCH, int NUM_WARPS, bool FUSE_IN_WHT>
__device__ __forceinline__ void stage_x_to_lds(
    uint32_t* __restrict__ s_x_u32,
    const __half* __restrict__ x_in,
    const __half* __restrict__ suh,
    int K,
    int chunk_begin,
    int chunks_slice,
    int warp_id,
    int lane_id)
{
    const int half_idx = (lane_id >> 1) & 1;
    const int r_pair0  = (lane_id & 1) << 1;
    const int r_pair1  = r_pair0 + 1;
    const int local_t  = lane_id >> 2;  // 0..7 within 128-element chunk
    const int total_tasks = chunks_slice * M_BATCH;

    for (int task = warp_id; task < total_tasks; task += NUM_WARPS) {
        int c, m;
        if constexpr (M_BATCH == 1) {
            c = task;
            m = 0;
        } else if constexpr (M_BATCH == 2) {
            c = task >> 1;
            m = task & 1;
        } else if constexpr (M_BATCH == 4) {
            c = task >> 2;
            m = task & 3;
        } else {
            c = task / M_BATCH;
            m = task - c * M_BATCH;
        }

        const int global_k = ((chunk_begin + c) << 7) + (lane_id << 2);
        const __half2* in2 = reinterpret_cast<const __half2*>(
            x_in + static_cast<size_t>(m) * K + global_k);
        __half2 y01 = in2[0];
        __half2 y23 = in2[1];

        if constexpr (FUSE_IN_WHT) {
            if (suh != nullptr) {
                const __half2* s2 = reinterpret_cast<const __half2*>(suh + global_k);
                y01 = __hmul2(y01, s2[0]);
                y23 = __hmul2(y23, s2[1]);
            }
            float v0 = __half2float(__low2half(y01));
            float v1 = __half2float(__high2half(y01));
            float v2 = __half2float(__low2half(y23));
            float v3 = __half2float(__high2half(y23));
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            y01 = __floats2half2_rn(v0, v1);
            y23 = __floats2half2_rn(v2, v3);
        }

        const int t = (c << 3) + local_t;
        const int base0 = ((t * 4 + r_pair0) * M_BATCH + m) * 2 + half_idx;
        const int base1 = ((t * 4 + r_pair1) * M_BATCH + m) * 2 + half_idx;
        s_x_u32[base0] = *reinterpret_cast<const uint32_t*>(&y01);
        s_x_u32[base1] = *reinterpret_cast<const uint32_t*>(&y23);
    }
}

template <int M_BATCH>
__device__ __forceinline__ void fma_tile_lds(
    const uint2* __restrict__ s_x_u2,
    int t_local,
    int r_pair,
    __half2 f00, __half2 f01,
    __half2 f10, __half2 f11,
    float acc_lo[M_BATCH],
    float acc_hi[M_BATCH])
{
    const uint2* xp = s_x_u2 + (t_local * 4 + r_pair) * M_BATCH;
    if constexpr (M_BATCH == 1) {
        const uint2 p0 = xp[0];
        const __half2 x0 = *reinterpret_cast<const __half2*>(&p0.x);
        const __half2 x1 = *reinterpret_cast<const __half2*>(&p0.y);
        acc_lo[0] = fdot2_h2(x0, f00, acc_lo[0]);
        acc_lo[0] = fdot2_h2(x1, f01, acc_lo[0]);
        acc_hi[0] = fdot2_h2(x0, f10, acc_hi[0]);
        acc_hi[0] = fdot2_h2(x1, f11, acc_hi[0]);
    } else if constexpr (M_BATCH == 2) {
        const uint4 q0 = *reinterpret_cast<const uint4*>(xp);
        const __half2 x00 = *reinterpret_cast<const __half2*>(&q0.x);
        const __half2 x01 = *reinterpret_cast<const __half2*>(&q0.y);
        const __half2 x10 = *reinterpret_cast<const __half2*>(&q0.z);
        const __half2 x11 = *reinterpret_cast<const __half2*>(&q0.w);
        acc_lo[0] = fdot2_h2(x00, f00, acc_lo[0]);
        acc_lo[0] = fdot2_h2(x01, f01, acc_lo[0]);
        acc_hi[0] = fdot2_h2(x00, f10, acc_hi[0]);
        acc_hi[0] = fdot2_h2(x01, f11, acc_hi[0]);
        acc_lo[1] = fdot2_h2(x10, f00, acc_lo[1]);
        acc_lo[1] = fdot2_h2(x11, f01, acc_lo[1]);
        acc_hi[1] = fdot2_h2(x10, f10, acc_hi[1]);
        acc_hi[1] = fdot2_h2(x11, f11, acc_hi[1]);
    } else if constexpr (M_BATCH == 4) {
        const uint4 q0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 q1 = *reinterpret_cast<const uint4*>(xp + 2);
        const __half2 x00 = *reinterpret_cast<const __half2*>(&q0.x);
        const __half2 x01 = *reinterpret_cast<const __half2*>(&q0.y);
        const __half2 x10 = *reinterpret_cast<const __half2*>(&q0.z);
        const __half2 x11 = *reinterpret_cast<const __half2*>(&q0.w);
        const __half2 x20 = *reinterpret_cast<const __half2*>(&q1.x);
        const __half2 x21 = *reinterpret_cast<const __half2*>(&q1.y);
        const __half2 x30 = *reinterpret_cast<const __half2*>(&q1.z);
        const __half2 x31 = *reinterpret_cast<const __half2*>(&q1.w);
        // Group by weight operand so all 4 rows dual-issue via v_dual_dot2acc_f32_f16
        // with zero back-to-back accumulator RAW stalls.
        acc_lo[0] = fdot2_h2(x00, f00, acc_lo[0]);
        acc_lo[1] = fdot2_h2(x10, f00, acc_lo[1]);
        acc_lo[2] = fdot2_h2(x20, f00, acc_lo[2]);
        acc_lo[3] = fdot2_h2(x30, f00, acc_lo[3]);
        acc_hi[0] = fdot2_h2(x00, f10, acc_hi[0]);
        acc_hi[1] = fdot2_h2(x10, f10, acc_hi[1]);
        acc_hi[2] = fdot2_h2(x20, f10, acc_hi[2]);
        acc_hi[3] = fdot2_h2(x30, f10, acc_hi[3]);
        acc_lo[0] = fdot2_h2(x01, f01, acc_lo[0]);
        acc_lo[1] = fdot2_h2(x11, f01, acc_lo[1]);
        acc_lo[2] = fdot2_h2(x21, f01, acc_lo[2]);
        acc_lo[3] = fdot2_h2(x31, f01, acc_lo[3]);
        acc_hi[0] = fdot2_h2(x01, f11, acc_hi[0]);
        acc_hi[1] = fdot2_h2(x11, f11, acc_hi[1]);
        acc_hi[2] = fdot2_h2(x21, f11, acc_hi[2]);
        acc_hi[3] = fdot2_h2(x31, f11, acc_hi[3]);
    } else {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint2 pm = xp[m];
            const __half2 x0 = *reinterpret_cast<const __half2*>(&pm.x);
            const __half2 x1 = *reinterpret_cast<const __half2*>(&pm.y);
            acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]);
            acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
            acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]);
            acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
        }
    }
}

template <int M_BATCH>
__device__ __forceinline__ void fma_tile_global(
    const __half* __restrict__ x_rot,
    int K,
    int k_base,
    __half2 f00, __half2 f01,
    __half2 f10, __half2 f11,
    float acc_lo[M_BATCH],
    float acc_hi[M_BATCH])
{
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const __half* xm = x_rot + static_cast<size_t>(m) * K + k_base;
        const __half2 x0 = *reinterpret_cast<const __half2*>(xm);
        const __half2 x1 = *reinterpret_cast<const __half2*>(xm + 8);
        acc_lo[m] = fdot2_h2(x0, f00, acc_lo[m]);
        acc_lo[m] = fdot2_h2(x1, f01, acc_lo[m]);
        acc_hi[m] = fdot2_h2(x0, f10, acc_hi[m]);
        acc_hi[m] = fdot2_h2(x1, f11, acc_hi[m]);
    }
}

// ============================================================================
// 3. RDNA 4 (gfx1201) Wave32 Single-Launch EXL3 GEMV Kernel
//    - 1 Workgroup = (8 * K_WARPS) Wave32s covering 8 N-tiles = 128 output cols.
//    - Supports persistent grid-stride loop over N-blocks (gridDim.x < n_blocks)
//      so large N (e.g., lm_head 248K) computes suh + WHT-128 into LDS ONCE per
//      persistent WG and reuses s_x_rot across all assigned N-blocks!
//    - SGPR wave-uniform trellis base pointer + software-pipelined prefetching.
// ============================================================================
template <int BITS, int CB, int M_BATCH, int K_WARPS, bool STAGE_X_LDS, bool FUSE_IN_WHT, bool FUSE_OUT_WHT,
          bool PERSISTENT = false, bool FUSE_ARGMAX = false, bool INDEXED = false>
__global__ __launch_bounds__(256 * K_WARPS)
void exl3_gemv_single_split_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_in,    // [M_BATCH, K] (raw x if FUSE_IN_WHT, else x_rot)
    const __half* __restrict__ suh,     // [K] if FUSE_IN_WHT
    __half* __restrict__ y_out,         // [M_BATCH, N] (nullable when FUSE_ARGMAX)
    const __half* __restrict__ svh,     // [N] if FUSE_OUT_WHT
    int K,
    int N,
    float* __restrict__ block_vals = nullptr,
    int32_t* __restrict__ block_ids = nullptr,
    const int32_t* __restrict__ selected = nullptr)
{
    extern __shared__ uint32_t smem[];

    constexpr int kTileU32 = exl3_tile_u32(BITS);
    constexpr int kNumWarps = 8 * K_WARPS;

    const int lane_id = threadIdx.x & 31;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int n_warp  = warp_id & 7;
    const int k_warp  = warp_id >> 3;

    const int tiles_k  = K >> 4;
    const int tiles_n  = N >> 4;
    const int n_blocks = INDEXED ? static_cast<int>(gridDim.x) : (N >> 7);

    if constexpr (STAGE_X_LDS) {
        stage_x_to_lds<M_BATCH, kNumWarps, FUSE_IN_WHT>(
            smem, x_in, suh, K, 0, K >> 7, warp_id, lane_id);
        lds_barrier();
    }

    const int kb_begin = (K_WARPS == 1) ? 0 : ((tiles_k * k_warp) / K_WARPS);
    const int kb_end   = (K_WARPS == 1) ? tiles_k : ((tiles_k * (k_warp + 1)) / K_WARPS);

    const int r_pair    = lane_id & 3;
    const int r_in_tile = r_pair << 1;
    const int c_in_tile = lane_id >> 2;

    const uint2* s_x_u2 = reinterpret_cast<const uint2*>(smem);
    // When persistent, place s_red after s_x_u2 so s_x_u2 stays intact across N-blocks.
    // When single-block, overlap s_red at smem[0] to minimize LDS footprint.
    const size_t x_lds_u32 = STAGE_X_LDS
        ? (static_cast<size_t>(M_BATCH) * (K >> 1))
        : 0;
    float* s_red = reinterpret_cast<float*>(smem + (PERSISTENT ? x_lds_u32 : 0));

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const uint32_t* kb_base_ptr = trellis_u32 + static_cast<size_t>(kb_begin) * k_stride_u32;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    const int blk_step = PERSISTENT ? static_cast<int>(gridDim.x) : n_blocks;
    int iter = 0;
    for (int blk = static_cast<int>(blockIdx.x); blk < n_blocks; blk += blk_step, ++iter) {
        const int nb_base = (INDEXED ? selected[blk] : blk) << 3;
        const int nb      = nb_base + n_warp;

        float acc_lo[M_BATCH];
        float acc_hi[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc_lo[m] = 0.0f;
            acc_hi[m] = 0.0f;
        }

        const uint32_t* tile_ptr = kb_base_ptr + static_cast<size_t>(nb) * kTileU32;

        if constexpr (PERSISTENT) {
            // Direct 4-tile unroll gives clean s_clause batching at <=78 VGPRs (16 waves/SIMD).
            #pragma unroll 4
            for (int kb = kb_begin; kb < kb_end; ++kb) {
                __half2 f00, f01, f10, f11;
                dq8_tile<BITS, CB>(tile_ptr, lane_id, f00, f01, f10, f11);
                tile_ptr += k_stride_u32;

                if constexpr (STAGE_X_LDS) {
                    fma_tile_lds<M_BATCH>(s_x_u2, kb, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
                } else {
                    fma_tile_global<M_BATCH>(x_in, K, (kb << 4) + r_in_tile, f00, f01, f10, f11, acc_lo, acc_hi);
                }
            }
        } else {
            if (kb_begin < kb_end) {
                TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(tile_ptr, lane_id);
                tile_ptr += k_stride_u32;

                #pragma unroll 2
                for (int kb = kb_begin; kb < kb_end - 1; ++kb) {
                    TrellisRaw<BITS> raw_nxt = load_trellis_raw<BITS>(tile_ptr, lane_id);
                    tile_ptr += k_stride_u32;

                    __half2 f00, f01, f10, f11;
                    decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);

                    if constexpr (STAGE_X_LDS) {
                        fma_tile_lds<M_BATCH>(s_x_u2, kb, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
                    } else {
                        fma_tile_global<M_BATCH>(x_in, K, (kb << 4) + r_in_tile, f00, f01, f10, f11, acc_lo, acc_hi);
                    }
                    raw_cur = raw_nxt;
                }

                {
                    __half2 f00, f01, f10, f11;
                    decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
                    const int kb = kb_end - 1;
                    if constexpr (STAGE_X_LDS) {
                        fma_tile_lds<M_BATCH>(s_x_u2, kb, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
                    } else {
                        fma_tile_global<M_BATCH>(x_in, K, (kb << 4) + r_in_tile, f00, f01, f10, f11, acc_lo, acc_hi);
                    }
                }
            }
        }

        // 4-lane reduction across the 16 K rows inside each column group.
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc_lo[m] = gemv_quad_sum_f32(acc_lo[m]);
            acc_hi[m] = gemv_quad_sum_f32(acc_hi[m]);
        }

        if constexpr (K_WARPS == 1 && !FUSE_OUT_WHT) {
            if (r_pair == 0) {
                const int col = nb * 16 + c_in_tile;
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    y_out[static_cast<size_t>(m) * N + col]     = __float2half_rn(acc_lo[m]);
                    y_out[static_cast<size_t>(m) * N + col + 8] = __float2half_rn(acc_hi[m]);
                }
            }
        } else {
            float* s_red_cur = PERSISTENT
                ? (s_red + (iter & 1) * (K_WARPS * M_BATCH * 128))
                : s_red;
            if constexpr (STAGE_X_LDS && !PERSISTENT) {
                lds_barrier();
            }
            if (r_pair == 0) {
                const int local_col = n_warp * 16 + c_in_tile;
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    float* dst = s_red_cur + (k_warp * M_BATCH + m) * 128 + local_col;
                    dst[0] = acc_lo[m];
                    dst[8] = acc_hi[m];
                }
            }
            lds_barrier();

            if (warp_id < M_BATCH) {
                const int m = warp_id;
                const int c4 = lane_id << 2;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                #pragma unroll
                for (int kw = 0; kw < K_WARPS; ++kw) {
                    const float4 p = *reinterpret_cast<const float4*>(
                        s_red_cur + (kw * M_BATCH + m) * 128 + c4);
                    v0 += p.x;
                    v1 += p.y;
                    v2 += p.z;
                    v3 += p.w;
                }

                const int global_col = nb_base * 16 + c4;
                __half2 y01, y23;
                if constexpr (FUSE_OUT_WHT) {
                    wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
                    const uint2 svh_u2 = *reinterpret_cast<const uint2*>(svh + global_col);
                    const __half2 s01 = *reinterpret_cast<const __half2*>(&svh_u2.x);
                    const __half2 s23 = *reinterpret_cast<const __half2*>(&svh_u2.y);
                    y01 = __hmul2(__floats2half2_rn(v0, v1), s01);
                    y23 = __hmul2(__floats2half2_rn(v2, v3), s23);
                } else {
                    y01 = __floats2half2_rn(v0, v1);
                    y23 = __floats2half2_rn(v2, v3);
                }
                if constexpr (!FUSE_ARGMAX) {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&y01);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&y23);
                    const uint64_t packed64 = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
                    uint64_t* dst64 = reinterpret_cast<uint64_t*>(
                        y_out + static_cast<size_t>(m) * N + global_col);
                    if constexpr (PERSISTENT) {
                        __builtin_nontemporal_store(packed64, dst64);
                    } else {
                        *dst64 = packed64;
                    }
                } else {
                    if (y_out != nullptr) {
                        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&y01);
                        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&y23);
                        const uint64_t packed64 = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
                        uint64_t* dst64 = reinterpret_cast<uint64_t*>(
                            y_out + static_cast<size_t>(m) * N + global_col);
                        __builtin_nontemporal_store(packed64, dst64);
                    }
                    const float2 f01 = __half22float2(y01);
                    const float2 f23 = __half22float2(y23);
                    auto upd = [&](float v, int32_t idx) {
                        if (v > best_v || (v == best_v && idx < best_i)) {
                            best_v = v;
                            best_i = idx;
                        }
                    };
                    upd(f01.x, global_col + 0);
                    upd(f01.y, global_col + 1);
                    upd(f23.x, global_col + 2);
                    upd(f23.y, global_col + 3);
                }
            }
        }
    }

    if constexpr (FUSE_ARGMAX) {
        if (warp_id < M_BATCH) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 32);
                const int32_t oi = __shfl_xor(best_i, off, 32);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane_id == 0) {
                block_vals[static_cast<size_t>(warp_id) * gridDim.x + blockIdx.x] = best_v;
                block_ids[static_cast<size_t>(warp_id) * gridDim.x + blockIdx.x]  = best_i;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void exl3_argmax_stage2_kernel(
    const float* __restrict__ block_vals_batch,
    const int32_t* __restrict__ block_ids_batch,
    int num_blocks,
    int32_t* __restrict__ out_tokens)
{
    const int m = blockIdx.x;
    const float* block_vals = block_vals_batch + static_cast<size_t>(m) * num_blocks;
    const int32_t* block_ids = block_ids_batch + static_cast<size_t>(m) * num_blocks;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = (tid < num_blocks) ? block_vals[tid] : -FLT_MAX;
    int32_t best_i = (tid < num_blocks) ? block_ids[tid] : 0;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    lds_barrier();

    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        best_i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_tokens[m] = best_i;
    }
}

// ============================================================================
// 4. Split-K EXL3 GEMV with fused input and output WHT.
//    The final workgroup normally reduces the partials. On larger verifier
//    batches, a second dispatch avoids the completion counter and fence.
// ============================================================================
// Use the same accumulation order in the final workgroup and in a separate reduction dispatch.
template <int M_BATCH, int K_WARPS, bool FUSE_OUT_WHT, bool INLINE_REDUCE>
__device__ __forceinline__ void splitk_reduce(
    const float* partial_out, __half* y_out, const __half* svh, int N, int k_splits)
{
    extern __shared__ uint32_t smem[];
    const int lane_id = threadIdx.x & 31;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    auto load_pair = [](const float* p) {
        if constexpr (INLINE_REDUCE) return gemv_load_l2_f2(p);
        return *reinterpret_cast<const float2*>(p);
    };
    if constexpr (K_WARPS >= 4) {
        // Parallel 4-warp-per-token L2 reduction (4 * M_BATCH <= 16 warps <= 32 warps):
        // Cuts 16-split L2 latency by 4x using only 4 * M_BATCH * 128 floats in smem!
        float* s_l2 = reinterpret_cast<float*>(smem);
        if (warp_id < 4 * M_BATCH) {
            const int m = warp_id >> 2;
            const int g = warp_id & 3;
            const int c4 = lane_id << 2;
            const int col = (blockIdx.x << 7) + c4;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            const float* base = partial_out + static_cast<size_t>(m) * k_splits * N + col;
            for (int s = g; s < k_splits; s += 4) {
                const float* sp = base + static_cast<size_t>(s) * N;
                const float2 p01 = load_pair(sp);
                const float2 p23 = load_pair(sp + 2);
                v0 += p01.x; v1 += p01.y; v2 += p23.x; v3 += p23.y;
            }
            *reinterpret_cast<float4*>(s_l2 + (g * M_BATCH + m) * 128 + c4) =
                make_float4(v0, v1, v2, v3);
        }
        lds_barrier();
        if (warp_id < M_BATCH) {
            const int m = warp_id;
            const int c4 = lane_id << 2;
            const int col = (blockIdx.x << 7) + c4;
            const float4 q0 = *reinterpret_cast<const float4*>(s_l2 + (0 * M_BATCH + m) * 128 + c4);
            const float4 q1 = *reinterpret_cast<const float4*>(s_l2 + (1 * M_BATCH + m) * 128 + c4);
            const float4 q2 = *reinterpret_cast<const float4*>(s_l2 + (2 * M_BATCH + m) * 128 + c4);
            const float4 q3 = *reinterpret_cast<const float4*>(s_l2 + (3 * M_BATCH + m) * 128 + c4);
            float v0 = (q0.x + q1.x) + (q2.x + q3.x);
            float v1 = (q0.y + q1.y) + (q2.y + q3.y);
            float v2 = (q0.z + q1.z) + (q2.z + q3.z);
            float v3 = (q0.w + q1.w) + (q2.w + q3.w);

            __half2* dst2 = reinterpret_cast<__half2*>(y_out + static_cast<size_t>(m) * N + col);
            if constexpr (FUSE_OUT_WHT) {
                wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
                const __half2* svh2 = reinterpret_cast<const __half2*>(svh + col);
                dst2[0] = __hmul2(__floats2half2_rn(v0, v1), svh2[0]);
                dst2[1] = __hmul2(__floats2half2_rn(v2, v3), svh2[1]);
            } else {
                dst2[0] = __floats2half2_rn(v0, v1);
                dst2[1] = __floats2half2_rn(v2, v3);
            }
        }
    } else if (warp_id < M_BATCH) {
        const int m = warp_id;
        const int col = (blockIdx.x << 7) + (lane_id << 2);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const float* base = partial_out + static_cast<size_t>(m) * k_splits * N + col;
        for (int s = 0; s < k_splits; ++s) {
            const float* sp = base + static_cast<size_t>(s) * N;
            const float2 p01 = load_pair(sp);
            const float2 p23 = load_pair(sp + 2);
            v0 += p01.x;
            v1 += p01.y;
            v2 += p23.x;
            v3 += p23.y;
        }

        __half2* dst2 = reinterpret_cast<__half2*>(y_out + static_cast<size_t>(m) * N + col);
        if constexpr (FUSE_OUT_WHT) {
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
            const __half2* svh2 = reinterpret_cast<const __half2*>(svh + col);
            dst2[0] = __hmul2(__floats2half2_rn(v0, v1), svh2[0]);
            dst2[1] = __hmul2(__floats2half2_rn(v2, v3), svh2[1]);
        } else {
            dst2[0] = __floats2half2_rn(v0, v1);
            dst2[1] = __floats2half2_rn(v2, v3);
        }
    }
}

template <int M_BATCH, int K_WARPS>
__global__ void splitk_reduce_kernel(
    const float* partial_out, __half* y_out, const __half* svh, int N, int k_splits)
{
    splitk_reduce<M_BATCH, K_WARPS, true, false>(partial_out, y_out, svh, N, k_splits);
}

template <int BITS, int CB, int M_BATCH, int K_WARPS, bool STAGE_X_LDS, bool FUSE_IN_WHT, bool FUSE_OUT_WHT, bool INLINE_REDUCE = true>
__global__ __launch_bounds__(256 * K_WARPS)
void exl3_gemv_splitk_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_in,    // [M_BATCH, K]
    const __half* __restrict__ suh,     // [K] if FUSE_IN_WHT
    float* __restrict__ partial_out,    // [M_BATCH, k_splits, N]
    __half* __restrict__ y_out,         // [M_BATCH, N]
    const __half* __restrict__ svh,     // [N] if FUSE_OUT_WHT
    int K,
    int N,
    int k_splits)
{
    extern __shared__ uint32_t smem[];

    constexpr int kTileU32 = exl3_tile_u32(BITS);
    constexpr int kNumWarps = 8 * K_WARPS;
    const int lane_id = threadIdx.x & 31;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int n_warp  = warp_id & 7;
    const int k_warp  = warp_id >> 3;
    const int nb      = (blockIdx.x << 3) + n_warp;
    const int split_id = blockIdx.y;
    const int tiles_n = N >> 4;
    const int chunks_k = K >> 7;

    // Align splits to 128-element WHT chunks so each split computes only its own WHT slice.
    const int chunk_begin = (chunks_k * split_id) / k_splits;
    const int chunk_end   = (chunks_k * (split_id + 1)) / k_splits;
    const int chunks_slice = chunk_end - chunk_begin;

    if constexpr (STAGE_X_LDS) {
        stage_x_to_lds<M_BATCH, kNumWarps, FUSE_IN_WHT>(
            smem, x_in, suh, K, chunk_begin, chunks_slice, warp_id, lane_id);
        lds_barrier();
    }

    const int split_kb_begin = chunk_begin << 3;
    const int split_tiles_k  = chunks_slice << 3;
    const int local_kb_begin = (K_WARPS == 1) ? 0 : ((split_tiles_k * k_warp) / K_WARPS);
    const int local_kb_end   = (K_WARPS == 1) ? split_tiles_k : ((split_tiles_k * (k_warp + 1)) / K_WARPS);
    const int kb_begin       = split_kb_begin + local_kb_begin;
    const int kb_end         = split_kb_begin + local_kb_end;

    const int r_pair    = lane_id & 3;
    const int r_in_tile = r_pair << 1;
    const int c_in_tile = lane_id >> 2;

    float acc_lo[M_BATCH];
    float acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    const uint2* s_x_u2 = reinterpret_cast<const uint2*>(smem);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const uint32_t* tile_ptr =
        trellis_u32 + (static_cast<size_t>(kb_begin) * tiles_n + nb) * kTileU32;

    if constexpr (M_BATCH <= 2) {
        #pragma unroll 4
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            __half2 f00, f01, f10, f11;
            dq8_tile<BITS, CB>(tile_ptr, lane_id, f00, f01, f10, f11);
            tile_ptr += k_stride_u32;

            if constexpr (STAGE_X_LDS) {
                fma_tile_lds<M_BATCH>(s_x_u2, kb - split_kb_begin, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
            } else {
                fma_tile_global<M_BATCH>(x_in, K, (kb << 4) + r_in_tile, f00, f01, f10, f11, acc_lo, acc_hi);
            }
        }
    } else {
        #pragma unroll 2
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            __half2 f00, f01, f10, f11;
            dq8_tile<BITS, CB>(tile_ptr, lane_id, f00, f01, f10, f11);
            tile_ptr += k_stride_u32;

            if constexpr (STAGE_X_LDS) {
                fma_tile_lds<M_BATCH>(s_x_u2, kb - split_kb_begin, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
            } else {
                fma_tile_global<M_BATCH>(x_in, K, (kb << 4) + r_in_tile, f00, f01, f10, f11, acc_lo, acc_hi);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = gemv_quad_sum_f32(acc_lo[m]);
        acc_hi[m] = gemv_quad_sum_f32(acc_hi[m]);
    }

    if constexpr (K_WARPS == 1) {
        if (r_pair == 0) {
            const int col = nb * 16 + c_in_tile;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float* dst = partial_out + (static_cast<size_t>(m) * k_splits + split_id) * N + col;
                dst[0] = acc_lo[m];
                dst[8] = acc_hi[m];
            }
        }
    } else {
        // Reduce K_WARPS intra-block halves in LDS (overlapping smem[0] after x_rot reads complete!)
        if constexpr (STAGE_X_LDS) {
            lds_barrier();
        }
        float* s_kred = reinterpret_cast<float*>(smem);
        if (r_pair == 0 && k_warp > 0) {
            const int lcol = n_warp * 16 + c_in_tile;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float* dst = s_kred + ((k_warp - 1) * M_BATCH + m) * 128 + lcol;
                dst[0] = acc_lo[m];
                dst[8] = acc_hi[m];
            }
        }
        lds_barrier();
        if (r_pair == 0 && k_warp == 0) {
            const int lcol = n_warp * 16 + c_in_tile;
            const int col  = nb * 16 + c_in_tile;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float lo = acc_lo[m];
                float hi = acc_hi[m];
                #pragma unroll
                for (int kw = 1; kw < K_WARPS; ++kw) {
                    const float* src = s_kred + ((kw - 1) * M_BATCH + m) * 128 + lcol;
                    lo += src[0];
                    hi += src[8];
                }
                float* dst = partial_out + (static_cast<size_t>(m) * k_splits + split_id) * N + col;
                dst[0] = lo;
                dst[8] = hi;
            }
        }
    }

    if constexpr (!INLINE_REDUCE) return;

    // Inline self-resetting L2 completion counter: last WG for this 128-col chunk reduces & runs WHT!
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        const int bank = gemv_ptr_bank(partial_out);
        const uint32_t done = __hip_atomic_fetch_add(
            &g_gemv_sk_done[bank][blockIdx.x], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == static_cast<uint32_t>(k_splits)) {
            __hip_atomic_store(&g_gemv_sk_done[bank][blockIdx.x], 0u,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    lds_barrier();

    if (s_is_last) {
        splitk_reduce<M_BATCH, K_WARPS, FUSE_OUT_WHT, true>(partial_out, y_out, svh, N, k_splits);
    }
}

// ============================================================================
// 5. Fused Qwen4 Hyper-Connection Up-Proj + Scaled SiLU + Gated Stream Mix
//    (K = 256, N = 8192 = 4 * 2048, M in [1..4])
//    - Grid: dim3(16, 2) = 32 WGs -> fills 100% of all 32 RX 9070 XT WGPs!
//    - Each WG computes 2 HC streams in 1 single pass (zero pass loop, low VGPRs)
//      and merges its 2-stream partial with its twin WG in L2 via self-resetting counter.
// ============================================================================
template <int BITS, int CB, int M_BATCH>
__global__ __launch_bounds__(512)
void exl3_hc_up_silu_gated_mix_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ suh,           // [256]
    const __half* __restrict__ svh,           // [8192]
    const __half* __restrict__ hc_mid,        // [M_BATCH, 256]
    const __half* __restrict__ hc_normed,     // [M_BATCH, 4, 2048]
    __half* __restrict__ x_norm_out,          // [M_BATCH, 2048]
    float inv_hc_count)
{
    constexpr int K = 256;
    constexpr int D = 2048;
    constexpr int N = 4 * D;                  // 8192
    constexpr int tiles_k = K >> 4;           // 16
    constexpr int tiles_n = N >> 4;           // 512
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    constexpr float kLog2E = 1.44269504088896340736f;

    const int blk   = blockIdx.x;             // 0..15 (owns cols blk*128 .. blk*128 + 127)
    const int pair_id = blockIdx.y;           // 0 -> streams {0,1}, 1 -> streams {2,3}
    const int tid = threadIdx.x;              // 0..511
    const int warp_id = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..15
    const int lane_id = tid & 31;             // 0..31
    const int sub_c = warp_id >> 3;           // 0 or 1
    const int n_warp = warp_id & 7;           // 0..7

    __shared__ uint32_t s_x_u32[tiles_k * 4 * M_BATCH * 2];
    __shared__ float s_red[2][M_BATCH][128];

    // 1. Stage silu(hc_mid * inv_hc_count) * suh -> WHT_128 into s_x_u32
    const int half_idx = (lane_id >> 1) & 1;
    const int r_pair0  = (lane_id & 1) << 1;
    const int r_pair1  = r_pair0 + 1;
    const int local_t  = lane_id >> 2;
    constexpr int total_tasks = 2 * M_BATCH;  // 2 chunks of 128 per token
    if (warp_id < total_tasks) {
        const int c = warp_id / M_BATCH;
        const int m = warp_id - c * M_BATCH;
        const int global_k = (c << 7) + (lane_id << 2);
        const __half2* in2 = reinterpret_cast<const __half2*>(hc_mid + static_cast<size_t>(m) * K + global_k);
        const __half2* s2  = reinterpret_cast<const __half2*>(suh + global_k);
        const float2 f01 = __half22float2(in2[0]);
        const float2 f23 = __half22float2(in2[1]);
        auto silu_s = [&](float x) {
            float xs = x * inv_hc_count;
            return xs / (1.0f + exp2f(-xs * kLog2E));
        };
        __half2 y01 = __hmul2(__floats2half2_rn(silu_s(f01.x), silu_s(f01.y)), s2[0]);
        __half2 y23 = __hmul2(__floats2half2_rn(silu_s(f23.x), silu_s(f23.y)), s2[1]);
        float v0 = __half2float(__low2half(y01));
        float v1 = __half2float(__high2half(y01));
        float v2 = __half2float(__low2half(y23));
        float v3 = __half2float(__high2half(y23));
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        y01 = __floats2half2_rn(v0, v1);
        y23 = __floats2half2_rn(v2, v3);

        const int t = (c << 3) + local_t;
        const int base0 = ((t * 4 + r_pair0) * M_BATCH + m) * 2 + half_idx;
        const int base1 = ((t * 4 + r_pair1) * M_BATCH + m) * 2 + half_idx;
        s_x_u32[base0] = *reinterpret_cast<const uint32_t*>(&y01);
        s_x_u32[base1] = *reinterpret_cast<const uint32_t*>(&y23);
    }
    lds_barrier();

    const uint2* s_x_u2 = reinterpret_cast<const uint2*>(s_x_u32);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    constexpr size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int r_pair = lane_id & 3;
    const int c_in_tile = lane_id >> 2;

    // 2. Compute 2 HC stream slices in 1 single pass (bounded unroll keeps VGPRs low!)
    const int stream_c = pair_id * 2 + sub_c;  // 0..3
    const int nb = stream_c * 128 + blk * 8 + n_warp;
    const uint32_t* tile_ptr = trellis_u32 + static_cast<size_t>(nb) * kTileU32;

    float acc_lo[M_BATCH];
    float acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(tile_ptr, lane_id);
    tile_ptr += k_stride_u32;
    #pragma unroll 4
    for (int kb = 0; kb < tiles_k - 1; ++kb) {
        TrellisRaw<BITS> raw_nxt = load_trellis_raw<BITS>(tile_ptr, lane_id);
        tile_ptr += k_stride_u32;
        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
        raw_cur = raw_nxt;
        fma_tile_lds<M_BATCH>(s_x_u2, kb, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
    }
    {
        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
        fma_tile_lds<M_BATCH>(s_x_u2, tiles_k - 1, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = gemv_quad_sum_f32(acc_lo[m]);
        acc_hi[m] = gemv_quad_sum_f32(acc_hi[m]);
    }

    if (r_pair == 0) {
        const int local_col = n_warp * 16 + c_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            s_red[sub_c][m][local_col]     = acc_lo[m];
            s_red[sub_c][m][local_col + 8] = acc_hi[m];
        }
    }
    lds_barrier();

    // 3. Output WHT_128 * svh + sigmoid(logit) * hc_normed across 2 * M_BATCH warps (<= 8 warps)
    if (warp_id < 2 * M_BATCH) {
        const int m = warp_id >> 1;
        const int sc = warp_id & 1;
        const int c = pair_id * 2 + sc;
        const int c4 = lane_id << 2;
        const int col_d = (blk << 7) + c4;
        const int col_n = c * D + col_d;

        const float4 p = *reinterpret_cast<const float4*>(&s_red[sc][m][c4]);
        float v0 = p.x, v1 = p.y, v2 = p.z, v3 = p.w;
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

        const __half2* svh2 = reinterpret_cast<const __half2*>(svh + col_n);
        const __half2 l01 = __hmul2(__floats2half2_rn(v0, v1), svh2[0]);
        const __half2 l23 = __hmul2(__floats2half2_rn(v2, v3), svh2[1]);
        const float2 lf01 = __half22float2(l01);
        const float2 lf23 = __half22float2(l23);

        const __half2* hn2 = reinterpret_cast<const __half2*>(
            hc_normed + (static_cast<size_t>(m) * 4 + c) * D + col_d);
        const float2 hf01 = __half22float2(hn2[0]);
        const float2 hf23 = __half22float2(hn2[1]);

        auto sig = [](float x) { return 1.0f / (1.0f + exp2f(-x * kLog2E)); };
        s_red[sc][m][c4 + 0] = sig(lf01.x) * hf01.x;
        s_red[sc][m][c4 + 1] = sig(lf01.y) * hf01.y;
        s_red[sc][m][c4 + 2] = sig(lf23.x) * hf23.x;
        s_red[sc][m][c4 + 3] = sig(lf23.y) * hf23.y;
    }
    lds_barrier();

    // 4. Write our 2-stream sum into g_hc_up_pair[bank][pair_id], synchronize twin WGs in L2,
    //    and have the 2nd-arriving WG add the other twin's sum & write x_norm_out!
    const int bank = gemv_ptr_bank(x_norm_out) & (kHcUpBanks - 1);
    float4 my_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    if (warp_id < M_BATCH) {
        const int m = warp_id;
        const int c4 = lane_id << 2;
        const int col_d = (blk << 7) + c4;
        const float4 r0 = *reinterpret_cast<const float4*>(&s_red[0][m][c4]);
        const float4 r1 = *reinterpret_cast<const float4*>(&s_red[1][m][c4]);
        my_sum = make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w);
        *reinterpret_cast<float4*>(&g_hc_up_pair[bank][pair_id][m][col_d]) = my_sum;
    }
    __syncthreads();

    __shared__ uint32_t s_is_second;
    if (tid == 0) {
        __threadfence();
        const uint32_t done = __hip_atomic_fetch_add(
            &g_hc_up_done[bank][blk], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == 2u) {
            __hip_atomic_store(&g_hc_up_done[bank][blk], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_second = 1u;
        } else {
            s_is_second = 0u;
        }
    }
    __syncthreads();

    if (s_is_second && warp_id < M_BATCH) {
        const int m = warp_id;
        const int col_d = (blk << 7) + (lane_id << 2);
        const float* other_p = &g_hc_up_pair[bank][pair_id ^ 1][m][col_d];
        const float2 o01 = gemv_load_l2_f2(other_p);
        const float2 o23 = gemv_load_l2_f2(other_p + 2);
        __half2* out2 = reinterpret_cast<__half2*>(x_norm_out + static_cast<size_t>(m) * D + col_d);
        out2[0] = __floats2half2_rn((my_sum.x + o01.x) * 0.25f, (my_sum.y + o01.y) * 0.25f);
        out2[1] = __floats2half2_rn((my_sum.z + o23.x) * 0.25f, (my_sum.w + o23.y) * 0.25f);
    }
}

// ============================================================================
// RX 9070 XT (gfx1201: 32 WGPs / 64 CUs / 128 SIMD32s / 2048 max waves)
// Launch Heuristics
// ============================================================================
inline int choose_k_splits(int K, int N, int bpw) {
    const int n_blocks = N >> 7;
    if (n_blocks >= 32 || N > 8192) return 1;
    const int chunks_k = K >> 7;
    // Small K (<= 512): single launch with intra-WG K_WARPS=4 takes only ~6 us (0 reduce launch).
    if (chunks_k <= 4) return 1;

    // For tiny N (n_blocks <= 4 -> N <= 512) with K >= 1024, split K across 8-16 WGs so
    // all 32 WGPs participate instead of stalling 32 K-tiles serially on 2-4 WGPs.
    // For medium N (n_blocks in 8..16 -> N in 1024..2048), split K when weight > 1.5 MiB.
    const size_t weight_bytes = (static_cast<size_t>(K) * N * exl3_bpw_x2(bpw)) >> 4;
    if (n_blocks > 8 && weight_bytes <= (1536u * 1024u)) return 1;
    const int target = 64 / (n_blocks > 0 ? n_blocks : 1);
    int splits = 1;
    while (splits * 2 <= target && splits * 2 <= chunks_k && splits < 16) {
        splits <<= 1;
    }
    return splits;
}

inline int choose_k_warps(int K, int N, int /*M*/) {
    const int n_blocks = N >> 7;
    const int tiles_k = K >> 4;
    // Large streaming layers (e.g., lm_head n_blocks=1940):
    //   K_WARPS=2 with 128 persistent WGs = 2048 active waves (100% occupancy for M=1..4)
    //   and 192 KiB contiguous DRAM burst per kb step.
    if (n_blocks >= 256) {
        return (tiles_k >= 16) ? 2 : 1;
    }
    // N <= 8192 (n_blocks <= 64): K_WARPS=4 gives up to 64*32 = 2048 active waves (100% occupancy).
    if (tiles_k >= 32) return 4;
    if (tiles_k >= 16) return 2;
    return 1;
}

template <int BITS, int CB, int M_BATCH, int KW, bool FUSE_IN_WHT>
void launch_single_kw(
    const uint16_t* d_trellis,
    const __half* d_x_in,
    const __half* d_suh,
    __half* d_y_out,
    const __half* d_svh,
    int K,
    int N,
    bool stage_x_lds,
    bool fuse_out_wht,
    hipStream_t stream)
{
    const int n_blocks = N >> 7;
    const size_t x_lds_bytes = static_cast<size_t>(M_BATCH) * K * sizeof(__half);
    const size_t epilogue_lds = (KW > 1 || fuse_out_wht)
        ? (static_cast<size_t>(KW) * M_BATCH * 128 * sizeof(float))
        : 0;

    int grid_x = n_blocks;
    if (stage_x_lds && n_blocks >= 256) {
        const int persistent_wgs = (KW == 4) ? 64 : (KW == 2 ? 128 : 256);
        // Double-buffered s_red (2 * epilogue_lds) eliminates the second barrier per block.
        if (x_lds_bytes + 2 * epilogue_lds <= 49152u) {
            grid_x = persistent_wgs;
        }
    }
    const bool persistent = (grid_x < n_blocks);
    const size_t smem_bytes = persistent
        ? (x_lds_bytes + 2 * epilogue_lds)
        : std::max(stage_x_lds ? x_lds_bytes : 0ul, epilogue_lds);

    if constexpr (FUSE_IN_WHT) {
        if (persistent) {
            exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, KW, true, true, true, true>
                <<<dim3(grid_x), dim3(256 * KW), smem_bytes, stream>>>(
                    d_trellis, d_x_in, d_suh, d_y_out, d_svh, K, N);
        } else {
            exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, KW, true, true, true, false>
                <<<dim3(n_blocks), dim3(256 * KW), smem_bytes, stream>>>(
                    d_trellis, d_x_in, d_suh, d_y_out, d_svh, K, N);
        }
    } else if (stage_x_lds) {
        if (fuse_out_wht) {
            if (persistent) {
                exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, KW, true, false, true, true>
                    <<<dim3(grid_x), dim3(256 * KW), smem_bytes, stream>>>(
                        d_trellis, d_x_in, nullptr, d_y_out, d_svh, K, N);
            } else {
                exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, KW, true, false, true, false>
                    <<<dim3(n_blocks), dim3(256 * KW), smem_bytes, stream>>>(
                        d_trellis, d_x_in, nullptr, d_y_out, d_svh, K, N);
            }
        } else {
            exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, KW, true, false, false, false>
                <<<dim3(n_blocks), dim3(256 * KW), std::max(x_lds_bytes, epilogue_lds), stream>>>(
                    d_trellis, d_x_in, nullptr, d_y_out, nullptr, K, N);
        }
    } else {
        if (fuse_out_wht) {
            exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, 1, false, false, true, false>
                <<<dim3(n_blocks), dim3(256), epilogue_lds, stream>>>(
                    d_trellis, d_x_in, nullptr, d_y_out, d_svh, K, N);
        } else {
            exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, 1, false, false, false, false>
                <<<dim3(n_blocks), dim3(256), 0, stream>>>(
                    d_trellis, d_x_in, nullptr, d_y_out, nullptr, K, N);
        }
    }
}

template <int BITS, int CB, int M_BATCH, bool FUSE_IN_WHT>
void launch_gemv_typed(
    const uint16_t* d_trellis,
    const __half* d_x_in,
    const __half* d_suh,
    __half* d_y_out,
    const __half* d_svh,
    float* d_partial,
    int K,
    int N,
    bool fuse_out_wht,
    hipStream_t stream)
{
    const int n_blocks = N >> 7;
    const int k_splits = (d_partial != nullptr) ? choose_k_splits(K, N, BITS) : 1;

    if (k_splits == 1) {
        const size_t x_lds_bytes = static_cast<size_t>(M_BATCH) * K * sizeof(__half);
        const bool stage_x_lds = (x_lds_bytes <= kMaxLdsXBytes);
        const int k_warps = stage_x_lds ? choose_k_warps(K, N, M_BATCH) : 1;

        if (k_warps == 4) {
            launch_single_kw<BITS, CB, M_BATCH, 4, FUSE_IN_WHT>(
                d_trellis, d_x_in, d_suh, d_y_out, d_svh, K, N, stage_x_lds, fuse_out_wht, stream);
        } else if (k_warps == 2) {
            launch_single_kw<BITS, CB, M_BATCH, 2, FUSE_IN_WHT>(
                d_trellis, d_x_in, d_suh, d_y_out, d_svh, K, N, stage_x_lds, fuse_out_wht, stream);
        } else {
            launch_single_kw<BITS, CB, M_BATCH, 1, FUSE_IN_WHT>(
                d_trellis, d_x_in, d_suh, d_y_out, d_svh, K, N, stage_x_lds, fuse_out_wht, stream);
        }
    } else {
        const int chunks_k = K >> 7;
        const int max_chunks_per_split = (chunks_k + k_splits - 1) / k_splits;
        const int min_chunks_per_split = chunks_k / k_splits;
        const size_t x_lds_bytes = static_cast<size_t>(M_BATCH) * (max_chunks_per_split << 7) * sizeof(__half);
        const bool stage_x_lds = (x_lds_bytes <= kMaxLdsXBytes);
        // Keep the reduction tree independent of batch width. Changing it
        // for a single 5-bit row changed FP16 projections during verification.
        const bool use_kw4 = (min_chunks_per_split >= 4) && (n_blocks * k_splits <= 32);
        const bool use_kw2 = !use_kw4 && (min_chunks_per_split >= 2) &&
            (n_blocks * k_splits <= 32);
        const int kw_red_rows = use_kw4 ? 4 : (use_kw2 ? 1 : 0);
        const size_t kred_bytes = static_cast<size_t>(kw_red_rows) * M_BATCH * 128 * sizeof(float);
        const size_t smem_sk = std::max(stage_x_lds ? x_lds_bytes : 0ul, kred_bytes);

        if constexpr (FUSE_IN_WHT) {
            if (use_kw4) {
                constexpr bool separate = BITS == 8 && M_BATCH >= 3;
                exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 4, true, true, true, !separate>
                    <<<dim3(n_blocks, k_splits), dim3(1024), smem_sk, stream>>>(
                        d_trellis, d_x_in, d_suh, d_partial, d_y_out, d_svh, K, N, k_splits);
                if constexpr (separate) {
                    splitk_reduce_kernel<M_BATCH, 4><<<dim3(n_blocks), dim3(128 * M_BATCH), kred_bytes, stream>>>(
                        d_partial, d_y_out, d_svh, N, k_splits);
                }
            } else if (use_kw2) {
                exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 2, true, true, true>
                    <<<dim3(n_blocks, k_splits), dim3(512), smem_sk, stream>>>(
                        d_trellis, d_x_in, d_suh, d_partial, d_y_out, d_svh, K, N, k_splits);
            } else {
                constexpr bool separate = (BITS == 5 || BITS == 6) && M_BATCH >= 3;
                exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 1, true, true, true, !separate>
                    <<<dim3(n_blocks, k_splits), dim3(256), smem_sk, stream>>>(
                        d_trellis, d_x_in, d_suh, d_partial, d_y_out, d_svh, K, N, k_splits);
                if constexpr (separate) {
                    splitk_reduce_kernel<M_BATCH, 1><<<dim3(n_blocks), dim3(32 * M_BATCH), 0, stream>>>(
                        d_partial, d_y_out, d_svh, N, k_splits);
                }
            }
        } else if (stage_x_lds) {
            if (fuse_out_wht) {
                if (use_kw4) {
                    exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 4, true, false, true>
                        <<<dim3(n_blocks, k_splits), dim3(1024), smem_sk, stream>>>(
                            d_trellis, d_x_in, nullptr, d_partial, d_y_out, d_svh, K, N, k_splits);
                } else if (use_kw2) {
                    exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 2, true, false, true>
                        <<<dim3(n_blocks, k_splits), dim3(512), smem_sk, stream>>>(
                            d_trellis, d_x_in, nullptr, d_partial, d_y_out, d_svh, K, N, k_splits);
                } else {
                    exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 1, true, false, true>
                        <<<dim3(n_blocks, k_splits), dim3(256), smem_sk, stream>>>(
                            d_trellis, d_x_in, nullptr, d_partial, d_y_out, d_svh, K, N, k_splits);
                }
            } else {
                exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 1, true, false, false>
                    <<<dim3(n_blocks, k_splits), dim3(256), smem_sk, stream>>>(
                        d_trellis, d_x_in, nullptr, d_partial, d_y_out, nullptr, K, N, k_splits);
            }
        } else {
            if (fuse_out_wht) {
                exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 1, false, false, true>
                    <<<dim3(n_blocks, k_splits), dim3(256), 0, stream>>>(
                        d_trellis, d_x_in, nullptr, d_partial, d_y_out, d_svh, K, N, k_splits);
            } else {
                exl3_gemv_splitk_kernel<BITS, CB, M_BATCH, 1, false, false, false>
                    <<<dim3(n_blocks, k_splits), dim3(256), 0, stream>>>(
                        d_trellis, d_x_in, nullptr, d_partial, d_y_out, nullptr, K, N, k_splits);
            }
        }
    }
    HIP_CHECK(hipGetLastError());
}

template <int BITS, int CB, bool FUSE_IN_WHT>
void dispatch_m(
    const uint16_t* d_trellis,
    const __half* d_x_in,
    const __half* d_suh,
    __half* d_y_out,
    const __half* d_svh,
    float* d_partial,
    int M, int K, int N,
    bool fuse_out_wht,
    hipStream_t stream)
{
    switch (M) {
        case 1: launch_gemv_typed<BITS, CB, 1, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        case 2: launch_gemv_typed<BITS, CB, 2, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        case 3: launch_gemv_typed<BITS, CB, 3, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        case 4: launch_gemv_typed<BITS, CB, 4, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        default:
            throw std::invalid_argument("exl3_gemv: M must be in [1..4] for Phase 1 GEMV");
    }
}

template <int CB, bool FUSE_IN_WHT>
void dispatch_bpw_m(
    const uint16_t* d_trellis,
    const __half* d_x_in,
    const __half* d_suh,
    __half* d_y_out,
    const __half* d_svh,
    float* d_partial,
    int M, int K, int N,
    int bpw,
    bool fuse_out_wht,
    hipStream_t stream)
{
    if constexpr (CB == 1) {
        switch (bpw) {
            case kExl3Bpw2_5: dispatch_m<kExl3Bpw2_5, 1, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 3:           dispatch_m<3, 1, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 4:           dispatch_m<4, 1, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 5:           dispatch_m<5, 1, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 6:           dispatch_m<6, 1, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            default: throw std::invalid_argument("Unsupported EXL3 mul1 bpw");
        }
    } else {
        switch (bpw) {
            case 2: dispatch_m<2, 0, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 3: dispatch_m<3, 0, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 4: dispatch_m<4, 0, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 6: dispatch_m<6, 0, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            case 8: dispatch_m<8, 0, FUSE_IN_WHT>(d_trellis, d_x_in, d_suh, d_y_out, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
            default: throw std::invalid_argument("Unsupported EXL3 mcg bpw");
        }
    }
}

template <int CB>
void dispatch_reconstruct_bpw(
    const uint16_t* d_trellis,
    __half* d_out,
    int K, int N, int bpw,
    hipStream_t stream)
{
    dim3 grid(((N >> 4) + 7) >> 3, K >> 4);
    dim3 block(256);
    if constexpr (CB == 1) {
        switch (bpw) {
            case kExl3Bpw2_5: reconstruct_mcg_kernel<kExl3Bpw2_5, 1><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 3:           reconstruct_mcg_kernel<3, 1><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 4:           reconstruct_mcg_kernel<4, 1><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 5:           reconstruct_mcg_kernel<5, 1><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 6:           reconstruct_mcg_kernel<6, 1><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            default: throw std::invalid_argument("Unsupported EXL3 mul1 bpw");
        }
    } else {
        switch (bpw) {
            case 2: reconstruct_mcg_kernel<2, 0><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 3: reconstruct_mcg_kernel<3, 0><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 4: reconstruct_mcg_kernel<4, 0><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 6: reconstruct_mcg_kernel<6, 0><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            case 8: reconstruct_mcg_kernel<8, 0><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
            default: throw std::invalid_argument("Unsupported EXL3 mcg bpw");
        }
    }
}

}  // namespace

void exl3_gemv_selected_blocks(
    const Exl3LinearGpu& w, const __half* d_x, __half* d_logits,
    const int32_t* d_selected, int count, hipStream_t stream)
{
    if (w.K != 2048 || (w.N & 127) || w.bpw != 6 || w.codebook != Exl3Codebook::Mul1 ||
        count <= 0 || count > w.N / 128) {
        throw std::invalid_argument("Unsupported indexed EXL3 projection");
    }
    // Keep the full head's two K partitions and trellis stride. Each WG writes
    // the 128 original token IDs of one complete output Hadamard block.
    constexpr size_t smem = 2048 * sizeof(__half) + 2 * 2 * 128 * sizeof(float);
    exl3_gemv_single_split_kernel<6, 1, 1, 2, true, true, true, true, false, true>
        <<<count, 512, smem, stream>>>(
            w.trellis, d_x, w.suh, d_logits, w.svh, w.K, w.N, nullptr, nullptr, d_selected);
    HIP_CHECK(hipGetLastError());
}

void exl3_reconstruct_mcg(
    const uint16_t* d_trellis,
    __half* d_out,
    int K,
    int N,
    int bpw,
    hipStream_t stream,
    Exl3Codebook codebook)
{
    if ((K & 15) != 0 || (N & 15) != 0) {
        throw std::invalid_argument("exl3_reconstruct_mcg: K and N must be multiples of 16");
    }
    if (codebook == Exl3Codebook::Mul1) {
        dispatch_reconstruct_bpw<1>(d_trellis, d_out, K, N, bpw, stream);
    } else {
        dispatch_reconstruct_bpw<0>(d_trellis, d_out, K, N, bpw, stream);
    }
    HIP_CHECK(hipGetLastError());
}

void wht_128_fp16(
    const __half* d_in,
    __half* d_out,
    const __half* d_pre_scale,
    const __half* d_post_scale,
    int M,
    int D,
    hipStream_t stream)
{
    if ((D & 127) != 0) {
        throw std::invalid_argument("wht_128_fp16: D must be a multiple of 128");
    }
    const int chunks = D >> 7;
    dim3 grid((chunks + 7) >> 3, M);
    dim3 block(256);
    if (d_pre_scale && d_post_scale) {
        wht_128_kernel<true, true><<<grid, block, 0, stream>>>(d_in, d_out, d_pre_scale, d_post_scale, M, D);
    } else if (d_pre_scale) {
        wht_128_kernel<true, false><<<grid, block, 0, stream>>>(d_in, d_out, d_pre_scale, nullptr, M, D);
    } else if (d_post_scale) {
        wht_128_kernel<false, true><<<grid, block, 0, stream>>>(d_in, d_out, nullptr, d_post_scale, M, D);
    } else {
        wht_128_kernel<false, false><<<grid, block, 0, stream>>>(d_in, d_out, nullptr, nullptr, M, D);
    }
    HIP_CHECK(hipGetLastError());
}

void exl3_gemv_raw(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    const __half* d_svh,
    float* d_partial,
    int M,
    int K,
    int N,
    int bpw,
    bool fuse_out_wht,
    hipStream_t stream,
    Exl3Codebook codebook)
{
    if ((K & 127) != 0 || (N & 127) != 0) {
        throw std::invalid_argument("exl3_gemv_raw: K and N must be multiples of 128");
    }
    if (codebook == Exl3Codebook::Mul1) {
        dispatch_bpw_m<1, false>(d_trellis, d_x_rot, nullptr, d_y_rot, d_svh, d_partial, M, K, N, bpw, fuse_out_wht, stream);
    } else {
        dispatch_bpw_m<0, false>(d_trellis, d_x_rot, nullptr, d_y_rot, d_svh, d_partial, M, K, N, bpw, fuse_out_wht, stream);
    }
}

void exl3_gemv_forward(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y,
    __half* d_x_rot,
    float* d_partial,
    int M,
    hipStream_t stream)
{
    if ((w.K & 127) != 0 || (w.N & 127) != 0) {
        throw std::invalid_argument("exl3_gemv_forward: K and N must be multiples of 128");
    }

    // Fuse input suh + WHT-128 directly into LDS whenever the per-split x_rot slice fits.
    const int k_splits = (d_partial != nullptr) ? choose_k_splits(w.K, w.N, w.bpw) : 1;
    const int chunks_k = w.K >> 7;
    const int max_chunks_per_split = (chunks_k + k_splits - 1) / k_splits;
    const size_t x_lds_bytes = static_cast<size_t>(M) * (max_chunks_per_split << 7) * sizeof(__half);

    if (x_lds_bytes <= kMaxLdsXBytes) {
        if (w.codebook == Exl3Codebook::Mul1) {
            dispatch_bpw_m<1, true>(w.trellis, d_x, w.suh, d_y, w.svh, d_partial, M, w.K, w.N, w.bpw, true, stream);
        } else {
            dispatch_bpw_m<0, true>(w.trellis, d_x, w.suh, d_y, w.svh, d_partial, M, w.K, w.N, w.bpw, true, stream);
        }
        return;
    }

    // Fallback for huge K (> 4096 at M=4) where x_rot slice exceeds 32 KiB LDS:
    wht_128_fp16(d_x, d_x_rot, w.suh, nullptr, M, w.K, stream);
    exl3_gemv_raw(w.trellis, d_x_rot, d_y, w.svh, d_partial, M, w.K, w.N, w.bpw, true, stream, w.codebook);
}

namespace {

template <int BITS, int CB, int M_BATCH>
void launch_gemv_argmax_typed(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y_optional,
    float* d_block_vals,
    int32_t* d_block_ids,
    int32_t* d_out_tokens,
    hipStream_t stream)
{
    const int n_blocks = w.N >> 7;
    const int grid_x = std::min(n_blocks, 128);
    constexpr int KW = 2;
    const size_t x_lds_bytes = static_cast<size_t>(M_BATCH) * w.K * sizeof(__half);
    const size_t epilogue_lds = static_cast<size_t>(KW) * M_BATCH * 128 * sizeof(float);
    const size_t smem_bytes = x_lds_bytes + 2 * epilogue_lds;

    exl3_gemv_single_split_kernel<BITS, CB, M_BATCH, KW, true, true, true, true, true>
        <<<dim3(grid_x), dim3(256 * KW), smem_bytes, stream>>>(
            w.trellis, d_x, w.suh, d_y_optional, w.svh, w.K, w.N,
            d_block_vals, d_block_ids);
    exl3_argmax_stage2_kernel<<<dim3(M_BATCH), dim3(256), 0, stream>>>(
        d_block_vals, d_block_ids, grid_x, d_out_tokens);
    HIP_CHECK(hipGetLastError());
}

template <int BITS, int CB>
void dispatch_gemv_argmax_m(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y_optional,
    float* d_block_vals,
    int32_t* d_block_ids,
    int32_t* d_out_tokens,
    int M,
    hipStream_t stream)
{
    switch (M) {
        case 1: launch_gemv_argmax_typed<BITS, CB, 1>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, stream); break;
        case 2: launch_gemv_argmax_typed<BITS, CB, 2>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, stream); break;
        case 3: launch_gemv_argmax_typed<BITS, CB, 3>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, stream); break;
        case 4: launch_gemv_argmax_typed<BITS, CB, 4>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, stream); break;
        default: throw std::invalid_argument("exl3_gemv_argmax_forward: M must be in [1..4]");
    }
}

template <int CB>
void dispatch_gemv_argmax_bpw(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y_optional,
    float* d_block_vals,
    int32_t* d_block_ids,
    int32_t* d_out_tokens,
    int M,
    hipStream_t stream)
{
    if (w.bpw == 6) {
        dispatch_gemv_argmax_m<6, CB>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, M, stream);
    } else {
        throw std::invalid_argument("exl3_gemv_argmax_forward: unsupported bpw (expected 6)");
    }
}

}  // namespace

void exl3_gemv_argmax_forward(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y_optional,
    __half* d_x_rot,
    float* d_block_vals,
    int32_t* d_block_ids,
    int32_t* d_out_tokens,
    int M,
    hipStream_t stream)
{
    if ((w.K & 127) != 0 || (w.N & 127) != 0) {
        throw std::invalid_argument("exl3_gemv_argmax_forward: K and N must be multiples of 128");
    }
    const size_t x_lds_bytes = static_cast<size_t>(M) * w.K * sizeof(__half);
    const size_t epilogue_lds = static_cast<size_t>(2) * M * 128 * sizeof(float);
    if (x_lds_bytes + 2 * epilogue_lds > 49152u) {
        throw std::invalid_argument("exl3_gemv_argmax_forward: LDS budget exceeded for K/M");
    }
    (void)d_x_rot;
    if (w.codebook == Exl3Codebook::Mul1) {
        dispatch_gemv_argmax_bpw<1>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, M, stream);
    } else {
        dispatch_gemv_argmax_bpw<0>(w, d_x, d_y_optional, d_block_vals, d_block_ids, d_out_tokens, M, stream);
    }
}

namespace {

template <int BITS, int CB>
void dispatch_hc_up_m(
    const Exl3LinearGpu& w_up,
    const __half* d_hc_mid,
    const __half* d_hc_normed,
    __half* d_x_norm,
    float inv_hc_count,
    int M,
    hipStream_t stream)
{
    dim3 grid(16, 2);
    dim3 block(512);
    switch (M) {
        case 1: exl3_hc_up_silu_gated_mix_kernel<BITS, CB, 1><<<grid, block, 0, stream>>>(w_up.trellis, w_up.suh, w_up.svh, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 2: exl3_hc_up_silu_gated_mix_kernel<BITS, CB, 2><<<grid, block, 0, stream>>>(w_up.trellis, w_up.suh, w_up.svh, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 3: exl3_hc_up_silu_gated_mix_kernel<BITS, CB, 3><<<grid, block, 0, stream>>>(w_up.trellis, w_up.suh, w_up.svh, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 4: exl3_hc_up_silu_gated_mix_kernel<BITS, CB, 4><<<grid, block, 0, stream>>>(w_up.trellis, w_up.suh, w_up.svh, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        default: throw std::invalid_argument("exl3_hc_up_silu_gated_mix_fp16: M must be in [1..4]");
    }
    HIP_CHECK(hipGetLastError());
}

}  // namespace

void exl3_hc_up_silu_gated_mix_fp16(
    const Exl3LinearGpu& w_up,
    const __half* d_hc_mid,
    const __half* d_hc_normed,
    __half* d_x_norm,
    float inv_hc_count,
    int M,
    hipStream_t stream)
{
    if (w_up.K != 256 || w_up.N != 8192) {
        throw std::invalid_argument("exl3_hc_up_silu_gated_mix_fp16: expected K=256, N=8192");
    }
    if (w_up.codebook != Exl3Codebook::Mcg) {
        throw std::invalid_argument("exl3_hc_up_silu_gated_mix_fp16: only mcg EXL3 HC is supported");
    }
    if (w_up.bpw == 8) {
        dispatch_hc_up_m<8, 0>(w_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count, M, stream);
    } else if (w_up.bpw == 6) {
        dispatch_hc_up_m<6, 0>(w_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count, M, stream);
    } else {
        throw std::invalid_argument("exl3_hc_up_silu_gated_mix_fp16: unsupported bpw");
    }
}

// ============================================================================
// 6. Fused Linear-Attention (DeltaNet) Input Projections + Inline Conv1d-SiLU + a/b Proj
//    Grid: 100 WGs (64 qkv+conv + 32 z + 4 ab) x 512 threads (K_WARPS=2 = 1600 waves, 1-wave fit!)
// ============================================================================
namespace {

__device__ __forceinline__ float gemv_warp_sum_f32(float v) {
    v += gemv_lane_xor1_f32(v);
    v += gemv_lane_xor2_f32(v);
    v += gemv_lane_xor4_f32(v);
    v += gemv_lane_xor8_f32(v);
    v += gemv_lane_xor16_f32(v);
    return v;
}

template <int BITS, int CB, int M_BATCH, bool Independent>
__global__ __launch_bounds__(512)
void deltanet_in_proj_fused_kernel(
    const uint16_t* __restrict__ qkv_trellis,
    const __half* __restrict__ qkv_suh,
    const __half* __restrict__ qkv_svh,
    const uint16_t* __restrict__ z_trellis,
    const __half* __restrict__ z_suh,
    const __half* __restrict__ z_svh,
    const __half* __restrict__ in_proj_a_w,
    const __half* __restrict__ in_proj_b_w,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    const __half* __restrict__ x_in,
    __half* __restrict__ qkv_conv_out,
    __half* __restrict__ z_out,
    __half* __restrict__ a_out,
    __half* __restrict__ b_out,
    __half* __restrict__ first_qkv, size_t state_stride_bytes)
{
    constexpr int K = 2048;
    constexpr int K_WARPS = 2;
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    constexpr int tiles_k = K >> 4;  // 128
    constexpr float kLog2E = 1.44269504088896340736f;

    const int blk     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane_id = tid & 31;
    const int warp_id = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..15

    // WGs 96..99 (64 warps total): FP16 a/b projections (warps 0..31 -> a, 32..63 -> b)
    if (blk >= 96) {
        const int w_global = ((blk - 96) << 4) + warp_id;  // 0..63
        const bool is_b = (w_global >= 32);
        const int hv = w_global & 31;
        const __half* w_row = (is_b ? in_proj_b_w : in_proj_a_w) + static_cast<size_t>(hv) * K;
        __half* out_ptr = is_b ? b_out : a_out;

        float acc[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

        for (int k = lane_id * 8; k < K; k += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x_in + static_cast<size_t>(m) * K + k);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                acc[m] = fdot2_h2(x2[0], w2[0], acc[m]);
                acc[m] = fdot2_h2(x2[1], w2[1], acc[m]);
                acc[m] = fdot2_h2(x2[2], w2[2], acc[m]);
                acc[m] = fdot2_h2(x2[3], w2[3], acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float s = gemv_warp_sum_f32(acc[m]);
            if (lane_id == 0) {
                out_ptr[static_cast<size_t>(m) * 32 + hv] = __float2half_rn(s);
            }
        }
        return;
    }

    const bool is_z = (blk >= 64);
    const int local_blk = is_z ? (blk - 64) : blk;
    const int N         = is_z ? 4096 : 8192;
    const int tiles_n   = N >> 4;
    const uint16_t* trellis = is_z ? z_trellis : qkv_trellis;
    const __half* suh       = is_z ? z_suh     : qkv_suh;
    const __half* svh       = is_z ? z_svh     : qkv_svh;

    extern __shared__ uint32_t smem[];
    __shared__ __half s_conv[M_BATCH][128];

    stage_x_to_lds<M_BATCH, 8 * K_WARPS, true>(
        smem, x_in, suh, K, 0, K >> 7, warp_id, lane_id);
    lds_barrier();

    const int n_warp = warp_id & 7;
    const int k_warp = warp_id >> 3;
    const int kb_begin = (tiles_k * k_warp) / K_WARPS;
    const int kb_end   = (tiles_k * (k_warp + 1)) / K_WARPS;
    const int nb_base  = local_blk << 3;
    const int nb       = nb_base + n_warp;
    const int r_pair   = lane_id & 3;
    const int c_in_tile = lane_id >> 2;

    const uint2* s_x_u2 = reinterpret_cast<const uint2*>(smem);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(kb_begin) * tiles_n + nb) * kTileU32;

    float acc_lo[M_BATCH];
    float acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(tile_ptr, lane_id);
    tile_ptr += k_stride_u32;
    #pragma unroll 2
    for (int kb = kb_begin; kb < kb_end - 1; ++kb) {
        TrellisRaw<BITS> raw_nxt = load_trellis_raw<BITS>(tile_ptr, lane_id);
        tile_ptr += k_stride_u32;
        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
        raw_cur = raw_nxt;
        fma_tile_lds<M_BATCH>(s_x_u2, kb, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
    }
    {
        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
        fma_tile_lds<M_BATCH>(s_x_u2, kb_end - 1, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = gemv_quad_sum_f32(acc_lo[m]);
        acc_hi[m] = gemv_quad_sum_f32(acc_hi[m]);
    }

    lds_barrier();
    float* s_red = reinterpret_cast<float*>(smem);
    if (r_pair == 0) {
        const int local_col = n_warp * 16 + c_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float* dst = s_red + (k_warp * M_BATCH + m) * 128 + local_col;
            dst[0] = acc_lo[m];
            dst[8] = acc_hi[m];
        }
    }
    lds_barrier();

    if (warp_id < M_BATCH) {
        const int m = warp_id;
        const int c4 = lane_id << 2;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll
        for (int kw = 0; kw < K_WARPS; ++kw) {
            const float4 p = *reinterpret_cast<const float4*>(
                s_red + (kw * M_BATCH + m) * 128 + c4);
            v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        }
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        const int global_col = (local_blk << 7) + c4;
        const uint2 svh_u2 = *reinterpret_cast<const uint2*>(svh + global_col);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&svh_u2.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&svh_u2.y);
        const __half2 y01 = __hmul2(__floats2half2_rn(v0, v1), s01);
        const __half2 y23 = __hmul2(__floats2half2_rn(v2, v3), s23);

        if (is_z) {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&y01);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&y23);
            const uint64_t packed64 = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
            *reinterpret_cast<uint64_t*>(z_out + static_cast<size_t>(m) * 4096 + global_col) = packed64;
        } else {
            __half2* dst2 = reinterpret_cast<__half2*>(s_conv[m] + c4);
            dst2[0] = y01;
            dst2[1] = y23;
        }
    }

    if (!is_z) {
        lds_barrier();
        if (tid < 128) {
            const int c = (local_blk << 7) + tid;
            if constexpr (M_BATCH == 4) {
                if (first_qkv) first_qkv[c] = s_conv[0][tid];
            }
            __half* st = conv_state + static_cast<size_t>(c) * 3;
            const __half* cw = conv_w + static_cast<size_t>(c) * 4;
            const float w0 = __half2float(cw[0]);
            const float w1 = __half2float(cw[1]);
            const float w2 = __half2float(cw[2]);
            const float w3 = __half2float(cw[3]);
            // The sequential path keeps a single history in registers.
            // Independent requests each consume and update their own history.
            float s0, s1, s2;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                __half* row = st + (Independent ? m * (state_stride_bytes / sizeof(__half)) : 0);
                if (Independent || m == 0) {
                    s0 = __half2float(row[0]);
                    s1 = __half2float(row[1]);
                    s2 = __half2float(row[2]);
                }
                const float xf = __half2float(s_conv[m][tid]);
                const float acc = fmaf(xf, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
                const float act = acc / (1.0f + exp2f(-acc * kLog2E));
                qkv_conv_out[static_cast<size_t>(m) * 8192 + c] = __float2half_rn(act);
                s0 = s1;
                s1 = s2;
                s2 = xf;
                if (Independent || m + 1 == M_BATCH) {
                    row[0] = __float2half_rn(s0);
                    row[1] = __float2half_rn(s1);
                    row[2] = __float2half_rn(s2);
                }
            }
        }
    }
}

// ============================================================================
// 7. Fused Full-Attention (QSA) Input Projections: q_proj + k_proj + v_proj + optional index_qk_proj
//    Grid: (N_q + N_k + N_v + N_idx) / 128 = 77 WGs x 512 threads (K_WARPS=2 = 1232 waves, 1-wave fit!)
// ============================================================================
template <int QKV_BITS, int IDX_BITS, int CB, int M_BATCH>
__global__ __launch_bounds__(512)
void qsa_qkv_idx_proj_fused_kernel(
    const uint16_t* __restrict__ q_trellis, const __half* __restrict__ q_suh, const __half* __restrict__ q_svh, int N_q, __half* __restrict__ q_out,
    const uint16_t* __restrict__ k_trellis, const __half* __restrict__ k_suh, const __half* __restrict__ k_svh, int N_k, __half* __restrict__ k_out,
    const uint16_t* __restrict__ v_trellis, const __half* __restrict__ v_suh, const __half* __restrict__ v_svh, int N_v, __half* __restrict__ v_out,
    const uint16_t* __restrict__ i_trellis, const __half* __restrict__ i_suh, const __half* __restrict__ i_svh, int N_i, __half* __restrict__ i_out,
    const __half* __restrict__ x_in,
    int K)
{
    constexpr int K_WARPS = 2;

    const int blk = static_cast<int>(blockIdx.x);
    const int nq_blks = N_q >> 7;
    const int nk_blks = N_k >> 7;
    const int nv_blks = N_v >> 7;
    const bool is_idx = (blk >= nq_blks + nk_blks + nv_blks);

    const uint16_t* trellis;
    const __half* suh;
    const __half* svh;
    __half* y_out;
    int N;
    int local_blk;
    if (blk < nq_blks) {
        trellis = q_trellis; suh = q_suh; svh = q_svh; y_out = q_out; N = N_q; local_blk = blk;
    } else if (blk < nq_blks + nk_blks) {
        trellis = k_trellis; suh = k_suh; svh = k_svh; y_out = k_out; N = N_k; local_blk = blk - nq_blks;
    } else if (!is_idx) {
        trellis = v_trellis; suh = v_suh; svh = v_svh; y_out = v_out; N = N_v; local_blk = blk - (nq_blks + nk_blks);
    } else {
        trellis = i_trellis; suh = i_suh; svh = i_svh; y_out = i_out; N = N_i; local_blk = blk - (nq_blks + nk_blks + nv_blks);
    }

    extern __shared__ uint32_t smem[];
    const int lane_id = threadIdx.x & 31;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int n_warp  = warp_id & 7;
    const int k_warp  = warp_id >> 3;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    stage_x_to_lds<M_BATCH, 8 * K_WARPS, true>(
        smem, x_in, suh, K, 0, K >> 7, warp_id, lane_id);
    lds_barrier();

    const int kb_begin = (tiles_k * k_warp) / K_WARPS;
    const int kb_end   = (tiles_k * (k_warp + 1)) / K_WARPS;
    const int nb_base  = local_blk << 3;
    const int nb       = nb_base + n_warp;
    const int r_pair   = lane_id & 3;
    const int c_in_tile = lane_id >> 2;

    const uint2* s_x_u2 = reinterpret_cast<const uint2*>(smem);
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);

    float acc_lo[M_BATCH];
    float acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    auto run_k_loop = [&]<int BITS>() {
        constexpr int kTileU32 = exl3_tile_u32(BITS);
        const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
        const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(kb_begin) * tiles_n + nb) * kTileU32;
        TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(tile_ptr, lane_id);
        tile_ptr += k_stride_u32;
        #pragma unroll 2
        for (int kb = kb_begin; kb < kb_end - 1; ++kb) {
            TrellisRaw<BITS> raw_nxt = load_trellis_raw<BITS>(tile_ptr, lane_id);
            tile_ptr += k_stride_u32;
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
            raw_cur = raw_nxt;
            fma_tile_lds<M_BATCH>(s_x_u2, kb, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur, lane_id, f00, f01, f10, f11);
            fma_tile_lds<M_BATCH>(s_x_u2, kb_end - 1, r_pair, f00, f01, f10, f11, acc_lo, acc_hi);
        }
    };

    if constexpr (QKV_BITS == IDX_BITS) {
        run_k_loop.template operator()<QKV_BITS>();
    } else {
        if (is_idx) {
            run_k_loop.template operator()<IDX_BITS>();
        } else {
            run_k_loop.template operator()<QKV_BITS>();
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = gemv_quad_sum_f32(acc_lo[m]);
        acc_hi[m] = gemv_quad_sum_f32(acc_hi[m]);
    }

    lds_barrier();
    float* s_red = reinterpret_cast<float*>(smem);
    if (r_pair == 0) {
        const int local_col = n_warp * 16 + c_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float* dst = s_red + (k_warp * M_BATCH + m) * 128 + local_col;
            dst[0] = acc_lo[m];
            dst[8] = acc_hi[m];
        }
    }
    lds_barrier();

    if (warp_id < M_BATCH) {
        const int m = warp_id;
        const int c4 = lane_id << 2;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll
        for (int kw = 0; kw < K_WARPS; ++kw) {
            const float4 p = *reinterpret_cast<const float4*>(
                s_red + (kw * M_BATCH + m) * 128 + c4);
            v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        }
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        const int global_col = (local_blk << 7) + c4;
        const uint2 svh_u2 = *reinterpret_cast<const uint2*>(svh + global_col);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&svh_u2.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&svh_u2.y);
        const __half2 y01 = __hmul2(__floats2half2_rn(v0, v1), s01);
        const __half2 y23 = __hmul2(__floats2half2_rn(v2, v3), s23);
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&y01);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&y23);
        const uint64_t packed64 = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
        *reinterpret_cast<uint64_t*>(y_out + static_cast<size_t>(m) * N + global_col) = packed64;
    }
}

}  // namespace

void exl3_deltanet_in_proj_fused_fp16(
    const Exl3LinearGpu& w_qkv,
    const Exl3LinearGpu& w_z,
    const __half* d_in_proj_a_w,
    const __half* d_in_proj_b_w,
    const __half* d_conv_w,
    __half* d_conv_state,
    const __half* d_x_norm,
    __half* d_qkv_conv_out,
    __half* d_z_out,
    __half* d_a_out,
    __half* d_b_out,
    int M,
    hipStream_t stream,
    __half* d_first_qkv, size_t state_stride_bytes)
{
    if (state_stride_bytes && (d_first_qkv || state_stride_bytes < 8192 * 3 * sizeof(__half) ||
                               state_stride_bytes % alignof(__half))) {
        throw std::invalid_argument("Invalid independent DeltaNet convolution geometry");
    }
    const size_t x_lds_bytes = static_cast<size_t>(M) * 2048 * sizeof(__half);
    const size_t red_bytes   = static_cast<size_t>(2) * M * 128 * sizeof(float);
    const size_t smem_bytes  = std::max(x_lds_bytes, red_bytes);
    dim3 grid(100);
    dim3 block(512);
    auto launch = [&]<int BITS, int CB>() {
        auto project = [&]<int Rows, bool Independent>() {
            deltanet_in_proj_fused_kernel<BITS, CB, Rows, Independent><<<grid, block, smem_bytes, stream>>>(
                w_qkv.trellis, w_qkv.suh, w_qkv.svh, w_z.trellis, w_z.suh, w_z.svh,
                d_in_proj_a_w, d_in_proj_b_w, d_conv_w, d_conv_state,
                d_x_norm, d_qkv_conv_out, d_z_out, d_a_out, d_b_out, d_first_qkv, state_stride_bytes);
        };
        auto dispatch = [&]<int Rows>() {
            if constexpr (Rows > 1) {
                if (state_stride_bytes) return project.template operator()<Rows, true>();
            }
            project.template operator()<Rows, false>();
        };
        switch (M) {
            case 1: dispatch.template operator()<1>(); break;
            case 2: dispatch.template operator()<2>(); break;
            case 3: dispatch.template operator()<3>(); break;
            case 4: dispatch.template operator()<4>(); break;
            default:
                throw std::invalid_argument("exl3_deltanet_in_proj_fused_fp16: M must be in [1..4]");
        }
    };
    if (w_qkv.codebook == Exl3Codebook::Mul1) {
        if (w_qkv.bpw == 5) launch.template operator()<5, 1>();
        else throw std::invalid_argument("exl3_deltanet_in_proj_fused_fp16: unsupported mul1 bpw");
    } else {
        if (w_qkv.bpw == 6) launch.template operator()<6, 0>();
        else throw std::invalid_argument("exl3_deltanet_in_proj_fused_fp16: unsupported mcg bpw");
    }
    HIP_CHECK(hipGetLastError());
}

void exl3_qsa_qkv_idx_proj_fused_fp16(
    const Exl3LinearGpu& w_q,
    const Exl3LinearGpu& w_k,
    const Exl3LinearGpu& w_v,
    const Exl3LinearGpu* w_idx,
    const __half* d_x_norm,
    __half* d_q_raw_out,
    __half* d_k_out,
    __half* d_v_out,
    __half* d_idx_qk_out,
    int M,
    hipStream_t stream)
{
    const int N_i = (w_idx != nullptr) ? w_idx->N : 0;
    const int total_blks = (w_q.N + w_k.N + w_v.N + N_i) >> 7;
    const size_t x_lds_bytes = static_cast<size_t>(M) * w_q.K * sizeof(__half);
    const size_t red_bytes   = static_cast<size_t>(2) * M * 128 * sizeof(float);
    const size_t smem_bytes  = std::max(x_lds_bytes, red_bytes);
    const uint16_t* i_t = (w_idx != nullptr) ? w_idx->trellis : nullptr;
    const __half*   i_suh = (w_idx != nullptr) ? w_idx->suh : nullptr;
    const __half*   i_svh = (w_idx != nullptr) ? w_idx->svh : nullptr;
    dim3 grid(total_blks);
    dim3 block(512);
    auto launch = [&]<int QKV_BITS, int IDX_BITS, int CB>() {
        switch (M) {
            case 1: qsa_qkv_idx_proj_fused_kernel<QKV_BITS, IDX_BITS, CB, 1><<<grid, block, smem_bytes, stream>>>(
                w_q.trellis, w_q.suh, w_q.svh, w_q.N, d_q_raw_out,
                w_k.trellis, w_k.suh, w_k.svh, w_k.N, d_k_out,
                w_v.trellis, w_v.suh, w_v.svh, w_v.N, d_v_out,
                i_t, i_suh, i_svh, N_i, d_idx_qk_out, d_x_norm, w_q.K); break;
            case 2: qsa_qkv_idx_proj_fused_kernel<QKV_BITS, IDX_BITS, CB, 2><<<grid, block, smem_bytes, stream>>>(
                w_q.trellis, w_q.suh, w_q.svh, w_q.N, d_q_raw_out,
                w_k.trellis, w_k.suh, w_k.svh, w_k.N, d_k_out,
                w_v.trellis, w_v.suh, w_v.svh, w_v.N, d_v_out,
                i_t, i_suh, i_svh, N_i, d_idx_qk_out, d_x_norm, w_q.K); break;
            case 3: qsa_qkv_idx_proj_fused_kernel<QKV_BITS, IDX_BITS, CB, 3><<<grid, block, smem_bytes, stream>>>(
                w_q.trellis, w_q.suh, w_q.svh, w_q.N, d_q_raw_out,
                w_k.trellis, w_k.suh, w_k.svh, w_k.N, d_k_out,
                w_v.trellis, w_v.suh, w_v.svh, w_v.N, d_v_out,
                i_t, i_suh, i_svh, N_i, d_idx_qk_out, d_x_norm, w_q.K); break;
            case 4: qsa_qkv_idx_proj_fused_kernel<QKV_BITS, IDX_BITS, CB, 4><<<grid, block, smem_bytes, stream>>>(
                w_q.trellis, w_q.suh, w_q.svh, w_q.N, d_q_raw_out,
                w_k.trellis, w_k.suh, w_k.svh, w_k.N, d_k_out,
                w_v.trellis, w_v.suh, w_v.svh, w_v.N, d_v_out,
                i_t, i_suh, i_svh, N_i, d_idx_qk_out, d_x_norm, w_q.K); break;
            default:
                throw std::invalid_argument("exl3_qsa_qkv_idx_proj_fused_fp16: M must be in [1..4]");
        }
    };
    const int idx_bpw = (w_idx != nullptr) ? w_idx->bpw : w_q.bpw;
    if (w_q.codebook == Exl3Codebook::Mul1) {
        if (w_q.bpw == 5 && idx_bpw == 6) launch.template operator()<5, 6, 1>();
        else if (w_q.bpw == 4 && idx_bpw == 4) launch.template operator()<4, 4, 1>();
        else throw std::invalid_argument("exl3_qsa_qkv_idx_proj_fused_fp16: unsupported mul1 bpw");
    } else {
        if (w_q.bpw == 6 && idx_bpw == 6) launch.template operator()<6, 6, 0>();
        else throw std::invalid_argument("exl3_qsa_qkv_idx_proj_fused_fp16: unsupported mcg bpw");
    }
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
