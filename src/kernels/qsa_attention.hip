#include "kernels/qsa_attention.hpp"
#include "core/qprof.hpp"
#include "core/hip_utils.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <rocprim/block/block_radix_sort.hpp>

namespace qwen4 {

namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2   = 0.69314718055994530942f;

// LDS-only workgroup barrier on gfx1201: avoids unnecessary global_inv (L1D flush)
// and allows software-pipelined global loads to remain in flight across the barrier.
__device__ __forceinline__ void qsa_lds_barrier() {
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

__device__ __forceinline__ float qsa_fdot2_h2(__half2 a, __half2 b, float acc) {
    fp16x2_t va = *reinterpret_cast<const fp16x2_t*>(&a);
    fp16x2_t vb = *reinterpret_cast<const fp16x2_t*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

// Zero-LDS Wave32 register-file butterfly helpers for gfx1201 (RDNA 4):
//   off=1,2: 1-cycle DPP quad_perm (0xB1, 0x4E)
//   off=4,8: 2-cycle v_permlane16_b32
//   off=16:  2-cycle v_permlanex16_b32
__device__ __forceinline__ float lane_xor1_f32(float v) {
    int r = __builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true);
    return __int_as_float(r);
}
__device__ __forceinline__ float lane_xor2_f32(float v) {
    int r = __builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true);
    return __int_as_float(r);
}
__device__ __forceinline__ float lane_xor4_f32(float v) {
    int vi = __float_as_int(v);
    int r = __builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false);
    return __int_as_float(r);
}
__device__ __forceinline__ float lane_xor8_f32(float v) {
    int vi = __float_as_int(v);
    int r = __builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false);
    return __int_as_float(r);
}
__device__ __forceinline__ float lane_xor16_f32(float v) {
    int vi = __float_as_int(v);
    int r = __builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(r);
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, lane_xor1_f32(v));
    v = fmaxf(v, lane_xor2_f32(v));
    v = fmaxf(v, lane_xor4_f32(v));
    v = fmaxf(v, lane_xor8_f32(v));
    v = fmaxf(v, lane_xor16_f32(v));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += lane_xor1_f32(v);
    v += lane_xor2_f32(v);
    v += lane_xor4_f32(v);
    v += lane_xor8_f32(v);
    v += lane_xor16_f32(v);
    return v;
}

__device__ __forceinline__ uint32_t warp_prefix_sum_u32(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Quantize one 32-element group using a single Wave32 (1 elem/lane).
// Group type selects INT4 (18 B, [-7..7] biased +8, nibble packed) or
// INT8 (36 B, [-127..127], one byte per lane).
template <typename Grp>
__device__ __forceinline__ void quantize_group32_wave32(
    float val, int lane, Grp* dst)
{
    float amax = warp_max(fabsf(val));
    if constexpr (sizeof(Grp) == sizeof(Int4Group32)) {
        float scale = (amax > 1e-8f) ? (amax / 7.0f) : 1.0f;
        float inv_scale = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
        int q = __float2int_rn(val * inv_scale);
        q = max(-7, min(7, q)) + 8;  // bias to [1..15]

        // Pack pairs of lanes (2*i, 2*i+1) into uint8_t
        int partner = __shfl_xor(q, 1, 32);
        if ((lane & 1) == 0) {
            dst->q[lane >> 1] = static_cast<uint8_t>((q & 0xF) | ((partner & 0xF) << 4));
        }
        if (lane == 0) {
            dst->scale = __float2half_rn(scale);
        }
    } else {
        float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * inv_scale);
        q = max(-127, min(127, q));
        dst->q[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst->scale = __float2half_rn(scale);
        }
    }
}

template <typename Grp>
__global__ __launch_bounds__(256)
void kv_cache_append_int4_batch_kernel(
    const __half* __restrict__ k_batch,
    const __half* __restrict__ v_batch,
    const int32_t* __restrict__ page_table,
    Grp* __restrict__ k_pages,
    Grp* __restrict__ v_pages,
    int start_pos,
    const QsaStepMeta* __restrict__ step_meta,
    int num_kv_heads,
    int head_dim,
    int page_tokens)
{
    if (step_meta != nullptr) {
        start_pos = step_meta->start_pos;
    }
    // 1 Wave32 per (kv_head, group32), grid.y = M.
    const int m = blockIdx.y;
    const int groups_per_head = head_dim >> 5;
    const int wave_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int total_waves = num_kv_heads * groups_per_head;
    if (wave_global >= total_waves) return;

    const int lane = threadIdx.x & 31;
    const int h = wave_global / groups_per_head;
    const int g = wave_global % groups_per_head;

    const int token_pos = start_pos + m;
    const int logical_page = token_pos / page_tokens;
    const int offset_in_page = token_pos % page_tokens;
    const int phys_page = page_table[logical_page];

    const size_t dst_idx =
        ((static_cast<size_t>(phys_page) * page_tokens + offset_in_page) * num_kv_heads + h) *
            groups_per_head + g;

    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * head_dim;
    const int elem_idx = h * head_dim + g * 32 + lane;
    quantize_group32_wave32(__half2float(k_batch[m * kv_stride + elem_idx]), lane, &k_pages[dst_idx]);
    quantize_group32_wave32(__half2float(v_batch[m * kv_stride + elem_idx]), lane, &v_pages[dst_idx]);
}

__global__ __launch_bounds__(128)
void qsa_indexer_append_k_kernel(
    const __half* __restrict__ idx_k,
    Int8Vec128* __restrict__ cache,
    int compressed_idx)
{
    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float v = __half2float(idx_k[tid]);
    float amax = warp_max(fabsf(v));
    __shared__ float s_max[4];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float gmax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
    float inv_scale = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;

    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    cache[compressed_idx].q[tid] = static_cast<int8_t>(q);
    if (tid == 0) cache[compressed_idx].scale = __float2half_rn(scale);
}

// Helper: interleaved M-RoPE rotation on 128-dim vector in LDS (rotary_dim=64, section=[11,11,10]).
__device__ __forceinline__ float apply_idx_mrope_128(
    const float* s_vec, int d, const int32_t pos3[3], float rope_theta)
{
    if (d >= 64) return s_vec[d];
    const int pair = (d < 32) ? d : (d - 32);
    int axis = pair % 3;
    if (axis == 2 && (pair / 3) >= 10) axis = 0;
    const float pos = static_cast<float>(pos3[axis]);
    // exp2f/log2f map to single MUFU instructions; powf was a multi-instruction
    // software routine executed for every (token, head, dim<64).
    const float inv_freq = exp2f(log2f(rope_theta) * (static_cast<float>(-pair) / 32.0f));
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    const float x0 = s_vec[pair];
    const float x1 = s_vec[pair + 32];
    return (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
}

// Single-block (128 threads) fused QSA Indexer Q norm+RoPE + K group-4 mean-pool/norm/RoPE/INT8 append.
__global__ __launch_bounds__(128)
void qsa_indexer_prep_qk_update_k_kernel(
    const __half* __restrict__ idx_qk,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ page_table,
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    int M,
    QsaIndexerTailState* __restrict__ tail,
    Int8Vec128* __restrict__ idx_k_cache,
    __half* __restrict__ idx_q_out,
    int page_tokens,
    float eps,
    float rope_theta)
{
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;    // 0..3
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;

    __shared__ float s_vec[128];
    __shared__ float s_warp[4];

    // 1. Prepare idx_q [4, 128] for token m_q = M - 1: centered RMSNorm (1+w) + partial M-RoPE(64)
    if (idx_q_out != nullptr) {
        const int m_q = M - 1;
        const int32_t q_pos[3] = {
            pos_ids[m_q * 3 + 0],
            pos_ids[m_q * 3 + 1],
            pos_ids[m_q * 3 + 2]
        };
        const float wq = 1.0f + __half2float(q_norm_w[d]);
        const __half* q_src_base = idx_qk + static_cast<size_t>(m_q) * 640;

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float x = __half2float(q_src_base[h * 128 + d]);
            float wsum = warp_sum(x * x);
            if (lane == 0) s_warp[warp] = wsum;
            __syncthreads();
            const float inv_rms = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) + eps);
            s_vec[d] = x * inv_rms * wq;
            __syncthreads();
            const float q_rot = apply_idx_mrope_128(s_vec, d, q_pos, rope_theta);
            idx_q_out[h * 128 + d] = __float2half_rn(q_rot);
            __syncthreads();
        }
    }

    // 2. Update K group-4 compression tail for m = 0..M-1; commit completed groups to idx_k_cache
    const float wk = 1.0f + __half2float(k_norm_w[d]);
    for (int m = 0; m < M; ++m) {
        const int p = start_pos + m;
        const int slot = p & 3;
        const __half raw_kh = idx_qk[static_cast<size_t>(m) * 640 + 512 + d];
        tail->raw_k[slot * 128 + d] = raw_kh;
        if (slot == 0 && d < 3) {
            tail->group_start_pos[d] = pos_ids[m * 3 + d];
        }
        __syncthreads();

        if (slot == 3) {
            const float mean_k = 0.25f * (
                __half2float(tail->raw_k[0 * 128 + d]) +
                __half2float(tail->raw_k[1 * 128 + d]) +
                __half2float(tail->raw_k[2 * 128 + d]) +
                __half2float(raw_kh));
            float wsum = warp_sum(mean_k * mean_k);
            if (lane == 0) s_warp[warp] = wsum;
            __syncthreads();
            const float inv_rms = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) + eps);
            s_vec[d] = mean_k * inv_rms * wk;
            __syncthreads();

            const int32_t g_pos[3] = {
                tail->group_start_pos[0],
                tail->group_start_pos[1],
                tail->group_start_pos[2]
            };
            const float k_rot = apply_idx_mrope_128(s_vec, d, g_pos, rope_theta);
            float wmax = warp_max(fabsf(k_rot));
            if (lane == 0) s_warp[warp] = wmax;
            __syncthreads();
            const float gmax = fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3]));
            const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
            const float inv_scale = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
            int qv = max(-127, min(127, __float2int_rn(k_rot * inv_scale)));

            const int logical_g = p >> 2;
            int phys_g = logical_g;
            if (page_table != nullptr && page_tokens == 16) {
                phys_g = (page_table[logical_g >> 2] << 2) | (logical_g & 3);
            }
            idx_k_cache[phys_g].q[d] = static_cast<int8_t>(qv);
            if (d == 0) idx_k_cache[phys_g].scale = __float2half_rn(scale);
            __syncthreads();
        }
    }
}

// Shift signed bytes to [0,255], inject them into the binary16 mantissa
// of 1024 and subtract 1152. Every int8 is represented exactly.
__device__ __forceinline__ void unpack_i8(uint32_t word, __half2& a, __half2& b) {
    const uint32_t p = word ^ 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64006400u, p, 0x05010500u);
    const uint32_t hi = __builtin_amdgcn_perm(0x64006400u, p, 0x05030502u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    a = __hadd2(__builtin_bit_cast(__half2, lo), bias);
    b = __hadd2(__builtin_bit_cast(__half2, hi), bias);
}

// Fixed-grid (HIP Graph safe!) grid-stride QSA indexer scorer reading complete_groups from step_meta.
__global__ __launch_bounds__(256)
void qsa_indexer_score_devpos_kernel(
    const __half* __restrict__ idx_q,        // [4, 128]
    const Int8Vec128* __restrict__ idx_k,    // [max_compressed]
    const int32_t* __restrict__ page_table,  // [max_pages] (nullable)
    const QsaStepMeta* __restrict__ step_meta,
    int host_complete_groups,
    int block_budget,
    int page_tokens,
    float* __restrict__ scores)
{
    const int complete_groups = (step_meta != nullptr) ? step_meta->complete_groups : host_complete_groups;
    if (complete_groups <= block_budget) return;  // Fast early exit when all blocks fit in budget!

    __shared__ __half2 s_q[4][64];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_q[i >> 6][i & 63] = *reinterpret_cast<const __half2*>(idx_q + (i << 1));
    }
    qsa_lds_barrier();

    const int lane = threadIdx.x & 31;
    const int lane2 = lane << 1;
    const int base = lane << 2;
    const int warp_start = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int warp_stride = gridDim.x * (blockDim.x >> 5);

    const __half2 q0a = s_q[0][lane2]; const __half2 q0b = s_q[0][lane2 + 1];
    const __half2 q1a = s_q[1][lane2]; const __half2 q1b = s_q[1][lane2 + 1];
    const __half2 q2a = s_q[2][lane2]; const __half2 q2b = s_q[2][lane2 + 1];
    const __half2 q3a = s_q[3][lane2]; const __half2 q3b = s_q[3][lane2 + 1];

    constexpr float kInvSqrt128 = 0.08838834764831845f;

    // One wave reads the four keys of a page. Stage all reads before
    // the reductions so the page-table dependency is paid once per page.
    for (int first = warp_start * 4; first < complete_groups; first += warp_stride * 4) {
        const int phys = (page_table && page_tokens == 16)
            ? page_table[first >> 2] << 2 : first;
        uint32_t keys[4];
        float scales[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (first + i < complete_groups) {
                const auto& k = idx_k[phys + i];
                scales[i] = __half2float(k.scale) * kInvSqrt128;
                keys[i] = *reinterpret_cast<const uint32_t*>(k.q + base);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (first + i >= complete_groups) break;
            const uint32_t pk = keys[i];
            const int g = first + i;
            const float k_scale = scales[i];
            __half2 ka, kb2;
            unpack_i8(pk, ka, kb2);

            float d0 = qsa_fdot2_h2(q0b, kb2, qsa_fdot2_h2(q0a, ka, 0.0f));
            float d1 = qsa_fdot2_h2(q1b, kb2, qsa_fdot2_h2(q1a, ka, 0.0f));
            float d2 = qsa_fdot2_h2(q2b, kb2, qsa_fdot2_h2(q2a, ka, 0.0f));
            float d3 = qsa_fdot2_h2(q3b, kb2, qsa_fdot2_h2(q3a, ka, 0.0f));
            d0 = warp_sum(d0) * k_scale;
            d1 = warp_sum(d1) * k_scale;
            d2 = warp_sum(d2) * k_scale;
            d3 = warp_sum(d3) * k_scale;
            if (lane == 0) {
                scores[g] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
    }
}

// Shared exact top-K selector (512 threads):
//   - Fuses ReLU zero-partition + 11-bit MSB histogram in 1 pass (0 LDS atomics on +0.0f)
//   - Parallel 32-lane Wave32 bin finder + 10-bit Pass 1 & 11-bit Pass 2 (early-exits when c == rem)
//   - Zero-barrier atomic emit + Wave32-register/LDS bitonic sort when <= 1024 blocks & ties fit,
//     with exact tile prefix-sum ordered emit fallback otherwise.
__device__ __forceinline__ uint32_t qsa_warp_find_bin_desc(
    const uint32_t* __restrict__ s_hist,
    int lo_bkt,
    int hi_bkt,
    int lane,
    int& io_rem,
    int& out_chosen_cnt)
{
    uint32_t chosen = static_cast<uint32_t>(lo_bkt);
    int chosen_cnt = 0;
    for (int chunk_hi = hi_bkt; chunk_hi >= lo_bkt; chunk_hi -= 32) {
        const int b = chunk_hi - lane;  // lane 0 = highest bin in chunk
        const uint32_t c = (b >= lo_bkt) ? s_hist[b] : 0u;
        const uint32_t inc = warp_prefix_sum_u32(c, lane);
        const uint32_t chunk_sum = __shfl(inc, 31, 32);
        if (static_cast<int>(chunk_sum) >= io_rem) {
            const uint32_t prev = inc - c;
            const bool match = (b >= lo_bkt) &&
                               (static_cast<int>(prev) < io_rem) &&
                               (static_cast<int>(inc) >= io_rem);
            const uint64_t ballot = __ballot(match);
            const int win_lane = (ballot != 0ULL) ? (__ffsll(static_cast<long long>(ballot)) - 1) : 0;
            io_rem -= static_cast<int>(__shfl(prev, win_lane, 32));
            chosen = static_cast<uint32_t>(chunk_hi - win_lane);
            chosen_cnt = static_cast<int>(__shfl(c, win_lane, 32));
            break;
        }
        io_rem -= static_cast<int>(chunk_sum);
    }
    out_chosen_cnt = chosen_cnt;
    return chosen;
}
// QSA scores are sums of ReLUs. Pool each disjoint set of four scores by
// maximum. The 512th largest pooled score is a lower bound on the true
// 512th score. Round the bound down, then rank the survivors at full precision.
// A wide cutoff bucket falls back to the general selector below.
__device__ __forceinline__ bool qsa_select_512(
    const float* scores, int n, int32_t* selected)
{
    using Rank = rocprim::block_radix_sort<uint64_t, 512, 2>;
    using Reorder = rocprim::block_radix_sort<uint32_t, 512, 1>;
    union Storage {
        uint32_t hist[2048];
        uint64_t keys[1024];
        Rank::storage_type rank;
        Reorder::storage_type reorder;
    };
    __shared__ Storage s;
    __shared__ uint32_t cutoff, count, totals[16];
    const int t = threadIdx.x;
    const int lane = t & 31;
    for (int i = t; i < 2048; i += 512) s.hist[i] = 0;
    if (t == 0) count = cutoff = 0;
    __syncthreads();

    // Seven mantissa bits per exponent, clamped to [2^-6, 2^10).
    // A partial vector can only raise the true cutoff, so omit it here.
    constexpr uint32_t base = (127 - 6) * 128;
    const auto* vec = reinterpret_cast<const float4*>(scores);
    const int tail = (n & ~3) + t;
    bool any = tail < n && scores[tail] > 0.0f;
    #pragma unroll 4
    for (int i = t; i < n / 4; i += 512) {
        const float4 v = vec[i];
        const float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (m > 0.0f) {
            const uint32_t b = min(max(__float_as_uint(m) >> 16, base) - base, 2047u);
            atomicAdd(&s.hist[2047 - b], 1u);
            any = true;
        }
    }
    if (!__syncthreads_or(any)) {
        selected[t] = t;
        return true;
    }

    // Scan in descending score order, four buckets per lane.
    const uint4 h = reinterpret_cast<const uint4*>(s.hist)[t];
    const uint32_t sum = h.x + h.y + h.z + h.w;
    const uint32_t inc = warp_prefix_sum_u32(sum, lane);
    if (lane == 31) totals[t >> 5] = inc;
    __syncthreads();
    const uint32_t waves = warp_prefix_sum_u32(lane < 16 ? totals[lane] : 0, lane);
    const uint32_t start = t >= 32 ? __shfl(waves, (t >> 5) - 1) : 0;
    const uint32_t rem = 512 - (start + inc - sum);
    if (rem > 0 && rem <= sum) {
        const int k = (rem > h.x) + (rem > h.x + h.y) + (rem > h.x + h.y + h.z);
        const uint32_t b = 2047 - (t * 4 + k);
        // At least one score survives per pooled maximum in the chosen bins.
        const uint32_t through = k == 0 ? h.x : k == 1 ? h.x + h.y : k == 2 ? h.x + h.y + h.z : sum;
        if (through - rem > 512) cutoff = UINT32_MAX;
        else if (b) cutoff = (base + b) << 16;
    }
    __syncthreads();

    if (cutoff == UINT32_MAX) return false;

    // A zero cutoff needs all positive scores and only the first 512
    // positions for zero ties. Reverse the 17-bit index to prefer lower IDs.
    constexpr uint32_t mask = (1u << 17) - 1;
    auto emit = [&](int i, float v) {
        if (v >= __uint_as_float(cutoff) && (i < 512 || v > 0.0f)) {
            const uint32_t j = atomicAdd(&count, 1u);
            const uint64_t bits = __float_as_uint(v) & 0x7fffffffu;
            if (j < 1024) s.keys[j] = (bits << 17) | (mask - i);
        }
    };
    #pragma unroll 4
    for (int i = t; i < n / 4; i += 512) {
        const float4 v = vec[i];
        emit(i * 4, v.x);
        emit(i * 4 + 1, v.y);
        emit(i * 4 + 2, v.z);
        emit(i * 4 + 3, v.w);
    }
    if (tail < n) emit(tail, scores[tail]);
    __syncthreads();
    if (count > 1024 || count < 512) return false;

    uint64_t keys[2];
    for (int i = 0; i < 2; ++i) keys[i] = t * 2 + i < count ? s.keys[t * 2 + i] : 0;
    __syncthreads();
    Rank().sort_desc(keys, s.rank, 0, 49);
    __syncthreads();

    // Restore chronological order so attention uses the same reduction order.
    if (t < 256) {
        for (int i = 0; i < 2; ++i) s.hist[t * 2 + i] = mask - (keys[i] & mask);
    }
    __syncthreads();
    uint32_t id[1] = {s.hist[t]};
    __syncthreads();
    Reorder().sort(id, s.reorder, 0, 17);
    selected[t] = id[0];
    return true;
}

__device__ __forceinline__ void qsa_block_select_topk(
    const float* __restrict__ scores,
    int complete_groups,
    int block_budget,
    bool has_tail,
    int32_t* __restrict__ selected_blocks)
{
    constexpr int kThreads = 512;
    constexpr int kWarps = kThreads >> 5;
    constexpr uint32_t kZeroOrdered = 0x80000000u;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (complete_groups <= block_budget) {
        const int total_blks = complete_groups + (has_tail ? 1 : 0);
        for (int i = tid; i < total_blks; i += kThreads) {
            selected_blocks[i] = i;
        }
        return;
    }

    if (block_budget == 512 && complete_groups >= 4096 && complete_groups <= 131072 &&
        (reinterpret_cast<uintptr_t>(scores) & 15u) == 0 &&
        qsa_select_512(scores, complete_groups, selected_blocks)) {
        if (tid == 0 && has_tail) selected_blocks[512] = complete_groups;
        return;
    }
    const int k_sel = block_budget;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_rem_k;
    __shared__ int s_zero_mode;   // 0 = positive (>0), 1 = exact +0.0f thresh, 2 = negative (<0)
    __shared__ int s_fast_done;   // non-zero when exact threshold requires no tie-breaking & k_sel <= 1024
    __shared__ uint32_t s_warp_sums[kWarps];
    __shared__ uint32_t s_warp_eq0[kWarps];
    __shared__ uint32_t s_out_cnt;
    __shared__ int32_t s_sel_ids[1024];

    for (int i = tid; i < 2048; i += kThreads) s_hist[i] = 0u;
    __syncthreads();

    uint32_t my_gt0 = 0u, my_eq0 = 0u;
    for (int i = tid; i < complete_groups; i += kThreads) {
        const uint32_t key = float_to_ordered_u32(scores[i]);
        if (key > kZeroOrdered) {
            ++my_gt0;
            atomicAdd(&s_hist[key >> 21], 1u);
        } else if (key == kZeroOrdered) {
            ++my_eq0;
        } else {
            atomicAdd(&s_hist[key >> 21], 1u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_gt0 += __shfl_xor(my_gt0, off, 32);
        my_eq0 += __shfl_xor(my_eq0, off, 32);
    }
    if (lane == 0) {
        s_warp_sums[warp_id] = my_gt0;
        s_warp_eq0[warp_id]  = my_eq0;
    }
    __syncthreads();

    if (warp_id == 0) {
        uint32_t g0 = (lane < kWarps) ? s_warp_sums[lane] : 0u;
        uint32_t e0 = (lane < kWarps) ? s_warp_eq0[lane]  : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_xor(g0, off, 32);
            e0 += __shfl_xor(e0, off, 32);
        }
        if (static_cast<int>(g0) >= k_sel) {
            int rem = k_sel;
            int chosen_cnt = 0;
            const uint32_t chosen = qsa_warp_find_bin_desc(s_hist, 1024, 2047, lane, rem, chosen_cnt);
            if (lane == 0) {
                s_fast_done = (chosen_cnt == rem && k_sel <= 1024) ? 1 : 0;
                s_out_cnt = 0u;
                s_zero_mode = 0;
                s_rem_k = rem;
                s_prefix = chosen << 21;
                s_prefix_mask = 0xFFE00000u;
            }
        } else if (static_cast<int>(g0 + e0) >= k_sel) {
            if (lane == 0) {
                s_fast_done = (static_cast<int>(g0 + e0) == k_sel && k_sel <= 1024) ? 1 : 0;
                s_out_cnt = 0u;
                s_zero_mode = 1;
                s_prefix = kZeroOrdered;
                s_prefix_mask = 0xFFFFFFFFu;
                s_rem_k = k_sel - static_cast<int>(g0);
            }
        } else {
            int rem = k_sel - static_cast<int>(g0 + e0);
            int chosen_cnt = 0;
            const uint32_t chosen = qsa_warp_find_bin_desc(s_hist, 0, 1023, lane, rem, chosen_cnt);
            if (lane == 0) {
                s_fast_done = (chosen_cnt == rem && k_sel <= 1024) ? 1 : 0;
                s_out_cnt = 0u;
                s_zero_mode = 2;
                s_rem_k = rem;
                s_prefix = chosen << 21;
                s_prefix_mask = 0xFFE00000u;
            }
        }
    }
    __syncthreads();

    if (s_zero_mode != 1 && s_fast_done == 0) {
        const int zmode = s_zero_mode;
        // Pass 1: bits [20..11] (10 bits -> 1024 bins); Pass 2: bits [10..0] (11 bits -> 2048 bins)
        #pragma unroll
        for (int pass = 1; pass <= 2; ++pass) {
            if (s_fast_done != 0) break;
            const uint32_t shift = (pass == 1) ? 11u : 0u;
            const int num_bins   = (pass == 1) ? 1024 : 2048;
            const uint32_t bmask = static_cast<uint32_t>(num_bins - 1);

            for (int i = tid; i < num_bins; i += kThreads) s_hist[i] = 0u;
            __syncthreads();

            const uint32_t prefix = s_prefix;
            const uint32_t pmask  = s_prefix_mask;
            for (int i = tid; i < complete_groups; i += kThreads) {
                const uint32_t key = float_to_ordered_u32(scores[i]);
                if (zmode == 0) {
                    if (key <= kZeroOrdered) continue;
                } else {
                    if (key >= kZeroOrdered) continue;
                }
                if ((key & pmask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();

            if (warp_id == 0) {
                int rem = s_rem_k;
                int chosen_cnt = 0;
                const uint32_t chosen = qsa_warp_find_bin_desc(
                    s_hist, 0, num_bins - 1, lane, rem, chosen_cnt);
                if (lane == 0) {
                    s_rem_k = rem;
                    s_prefix = prefix | (chosen << shift);
                    s_prefix_mask = pmask | (bmask << shift);
                    if (chosen_cnt == rem && k_sel <= 1024) s_fast_done = 1;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t threshold = s_prefix;
    const int zmode = s_zero_mode;

    if (s_fast_done != 0 && k_sel <= 1024) {
        // Zero-barrier atomic emit into LDS followed by Wave32 register / LDS bitonic sort
        for (int i = tid; i < complete_groups; i += kThreads) {
            const uint32_t key = float_to_ordered_u32(scores[i]);
            const bool take = (zmode == 0)
                ? (key > kZeroOrdered && key >= threshold)
                : (key >= threshold);
            if (take) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(k_sel)) {
                    s_sel_ids[pos] = i;
                }
            }
        }
        __syncthreads();

        int P = 1;
        while (P < k_sel) P <<= 1;
        const int emitted = min(k_sel, static_cast<int>(s_out_cnt));
        for (int i = emitted + tid; i < P; i += kThreads) {
            s_sel_ids[i] = INT32_MAX;
        }
        qsa_lds_barrier();

        if (P <= 512) {
            int32_t xr = (tid < P) ? s_sel_ids[tid] : 0;
            const int max_wk = min(P, 32);
            for (int k = 2; k <= max_wk; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int32_t yr = __shfl_xor(xr, j, 32);
                    const bool up = ((lane & j) == 0);
                    const bool dir_asc = ((tid & k) == 0);
                    xr = (up == dir_asc) ? min(xr, yr) : max(xr, yr);
                }
            }
            if (tid < P) s_sel_ids[tid] = xr;
            qsa_lds_barrier();

            for (int k = 64; k <= P; k <<= 1) {
                for (int j = k >> 1; j >= 32; j >>= 1) {
                    for (int t = tid; t < (P >> 1); t += kThreads) {
                        const int i = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                        const int ixj = i | j;
                        const int32_t a = s_sel_ids[i];
                        const int32_t b = s_sel_ids[ixj];
                        const bool dir_asc = ((i & k) == 0);
                        if (dir_asc ? (a > b) : (a < b)) {
                            s_sel_ids[i] = b;
                            s_sel_ids[ixj] = a;
                        }
                    }
                    qsa_lds_barrier();
                }
                int32_t xl = (tid < P) ? s_sel_ids[tid] : 0;
                const bool dir_asc = ((tid & k) == 0);
                #pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const int32_t yl = __shfl_xor(xl, j, 32);
                    const bool up = ((lane & j) == 0);
                    xl = (up == dir_asc) ? min(xl, yl) : max(xl, yl);
                }
                if (tid < P) s_sel_ids[tid] = xl;
                qsa_lds_barrier();
            }
        } else {
            for (int k = 2; k <= P; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int t = tid; t < (P >> 1); t += kThreads) {
                        const int i = ((t & ~(j - 1)) << 1) | (t & (j - 1));
                        const int ixj = i | j;
                        const int32_t a = s_sel_ids[i];
                        const int32_t b = s_sel_ids[ixj];
                        const bool dir_asc = ((i & k) == 0);
                        if (dir_asc ? (a > b) : (a < b)) {
                            s_sel_ids[i] = b;
                            s_sel_ids[ixj] = a;
                        }
                    }
                    qsa_lds_barrier();
                }
            }
        }
        for (int i = tid; i < k_sel; i += kThreads) {
            selected_blocks[i] = s_sel_ids[i];
        }
        if (tid == 0 && has_tail) {
            selected_blocks[k_sel] = complete_groups;
        }
        return;
    }

    // Exact ascending tie-breaking fallback when s_eq_total > eq_allowed (or k_sel > 1024)
    const int eq_allowed = s_rem_k;
    int eq_emitted = 0;
    int out_emitted = 0;

    for (int base = 0; base < complete_groups && out_emitted < k_sel; base += kThreads) {
        const int idx = base + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (idx < complete_groups) {
            const uint32_t key = float_to_ordered_u32(scores[idx]);
            is_gt = (key > threshold) ? 1u : 0u;
            is_eq = (key == threshold) ? 1u : 0u;
        }

        uint32_t eq_inc = warp_prefix_sum_u32(is_eq, lane);
        if (lane == 31) s_warp_sums[warp_id] = eq_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wv = (lane < kWarps) ? s_warp_sums[lane] : 0u;
            wv = warp_prefix_sum_u32(wv, lane);
            if (lane < kWarps) s_warp_sums[lane] = wv;
        }
        __syncthreads();
        const uint32_t eq_warp_off = (warp_id > 0) ? s_warp_sums[warp_id - 1] : 0u;
        const uint32_t eq_rank = eq_warp_off + eq_inc - is_eq;
        const int tile_eq_total = static_cast<int>(s_warp_sums[kWarps - 1]);

        const uint32_t take =
            (is_gt || (is_eq && (eq_emitted + static_cast<int>(eq_rank) < eq_allowed))) ? 1u : 0u;
        __syncthreads();

        uint32_t sel_inc = warp_prefix_sum_u32(take, lane);
        if (lane == 31) s_warp_sums[warp_id] = sel_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wv = (lane < kWarps) ? s_warp_sums[lane] : 0u;
            wv = warp_prefix_sum_u32(wv, lane);
            if (lane < kWarps) s_warp_sums[lane] = wv;
        }
        __syncthreads();
        const uint32_t sel_warp_off = (warp_id > 0) ? s_warp_sums[warp_id - 1] : 0u;
        const uint32_t sel_rank = sel_warp_off + sel_inc - take;
        const int tile_sel_total = static_cast<int>(s_warp_sums[kWarps - 1]);

        if (take) {
            const int dst = out_emitted + static_cast<int>(sel_rank);
            if (dst < k_sel) selected_blocks[dst] = idx;
        }
        eq_emitted += tile_eq_total;
        out_emitted += tile_sel_total;
        __syncthreads();
    }

    // Always append unfinished tail group so current token attends to itself & recent group tokens!
    if (tid == 0 && has_tail) {
        selected_blocks[k_sel] = complete_groups;
    }
}

// Device-pos exact top-K selector with automatic iota fast path + unfinished tail block inclusion!
__global__ __launch_bounds__(512)
void qsa_indexer_select_devpos_kernel(
    const float* __restrict__ scores,
    const QsaStepMeta* __restrict__ step_meta,
    int host_complete_groups,
    int host_max_seq,
    int block_budget,
    int M,
    int32_t* __restrict__ selected_blocks)
{
    const int max_seq = (step_meta != nullptr) ? (step_meta->start_pos + M) : host_max_seq;
    const int complete_groups = (step_meta != nullptr) ? step_meta->complete_groups : host_complete_groups;
    const bool has_tail = ((max_seq & 3) != 0);
    qsa_block_select_topk(scores, complete_groups, block_budget, has_tail, selected_blocks);
}

// Batched WMMA QSA Indexer Scorer (100% HIP-Graph safe, 2x Key Reuse, Raw INT8 LDS!):
//   Grid: dim3(groups, (B + 7) / 8), Block: dim3(128) (4 Wave32s)
//   Each blockIdx.y handles up to 8 tokens (32 query rows = 2x 16-row Q tiles cached in VGPRs).
//   Eight lanes cooperate per key, staging 16 keys per wave with four uint4
//   loads per lane. Both WMMA query tiles share the unpacked keys.
__global__ __launch_bounds__(128)
void qsa_indexer_score_batch_wmma_kernel(
    const __half* __restrict__ idx_q_batch,  // [M, 4, 128]
    const Int8Vec128* __restrict__ idx_k,    // [max_compressed]
    const int32_t* __restrict__ page_table,  // [max_pages] (nullable)
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    int b_start,
    int B,
    int block_budget,
    int page_tokens,
    int score_stride,
    float* __restrict__ scores_batch)        // [B, score_stride]
{
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;
    const int b_base = blockIdx.y * 8;
    if (b_base >= B) return;

    const int q_tok_count = min(8, B - b_base);
    const bool has_hi_quad = (q_tok_count > 4);
    const int comp_limit = (start_pos + b_start + b_base + q_tok_count) >> 2;
    if (comp_limit <= block_budget) return;

    const int tid = threadIdx.x;     // 0..127
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;       // 0..31
    const int lane_lo = lane & 15;   // 0..15
    const int lane_hi = lane >> 4;   // 0..1

    // Reuse the query tile storage for aligned 16-byte key loads.
    union alignas(16) IdxSmem {
        _Float16 s_Q[32][136];       // 32 rows x 136 halfs (16B aligned row stride!)
        uint32_t s_K[4][16][36];     // [warp][gk][32 u32 + 4 pad]
    };
    __shared__ IdxSmem smem;
    __shared__ float s_scale[4][16];

    // Stage up to 32 query rows (8 tokens x 4 heads) via coalesced uint2 (256B/row)
    const int total_rows = has_hi_quad ? 32 : 16;
    for (int row = warp; row < total_rows; row += 4) {
        const int tok_in_blk = row >> 2;
        const int head = row & 3;
        const int d_base = lane << 2;
        uint2 v = make_uint2(0u, 0u);
        if (tok_in_blk < q_tok_count) {
            const int m_idx = b_start + b_base + tok_in_blk;
            v = *reinterpret_cast<const uint2*>(
                idx_q_batch + (static_cast<size_t>(m_idx) * 4 + head) * 128 + d_base);
        }
        *reinterpret_cast<uint2*>(&smem.s_Q[row][d_base]) = v;
    }
    qsa_lds_barrier();

    // Pin query fragments into VGPRs via 16B-aligned ds_load_b128 (uint4)
    fp16x8_t q_frag0[8];
    fp16x8_t q_frag1[8];
    const int q_k_off = lane_hi * 8;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int k_base = (kt << 4) + q_k_off;
        uint4 v0 = *reinterpret_cast<const uint4*>(&smem.s_Q[lane_lo][k_base]);
        q_frag0[kt] = *reinterpret_cast<const fp16x8_t*>(&v0);
        if (has_hi_quad) {
            uint4 v1 = *reinterpret_cast<const uint4*>(&smem.s_Q[16 + lane_lo][k_base]);
            q_frag1[kt] = *reinterpret_cast<const fp16x8_t*>(&v1);
        }
    }
    qsa_lds_barrier();

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const int g_step = gridDim.x * 64;
    for (int g_base_wg = blockIdx.x * 64; g_base_wg < comp_limit; g_base_wg += g_step) {
        const int g_tile = g_base_wg + warp * 16;

        // Each group of four keys shares a 16-token page.
        #pragma unroll
        for (int page = 0; page < 4; ++page) {
            const int gk = page * 4 + (lane >> 3);
            const int g = g_tile + gk;
            if (g < comp_limit) {
                const int pg = (page_table && page_tokens == 16)
                    ? (page_table[g >> 2] << 2) | (g & 3) : g;
                const Int8Vec128* kb = &idx_k[pg];
                if ((lane & 7) == 0) s_scale[warp][gk] = __half2float(kb->scale);
                reinterpret_cast<uint4*>(smem.s_K[warp][gk])[lane & 7] =
                    reinterpret_cast<const uint4*>(kb->q)[lane & 7];
            }
        }
        // Warp-private LDS wait only: ZERO inter-warp barrier needed!
#if defined(__gfx1200__) || defined(__gfx1201__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
#else
        __syncthreads();
#endif

        fp32x8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        fp32x8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t* sk_row = smem.s_K[warp][lane_lo];
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint2 pk = *reinterpret_cast<const uint2*>(sk_row + (kt << 2) + (lane_hi << 1));
            __half2 values[4];
            unpack_i8(pk.x, values[0], values[1]);
            unpack_i8(pk.y, values[2], values[3]);
            const auto k_frag = __builtin_bit_cast(fp16x8_t, values);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag0[kt], k_frag, acc0);
            if (has_hi_quad) {
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag1[kt], k_frag, acc1);
            }
        }

        const int g_out = g_tile + lane_lo;
        if (g_out < comp_limit) {
            const float ks = s_scale[warp][lane_lo] * kInvSqrt128;
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int tok_in_quad = lane_hi * 2 + pair;
                const int b_idx0 = b_base + tok_in_quad;
                if (b_idx0 < B) {
                    const float sc0 =
                        fmaxf(acc0[pair * 4 + 0] * ks, 0.0f) +
                        fmaxf(acc0[pair * 4 + 1] * ks, 0.0f) +
                        fmaxf(acc0[pair * 4 + 2] * ks, 0.0f) +
                        fmaxf(acc0[pair * 4 + 3] * ks, 0.0f);
                    scores_batch[static_cast<size_t>(b_idx0) * score_stride + g_out] = sc0;
                }
                if (has_hi_quad) {
                    const int b_idx1 = b_base + 4 + tok_in_quad;
                    if (b_idx1 < B) {
                        const float sc1 =
                            fmaxf(acc1[pair * 4 + 0] * ks, 0.0f) +
                            fmaxf(acc1[pair * 4 + 1] * ks, 0.0f) +
                            fmaxf(acc1[pair * 4 + 2] * ks, 0.0f) +
                            fmaxf(acc1[pair * 4 + 3] * ks, 0.0f);
                        scores_batch[static_cast<size_t>(b_idx1) * score_stride + g_out] = sc1;
                    }
                }
            }
        }
    }
}

// Parallel dim3(B) top-K selector (one 512-thread workgroup per token in mini-batch B).
__global__ __launch_bounds__(512)
void qsa_indexer_select_batch_devpos_kernel(
    const float* __restrict__ scores_batch,  // [B, score_stride]
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    int b_start,
    int block_budget,
    int score_stride,
    int sel_stride,
    int32_t* __restrict__ selected_batch)    // [M, sel_stride]
{
    const int b = blockIdx.x;
    const int m = b_start + b;
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;
    const int max_seq = start_pos + m + 1;
    const int complete_groups = max_seq >> 2;
    const bool has_tail = ((max_seq & 3) != 0);
    int32_t* selected_blocks = selected_batch + static_cast<size_t>(m) * sel_stride;
    const float* scores = scores_batch + static_cast<size_t>(b) * score_stride;
    qsa_block_select_topk(scores, complete_groups, block_budget, has_tail, selected_blocks);
}

// Score every compressed indexer block in parallel (1 Wave32 per compressed block).
// Stages idx_q into LDS once per workgroup and uses vectorized uint16 loads for Int8Vec128.
__global__ __launch_bounds__(256)
void qsa_indexer_score_kernel(
    const __half* __restrict__ idx_q,        // [indexer_n_heads, 128]
    const Int8Vec128* __restrict__ idx_k,    // [num_compressed]
    float* __restrict__ scores,              // [num_compressed]
    int num_compressed,
    int indexer_n_heads)
{
    __shared__ float s_q[8][128];
    const int n_heads = min(indexer_n_heads, 8);
    const int total_q = n_heads * 128;
    for (int i = threadIdx.x; i < total_q; i += blockDim.x) {
        s_q[i >> 7][i & 127] = __half2float(idx_q[i]);
    }
    __syncthreads();

    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= num_compressed) return;
    const int lane = threadIdx.x & 31;

    const Int8Vec128* kb = &idx_k[warp_global];
    const float k_scale = __half2float(kb->scale);
    const int base = lane << 2;

    // Int8Vec128::q is 16B aligned -> single coalesced 128B transaction per Wave32!
    const uint32_t pk = *reinterpret_cast<const uint32_t*>(kb->q + base);
    const float k0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * k_scale;
    const float k1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * k_scale;
    const float k2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * k_scale;
    const float k3 = static_cast<float>(static_cast<int8_t>(pk >> 24)) * k_scale;

    float total_score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][base]);
        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        dot = warp_sum(dot) * 0.08838834764831845f;  // / sqrt(128)
        total_score += fmaxf(dot, 0.0f);
    }
    if (lane == 0) scores[warp_global] = total_score;
}

__global__ __launch_bounds__(256)
void qsa_indexer_iota_kernel(int32_t* __restrict__ out_blocks, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_blocks[i] = i;
}

// Pure-GPU, zero-host-sync, zero-extra-scratch exact top-K radix selector (HIP Graph safe!).
// Selects the exact `k_sel` largest entries of `scores[0..num_compressed-1]` and writes their
// indices in strictly ascending order into `selected_blocks[0..k_sel-1]`.
__global__ __launch_bounds__(512)
void qsa_indexer_radix_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_blocks,
    int num_compressed,
    int k_sel)
{
    constexpr int kThreads = 512;
    constexpr int kWarps = kThreads >> 5;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_rem_k;
    __shared__ int s_zero_mode;
    __shared__ uint32_t s_warp_sums[kWarps];
    __shared__ uint32_t s_warp_eq0[kWarps];

    constexpr uint32_t kZeroOrdered = 0x80000000u;
    uint32_t my_gt0 = 0u, my_eq0 = 0u;
    for (int i = tid; i < num_compressed; i += kThreads) {
        const uint32_t key = float_to_ordered_u32(scores[i]);
        if (key > kZeroOrdered) ++my_gt0;
        else if (key == kZeroOrdered) ++my_eq0;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_gt0 += __shfl_xor(my_gt0, off, 32);
        my_eq0 += __shfl_xor(my_eq0, off, 32);
    }
    if (lane == 0) {
        s_warp_sums[warp_id] = my_gt0;
        s_warp_eq0[warp_id]  = my_eq0;
    }
    __syncthreads();

    if (warp_id == 0) {
        uint32_t g0 = (lane < kWarps) ? s_warp_sums[lane] : 0u;
        uint32_t e0 = (lane < kWarps) ? s_warp_eq0[lane]  : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_xor(g0, off, 32);
            e0 += __shfl_xor(e0, off, 32);
        }
        if (lane == 0) {
            s_prefix_mask = 0u;
            if (static_cast<int>(g0) >= k_sel) {
                s_zero_mode = 0;
                s_prefix = 0u;
                s_rem_k = k_sel;
            } else if (static_cast<int>(g0 + e0) >= k_sel) {
                s_zero_mode = 1;
                s_prefix = kZeroOrdered;
                s_rem_k = k_sel - static_cast<int>(g0);
            } else {
                s_zero_mode = 2;
                s_prefix = 0u;
                s_rem_k = k_sel - static_cast<int>(g0 + e0);
            }
        }
    }
    __syncthreads();

    if (s_zero_mode != 1) {
        const int zmode = s_zero_mode;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();

            const uint32_t prefix = s_prefix;
            const uint32_t pmask = s_prefix_mask;
            for (int i = tid; i < num_compressed; i += kThreads) {
                const uint32_t key = float_to_ordered_u32(scores[i]);
                if (zmode == 0) {
                    if (key <= kZeroOrdered) continue;
                } else {
                    if (key >= kZeroOrdered) continue;
                }
                if ((key & pmask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            if (tid == 0) {
                int rem = s_rem_k;
                uint32_t chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    int c = static_cast<int>(s_hist[b]);
                    if (c >= rem) {
                        chosen = static_cast<uint32_t>(b);
                        break;
                    }
                    rem -= c;
                }
                s_rem_k = rem;
                s_prefix = prefix | (chosen << shift);
                s_prefix_mask = pmask | (0xFFu << shift);
            }
            __syncthreads();
        }
    }

    const uint32_t threshold = s_prefix;
    const int eq_allowed = s_rem_k;  // Exact number of ties at `threshold` needed to reach k_sel.

    int eq_emitted = 0;
    int out_emitted = 0;

    // Emit selected indices in strictly ascending order via tiled block prefix sums.
    for (int base = 0; base < num_compressed && out_emitted < k_sel; base += kThreads) {
        const int idx = base + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (idx < num_compressed) {
            const uint32_t key = float_to_ordered_u32(scores[idx]);
            is_gt = (key > threshold) ? 1u : 0u;
            is_eq = (key == threshold) ? 1u : 0u;
        }

        // Block exclusive prefix sum of is_eq
        uint32_t eq_inc = warp_prefix_sum_u32(is_eq, lane);
        if (lane == 31) s_warp_sums[warp_id] = eq_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wv = (lane < kWarps) ? s_warp_sums[lane] : 0u;
            wv = warp_prefix_sum_u32(wv, lane);
            if (lane < kWarps) s_warp_sums[lane] = wv;
        }
        __syncthreads();
        const uint32_t eq_warp_off = (warp_id > 0) ? s_warp_sums[warp_id - 1] : 0u;
        const uint32_t eq_rank = eq_warp_off + eq_inc - is_eq;
        const int tile_eq_total = static_cast<int>(s_warp_sums[kWarps - 1]);

        const uint32_t take =
            (is_gt || (is_eq && (eq_emitted + static_cast<int>(eq_rank) < eq_allowed))) ? 1u : 0u;
        __syncthreads();

        // Block exclusive prefix sum of take
        uint32_t sel_inc = warp_prefix_sum_u32(take, lane);
        if (lane == 31) s_warp_sums[warp_id] = sel_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wv = (lane < kWarps) ? s_warp_sums[lane] : 0u;
            wv = warp_prefix_sum_u32(wv, lane);
            if (lane < kWarps) s_warp_sums[lane] = wv;
        }
        __syncthreads();
        const uint32_t sel_warp_off = (warp_id > 0) ? s_warp_sums[warp_id - 1] : 0u;
        const uint32_t sel_rank = sel_warp_off + sel_inc - take;
        const int tile_sel_total = static_cast<int>(s_warp_sums[kWarps - 1]);

        if (take) {
            const int dst = out_emitted + static_cast<int>(sel_rank);
            if (dst < k_sel) selected_blocks[dst] = idx;
        }
        eq_emitted += tile_eq_total;
        out_emitted += tile_sel_total;
        __syncthreads();
    }
}

// ============================================================================
// Vectorized Wave32 INT4 Dequantizer for one 256-dim KV vector (8 Int4Group32 = 144 B).
//   - Base pointer is guaranteed 16-byte aligned (8 * 18 = 144 bytes per KV head).
//   - Coalesced 32-bit global loads (32 + 4 words = 144 bytes) + 3 wave shuffles.
//   - Bit-exact FP16 unpack: (0x6400 | nibble) - 1032.0h = (nibble - 8) in FP16!
//   - Writes 8 contiguous FP16 elements (1 uint4 = 16 B) per lane -> 0 LDS bank conflicts!
// ============================================================================
__device__ __forceinline__ void dequant_int4_vec256_from_u16(
    uint16_t scale_bits,
    uint16_t lo16,
    uint16_t hi16,
    int lane,
    uint4* __restrict__ dst_lds_u4)
{
    const __half scale_h = *reinterpret_cast<const __half*>(&scale_bits);
    const __half2 scale_h2 = __half2half2(scale_h);
    const uint32_t packed = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);

    // Fast exact FP16 dequant: (1024 + nibble - 1032) * scale = (nibble - 8) * scale
    const __half2 h2_1032 = __float2half2_rn(1032.0f);
    auto unpack2 = [&](uint32_t byte_val) -> uint32_t {
        uint32_t u = (byte_val & 0x000Fu) | ((byte_val & 0x00F0u) << 12) | 0x64006400u;
        __half2 h = *reinterpret_cast<const __half2*>(&u);
        __half2 d = __hmul2(__hsub2(h, h2_1032), scale_h2);
        return *reinterpret_cast<const uint32_t*>(&d);
    };

    dst_lds_u4[lane] = make_uint4(
        unpack2(packed),
        unpack2(packed >> 8),
        unpack2(packed >> 16),
        unpack2(packed >> 24));
}

// INT8 group dequant: q[32] signed int8 -> 8 FP16 per lane via the exact
// binary16 mantissa trick (unpack_i8), scaled by the per-group half scale.
__device__ __forceinline__ void dequant_int8_vec256_from_u32(
    uint16_t scale_bits, uint32_t w0, uint32_t w1, int lane, uint4* __restrict__ dst_lds_u4)
{
    const __half scale_h = *reinterpret_cast<const __half*>(&scale_bits);
    const __half2 s2 = __half2half2(scale_h);
    __half2 a, b, c, d;
    unpack_i8(w0, a, b);
    unpack_i8(w1, c, d);
    a = __hmul2(a, s2); b = __hmul2(b, s2); c = __hmul2(c, s2); d = __hmul2(d, s2);
    dst_lds_u4[lane] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&a),
        *reinterpret_cast<const uint32_t*>(&b),
        *reinterpret_cast<const uint32_t*>(&c),
        *reinterpret_cast<const uint32_t*>(&d));
}

template <typename Grp>
__device__ __forceinline__ void load_dequant_vec256_wave32(
    const Grp* __restrict__ vec_ptr, int lane, uint4* __restrict__ dst_lds_u4)
{
    const int g = lane >> 2;
    const int sub = lane & 3;
    if constexpr (sizeof(Grp) == sizeof(Int4Group32)) {
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(vec_ptr + g);
        dequant_int4_vec256_from_u16(gp[0], gp[1 + (sub << 1)], gp[2 + (sub << 1)], lane, dst_lds_u4);
    } else {
        // Int8Group32: [scale u16 | pad u16 | q[32]] -> p[0]=scale+pad, p[1..8]=q bytes
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(vec_ptr + g);
        dequant_int8_vec256_from_u32(static_cast<uint16_t>(gp[0] & 0xFFFFu),
                                     gp[1 + (sub << 1)], gp[2 + (sub << 1)], lane, dst_lds_u4);
    }
}

// Raw triple (scale, a, b) -> 256-dim FP16 vector. INT4: (u16 scale, u16 lo, u16 hi);
// INT8: (u16 scale, u32 w0, u32 w1).
template <typename Grp>
__device__ __forceinline__ void dequant_vec256_from_raw(
    uint32_t sc, uint32_t a, uint32_t b, int lane, uint4* __restrict__ dst_lds_u4)
{
    if constexpr (sizeof(Grp) == sizeof(Int4Group32)) {
        dequant_int4_vec256_from_u16(static_cast<uint16_t>(sc), static_cast<uint16_t>(a),
                                     static_cast<uint16_t>(b), lane, dst_lds_u4);
    } else {
        dequant_int8_vec256_from_u32(static_cast<uint16_t>(sc), a, b, lane, dst_lds_u4);
    }
}

__device__ __forceinline__ void warp_sum4(float& d0, float& d1, float& d2, float& d3) {
    d0 += lane_xor1_f32(d0);  d1 += lane_xor1_f32(d1);  d2 += lane_xor1_f32(d2);  d3 += lane_xor1_f32(d3);
    d0 += lane_xor2_f32(d0);  d1 += lane_xor2_f32(d1);  d2 += lane_xor2_f32(d2);  d3 += lane_xor2_f32(d3);
    d0 += lane_xor4_f32(d0);  d1 += lane_xor4_f32(d1);  d2 += lane_xor4_f32(d2);  d3 += lane_xor4_f32(d3);
    d0 += lane_xor8_f32(d0);  d1 += lane_xor8_f32(d1);  d2 += lane_xor8_f32(d2);  d3 += lane_xor8_f32(d3);
    d0 += lane_xor16_f32(d0); d1 += lane_xor16_f32(d1); d2 += lane_xor16_f32(d2); d3 += lane_xor16_f32(d3);
}

// ============================================================================
// Stage 2A (FAST GQA-8 PATH): 16-Wave Dual-Subgroup Pipelined FlashDecoding
//   - Grid: (num_kv_heads = 2, num_splits = 32), Block: 512 (16 Wave32s = 2 subgroups x 8 waves).
//   - Subgroup 0 processes even blocks (b_begin + 0, +2, ...), Subgroup 1 processes odd blocks
//     (b_begin + 1, +3, ...), doubling wave occupancy (8 waves/SIMD) and halving barrier count!
//   - ALL 8 Q heads per KV head (and ALL M tokens in [1..4]!) share ONE single
//     coalesced INT4 K & V load and dequantization (8x BW win for M=1, 32x for M=4!).
//   - Zero-LDS DPP/permlane warp reductions + compile-time page_tokens=16 shift/mask.
//   - Uses RDNA 4 native v_dot2_f32_f16 (fdot2) for BOTH Q.K AND W.V accumulation!
// Per-bank union table for M=2..4 sparse QSA block deduplication (100% HIP-Graph safe).
constexpr int kQsaUnionBanks = 8;
constexpr int kQsaUnionMaxBlks = 2064;  // >= 4 * 513
struct QsaUnionTable {
    int32_t num_union;
    uint32_t packed[kQsaUnionMaxBlks];  // bits[0..27] = block_id, bits[28..31] = 4-bit tok_mask
};
__device__ QsaUnionTable g_qsa_union[kQsaUnionBanks];

__device__ __forceinline__ int qsa_ptr_bank(const void* p) {
    return static_cast<int>((reinterpret_cast<uintptr_t>(p) >> 10) & (kQsaUnionBanks - 1));
}

template <int M_BATCH>
__global__ __launch_bounds__(256)
void qsa_union_selected_blocks_kernel(
    const int32_t* __restrict__ selected_blocks,
    int start_seq_len,
    const QsaStepMeta* __restrict__ step_meta,
    int sel_stride,
    int block_budget)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base_seq = (step_meta != nullptr) ? step_meta->start_seq_len : start_seq_len;

    __shared__ int32_t  s_sel[M_BATCH][516];
    __shared__ uint32_t s_merged[kQsaUnionMaxBlks];
    __shared__ uint32_t s_warp_sums[8];

    int lens[M_BATCH];
    int offs[M_BATCH + 1];
    offs[0] = 0;
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const int seq_m  = base_seq + m;
        const int comp_m = seq_m >> 2;
        const int tail_m = ((seq_m & 3) != 0) ? 1 : 0;
        int lm = min(comp_m, block_budget) + tail_m;
        if (lm > 513) lm = 513;
        lens[m] = lm;
        offs[m + 1] = offs[m] + lm;
        const int32_t* src = selected_blocks + static_cast<size_t>(m) * sel_stride;
        for (int i = tid; i < lm; i += 256) {
            s_sel[m][i] = src[i];
        }
    }
    qsa_lds_barrier();

    const int total_L = offs[M_BATCH];

    // 256-thread exact parallel lexicographic merge of M_BATCH strictly-sorted lists into s_merged[0..total_L-1].
    // For element x = s_sel[m][i]:
    //   rank = i + sum_{o < m} upper_bound(s_sel[o], x) + sum_{o > m} lower_bound(s_sel[o], x)
    for (int g = tid; g < total_L; g += 256) {
        int m = 0;
        #pragma unroll
        for (int k = 1; k < M_BATCH; ++k) {
            if (g >= offs[k]) m = k;
        }
        const int i = g - offs[m];
        const int32_t x = s_sel[m][i];

        int pos = i;
        #pragma unroll
        for (int o = 0; o < M_BATCH; ++o) {
            if (o != m) {
                int lo = 0;
                int hi = lens[o];
                const int32_t* arr = s_sel[o];
                if (o < m) {
                    while (lo < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (arr[mid] <= x) lo = mid + 1;
                        else hi = mid;
                    }
                } else {
                    while (lo < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (arr[mid] < x) lo = mid + 1;
                        else hi = mid;
                    }
                }
                pos += lo;
            }
        }
        s_merged[pos] = (static_cast<uint32_t>(x) << 2) | static_cast<uint32_t>(m);
    }
    qsa_lds_barrier();

    // 256-thread parallel deduplication + 4-bit tok_mask + prefix-sum compaction directly to g_qsa_union[bank].
    const int bank = qsa_ptr_bank(selected_blocks);
    uint32_t* dst_packed = g_qsa_union[bank].packed;
    int out_base = 0;
    for (int base = 0; base < total_L; base += 256) {
        const int k = base + tid;
        uint32_t is_head = 0u;
        uint32_t packed_val = 0u;
        if (k < total_L) {
            const uint32_t cur = s_merged[k];
            const uint32_t blk = cur >> 2;
            if (k == 0 || (s_merged[k - 1] >> 2) != blk) {
                is_head = 1u;
                uint32_t mask = 1u << (cur & 3u);
                #pragma unroll
                for (int d = 1; d < M_BATCH; ++d) {
                    if (k + d < total_L) {
                        const uint32_t nxt = s_merged[k + d];
                        if ((nxt >> 2) == blk) mask |= (1u << (nxt & 3u));
                        else break;
                    }
                }
                packed_val = (blk & 0x0FFFFFFFu) | (mask << 28);
            }
        }

        uint32_t w_inc = warp_prefix_sum_u32(is_head, lane);
        if (lane == 31) s_warp_sums[warp] = w_inc;
        qsa_lds_barrier();

        if (warp == 0) {
            uint32_t wv = (lane < 8) ? s_warp_sums[lane] : 0u;
            wv = warp_prefix_sum_u32(wv, lane);
            if (lane < 8) s_warp_sums[lane] = wv;
        }
        qsa_lds_barrier();

        const uint32_t w_off = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
        const uint32_t rank  = w_off + w_inc - is_head;
        if (is_head) {
            dst_packed[out_base + static_cast<int>(rank)] = packed_val;
        }
        out_base += static_cast<int>(s_warp_sums[7]);
        qsa_lds_barrier();
    }

    if (tid == 0) {
        g_qsa_union[bank].num_union = out_base;
    }
}

// ============================================================================
template <int M_BATCH, int PAGE_TOKENS_STATIC, bool PER_TOK_Z = false, bool UNION_MASK = false,
          typename Grp = Int4Group32>
__global__ __launch_bounds__(512)
void qsa_sparse_flash_split_gqa8_kernel(
    const __half* __restrict__ q_batch,           // [M, num_q_heads, 256]
    const int32_t* __restrict__ page_table,
    const Grp* __restrict__ k_pages,
    const Grp* __restrict__ v_pages,
    const int32_t* __restrict__ selected_blocks,
    int num_selected,
    int start_seq_len,
    const QsaStepMeta* __restrict__ step_meta,
    float* __restrict__ split_o_batch,            // [M, num_q_heads, num_splits, 256]
    float* __restrict__ split_ml_batch,           // [M, num_q_heads, num_splits, 2]
    int num_q_heads,
    int num_kv_heads,
    int page_tokens_rt,
    int num_splits,
    int sel_stride = 0,
    int block_budget = 512)
{
    const uint32_t* union_packed = nullptr;
    if constexpr (UNION_MASK) {
        const int bank = qsa_ptr_bank(selected_blocks);
        union_packed  = g_qsa_union[bank].packed;
        num_selected  = g_qsa_union[bank].num_union;
        if (step_meta != nullptr) start_seq_len = step_meta->start_seq_len;
    } else if constexpr (PER_TOK_Z) {
        const int tok_z = blockIdx.z;
        q_batch         += static_cast<size_t>(tok_z) * num_q_heads * 256;
        split_o_batch   += static_cast<size_t>(tok_z) * num_q_heads * num_splits * 256;
        split_ml_batch  += static_cast<size_t>(tok_z) * num_q_heads * num_splits * 2;
        selected_blocks += static_cast<size_t>(tok_z) * sel_stride;
        const int base_seq = (step_meta != nullptr) ? step_meta->start_seq_len : start_seq_len;
        start_seq_len = base_seq + tok_z;
        const int comp_m = start_seq_len >> 2;
        const int has_tail_m = ((start_seq_len & 3) != 0) ? 1 : 0;
        num_selected = min(comp_m, block_budget) + has_tail_m;
    } else if (step_meta != nullptr) {
        num_selected  = step_meta->num_selected;
        start_seq_len = step_meta->start_seq_len;
    }
    const int hkv = blockIdx.x;
    const int sp  = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..15
    const int sub_id  = warp_id >> 3;      // 0 or 1 (2 independent subgroups per WG)
    const int q_warp  = warp_id & 7;       // 0..7 -> owns Q head hq = hkv * 8 + q_warp
    const int lane    = threadIdx.x & 31;  // 0..31 -> owns 8 dims [lane*8 .. lane*8 + 7]
    const int hq      = (hkv << 3) + q_warp;
    const int page_tokens = (PAGE_TOKENS_STATIC > 0) ? PAGE_TOKENS_STATIC : page_tokens_rt;

    constexpr float kScaleLog2E = 0.0625f * kLog2E;  // (1 / sqrt(256)) * log2(e)

    // Load Q[0..M_BATCH-1, hq, lane*8..lane*8+7] via vectorized uint4 (4 __half2 per m)
    __half2 q_h2[M_BATCH][4];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const __half* q_ptr = q_batch + (static_cast<size_t>(m) * num_q_heads + hq) * 256 + (lane << 3);
        const uint4 qv = *reinterpret_cast<const uint4*>(q_ptr);
        q_h2[m][0] = *reinterpret_cast<const __half2*>(&qv.x);
        q_h2[m][1] = *reinterpret_cast<const __half2*>(&qv.y);
        q_h2[m][2] = *reinterpret_cast<const __half2*>(&qv.z);
        q_h2[m][3] = *reinterpret_cast<const __half2*>(&qv.w);
    }

    float acc[M_BATCH][8];
    float m_max[M_BATCH];
    float l_sum[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        #pragma unroll
        for (int d = 0; d < 8; ++d) acc[m][d] = 0.0f;
        m_max[m] = -FLT_MAX;
        l_sum[m] = 0.0f;
    }

    // Double-buffered LDS for 2 subgroups x 4 tokens of K & V (16 KiB total, reused for final merge).
    union SharedBuf {
        struct {
            uint4 k[2][2][4][32];  // [sub_id][buf][t][lane]
            uint4 v[2][2][4][32];  // [sub_id][buf][t][lane]
        } kv;
        struct {
            float4 o[8][32][2];    // [q_warp][lane][0..1] = 8 KiB
            float ml[8][2];        // [q_warp][max, lsum]
        } merge;
    };
    __shared__ SharedBuf smem;

    const int b_begin = (num_selected * sp) / num_splits;
    const int b_end   = (num_selected * (sp + 1)) / num_splits;
    const int total_blks = b_end - b_begin;
    const int n_iters = (total_blks + 1) >> 1;  // both subgroups run the exact same # of syncs!
    const int max_seq_len = start_seq_len + M_BATCH - 1;
    const int is_v_loader = q_warp >> 2;  // warps 0..3 load K, warps 4..7 load V
    const int load_t      = q_warp & 3;   // token offset 0..3 within compressed block

    const int g_lane   = lane >> 2;
    const int sub_lane = lane & 3;

    auto issue_raw_load = [&](int bi_idx, int& out_tok_start, int& out_valid_any, uint32_t& out_tok_mask,
                              uint32_t& out_sc, uint32_t& out_lo, uint32_t& out_hi) {
        if (bi_idx >= b_end) {
            out_tok_start = max_seq_len;
            out_valid_any = 0;
            out_tok_mask = 0u;
            out_sc = 0u; out_lo = 0u; out_hi = 0u;
            return;
        }
        int comp_block;
        if constexpr (UNION_MASK) {
            const uint32_t pk = union_packed[bi_idx];
            comp_block = static_cast<int>(pk & 0x0FFFFFFFu);
            out_tok_mask = pk >> 28;
        } else {
            comp_block = selected_blocks[bi_idx];
            out_tok_mask = 0xFu;
        }
        out_tok_start = comp_block << 2;
        if (out_tok_start >= max_seq_len) {
            out_valid_any = 0;
            out_tok_mask = 0u;
            out_sc = 0u; out_lo = 0u; out_hi = 0u;
            return;
        }
        out_valid_any = min(4, max_seq_len - out_tok_start);
        int ppage_u = 0;
        int poff_base_u = 0;
        if constexpr (PAGE_TOKENS_STATIC == 16) {
            ppage_u = page_table[out_tok_start >> 4];
            poff_base_u = out_tok_start & 15;
        }
        if (load_t < out_valid_any) {
            int ppage, poff;
            if constexpr (PAGE_TOKENS_STATIC == 16) {
                ppage = ppage_u;
                poff  = poff_base_u + load_t;
            } else {
                const int tok = out_tok_start + load_t;
                ppage = page_table[tok / page_tokens];
                poff  = tok % page_tokens;
            }
            const size_t base_g =
                ((static_cast<size_t>(ppage) * page_tokens + poff) * num_kv_heads + hkv) << 3;
            const Grp* src_ptr = is_v_loader ? (v_pages + base_g) : (k_pages + base_g);
            if constexpr (sizeof(Grp) == sizeof(Int4Group32)) {
                const uint16_t* gp = reinterpret_cast<const uint16_t*>(src_ptr + g_lane);
                out_sc = gp[0];
                out_lo = gp[1 + (sub_lane << 1)];
                out_hi = gp[2 + (sub_lane << 1)];
            } else {
                const uint32_t* gp = reinterpret_cast<const uint32_t*>(src_ptr + g_lane);
                out_sc = gp[0] & 0xFFFFu;
                out_lo = gp[1 + (sub_lane << 1)];
                out_hi = gp[2 + (sub_lane << 1)];
            }
        } else {
            out_sc = 0u; out_lo = 0u; out_hi = 0u;
        }
    };

    if (n_iters > 0) {
        // Prologue: load & dequant iteration 0 into buf 0
        int cur_tok_start = 0, cur_valid_any = 0;
        uint32_t cur_tok_mask = 0u;
        uint32_t cur_sc = 0u, cur_lo = 0u, cur_hi = 0u;
        issue_raw_load(b_begin + sub_id, cur_tok_start, cur_valid_any, cur_tok_mask, cur_sc, cur_lo, cur_hi);
        if (load_t < cur_valid_any) {
            uint4* dst_lds = is_v_loader ? smem.kv.v[sub_id][0][load_t] : smem.kv.k[sub_id][0][load_t];
            dequant_vec256_from_raw<Grp>(cur_sc, cur_lo, cur_hi, lane, dst_lds);
        }
        qsa_lds_barrier();

        for (int it = 0; it < n_iters; ++it) {
            const int buf = it & 1;

            // Software prefetch: issue global loads for it + 1 BEFORE computing it!
            int nxt_tok_start = 0, nxt_valid_any = 0;
            uint32_t nxt_tok_mask = 0u;
            uint32_t nxt_sc = 0u, nxt_lo = 0u, nxt_hi = 0u;
            const bool has_next = (it + 1 < n_iters);
            if (has_next) {
                const int nxt_bi = b_begin + ((it + 1) << 1) + sub_id;
                issue_raw_load(nxt_bi, nxt_tok_start, nxt_valid_any, nxt_tok_mask, nxt_sc, nxt_lo, nxt_hi);
            }

            if (cur_valid_any > 0) {
                if (cur_tok_start + 4 <= start_seq_len) {
                    const uint4 ku0 = smem.kv.k[sub_id][buf][0][lane];
                    const uint4 ku1 = smem.kv.k[sub_id][buf][1][lane];
                    const uint4 ku2 = smem.kv.k[sub_id][buf][2][lane];
                    const uint4 ku3 = smem.kv.k[sub_id][buf][3][lane];

                    const __half2 k0_0 = *reinterpret_cast<const __half2*>(&ku0.x);
                    const __half2 k0_1 = *reinterpret_cast<const __half2*>(&ku0.y);
                    const __half2 k0_2 = *reinterpret_cast<const __half2*>(&ku0.z);
                    const __half2 k0_3 = *reinterpret_cast<const __half2*>(&ku0.w);

                    const __half2 k1_0 = *reinterpret_cast<const __half2*>(&ku1.x);
                    const __half2 k1_1 = *reinterpret_cast<const __half2*>(&ku1.y);
                    const __half2 k1_2 = *reinterpret_cast<const __half2*>(&ku1.z);
                    const __half2 k1_3 = *reinterpret_cast<const __half2*>(&ku1.w);

                    const __half2 k2_0 = *reinterpret_cast<const __half2*>(&ku2.x);
                    const __half2 k2_1 = *reinterpret_cast<const __half2*>(&ku2.y);
                    const __half2 k2_2 = *reinterpret_cast<const __half2*>(&ku2.z);
                    const __half2 k2_3 = *reinterpret_cast<const __half2*>(&ku2.w);

                    const __half2 k3_0 = *reinterpret_cast<const __half2*>(&ku3.x);
                    const __half2 k3_1 = *reinterpret_cast<const __half2*>(&ku3.y);
                    const __half2 k3_2 = *reinterpret_cast<const __half2*>(&ku3.z);
                    const __half2 k3_3 = *reinterpret_cast<const __half2*>(&ku3.w);

                    __half2 w01_m[M_BATCH], w23_m[M_BATCH];
                    float eold_m[M_BATCH];

                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        if constexpr (UNION_MASK) {
                            if (!(cur_tok_mask & (1u << m))) continue;
                        }
                        float d0 = qsa_fdot2_h2(q_h2[m][0], k0_0, 0.0f);
                        d0 = qsa_fdot2_h2(q_h2[m][1], k0_1, d0);
                        d0 = qsa_fdot2_h2(q_h2[m][2], k0_2, d0);
                        d0 = qsa_fdot2_h2(q_h2[m][3], k0_3, d0);

                        float d1 = qsa_fdot2_h2(q_h2[m][0], k1_0, 0.0f);
                        d1 = qsa_fdot2_h2(q_h2[m][1], k1_1, d1);
                        d1 = qsa_fdot2_h2(q_h2[m][2], k1_2, d1);
                        d1 = qsa_fdot2_h2(q_h2[m][3], k1_3, d1);

                        float d2 = qsa_fdot2_h2(q_h2[m][0], k2_0, 0.0f);
                        d2 = qsa_fdot2_h2(q_h2[m][1], k2_1, d2);
                        d2 = qsa_fdot2_h2(q_h2[m][2], k2_2, d2);
                        d2 = qsa_fdot2_h2(q_h2[m][3], k2_3, d2);

                        float d3 = qsa_fdot2_h2(q_h2[m][0], k3_0, 0.0f);
                        d3 = qsa_fdot2_h2(q_h2[m][1], k3_1, d3);
                        d3 = qsa_fdot2_h2(q_h2[m][2], k3_2, d3);
                        d3 = qsa_fdot2_h2(q_h2[m][3], k3_3, d3);

                        warp_sum4(d0, d1, d2, d3);
                        d0 *= kScaleLog2E;
                        d1 *= kScaleLog2E;
                        d2 *= kScaleLog2E;
                        d3 *= kScaleLog2E;

                        const float blk_max = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                        const float new_max = fmaxf(m_max[m], blk_max);
                        const float exp_old = (m_max[m] == -FLT_MAX) ? 0.0f : exp2f(m_max[m] - new_max);
                        const float w0 = exp2f(d0 - new_max);
                        const float w1 = exp2f(d1 - new_max);
                        const float w2 = exp2f(d2 - new_max);
                        const float w3 = exp2f(d3 - new_max);

                        l_sum[m] = fmaf(l_sum[m], exp_old, (w0 + w1) + (w2 + w3));
                        m_max[m] = new_max;
                        eold_m[m] = exp_old;
                        w01_m[m] = __floats2half2_rn(w0, w1);
                        w23_m[m] = __floats2half2_rn(w2, w3);
                    }

                    const uint4 vu0 = smem.kv.v[sub_id][buf][0][lane];
                    const uint4 vu1 = smem.kv.v[sub_id][buf][1][lane];
                    const uint4 vu2 = smem.kv.v[sub_id][buf][2][lane];
                    const uint4 vu3 = smem.kv.v[sub_id][buf][3][lane];

                    auto accum_v_pair_fdot2 = [&](uint32_t v0_p, uint32_t v1_p, uint32_t v2_p, uint32_t v3_p, int idx0) {
                        const __half2 h0 = *reinterpret_cast<const __half2*>(&v0_p);
                        const __half2 h1 = *reinterpret_cast<const __half2*>(&v1_p);
                        const __half2 h2 = *reinterpret_cast<const __half2*>(&v2_p);
                        const __half2 h3 = *reinterpret_cast<const __half2*>(&v3_p);
                        const __half2 v01_lo = __lows2half2(h0, h1);
                        const __half2 v01_hi = __highs2half2(h0, h1);
                        const __half2 v23_lo = __lows2half2(h2, h3);
                        const __half2 v23_hi = __highs2half2(h2, h3);
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            if constexpr (UNION_MASK) {
                                if (!(cur_tok_mask & (1u << m))) continue;
                            }
                            float a0 = qsa_fdot2_h2(w01_m[m], v01_lo, acc[m][idx0 + 0] * eold_m[m]);
                            float a1 = qsa_fdot2_h2(w01_m[m], v01_hi, acc[m][idx0 + 1] * eold_m[m]);
                            acc[m][idx0 + 0] = qsa_fdot2_h2(w23_m[m], v23_lo, a0);
                            acc[m][idx0 + 1] = qsa_fdot2_h2(w23_m[m], v23_hi, a1);
                        }
                    };
                    accum_v_pair_fdot2(vu0.x, vu1.x, vu2.x, vu3.x, 0);
                    accum_v_pair_fdot2(vu0.y, vu1.y, vu2.y, vu3.y, 2);
                    accum_v_pair_fdot2(vu0.z, vu1.z, vu2.z, vu3.z, 4);
                    accum_v_pair_fdot2(vu0.w, vu1.w, vu2.w, vu3.w, 6);
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t >= cur_valid_any) break;
                        const int tok = cur_tok_start + t;
                        const uint4 ku = smem.kv.k[sub_id][buf][t][lane];
                        const __half2 k0 = *reinterpret_cast<const __half2*>(&ku.x);
                        const __half2 k1 = *reinterpret_cast<const __half2*>(&ku.y);
                        const __half2 k2 = *reinterpret_cast<const __half2*>(&ku.z);
                        const __half2 k3 = *reinterpret_cast<const __half2*>(&ku.w);

                        const uint4 vu = smem.kv.v[sub_id][buf][t][lane];
                        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
                        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
                        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
                        const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));

                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            if constexpr (UNION_MASK) {
                                if (!(cur_tok_mask & (1u << m))) continue;
                            }
                            if (tok >= start_seq_len + m) continue;
                            float dot = qsa_fdot2_h2(q_h2[m][0], k0, 0.0f);
                            dot = qsa_fdot2_h2(q_h2[m][1], k1, dot);
                            dot = qsa_fdot2_h2(q_h2[m][2], k2, dot);
                            dot = qsa_fdot2_h2(q_h2[m][3], k3, dot);
                            dot = warp_sum(dot) * kScaleLog2E;

                            const float new_max = fmaxf(m_max[m], dot);
                            const float exp_old = (m_max[m] == -FLT_MAX) ? 0.0f : exp2f(m_max[m] - new_max);
                            const float exp_cur = exp2f(dot - new_max);
                            l_sum[m] = fmaf(l_sum[m], exp_old, exp_cur);
                            m_max[m] = new_max;

                            acc[m][0] = fmaf(exp_cur, vf0.x, acc[m][0] * exp_old);
                            acc[m][1] = fmaf(exp_cur, vf0.y, acc[m][1] * exp_old);
                            acc[m][2] = fmaf(exp_cur, vf1.x, acc[m][2] * exp_old);
                            acc[m][3] = fmaf(exp_cur, vf1.y, acc[m][3] * exp_old);
                            acc[m][4] = fmaf(exp_cur, vf2.x, acc[m][4] * exp_old);
                            acc[m][5] = fmaf(exp_cur, vf2.y, acc[m][5] * exp_old);
                            acc[m][6] = fmaf(exp_cur, vf3.x, acc[m][6] * exp_old);
                            acc[m][7] = fmaf(exp_cur, vf3.y, acc[m][7] * exp_old);
                        }
                    }
                }
            }

            if (has_next) {
                if (load_t < nxt_valid_any) {
                    uint4* dst_lds = is_v_loader ? smem.kv.v[sub_id][buf ^ 1][load_t]
                                                 : smem.kv.k[sub_id][buf ^ 1][load_t];
                    dequant_vec256_from_raw<Grp>(nxt_sc, nxt_lo, nxt_hi, lane, dst_lds);
                }
                cur_tok_start = nxt_tok_start;
                cur_valid_any = nxt_valid_any;
                cur_tok_mask  = nxt_tok_mask;
                qsa_lds_barrier();
            }
        }
    }

    // Merge subgroup 1 into subgroup 0 via LDS (1 pass per m) and write split partials!
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        qsa_lds_barrier();
        if (sub_id == 1) {
            smem.merge.o[q_warp][lane][0] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
            smem.merge.o[q_warp][lane][1] = make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
            if (lane == 0) {
                smem.merge.ml[q_warp][0] = m_max[m];
                smem.merge.ml[q_warp][1] = l_sum[m];
            }
        }
        qsa_lds_barrier();
        if (sub_id == 0) {
            const float m0 = m_max[m];
            const float l0 = l_sum[m];
            const float m1 = smem.merge.ml[q_warp][0];
            const float l1 = smem.merge.ml[q_warp][1];
            const float nm = fmaxf(m0, m1);
            const float w0 = (l0 > 0.0f) ? exp2f(m0 - nm) : 0.0f;
            const float w1 = (l1 > 0.0f) ? exp2f(m1 - nm) : 0.0f;
            const float nl = l0 * w0 + l1 * w1;

            const float4 o1_lo = smem.merge.o[q_warp][lane][0];
            const float4 o1_hi = smem.merge.o[q_warp][lane][1];

            float* split_o = split_o_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 256;
            float* split_ml = split_ml_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 2;
            float* dst_o = split_o + (static_cast<size_t>(hq) * num_splits + sp) * 256 + (lane << 3);
            float4* dst4 = reinterpret_cast<float4*>(dst_o);
            dst4[0] = make_float4(
                fmaf(w1, o1_lo.x, acc[m][0] * w0),
                fmaf(w1, o1_lo.y, acc[m][1] * w0),
                fmaf(w1, o1_lo.z, acc[m][2] * w0),
                fmaf(w1, o1_lo.w, acc[m][3] * w0));
            dst4[1] = make_float4(
                fmaf(w1, o1_hi.x, acc[m][4] * w0),
                fmaf(w1, o1_hi.y, acc[m][5] * w0),
                fmaf(w1, o1_hi.z, acc[m][6] * w0),
                fmaf(w1, o1_hi.w, acc[m][7] * w0));
            if (lane == 0) {
                float* dst_ml = split_ml + (static_cast<size_t>(hq) * num_splits + sp) * 2;
                dst_ml[0] = (nl > 0.0f) ? (nm * kLn2) : -FLT_MAX;
                dst_ml[1] = nl;
            }
        }
    }
}

// Generic fallback Split-K kernel for arbitrary GQA ratio / compress_ratio / M > 4.
template <typename Grp>
__global__ __launch_bounds__(32)
void qsa_sparse_flash_split_generic_kernel(
    const __half* __restrict__ q_batch,
    const int32_t* __restrict__ page_table,
    const Grp* __restrict__ k_pages,
    const Grp* __restrict__ v_pages,
    const int32_t* __restrict__ selected_blocks,
    int num_selected,
    int start_seq_len,
    const QsaStepMeta* __restrict__ step_meta,
    float* __restrict__ split_o_batch,
    float* __restrict__ split_ml_batch,
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    int compress_ratio,
    int num_splits)
{
    if (step_meta != nullptr) {
        num_selected  = step_meta->num_selected;
        start_seq_len = step_meta->start_seq_len;
    }
    const int m = blockIdx.z;
    const int hq = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;
    const int hkv = (hq * num_kv_heads) / num_q_heads;
    const int seq_len = start_seq_len + m;
    constexpr float kScaleLog2E = 0.0625f * kLog2E;

    const __half* q = q_batch + static_cast<size_t>(m) * num_q_heads * 256;
    float* split_o = split_o_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 256;
    float* split_ml = split_ml_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 2;

    const uint4 qv = *reinterpret_cast<const uint4*>(q + hq * 256 + (lane << 3));
    const __half2 q0 = *reinterpret_cast<const __half2*>(&qv.x);
    const __half2 q1 = *reinterpret_cast<const __half2*>(&qv.y);
    const __half2 q2 = *reinterpret_cast<const __half2*>(&qv.z);
    const __half2 q3 = *reinterpret_cast<const __half2*>(&qv.w);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    __shared__ uint4 s_tmp[32];

    const int b_begin = (num_selected * sp) / num_splits;
    const int b_end   = (num_selected * (sp + 1)) / num_splits;

    for (int bi = b_begin; bi < b_end; ++bi) {
        const int comp_block = selected_blocks[bi];
        const int tok_start = comp_block * compress_ratio;
        const int tok_end = min(tok_start + compress_ratio, seq_len);

        for (int tok = tok_start; tok < tok_end; ++tok) {
            const int lpage = tok / page_tokens;
            const int poff  = tok % page_tokens;
            const int ppage = page_table[lpage];
            const size_t base_g =
                ((static_cast<size_t>(ppage) * page_tokens + poff) * num_kv_heads + hkv) * 8;

            load_dequant_vec256_wave32<Grp>(k_pages + base_g, lane, s_tmp);
            const uint4 ku = s_tmp[lane];
            float dot = qsa_fdot2_h2(q0, *reinterpret_cast<const __half2*>(&ku.x), 0.0f);
            dot = qsa_fdot2_h2(q1, *reinterpret_cast<const __half2*>(&ku.y), dot);
            dot = qsa_fdot2_h2(q2, *reinterpret_cast<const __half2*>(&ku.z), dot);
            dot = qsa_fdot2_h2(q3, *reinterpret_cast<const __half2*>(&ku.w), dot);
            dot = warp_sum(dot) * kScaleLog2E;

            const float new_max = fmaxf(m_max, dot);
            const float exp_old = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - new_max);
            const float exp_cur = exp2f(dot - new_max);
            l_sum = fmaf(l_sum, exp_old, exp_cur);
            m_max = new_max;

            load_dequant_vec256_wave32<Grp>(v_pages + base_g, lane, s_tmp);
            const uint4 vu = s_tmp[lane];
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
            const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));
            acc[0] = fmaf(exp_cur, vf0.x, acc[0] * exp_old);
            acc[1] = fmaf(exp_cur, vf0.y, acc[1] * exp_old);
            acc[2] = fmaf(exp_cur, vf1.x, acc[2] * exp_old);
            acc[3] = fmaf(exp_cur, vf1.y, acc[3] * exp_old);
            acc[4] = fmaf(exp_cur, vf2.x, acc[4] * exp_old);
            acc[5] = fmaf(exp_cur, vf2.y, acc[5] * exp_old);
            acc[6] = fmaf(exp_cur, vf3.x, acc[6] * exp_old);
            acc[7] = fmaf(exp_cur, vf3.y, acc[7] * exp_old);
        }
    }

    float* dst_o = split_o + (static_cast<size_t>(hq) * num_splits + sp) * 256 + (lane << 3);
    float4* dst4 = reinterpret_cast<float4*>(dst_o);
    dst4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        float* dst_ml = split_ml + (static_cast<size_t>(hq) * num_splits + sp) * 2;
        dst_ml[0] = (l_sum > 0.0f) ? (m_max * kLn2) : -FLT_MAX;
        dst_ml[1] = l_sum;
    }
}

// Stage 2B: Fast LDS-weight Merge of Split-K partials across num_splits for each (m, Q head).
// Warp 0 precomputes normalized per-split weights ONCE (eliminates 256x duplicate expf & divs).
__global__ __launch_bounds__(256)
void qsa_sparse_flash_merge_kernel(
    const float* __restrict__ split_o_batch,
    const float* __restrict__ split_ml_batch,
    const __half* __restrict__ gate_batch,
    __half* __restrict__ out_batch,
    int num_q_heads,
    int num_splits)
{
    const int m = blockIdx.y;
    const int hq = blockIdx.x;
    const int d = threadIdx.x;  // 0..255

    const float* split_o = split_o_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 256;
    const float* split_ml = split_ml_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 2;
    __half* out = out_batch + static_cast<size_t>(m) * num_q_heads * 256;

    __shared__ float s_w[128];

    float val = 0.0f;
    if (num_splits <= 128) {
        if (d < 32) {
            const float* ml_hq = split_ml + static_cast<size_t>(hq) * num_splits * 2;
            float lmax = -FLT_MAX;
            for (int sp = d; sp < num_splits; sp += 32) {
                float mv = ml_hq[sp * 2 + 0];
                if (mv > lmax) lmax = mv;
            }
            const float g_max = warp_max(lmax);

            float gl_part = 0.0f;
            for (int sp = d; sp < num_splits; sp += 32) {
                const float mv = ml_hq[sp * 2 + 0];
                const float lv = ml_hq[sp * 2 + 1];
                const float w = (lv > 0.0f) ? expf(mv - g_max) : 0.0f;
                s_w[sp] = w;
                gl_part += lv * w;
            }
            const float g_l = warp_sum(gl_part);
            const float inv_gl = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            for (int sp = d; sp < num_splits; sp += 32) {
                s_w[sp] *= inv_gl;
            }
        }
        __syncthreads();

        const float* base_o = split_o + static_cast<size_t>(hq) * num_splits * 256 + d;
        float acc = 0.0f;
        #pragma unroll 4
        for (int sp = 0; sp < num_splits; ++sp) {
            acc = fmaf(base_o[static_cast<size_t>(sp) * 256], s_w[sp], acc);
        }
        val = acc;
    } else {
        float g_max = -FLT_MAX;
        for (int sp = 0; sp < num_splits; ++sp) {
            float mv = split_ml[(hq * num_splits + sp) * 2 + 0];
            if (mv > g_max) g_max = mv;
        }
        float acc = 0.0f;
        float g_l = 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) {
            const float mv = split_ml[(hq * num_splits + sp) * 2 + 0];
            const float lv = split_ml[(hq * num_splits + sp) * 2 + 1];
            if (lv > 0.0f) {
                const float w = expf(mv - g_max);
                g_l += lv * w;
                acc = fmaf(split_o[(static_cast<size_t>(hq) * num_splits + sp) * 256 + d], w, acc);
            }
        }
        val = (g_l > 0.0f) ? (acc / g_l) : 0.0f;
    }

    if (gate_batch != nullptr) {
        const float out_f = __half2float(__float2half_rn(val));
        const float g = __half2float(gate_batch[(static_cast<size_t>(m) * num_q_heads + hq) * 256 + d]);
        val = out_f * (1.0f / (1.0f + expf(-g)));
    }
    out[hq * 256 + d] = __float2half_rn(val);
}

// ============================================================================
// Fused Q+Gate Split + Centered Q/K RMSNorm + Interleaved Partial M-RoPE + INT4 KV Append
// Grid: dim3(num_q_heads + 2 * num_kv_heads, M), Block: dim3(256) (head_dim == 256, rotary_dim == 64)
// ============================================================================
template <typename Grp>
__global__ __launch_bounds__(256)
void qsa_prep_qkv_append_fused_256_kernel(
    const __half* __restrict__ q_raw,       // [M, num_q_heads, 512]
    const __half* __restrict__ k_in,        // [M, num_kv_heads, 256]
    const __half* __restrict__ v_in,        // [M, num_kv_heads, 256]
    const __half* __restrict__ q_norm_w,    // [256]
    const __half* __restrict__ k_norm_w,    // [256]
    const int32_t* __restrict__ pos_ids,    // [M, 3]
    const int32_t* __restrict__ page_table, // [max_pages]
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    __half* __restrict__ q_out,             // [M, num_q_heads, 256]
    __half* __restrict__ gate_out,          // [M, num_q_heads, 256]
    Grp* __restrict__ k_pages,
    Grp* __restrict__ v_pages,
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    float eps,
    float rope_theta)
{
    const int blk = blockIdx.x;
    const int m   = blockIdx.y;
    const int d   = threadIdx.x;       // 0..255
    const int lane = d & 31;
    const int warp = d >> 5;           // 0..7
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;
    const int token_pos = start_pos + m;

    // Fast path for V heads: blocks [num_q_heads + num_kv_heads .. num_q_heads + 2*num_kv_heads - 1]
    if (blk >= num_q_heads + num_kv_heads) {
        const int hkv = blk - (num_q_heads + num_kv_heads);
        const int logical_page = token_pos / page_tokens;
        const int offset_in_page = token_pos % page_tokens;
        const int phys_page = page_table[logical_page];
        const size_t dst_idx =
            ((static_cast<size_t>(phys_page) * page_tokens + offset_in_page) * num_kv_heads + hkv) * 8 + warp;
        const float v_val = __half2float(v_in[(static_cast<size_t>(m) * num_kv_heads + hkv) * 256 + d]);
        quantize_group32_wave32(v_val, lane, &v_pages[dst_idx]);
        return;
    }

    __shared__ float s_warp[8];
    __shared__ float s_rot[64];

    const bool is_q = (blk < num_q_heads);
    float x = 0.0f;
    float nw = 1.0f;

    if (is_q) {
        const int hq = blk;
        const size_t raw_off = (static_cast<size_t>(m) * num_q_heads + hq) * 512;
        const size_t out_off = (static_cast<size_t>(m) * num_q_heads + hq) * 256;
        gate_out[out_off + d] = q_raw[raw_off + 256 + d];
        x = __half2float(q_raw[raw_off + d]);
        nw = 1.0f + __half2float(q_norm_w[d]);
    } else {
        const int hkv = blk - num_q_heads;
        x = __half2float(k_in[(static_cast<size_t>(m) * num_kv_heads + hkv) * 256 + d]);
        nw = 1.0f + __half2float(k_norm_w[d]);
    }

    float sq = warp_sum(x * x);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    const __half normed_h = __float2half_rn(x * s_warp[0] * nw);
    float final_f = __half2float(normed_h);
    if (d < 64) {
        s_rot[d] = final_f;
    }
    __syncthreads();

    if (d < 64) {
        const int32_t pos3[3] = {pos_ids[m * 3 + 0], pos_ids[m * 3 + 1], pos_ids[m * 3 + 2]};
        final_f = apply_idx_mrope_128(s_rot, d, pos3, rope_theta);
        final_f = __half2float(__float2half_rn(final_f));
    }

    if (is_q) {
        const int hq = blk;
        q_out[(static_cast<size_t>(m) * num_q_heads + hq) * 256 + d] = __float2half_rn(final_f);
    } else {
        const int hkv = blk - num_q_heads;
        const int logical_page = token_pos / page_tokens;
        const int offset_in_page = token_pos % page_tokens;
        const int phys_page = page_table[logical_page];
        const size_t dst_idx =
            ((static_cast<size_t>(phys_page) * page_tokens + offset_in_page) * num_kv_heads + hkv) * 8 + warp;
        quantize_group32_wave32(final_f, lane, &k_pages[dst_idx]);
    }
}

// Precompute per-token indexer mRoPE cos/sin table: [M, 64] FP32 (cos[0..31], sin[32..63]).
__global__ __launch_bounds__(32)
void qsa_prep_mrope_table_kernel(
    const int32_t* __restrict__ pos_ids,   // [M, 3]
    float* __restrict__ table,             // [M, 64]
    int M,
    float rope_theta)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int pair = threadIdx.x;          // 0..31
    int axis = pair % 3;
    if (axis == 2 && (pair / 3) >= 10) axis = 0;
    const float pos = static_cast<float>(pos_ids[m * 3 + axis]);
    const float inv_freq = exp2f(log2f(rope_theta) * (static_cast<float>(-pair) / 32.0f));
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    table[m * 64 + pair] = c;
    table[m * 64 + 32 + pair] = s;
}

__device__ __forceinline__ uint32_t qsa_pack_i8x4(float a, float b, float c, float d, float inv) {
    const uint32_t qa = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(a * inv)))) & 0xffu;
    const uint32_t qb = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(b * inv)))) & 0xffu;
    const uint32_t qc = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(c * inv)))) & 0xffu;
    const uint32_t qd = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(d * inv)))) & 0xffu;
    return qa | (qb << 8) | (qc << 16) | (qd << 24);
}

// Warp-per-head QKV prep + KV append: one Wave32 handles one (token, head) pair
// with 8 consecutive dims per lane (uint4 loads/stores), warp-local LDS for the
// 64-dim partial mRoPE (precomputed table), and 4-lane subgroup INT8/INT4 KV
// group-32 quantization staged through LDS so the paged KV write (possibly
// pinned host memory in KVMem mode) is one coalesced 16-byte-per-lane burst.
// No block barriers; grid (ceil(heads/8), M).
template <typename Grp>
__global__ __launch_bounds__(256)
void qsa_prep_qkv_append_fused_warp_kernel(
    const __half* __restrict__ q_raw,       // [M, num_q_heads, 512]
    const __half* __restrict__ k_in,        // [M, num_kv_heads, 256]
    const __half* __restrict__ v_in,        // [M, num_kv_heads, 256]
    const __half* __restrict__ q_norm_w,    // [256]
    const __half* __restrict__ k_norm_w,    // [256]
    const int32_t* __restrict__ page_table, // [max_pages]
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    const float* __restrict__ rope_table,   // [M, 64]
    __half* __restrict__ q_out,             // [M, num_q_heads, 256]
    __half* __restrict__ gate_out,          // [M, num_q_heads, 256]
    Grp* __restrict__ k_pages,
    Grp* __restrict__ v_pages,
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    float eps)
{
    const int m = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + warp;
    const int total_heads = num_q_heads + 2 * num_kv_heads;
    if (blk >= total_heads) return;
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;
    const int token_pos = start_pos + m;

    __shared__ float s_rot[8][64];
    __shared__ __align__(16) uint8_t s_kv[8][288];
    float* wrot = &s_rot[warp][0];
    uint8_t* skv = &s_kv[warp][0];

    auto kv_dst = [&](int hkv) -> Grp* {
        int logical_page, offset_in_page;
        if (page_tokens == 16) {
            logical_page = token_pos >> 4;
            offset_in_page = token_pos & 15;
        } else {
            logical_page = token_pos / page_tokens;
            offset_in_page = token_pos - logical_page * page_tokens;
        }
        const int phys_page = page_table[logical_page];
        const size_t idx = ((static_cast<size_t>(phys_page) * page_tokens + offset_in_page) * num_kv_heads + hkv) * 8;
        return (blk >= num_q_heads + num_kv_heads ? v_pages : k_pages) + idx;
    };

    // Quantize 8 consecutive values per lane into the warp's 288-byte LDS KV slab.
#define QSA_QUANT_STAGE(V0, V1, V2, V3, V4, V5, V6, V7)                                            \
    do {                                                                                           \
        const float qv0 = (V0), qv1 = (V1), qv2 = (V2), qv3 = (V3);                                \
        const float qv4 = (V4), qv5 = (V5), qv6 = (V6), qv7 = (V7);                                \
        const int grp = lane >> 2;                                                                 \
        const int sub = lane & 3;                                                                  \
        float amax = fmaxf(fmaxf(fabsf(qv0), fabsf(qv1)), fmaxf(fabsf(qv2), fabsf(qv3)));          \
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4), fabsf(qv5)),                                    \
                                 fmaxf(fabsf(qv6), fabsf(qv7))));                                  \
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));                                               \
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));                                               \
        if constexpr (sizeof(Grp) == sizeof(Int4Group32)) {                                        \
            const float scale = (amax > 1e-8f) ? (amax / 7.0f) : 1.0f;                             \
            const float inv = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;                               \
            uint8_t* const d = skv + grp * 18;                                                     \
            const int qa0 = max(-7, min(7, __float2int_rn(qv0 * inv))) + 8;                        \
            const int qb0 = max(-7, min(7, __float2int_rn(qv1 * inv))) + 8;                        \
            const int qa1 = max(-7, min(7, __float2int_rn(qv2 * inv))) + 8;                        \
            const int qb1 = max(-7, min(7, __float2int_rn(qv3 * inv))) + 8;                        \
            const int qa2 = max(-7, min(7, __float2int_rn(qv4 * inv))) + 8;                        \
            const int qb2 = max(-7, min(7, __float2int_rn(qv5 * inv))) + 8;                        \
            const int qa3 = max(-7, min(7, __float2int_rn(qv6 * inv))) + 8;                        \
            const int qb3 = max(-7, min(7, __float2int_rn(qv7 * inv))) + 8;                        \
            d[2 + sub * 4 + 0] = static_cast<uint8_t>((qa0 & 0xF) | ((qb0 & 0xF) << 4));           \
            d[2 + sub * 4 + 1] = static_cast<uint8_t>((qa1 & 0xF) | ((qb1 & 0xF) << 4));           \
            d[2 + sub * 4 + 2] = static_cast<uint8_t>((qa2 & 0xF) | ((qb2 & 0xF) << 4));           \
            d[2 + sub * 4 + 3] = static_cast<uint8_t>((qa3 & 0xF) | ((qb3 & 0xF) << 4));           \
            if (sub == 0) {                                                                        \
                *reinterpret_cast<__half*>(d) = __float2half_rn(scale);                            \
            }                                                                                      \
        } else {                                                                                   \
            const float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;                           \
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;                             \
            uint8_t* const d = skv + grp * 36;                                                     \
            *reinterpret_cast<uint32_t*>(d + 4 + sub * 8) =                                        \
                qsa_pack_i8x4(qv0, qv1, qv2, qv3, inv);                                            \
            *reinterpret_cast<uint32_t*>(d + 8 + sub * 8) =                                        \
                qsa_pack_i8x4(qv4, qv5, qv6, qv7, inv);                                            \
            if (sub == 0) {                                                                        \
                const uint32_t sc = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(scale)));\
                *reinterpret_cast<uint32_t*>(d) = sc;                                              \
            }                                                                                      \
        }                                                                                          \
    } while (0)

    if (blk >= num_q_heads + num_kv_heads) {
        const int hkv = blk - (num_q_heads + num_kv_heads);
        const uint4 vv = *reinterpret_cast<const uint4*>(
            v_in + (static_cast<size_t>(m) * num_kv_heads + hkv) * 256 + lane * 8);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vv);
        const float2 f0 = __half22float2(v2[0]);
        const float2 f1 = __half22float2(v2[1]);
        const float2 f2 = __half22float2(v2[2]);
        const float2 f3 = __half22float2(v2[3]);
        QSA_QUANT_STAGE(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
        __syncwarp();
        Grp* const dst = kv_dst(hkv);
        constexpr int kVecs = static_cast<int>(8 * sizeof(Grp) / 16);
        if (lane < kVecs) {
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(dst) + lane * 16) =
                *reinterpret_cast<const uint4*>(skv + lane * 16);
        }
        return;
    }

    const bool is_q = (blk < num_q_heads);
    uint4 xv;
    const __half* nw_ptr;
    __half* dst_q_ptr = nullptr;
    if (is_q) {
        const int hq = blk;
        const size_t raw_off = (static_cast<size_t>(m) * num_q_heads + hq) * 512;
        const size_t out_off = (static_cast<size_t>(m) * num_q_heads + hq) * 256;
        xv = *reinterpret_cast<const uint4*>(q_raw + raw_off + lane * 8);
        const uint4 gv = *reinterpret_cast<const uint4*>(q_raw + raw_off + 256 + lane * 8);
        *reinterpret_cast<uint4*>(gate_out + out_off + lane * 8) = gv;
        nw_ptr = q_norm_w + lane * 8;
        dst_q_ptr = q_out + out_off + lane * 8;
    } else {
        const int hkv = blk - num_q_heads;
        xv = *reinterpret_cast<const uint4*>(
            k_in + (static_cast<size_t>(m) * num_kv_heads + hkv) * 256 + lane * 8);
        nw_ptr = k_norm_w + lane * 8;
    }

    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
    const uint4 nwv = *reinterpret_cast<const uint4*>(nw_ptr);
    const __half2* nw2 = reinterpret_cast<const __half2*>(&nwv);
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __half22float2(x2[i]);
        xf[2 * i] = p.x;
        xf[2 * i + 1] = p.y;
        sq = fmaf(p.x, p.x, fmaf(p.y, p.y, sq));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
    float nf[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 w = __half22float2(nw2[i]);
        nf[2 * i]     = __half2float(__float2half_rn(xf[2 * i]     * inv_rms * (1.0f + w.x)));
        nf[2 * i + 1] = __half2float(__float2half_rn(xf[2 * i + 1] * inv_rms * (1.0f + w.y)));
    }
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) wrot[lane * 8 + j] = nf[j];
    }
    __syncwarp();
    if (lane < 8) {
        const float* tab = rope_table + static_cast<size_t>(m) * 64;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dim = lane * 8 + j;
            const int pair = (dim < 32) ? dim : (dim - 32);
            const float c = tab[pair];
            const float s = tab[32 + pair];
            const float x0 = wrot[pair];
            const float x1 = wrot[pair + 32];
            const float rot = (dim < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            nf[j] = __half2float(__float2half_rn(rot));
        }
    }

    if (is_q) {
        uint4 outv;
        __half2* o2 = reinterpret_cast<__half2*>(&outv);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            o2[i] = __floats2half2_rn(nf[2 * i], nf[2 * i + 1]);
        *reinterpret_cast<uint4*>(dst_q_ptr) = outv;
    } else {
        const int hkv = blk - num_q_heads;
        QSA_QUANT_STAGE(nf[0], nf[1], nf[2], nf[3], nf[4], nf[5], nf[6], nf[7]);
        __syncwarp();
        Grp* const dst = kv_dst(hkv);
        constexpr int kVecs = static_cast<int>(8 * sizeof(Grp) / 16);
        if (lane < kVecs) {
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(dst) + lane * 16) =
                *reinterpret_cast<const uint4*>(skv + lane * 16);
        }
    }
#undef QSA_QUANT_STAGE
}

// Prepare all M tokens' idx_q [M, 4, 128] in parallel and sequentially update K group-4 tail/idx_k_cache.
__global__ __launch_bounds__(128)
void qsa_indexer_prefill_prep_q_batch_kernel(
    const __half* __restrict__ idx_qk,      // [M, 640]
    const __half* __restrict__ q_norm_w,    // [128]
    const int32_t* __restrict__ pos_ids,    // [M, 3]
    __half* __restrict__ idx_q_batch,       // [M, 4, 128]
    float eps,
    float rope_theta)
{
    const int m = blockIdx.x;
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;

    __shared__ float s_vec[128];
    __shared__ float s_warp[4];

    const int32_t q_pos[3] = {pos_ids[m * 3 + 0], pos_ids[m * 3 + 1], pos_ids[m * 3 + 2]};
    const float wq = 1.0f + __half2float(q_norm_w[d]);
    const __half* q_src = idx_qk + static_cast<size_t>(m) * 640;
    __half* q_dst = idx_q_batch + static_cast<size_t>(m) * 512;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float x = __half2float(q_src[h * 128 + d]);
        float wsum = warp_sum(x * x);
        if (lane == 0) s_warp[warp] = wsum;
        __syncthreads();
        const float inv_rms = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) + eps);
        s_vec[d] = x * inv_rms * wq;
        __syncthreads();
        q_dst[h * 128 + d] = __float2half_rn(apply_idx_mrope_128(s_vec, d, q_pos, rope_theta));
        __syncthreads();
    }
}

// Parallelized Prefill QSA Indexer K group-4 compression & INT8 cache commit (M >= 8):
// Replaces 1-block sequential M-loop (278 us/layer -> ~6 us/layer = 45x faster!).
__global__ __launch_bounds__(128)
void qsa_indexer_prefill_update_k_parallel_kernel(
    const __half* __restrict__ idx_qk,      // [M, 640]
    const __half* __restrict__ k_norm_w,    // [128]
    const int32_t* __restrict__ pos_ids,    // [M, 3]
    const int32_t* __restrict__ page_table, // [max_pages]
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    int M,
    const QsaIndexerTailState* __restrict__ tail,
    Int8Vec128* __restrict__ idx_k_cache,
    int page_tokens,
    float eps,
    float rope_theta)
{
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;
    const int first_g   = start_pos >> 2;
    const int end_g     = (start_pos + M) >> 2;
    const int num_comp  = end_g - first_g;
    const int g_idx     = static_cast<int>(blockIdx.x);
    if (g_idx >= num_comp) return;

    const int d    = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;       // 0..3

    const int logical_g = first_g + g_idx;
    const int p0 = logical_g << 2;

    float sum_k = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int p = p0 + s;
        const __half kh = (p < start_pos)
            ? tail->raw_k[s * 128 + d]
            : idx_qk[static_cast<size_t>(p - start_pos) * 640 + 512 + d];
        sum_k += __half2float(kh);
    }
    const float mean_k = 0.25f * sum_k;

    __shared__ float s_vec[128];
    __shared__ float s_warp[4];
    float wsum = warp_sum(mean_k * mean_k);
    if (lane == 0) s_warp[warp] = wsum;
    qsa_lds_barrier();

    const float inv_rms = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) + eps);
    const float wk = 1.0f + __half2float(k_norm_w[d]);
    s_vec[d] = mean_k * inv_rms * wk;
    qsa_lds_barrier();

    int32_t g_pos[3];
    if (p0 < start_pos) {
        g_pos[0] = tail->group_start_pos[0];
        g_pos[1] = tail->group_start_pos[1];
        g_pos[2] = tail->group_start_pos[2];
    } else {
        const int m0 = p0 - start_pos;
        g_pos[0] = pos_ids[m0 * 3 + 0];
        g_pos[1] = pos_ids[m0 * 3 + 1];
        g_pos[2] = pos_ids[m0 * 3 + 2];
    }
    const float k_rot = apply_idx_mrope_128(s_vec, d, g_pos, rope_theta);
    float wmax = warp_max(fabsf(k_rot));
    if (lane == 0) s_warp[warp] = wmax;
    qsa_lds_barrier();

    const float gmax = fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3]));
    const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
    const float inv_scale = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
    const int qv = max(-127, min(127, __float2int_rn(k_rot * inv_scale)));

    int phys_g = logical_g;
    if (page_table != nullptr && page_tokens == 16) {
        phys_g = (page_table[logical_g >> 2] << 2) | (logical_g & 3);
    }
    idx_k_cache[phys_g].q[d] = static_cast<int8_t>(qv);
    if (d == 0) idx_k_cache[phys_g].scale = __float2half_rn(scale);
}

__global__ __launch_bounds__(128)
void qsa_indexer_prefill_save_tail_kernel(
    const __half* __restrict__ idx_qk,      // [M, 640]
    const int32_t* __restrict__ pos_ids,    // [M, 3]
    const QsaStepMeta* __restrict__ step_meta,
    int host_start_pos,
    int M,
    QsaIndexerTailState* __restrict__ tail)
{
    const int d = threadIdx.x;  // 0..127
    const int start_pos = (step_meta != nullptr) ? step_meta->start_pos : host_start_pos;
    const int end_pos   = start_pos + M;
    const int tail_start = end_pos & ~3;
    const int tail_cnt   = end_pos & 3;
    for (int s = 0; s < tail_cnt; ++s) {
        const int p = tail_start + s;
        if (p >= start_pos) {
            const int m = p - start_pos;
            tail->raw_k[s * 128 + d] = idx_qk[static_cast<size_t>(m) * 640 + 512 + d];
            if (s == 0 && d < 3) {
                tail->group_start_pos[d] = pos_ids[m * 3 + d];
            }
        }
    }
}

// ============================================================================
// Native gfx1201 FlashAttention-2 WMMA Causal Prefill Kernel (INT4 Paged KV):
//   - Grid: dim3(num_q_heads / 2 = 8, (M + 15) / 16), Block: 256 (8 Wave32s = 2 Q-heads x 4 D-warps)
//   - 16x KV load & INT4 dequantization reuse across 16 query tokens x 2 Q-heads = 32x KV reuse!
//   - Native v_wmma_f32_16x16x16_f16_w32_gfx12 for BOTH Q @ K^T AND P @ V!
//   - Zero-LDS 16-lane half-warp DPP/permlane online softmax; ~70 VGPRs, 0 spills, 18 KiB LDS!
// ============================================================================
__device__ __forceinline__ float qsa_halfwarp_max16(float v) {
    v = fmaxf(v, lane_xor1_f32(v));
    v = fmaxf(v, lane_xor2_f32(v));
    v = fmaxf(v, lane_xor4_f32(v));
    v = fmaxf(v, lane_xor8_f32(v));
    return v;
}
__device__ __forceinline__ float qsa_halfwarp_sum16(float v) {
    v += lane_xor1_f32(v);
    v += lane_xor2_f32(v);
    v += lane_xor4_f32(v);
    v += lane_xor8_f32(v);
    return v;
}

template <typename Grp>
__global__ __launch_bounds__(256)
void qsa_prefill_causal_wmma_int4_kernel(
    const __half* __restrict__ q_batch,             // [M, 16, 256]
    const __half* __restrict__ gate_batch,          // [M, 16, 256] (nullable)
    const int32_t* __restrict__ page_table,         // [max_pages]
    const Grp* __restrict__ k_pages,
    const Grp* __restrict__ v_pages,
    bool has_sparse_fallback,
    int block_budget,
    int start_pos,
    const QsaStepMeta* __restrict__ step_meta,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    __half* __restrict__ out_batch,                 // [M, 16, 256]
    const Grp* __restrict__ k_stage,
    const Grp* __restrict__ v_stage,
    const int32_t* __restrict__ stage_bt)
{
    if (step_meta != nullptr) {
        start_pos = step_meta->start_pos;
    }
    const int m_base  = static_cast<int>(blockIdx.y) * 16;
    const int m_end   = min(M, m_base + 16);
    const int max_seq = start_pos + m_end;
    if (has_sparse_fallback && ((max_seq >> 2) > block_budget)) return;

    const int tid     = threadIdx.x;        // 0..255
    const int warp    = tid >> 5;           // 0..7
    const int lane    = tid & 31;           // 0..31
    const int lane_lo = lane & 15;          // 0..15
    const int lane_hi = lane >> 4;          // 0..1
    const int q_sub   = warp >> 2;          // 0 or 1
    const int d_sub   = warp & 3;           // 0..3 (owns 64 dims = 4 x 16)
    const int hq      = static_cast<int>(blockIdx.x) * 2 + q_sub;
    const int hkv     = hq >> 3;

    auto resolve_kv = [&](int tok, size_t& base_g, const Grp*& kp, const Grp*& vp) {
        if (stage_bt != nullptr) {
            const int slot = stage_bt[tok >> 2];
            if (slot >= 0) {
                const int row = slot * 4 + (tok & 3);
                base_g = (static_cast<size_t>(row) * num_kv_heads + hkv) * 8;
                kp = k_stage;
                vp = v_stage;
                return;
            }
        }
        const int lpage = tok / page_tokens;
        const int poff  = tok % page_tokens;
        const int ppage = page_table[lpage];
        base_g = ((static_cast<size_t>(ppage) * page_tokens + poff) * num_kv_heads + hkv) * 8;
        kp = k_pages;
        vp = v_pages;
    };

    constexpr float kScaleLog2E = 0.0625f * kLog2E;

    fp16x8_t q_reg[4];
    const int q_row = m_base + lane_lo;
    const bool q_valid = (q_row < M);
    const __half* q_row_ptr = q_batch + (static_cast<size_t>(q_valid ? q_row : 0) * num_q_heads + hq) * 256 +
                              d_sub * 64 + (lane_hi << 3);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const uint4 qv = q_valid ? *reinterpret_cast<const uint4*>(q_row_ptr + dt * 16)
                                 : make_uint4(0u, 0u, 0u, 0u);
        q_reg[dt] = *reinterpret_cast<const fp16x8_t*>(&qv);
    }

    fp32x8_t acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) acc[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_max[8];
    float l_sum[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_max[e] = -FLT_MAX;
        l_sum[e] = 0.0f;
    }

    __shared__ uint4  s_KV[16][33];      // 16 tokens x 264 halfs (stride 528B -> 0 bank conflicts!) = 8.4 KiB
    __shared__ float  s_S[2][4][16][17]; // 4 D-warp partial Q@K^T tiles per Q-head (stride 17 -> 0 bank conflicts!) = 8.5 KiB
    __shared__ __half s_P[2][16][24];    // FP16 softmax weights P[16, 16] (stride 48B = 16B aligned) = 1.5 KiB

    const __half* s_kv_h = reinterpret_cast<const __half*>(&s_KV[0][0]);
    for (int t_base = 0; t_base < max_seq; t_base += 16) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int slot = warp * 2 + u;
            const int tok  = t_base + slot;
            if (tok < max_seq) {
                size_t base_g = 0;
                const Grp* kp = nullptr;
                const Grp* vp = nullptr;
                resolve_kv(tok, base_g, kp, vp);
                load_dequant_vec256_wave32<Grp>(kp + base_g, lane, s_KV[slot]);
            } else {
                s_KV[slot][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        qsa_lds_barrier();

        fp32x8_t s_part = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const uint4 kv = s_KV[lane_lo][d_sub * 8 + dt * 2 + lane_hi];
            const fp16x8_t k_frag = *reinterpret_cast<const fp16x8_t*>(&kv);
            s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], k_frag, s_part);
        }

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_S[q_sub][d_sub][lane_hi * 8 + e][lane_lo] = s_part[e];
        }
        qsa_lds_barrier();

        const int tok_c = t_base + lane_lo;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = lane_hi * 8 + e;
            const int q_pos = start_pos + m_base + r;
            float score = (s_S[q_sub][0][r][lane_lo] + s_S[q_sub][1][r][lane_lo]) +
                          (s_S[q_sub][2][r][lane_lo] + s_S[q_sub][3][r][lane_lo]);
            score *= kScaleLog2E;
            if (tok_c > q_pos || (m_base + r) >= M) score = -FLT_MAX;

            const float row_max = qsa_halfwarp_max16(score);
            const float new_max = fmaxf(m_max[e], row_max);
            const float exp_old = (m_max[e] == -FLT_MAX) ? 0.0f : exp2f(m_max[e] - new_max);
            const float p_val   = (score == -FLT_MAX) ? 0.0f : exp2f(score - new_max);
            const float row_sum = qsa_halfwarp_sum16(p_val);

            l_sum[e] = fmaf(l_sum[e], exp_old, row_sum);
            m_max[e] = new_max;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) acc[dt][e] *= exp_old;
            if (d_sub == 0) {
                s_P[q_sub][r][lane_lo] = __float2half_rn(p_val);
            }
        }

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int slot = warp * 2 + u;
            const int tok  = t_base + slot;
            if (tok < max_seq) {
                size_t base_g = 0;
                const Grp* kp = nullptr;
                const Grp* vp = nullptr;
                resolve_kv(tok, base_g, kp, vp);
                load_dequant_vec256_wave32<Grp>(vp + base_g, lane, s_KV[slot]);
            } else {
                s_KV[slot][lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        qsa_lds_barrier();

        const uint4 pv = *reinterpret_cast<const uint4*>(&s_P[q_sub][lane_lo][lane_hi * 8]);
        const fp16x8_t p_frag = *reinterpret_cast<const fp16x8_t*>(&pv);
        const int t0 = lane_hi * 8;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_col = d_sub * 64 + dt * 16 + lane_lo;
            fp16x8_t v_frag;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v_frag[k] = *reinterpret_cast<const _Float16*>(&s_kv_h[(t0 + k) * 264 + d_col]);
            }
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p_frag, v_frag, acc[dt]);
        }
        qsa_lds_barrier();
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int out_m = m_base + lane_hi * 8 + e;
        if (out_m < M) {
            const float inv_l = (l_sum[e] > 0.0f) ? (1.0f / l_sum[e]) : 0.0f;
            const size_t row_off = (static_cast<size_t>(out_m) * num_q_heads + hq) * 256;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int out_d = d_sub * 64 + dt * 16 + lane_lo;
                float val = acc[dt][e] * inv_l;
                if (gate_batch != nullptr) {
                    const float out_f = __half2float(__float2half_rn(val));
                    const float g = __half2float(gate_batch[row_off + out_d]);
                    val = out_f * (1.0f / (1.0f + exp2f(-g * kLog2E)));
                }
                out_batch[row_off + out_d] = __float2half_rn(val);
            }
        }
    }
}

// ============================================================================
// Sparse-union prefill attention scratch builder.
//
// For each 16-query tile, computes the ascending union of the queries'
// indexer-selected 4-token KV blocks (dense-branch queries in a straddling
// tile contribute their whole block range) together with a 16-bit per-query
// membership mask.  Relies on the selector's ascending block order: each
// thread owns a range of 32-block words, finds each query's starting cursor
// with one binary search, then scans its word range sequentially.  No
// atomics; union_counts[tile] = U (>= 1) when the union fits in u_cap, else -1
// (tile falls back to the per-query kernel).
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_union_build_kernel(
    const int32_t* __restrict__ selected_batch,
    int sel_stride,
    int block_budget,
    int start_pos,
    const QsaStepMeta* __restrict__ step_meta,
    int M,
    int32_t* __restrict__ bitmap_all,     // [num_tiles, bitmap_words] (unused now)
    int32_t* __restrict__ prefix_all,     // [num_tiles, bitmap_words] (unused now)
    int32_t* __restrict__ union_blocks,   // [num_tiles, u_cap]
    uint32_t* __restrict__ union_masks,   // [num_tiles, u_cap]
    int32_t* __restrict__ union_counts,   // [num_tiles]
    int bitmap_words,
    int u_cap,
    int num_tiles)
{
    (void)bitmap_all;
    (void)prefix_all;
    if (step_meta != nullptr) start_pos = step_meta->start_pos;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= num_tiles) return;
    const int tid = threadIdx.x;
    const int m0 = tile * 16;
    if (m0 >= M) {
        if (tid == 0) union_counts[tile] = -1;
        return;
    }
    const int m_end = min(M, m0 + 16);
    const int tile_end = min(M, (tile << 4) + 16);
    if (((start_pos + tile_end) >> 2) <= block_budget) {
        if (tid == 0) union_counts[tile] = -1;
        return;
    }
    const int nq = m_end - m0;
    const int max_block = (start_pos + m_end) >> 2;
    int wcount = (max_block >> 5) + 1;
    if (wcount > bitmap_words) wcount = bitmap_words;
    if (wcount < 1) wcount = 1;

    int32_t* ub = union_blocks + static_cast<size_t>(tile) * u_cap;
    uint32_t* um = union_masks + static_cast<size_t>(tile) * u_cap;

    // Per-query virtual sorted list descriptor:
    //   dense query (complete <= budget): entries are 0 .. complete+tail-1
    //   sparse query: entries are sel[0..budget-1] plus tail block == complete
    int complete[16], last[16], dense[16];
    int cur_a[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int m = m0 + ((i < nq) ? i : 0);
        const int seq_len = start_pos + m + 1;
        complete[i] = seq_len >> 2;
        const int has_tail = ((seq_len & 3) != 0) ? 1 : 0;
        dense[i] = (complete[i] <= block_budget) ? 1 : 0;
        last[i] = dense[i] ? (complete[i] + has_tail) : (block_budget + has_tail);
        if (i >= nq) last[i] = 0;
        cur_a[i] = 0;
    }
    const int32_t* sel_tile = selected_batch + static_cast<size_t>(m0) * sel_stride;

    auto entry_of = [&](int i, int j) -> int {
        if (dense[i]) return j;
        if (j < block_budget) return sel_tile[static_cast<size_t>(i) * sel_stride + j];
        return complete[i];
    };
    auto lower_bound = [&](int i, int target) -> int {
        int lo = 0, hi = last[i];
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (entry_of(i, mid) < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    const int wpt = (wcount + 255) >> 8;
    const int w0 = tid * wpt;
    const int w1 = min(wcount, w0 + wpt);
    // Starting cursors for this thread's first word.
    if (w0 < w1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) cur_a[i] = lower_bound(i, w0 << 5);
    }

    // Pass A: popcount of each owned word.
    int local_sum = 0;
    if (w0 < w1) {
        for (int w = w0; w < w1; ++w) {
            const int lo_b = w << 5, hi_b = lo_b + 32;
            uint32_t bits = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c = cur_a[i];
                const int n = last[i];
                while (c < n) {
                    const int b = entry_of(i, c);
                    if (b >= hi_b) break;
                    if (b >= lo_b) bits |= 1u << (b - lo_b);
                    ++c;
                }
                cur_a[i] = c;
            }
            local_sum += __popc(bits);
        }
    }
    __shared__ int s_scan[256];
    s_scan[tid] = local_sum;
    __syncthreads();
#pragma unroll
    for (int d = 1; d < 256; d <<= 1) {
        const int add = (tid >= d) ? s_scan[tid - d] : 0;
        __syncthreads();
        s_scan[tid] += add;
        __syncthreads();
    }
    const int U = s_scan[255];
    const bool overflow = (U > u_cap);
    if (tid == 0) union_counts[tile] = (!overflow && U > 0) ? U : -1;
    if (overflow || U == 0) return;

    // Pass B: emit ascending union blocks with per-query masks.
    if (w0 < w1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) cur_a[i] = lower_bound(i, w0 << 5);
        int rank = (tid > 0) ? s_scan[tid - 1] : 0;
        for (int w = w0; w < w1; ++w) {
            const int lo_b = w << 5, hi_b = lo_b + 32;
            uint32_t qbits[16];
            uint32_t bits = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t qb = 0u;
                int c = cur_a[i];
                const int n = last[i];
                while (c < n) {
                    const int b = entry_of(i, c);
                    if (b >= hi_b) break;
                    if (b >= lo_b) qb |= 1u << (b - lo_b);
                    ++c;
                }
                cur_a[i] = c;
                qbits[i] = qb;
                bits |= qb;
            }
            while (bits) {
                const int bb = __ffs(bits) - 1;
                bits &= bits - 1;
                uint32_t mask = 0u;
#pragma unroll
                for (int i = 0; i < 16; ++i) mask |= ((qbits[i] >> bb) & 1u) << i;
                ub[rank] = lo_b + bb;
                um[rank] = mask;
                ++rank;
            }
        }
    }
}

// ============================================================================
// Sparse-union prefill attention: 16-query x 16-token WMMA tiles over the union
// of the tile's selected 4-token blocks (4 union blocks = 16 token slots per
// iteration), with a per-query x token validity mask.  Same fragment/softmax
// structure as the dense QSA WMMA kernel.
// ============================================================================
template <typename Grp>
__global__ __launch_bounds__(256)
void qsa_prefill_sparse_union_wmma_kernel(
    const __half* __restrict__ q_batch,             // [M, 16, 256]
    const __half* __restrict__ gate_batch,          // [M, 16, 256] (nullable)
    const int32_t* __restrict__ page_table,         // [max_pages]
    const Grp* __restrict__ k_pages,
    const Grp* __restrict__ v_pages,
    const int32_t* __restrict__ union_blocks,       // [num_tiles, u_cap]
    const uint32_t* __restrict__ union_masks,       // [num_tiles, u_cap]
    const int32_t* __restrict__ union_counts,       // [num_tiles]
    int u_cap,
    int start_pos,
    const QsaStepMeta* __restrict__ step_meta,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    __half* __restrict__ out_batch,                 // [M, 16, 256]
    const Grp* __restrict__ k_stage,
    const Grp* __restrict__ v_stage,
    const int32_t* __restrict__ stage_bt)
{
    if (step_meta != nullptr) start_pos = step_meta->start_pos;
    const int tile   = static_cast<int>(blockIdx.y);
    const int m_base = tile * 16;
    if (m_base >= M) return;
    const int U = __builtin_amdgcn_readfirstlane(union_counts[tile]);
    if (U <= 0) return;
    const int32_t* ub = union_blocks + static_cast<size_t>(tile) * u_cap;
    const uint32_t* um = union_masks + static_cast<size_t>(tile) * u_cap;
    const int max_seq_load = start_pos + M;

    const int tid     = threadIdx.x;        // 0..255
    const int warp    = tid >> 5;           // 0..7
    const int lane    = tid & 31;           // 0..31
    const int lane_lo = lane & 15;          // 0..15
    const int lane_hi = lane >> 4;          // 0..1
    const int q_sub   = warp >> 2;          // 0 or 1
    const int d_sub   = warp & 3;           // 0..3 (owns 64 dims = 4 x 16)
    const int hq      = static_cast<int>(blockIdx.x) * 2 + q_sub;
    const int hkv     = hq >> 3;

    auto resolve_kv = [&](int tok, size_t& base_g, const Grp*& kp, const Grp*& vp) {
        if (stage_bt != nullptr) {
            const int slot = stage_bt[tok >> 2];
            if (slot >= 0) {
                const int row = slot * 4 + (tok & 3);
                base_g = (static_cast<size_t>(row) * num_kv_heads + hkv) * 8;
                kp = k_stage;
                vp = v_stage;
                return;
            }
        }
        const int lpage = tok / page_tokens;
        const int poff  = tok % page_tokens;
        const int ppage = page_table[lpage];
        base_g = ((static_cast<size_t>(ppage) * page_tokens + poff) * num_kv_heads + hkv) * 8;
        kp = k_pages;
        vp = v_pages;
    };

    constexpr float kScaleLog2E = 0.0625f * kLog2E;

    fp16x8_t q_reg[4];
    const int q_row = m_base + lane_lo;
    const bool q_valid = (q_row < M);
    const __half* q_row_ptr = q_batch + (static_cast<size_t>(q_valid ? q_row : 0) * num_q_heads + hq) * 256 +
                              d_sub * 64 + (lane_hi << 3);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const uint4 qv = q_valid ? *reinterpret_cast<const uint4*>(q_row_ptr + dt * 16)
                                 : make_uint4(0u, 0u, 0u, 0u);
        q_reg[dt] = *reinterpret_cast<const fp16x8_t*>(&qv);
    }

    fp32x8_t acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) acc[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_max[8];
    float l_sum[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_max[e] = -FLT_MAX;
        l_sum[e] = 0.0f;
    }

    __shared__ uint4  s_KV[16][33];
    __shared__ float  s_S[2][4][16][17];
    __shared__ __half s_P[2][16][24];
    __shared__ uint8_t s_valid[16][16];

    const __half* s_kv_h = reinterpret_cast<const __half*>(&s_KV[0][0]);
    for (int it = 0; it < U; it += 4) {
        // Stage 4 union blocks = 16 token slots.
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int slot = warp * 2 + u;
            const int e = it + (slot >> 2);
            bool loaded = false;
            if (e < U) {
                const int tok = ub[e] * 4 + (slot & 3);
                if (tok < max_seq_load) {
                    size_t base_g = 0;
                    const Grp* kp = nullptr;
                    const Grp* vp = nullptr;
                    resolve_kv(tok, base_g, kp, vp);
                    load_dequant_vec256_wave32<Grp>(kp + base_g, lane, s_KV[slot]);
                    loaded = true;
                }
            }
            if (!loaded) s_KV[slot][lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = tid >> 4;
            const int slot = tid & 15;
            const int e = it + (slot >> 2);
            bool ok = false;
            if (e < U && (m_base + r) < M) {
                const uint32_t m16 = um[e];
                if ((m16 >> r) & 1u) {
                    const int tok = ub[e] * 4 + (slot & 3);
                    const int q_pos = start_pos + m_base + r;
                    ok = (tok <= q_pos);
                }
            }
            s_valid[r][slot] = ok ? 1 : 0;
        }
        qsa_lds_barrier();

        fp32x8_t s_part = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const uint4 kv = s_KV[lane_lo][d_sub * 8 + dt * 2 + lane_hi];
            const fp16x8_t k_frag = *reinterpret_cast<const fp16x8_t*>(&kv);
            s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_reg[dt], k_frag, s_part);
        }

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_S[q_sub][d_sub][lane_hi * 8 + e][lane_lo] = s_part[e];
        }
        qsa_lds_barrier();

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = lane_hi * 8 + e;
            float score = (s_S[q_sub][0][r][lane_lo] + s_S[q_sub][1][r][lane_lo]) +
                          (s_S[q_sub][2][r][lane_lo] + s_S[q_sub][3][r][lane_lo]);
            score *= kScaleLog2E;
            if (!s_valid[r][lane_lo] || (m_base + r) >= M) score = -FLT_MAX;

            const float row_max = qsa_halfwarp_max16(score);
            const float new_max = fmaxf(m_max[e], row_max);
            const float exp_old = (m_max[e] == -FLT_MAX) ? 0.0f : exp2f(m_max[e] - new_max);
            const float p_val   = (score == -FLT_MAX) ? 0.0f : exp2f(score - new_max);
            const float row_sum = qsa_halfwarp_sum16(p_val);

            l_sum[e] = fmaf(l_sum[e], exp_old, row_sum);
            m_max[e] = new_max;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) acc[dt][e] *= exp_old;
            if (d_sub == 0) {
                s_P[q_sub][r][lane_lo] = __float2half_rn(p_val);
            }
        }

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int slot = warp * 2 + u;
            const int e = it + (slot >> 2);
            bool loaded = false;
            if (e < U) {
                const int tok = ub[e] * 4 + (slot & 3);
                if (tok < max_seq_load) {
                    size_t base_g = 0;
                    const Grp* kp = nullptr;
                    const Grp* vp = nullptr;
                    resolve_kv(tok, base_g, kp, vp);
                    load_dequant_vec256_wave32<Grp>(vp + base_g, lane, s_KV[slot]);
                    loaded = true;
                }
            }
            if (!loaded) s_KV[slot][lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        qsa_lds_barrier();

        const uint4 pv = *reinterpret_cast<const uint4*>(&s_P[q_sub][lane_lo][lane_hi * 8]);
        const fp16x8_t p_frag = *reinterpret_cast<const fp16x8_t*>(&pv);
        const int t0 = lane_hi * 8;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_col = d_sub * 64 + dt * 16 + lane_lo;
            fp16x8_t v_frag;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v_frag[k] = *reinterpret_cast<const _Float16*>(&s_kv_h[(t0 + k) * 264 + d_col]);
            }
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p_frag, v_frag, acc[dt]);
        }
        qsa_lds_barrier();
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int out_m = m_base + lane_hi * 8 + e;
        if (out_m < M) {
            const float inv_l = (l_sum[e] > 0.0f) ? (1.0f / l_sum[e]) : 0.0f;
            const size_t row_off = (static_cast<size_t>(out_m) * num_q_heads + hq) * 256;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int out_d = d_sub * 64 + dt * 16 + lane_lo;
                float val = acc[dt][e] * inv_l;
                if (gate_batch != nullptr) {
                    const float out_f = __half2float(__float2half_rn(val));
                    const float g = __half2float(gate_batch[row_off + out_d]);
                    val = out_f * (1.0f / (1.0f + exp2f(-g * kLog2E)));
                }
                out_batch[row_off + out_d] = __float2half_rn(val);
            }
        }
    }
}

// Zero-scratch GQA-8 Batched Causal Prefill FlashAttention (8-token cooperative LDS KV reuse + fused sigmoid gate)
// Grid: dim3(num_kv_heads, M), Block: dim3(256) (8 Wave32s -> 1 Wave32 per GQA Q head sharing hkv!)
template <typename Grp>
__global__ __launch_bounds__(256)
void qsa_prefill_causal_gqa8_int4_kernel(
    const __half* __restrict__ q_batch,             // [M, 16, 256]
    const __half* __restrict__ gate_batch,          // [M, 16, 256] (nullable)
    const int32_t* __restrict__ page_table,         // [max_pages]
    const Grp* __restrict__ k_pages,
    const Grp* __restrict__ v_pages,
    const int32_t* __restrict__ selected_batch,     // [M, sel_stride] (used only when complete_m > block_budget)
    int sel_stride,
    int block_budget,
    int start_pos,
    const QsaStepMeta* __restrict__ step_meta,
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    __half* __restrict__ out_batch,                 // [M, 16, 256]
    int M_total,
    bool skip_dense_tiles,
    const Grp* __restrict__ k_stage,
    const Grp* __restrict__ v_stage,
    const int32_t* __restrict__ stage_bt,
    const int32_t* __restrict__ union_counts)
{
    if (step_meta != nullptr) {
        start_pos = step_meta->start_pos;
    }
    const int hkv = blockIdx.x;                     // 0..1
    const int m   = blockIdx.y;                     // 0..M-1
    if (skip_dense_tiles && union_counts != nullptr && union_counts[m >> 4] >= 0) return;
    if (skip_dense_tiles) {
        const int tile_m_end = min(M_total, ((m >> 4) << 4) + 16);
        if (selected_batch == nullptr || (((start_pos + tile_m_end) >> 2) <= block_budget)) return;
    }
    const int warp_id = threadIdx.x >> 5;           // 0..7
    const int lane    = threadIdx.x & 31;           // 0..31
    const int hq      = hkv * 8 + warp_id;          // 0..15
    const int seq_len = start_pos + m + 1;
    const int complete_m = seq_len >> 2;

    auto resolve_kv = [&](int tok, size_t& base_g, const Grp*& kp, const Grp*& vp) {
        if (stage_bt != nullptr) {
            const int slot = stage_bt[tok >> 2];
            if (slot >= 0) {
                const int row = slot * 4 + (tok & 3);
                base_g = (static_cast<size_t>(row) * num_kv_heads + hkv) * 8;
                kp = k_stage;
                vp = v_stage;
                return;
            }
        }
        const int lpage = tok / page_tokens;
        const int poff  = tok % page_tokens;
        const int ppage = page_table[lpage];
        base_g = ((static_cast<size_t>(ppage) * page_tokens + poff) * num_kv_heads + hkv) * 8;
        kp = k_pages;
        vp = v_pages;
    };
    constexpr float kScaleLog2E = 0.0625f * kLog2E;
    const __half* q_ptr = q_batch + (static_cast<size_t>(m) * num_q_heads + hq) * 256 + (lane << 3);
    const uint4 qv = *reinterpret_cast<const uint4*>(q_ptr);
    const __half2 q0 = *reinterpret_cast<const __half2*>(&qv.x);
    const __half2 q1 = *reinterpret_cast<const __half2*>(&qv.y);
    const __half2 q2 = *reinterpret_cast<const __half2*>(&qv.z);
    const __half2 q3 = *reinterpret_cast<const __half2*>(&qv.w);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];

    auto attend_one_lds_slot = [&](int slot) {
        const uint4 ku = s_k[slot][lane];
        float dot = qsa_fdot2_h2(q0, *reinterpret_cast<const __half2*>(&ku.x), 0.0f);
        dot = qsa_fdot2_h2(q1, *reinterpret_cast<const __half2*>(&ku.y), dot);
        dot = qsa_fdot2_h2(q2, *reinterpret_cast<const __half2*>(&ku.z), dot);
        dot = qsa_fdot2_h2(q3, *reinterpret_cast<const __half2*>(&ku.w), dot);
        dot = warp_sum(dot) * kScaleLog2E;

        const float new_max = fmaxf(m_max, dot);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - new_max);
        const float exp_cur = exp2f(dot - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_cur);
        m_max = new_max;

        const uint4 vu = s_v[slot][lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
        const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));
        acc[0] = fmaf(exp_cur, vf0.x, acc[0] * exp_old);
        acc[1] = fmaf(exp_cur, vf0.y, acc[1] * exp_old);
        acc[2] = fmaf(exp_cur, vf1.x, acc[2] * exp_old);
        acc[3] = fmaf(exp_cur, vf1.y, acc[3] * exp_old);
        acc[4] = fmaf(exp_cur, vf2.x, acc[4] * exp_old);
        acc[5] = fmaf(exp_cur, vf2.y, acc[5] * exp_old);
        acc[6] = fmaf(exp_cur, vf3.x, acc[6] * exp_old);
        acc[7] = fmaf(exp_cur, vf3.y, acc[7] * exp_old);
    };

    auto attend_four_lds_slots = [&](int s0) {
        const uint4 ku0 = s_k[s0 + 0][lane];
        const uint4 ku1 = s_k[s0 + 1][lane];
        const uint4 ku2 = s_k[s0 + 2][lane];
        const uint4 ku3 = s_k[s0 + 3][lane];

        float d0 = qsa_fdot2_h2(q0, *reinterpret_cast<const __half2*>(&ku0.x), 0.0f);
        d0 = qsa_fdot2_h2(q1, *reinterpret_cast<const __half2*>(&ku0.y), d0);
        d0 = qsa_fdot2_h2(q2, *reinterpret_cast<const __half2*>(&ku0.z), d0);
        d0 = qsa_fdot2_h2(q3, *reinterpret_cast<const __half2*>(&ku0.w), d0);

        float d1 = qsa_fdot2_h2(q0, *reinterpret_cast<const __half2*>(&ku1.x), 0.0f);
        d1 = qsa_fdot2_h2(q1, *reinterpret_cast<const __half2*>(&ku1.y), d1);
        d1 = qsa_fdot2_h2(q2, *reinterpret_cast<const __half2*>(&ku1.z), d1);
        d1 = qsa_fdot2_h2(q3, *reinterpret_cast<const __half2*>(&ku1.w), d1);

        float d2 = qsa_fdot2_h2(q0, *reinterpret_cast<const __half2*>(&ku2.x), 0.0f);
        d2 = qsa_fdot2_h2(q1, *reinterpret_cast<const __half2*>(&ku2.y), d2);
        d2 = qsa_fdot2_h2(q2, *reinterpret_cast<const __half2*>(&ku2.z), d2);
        d2 = qsa_fdot2_h2(q3, *reinterpret_cast<const __half2*>(&ku2.w), d2);

        float d3 = qsa_fdot2_h2(q0, *reinterpret_cast<const __half2*>(&ku3.x), 0.0f);
        d3 = qsa_fdot2_h2(q1, *reinterpret_cast<const __half2*>(&ku3.y), d3);
        d3 = qsa_fdot2_h2(q2, *reinterpret_cast<const __half2*>(&ku3.z), d3);
        d3 = qsa_fdot2_h2(q3, *reinterpret_cast<const __half2*>(&ku3.w), d3);

        warp_sum4(d0, d1, d2, d3);
        d0 *= kScaleLog2E;
        d1 *= kScaleLog2E;
        d2 *= kScaleLog2E;
        d3 *= kScaleLog2E;

        const float blk_max = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        const float new_max = fmaxf(m_max, blk_max);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : exp2f(m_max - new_max);
        const float w0 = exp2f(d0 - new_max);
        const float w1 = exp2f(d1 - new_max);
        const float w2 = exp2f(d2 - new_max);
        const float w3 = exp2f(d3 - new_max);
        l_sum = fmaf(l_sum, exp_old, (w0 + w1) + (w2 + w3));
        m_max = new_max;

        const __half2 w01 = __floats2half2_rn(w0, w1);
        const __half2 w23 = __floats2half2_rn(w2, w3);

        const uint4 vu0 = s_v[s0 + 0][lane];
        const uint4 vu1 = s_v[s0 + 1][lane];
        const uint4 vu2 = s_v[s0 + 2][lane];
        const uint4 vu3 = s_v[s0 + 3][lane];
        const __half2* v0 = reinterpret_cast<const __half2*>(&vu0);
        const __half2* v1 = reinterpret_cast<const __half2*>(&vu1);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vu2);
        const __half2* v3 = reinterpret_cast<const __half2*>(&vu3);

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half2 vp01_lo = __halves2half2(__low2half(v0[p]), __low2half(v1[p]));
            const __half2 vp23_lo = __halves2half2(__low2half(v2[p]), __low2half(v3[p]));
            const __half2 vp01_hi = __halves2half2(__high2half(v0[p]), __high2half(v1[p]));
            const __half2 vp23_hi = __halves2half2(__high2half(v2[p]), __high2half(v3[p]));
            acc[p * 2 + 0] = qsa_fdot2_h2(w23, vp23_lo, qsa_fdot2_h2(w01, vp01_lo, acc[p * 2 + 0] * exp_old));
            acc[p * 2 + 1] = qsa_fdot2_h2(w23, vp23_hi, qsa_fdot2_h2(w01, vp01_hi, acc[p * 2 + 1] * exp_old));
        }
    };

    if (complete_m <= block_budget || selected_batch == nullptr) {
        // Exact full causal attention over [0 .. seq_len - 1] in 8-token cooperative tiles
        for (int t_base = 0; t_base < seq_len; t_base += 8) {
            const int tok = t_base + warp_id;
            if (tok < seq_len) {
                size_t base_g = 0;
                const Grp* kp = nullptr;
                const Grp* vp = nullptr;
                resolve_kv(tok, base_g, kp, vp);
                load_dequant_vec256_wave32<Grp>(kp + base_g, lane, s_k[warp_id]);
                load_dequant_vec256_wave32<Grp>(vp + base_g, lane, s_v[warp_id]);
            }
            qsa_lds_barrier();
            const int tile_n = min(8, seq_len - t_base);
            int j = 0;
            for (; j + 4 <= tile_n; j += 4) {
                attend_four_lds_slots(j);
            }
            for (; j < tile_n; ++j) {
                attend_one_lds_slot(j);
            }
            qsa_lds_barrier();
        }
    } else {
        // Long-context exact QSA sparse attention over token m's selected 4-token blocks (2 blocks = 8 tokens/step)
        const bool has_tail = ((seq_len & 3) != 0);
        const int num_sel = block_budget + (has_tail ? 1 : 0);
        const int32_t* sel_m = selected_batch + static_cast<size_t>(m) * sel_stride;

        int bi = 0;
        if (page_tokens == 16 && block_budget == 512) {
            // All 512 selected groups are complete. Translate their pages once
            // in parallel instead of following two dependent loads per tile.
            __shared__ int offsets[512];
            for (int i = threadIdx.x; i < 512; i += 256) {
                const int cb = sel_m[i];
                int slot = -1;
                if (stage_bt != nullptr) slot = stage_bt[cb];
                if (slot >= 0) {
                    const int row = slot * 4;
                    offsets[i] = -((row * num_kv_heads + hkv) * 8) - 1;
                } else {
                    const int t = (page_table[cb >> 2] << 4) + ((cb & 3) << 2);
                    offsets[i] = (t * num_kv_heads + hkv) * 8;
                }
            }
            qsa_lds_barrier();

            struct Pair { uint32_t ks, kl, kh, vs, vl, vh; };
            auto fetch = [&](int i) {
                const int e = offsets[i + (warp_id >> 2)];
                const bool stg = e < 0;
                const int off = stg ? (-e - 1) : e;
                const int g = off + (warp_id & 3) * num_kv_heads * 8 + (lane >> 2);
                const int sub = (lane & 3) * 2;
                const Grp* kb = stg ? k_stage : k_pages;
                const Grp* vb = stg ? v_stage : v_pages;
                if constexpr (sizeof(Grp) == sizeof(Int4Group32)) {
                    const auto* k = reinterpret_cast<const uint16_t*>(kb + g);
                    const auto* v = reinterpret_cast<const uint16_t*>(vb + g);
                    return Pair{k[0], k[1 + sub], k[2 + sub], v[0], v[1 + sub], v[2 + sub]};
                } else {
                    const auto* k = reinterpret_cast<const uint32_t*>(kb + g);
                    const auto* v = reinterpret_cast<const uint32_t*>(vb + g);
                    return Pair{static_cast<uint32_t>(k[0] & 0xFFFFu), k[1 + sub], k[2 + sub],
                                static_cast<uint32_t>(v[0] & 0xFFFFu), v[1 + sub], v[2 + sub]};
                }
            };
            Pair cur = fetch(0);
            for (; bi < 512; bi += 2) {
                dequant_vec256_from_raw<Grp>(cur.ks, cur.kl, cur.kh, lane, s_k[warp_id]);
                dequant_vec256_from_raw<Grp>(cur.vs, cur.vl, cur.vh, lane, s_v[warp_id]);
                qsa_lds_barrier();
                if (bi + 2 < 512) cur = fetch(bi + 2);
                attend_four_lds_slots(0);
                attend_four_lds_slots(4);
                qsa_lds_barrier();
            }
        }
        // Handle a partial last group or a non-standard page/budget configuration.
        for (; bi < num_sel; bi += 2) {
            const int blk_slot = warp_id >> 2;   // 0 or 1
            const int sub_tok  = warp_id & 3;    // 0..3
            int valid_tok = -1;
            if (bi + blk_slot < num_sel) {
                const int cb = sel_m[bi + blk_slot];
                const int t = (cb << 2) + sub_tok;
                if (t < seq_len) valid_tok = t;
            }
            if (valid_tok >= 0) {
                size_t base_g = 0;
                const Grp* kp = nullptr;
                const Grp* vp = nullptr;
                resolve_kv(valid_tok, base_g, kp, vp);
                load_dequant_vec256_wave32<Grp>(kp + base_g, lane, s_k[warp_id]);
                load_dequant_vec256_wave32<Grp>(vp + base_g, lane, s_v[warp_id]);
            }
            qsa_lds_barrier();
            for (int s = 0; s < 2 && (bi + s) < num_sel; ++s) {
                const int cb = sel_m[bi + s];
                const int n_in_blk = min(4, seq_len - (cb << 2));
                if (n_in_blk == 4) {
                    attend_four_lds_slots(s * 4);
                } else {
                    for (int u = 0; u < n_in_blk; ++u) {
                        attend_one_lds_slot(s * 4 + u);
                    }
                }
            }
            qsa_lds_barrier();
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t out_off = (static_cast<size_t>(m) * num_q_heads + hq) * 256 + (lane << 3);
    if (gate_batch != nullptr) {
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_batch + out_off);
        const __half2* g2 = reinterpret_cast<const __half2*>(&gv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __half22float2(g2[p]);
            const float o0 = __half2float(__float2half_rn(acc[p * 2 + 0] * inv_l));
            const float o1 = __half2float(__float2half_rn(acc[p * 2 + 1] * inv_l));
            acc[p * 2 + 0] = o0 * (1.0f / (1.0f + expf(-gf.x)));
            acc[p * 2 + 1] = o1 * (1.0f / (1.0f + expf(-gf.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
    }

    uint4 out_u4;
    __half2* o2 = reinterpret_cast<__half2*>(&out_u4);
    o2[0] = __floats2half2_rn(acc[0], acc[1]);
    o2[1] = __floats2half2_rn(acc[2], acc[3]);
    o2[2] = __floats2half2_rn(acc[4], acc[5]);
    o2[3] = __floats2half2_rn(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(out_batch + out_off) = out_u4;
}

__global__ __launch_bounds__(256)
void kv_copy_page_all_layers_kernel(
    void* const* __restrict__ d_k_ptrs,
    void* const* __restrict__ d_v_ptrs,
    Int8Vec128* const* __restrict__ d_idx_ptrs,
    int num_layers,
    int32_t src_phys,
    int32_t dst_phys,
    size_t kv_page_bytes,
    int idx_blocks_per_page)
{
    const int layer = blockIdx.x;
    if (layer >= num_layers || src_phys == dst_phys) return;
    const int tid = threadIdx.x;

    const size_t src_off = static_cast<size_t>(src_phys) * kv_page_bytes;
    const size_t dst_off = static_cast<size_t>(dst_phys) * kv_page_bytes;

    uint8_t* k_base = reinterpret_cast<uint8_t*>(d_k_ptrs[layer]);
    uint8_t* v_base = reinterpret_cast<uint8_t*>(d_v_ptrs[layer]);
    if (k_base && v_base && kv_page_bytes > 0) {
        const size_t n_u16 = kv_page_bytes / sizeof(uint16_t);
        const uint16_t* k_src = reinterpret_cast<const uint16_t*>(k_base + src_off);
        uint16_t*       k_dst = reinterpret_cast<uint16_t*>(k_base + dst_off);
        const uint16_t* v_src = reinterpret_cast<const uint16_t*>(v_base + src_off);
        uint16_t*       v_dst = reinterpret_cast<uint16_t*>(v_base + dst_off);
        for (size_t i = tid; i < n_u16; i += blockDim.x) {
            k_dst[i] = k_src[i];
            v_dst[i] = v_src[i];
        }
    }

    if (d_idx_ptrs != nullptr && idx_blocks_per_page > 0) {
        Int8Vec128* idx_base = d_idx_ptrs[layer];
        if (idx_base != nullptr) {
            const size_t idx_bytes = static_cast<size_t>(idx_blocks_per_page) * sizeof(Int8Vec128);
            const size_t n_idx_u16 = idx_bytes / sizeof(uint16_t);
            const uint16_t* idx_src = reinterpret_cast<const uint16_t*>(
                idx_base + static_cast<size_t>(src_phys) * idx_blocks_per_page);
            uint16_t* idx_dst = reinterpret_cast<uint16_t*>(
                idx_base + static_cast<size_t>(dst_phys) * idx_blocks_per_page);
            for (size_t i = tid; i < n_idx_u16; i += blockDim.x) {
                idx_dst[i] = idx_src[i];
            }
        }
    }
}

}  // namespace

void kv_cache_append_int4(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    void* d_k_pages,
    void* d_v_pages,
    int token_pos,
    const QsaConfig& cfg,
    hipStream_t stream,
    bool kv_i8)
{
    kv_cache_append_int4_batch(d_k, d_v, d_page_table, d_k_pages, d_v_pages, token_pos, 1, cfg, stream, kv_i8);
}

void qsa_indexer_append_k(
    const __half* d_idx_k,
    Int8Vec128* d_idx_k_cache,
    int compressed_idx,
    hipStream_t stream)
{
    qsa_indexer_append_k_kernel<<<dim3(1), dim3(128), 0, stream>>>(
        d_idx_k, d_idx_k_cache, compressed_idx);
    HIP_CHECK(hipGetLastError());
}

void qsa_indexer_topk_gpu(
    const __half* d_idx_q,
    const Int8Vec128* d_idx_k_cache,
    float* d_scores_scratch,
    int32_t* d_selected_blocks,
    int num_compressed,
    const QsaConfig& cfg,
    hipStream_t stream)
{
    const int k_sel = std::min(num_compressed, cfg.indexer_budget);
    if (k_sel <= 0) return;

    if (num_compressed <= cfg.indexer_budget) {
        const int blocks = (k_sel + 255) >> 8;
        qsa_indexer_iota_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(d_selected_blocks, k_sel);
        HIP_CHECK(hipGetLastError());
        return;
    }

    const int score_blocks = (num_compressed + 7) >> 3;
    qsa_indexer_score_kernel<<<dim3(score_blocks), dim3(256), 0, stream>>>(
        d_idx_q, d_idx_k_cache, d_scores_scratch, num_compressed, cfg.indexer_n_heads);
    qsa_indexer_radix_topk_kernel<<<dim3(1), dim3(512), 0, stream>>>(
        d_scores_scratch, d_selected_blocks, num_compressed, k_sel);
    HIP_CHECK(hipGetLastError());
}

void qsa_indexer_score_and_select(
    const __half* d_idx_q,
    const Int8Vec128* d_idx_k_cache,
    float* d_scores_scratch,
    int32_t* d_selected_blocks,
    int num_compressed,
    int* out_num_selected,
    const QsaConfig& cfg,
    hipStream_t stream)
{
    const int k_sel = std::min(num_compressed, cfg.indexer_budget);
    if (out_num_selected) *out_num_selected = k_sel;
    qsa_indexer_topk_gpu(d_idx_q, d_idx_k_cache, d_scores_scratch, d_selected_blocks,
                         num_compressed, cfg, stream);
}

void qsa_sparse_flash_decode_int4(
    const __half* d_q,
    const int32_t* d_page_table,
    const void* d_k_pages,
    const void* d_v_pages,
    const int32_t* d_selected_blocks,
    int num_selected,
    int seq_len,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream,
    bool kv_i8)
{
    qsa_sparse_flash_decode_int4_batch(
        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
        num_selected, seq_len, 1, d_split_o, d_split_ml, d_out, cfg, num_splits, stream,
        nullptr, 0, kv_i8);
}

namespace {

void launch_kv_cache_append_impl(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    void* d_k_pages,
    void* d_v_pages,
    int start_pos,
    const QsaStepMeta* d_meta,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream,
    bool kv_i8)
{
    if (M <= 0) return;
    const int total_waves = cfg.num_kv_heads * (cfg.head_dim >> 5);
    const int blocks = (total_waves + 7) >> 3;
    if (kv_i8) {
        kv_cache_append_int4_batch_kernel<Int8Group32><<<dim3(blocks, M), dim3(256), 0, stream>>>(
            d_k, d_v, d_page_table, static_cast<Int8Group32*>(d_k_pages),
            static_cast<Int8Group32*>(d_v_pages), start_pos, d_meta,
            cfg.num_kv_heads, cfg.head_dim, cfg.page_tokens);
    } else {
        kv_cache_append_int4_batch_kernel<Int4Group32><<<dim3(blocks, M), dim3(256), 0, stream>>>(
            d_k, d_v, d_page_table, static_cast<Int4Group32*>(d_k_pages),
            static_cast<Int4Group32*>(d_v_pages), start_pos, d_meta,
            cfg.num_kv_heads, cfg.head_dim, cfg.page_tokens);
    }
    HIP_CHECK(hipGetLastError());
}

void launch_qsa_sparse_flash_impl(
    const __half* d_q,
    const int32_t* d_page_table,
    const void* d_k_pages,
    const void* d_v_pages,
    const int32_t* d_selected_blocks,
    int num_selected,
    int start_seq_len,
    const QsaStepMeta* d_meta,
    int M,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream,
    const __half* d_gate,
    int sel_stride = 0,
    bool kv_i8 = false)
{
    const bool use_gqa8 = (cfg.head_dim == 256) &&
                          (cfg.num_q_heads == cfg.num_kv_heads * 8) &&
                          (cfg.indexer_compress_ratio == 4) &&
                          (M >= 1 && M <= 4);

    if (use_gqa8) {
        const dim3 block(512);
        auto launch_gqa8 = [&]<int PT, typename Grp>() {
            const Grp* kp = static_cast<const Grp*>(d_k_pages);
            const Grp* vp = static_cast<const Grp*>(d_v_pages);
            if (sel_stride > 0 && M > 1) {
                if (cfg.indexer_block_budget <= 512) {
                    const dim3 grid_u(cfg.num_kv_heads, num_splits);
                    auto launch_union = [&]<int MB>() {
                        qsa_union_selected_blocks_kernel<MB><<<dim3(1), dim3(256), 0, stream>>>(
                            d_selected_blocks, start_seq_len, d_meta, sel_stride, cfg.indexer_block_budget);
                        qsa_sparse_flash_split_gqa8_kernel<MB, PT, false, true, Grp><<<grid_u, block, 0, stream>>>(
                            d_q, d_page_table, kp, vp, d_selected_blocks,
                            num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                            cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits,
                            sel_stride, cfg.indexer_block_budget);
                    };
                    switch (M) {
                        case 2: launch_union.template operator()<2>(); break;
                        case 3: launch_union.template operator()<3>(); break;
                        case 4: launch_union.template operator()<4>(); break;
                    }
                    return;
                }
                const dim3 grid_z(cfg.num_kv_heads, num_splits, M);
                qsa_sparse_flash_split_gqa8_kernel<1, PT, true, false, Grp><<<grid_z, block, 0, stream>>>(
                    d_q, d_page_table, kp, vp, d_selected_blocks,
                    num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                    cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits,
                    sel_stride, cfg.indexer_block_budget);
                return;
            }
            const dim3 grid(cfg.num_kv_heads, num_splits);
            switch (M) {
                case 1:
                    qsa_sparse_flash_split_gqa8_kernel<1, PT, false, false, Grp><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, kp, vp, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
                case 2:
                    qsa_sparse_flash_split_gqa8_kernel<2, PT, false, false, Grp><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, kp, vp, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
                case 3:
                    qsa_sparse_flash_split_gqa8_kernel<3, PT, false, false, Grp><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, kp, vp, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
                case 4:
                    qsa_sparse_flash_split_gqa8_kernel<4, PT, false, false, Grp><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, kp, vp, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
            }
        };
        if (cfg.page_tokens == 16) {
            if (kv_i8) launch_gqa8.template operator()<16, Int8Group32>();
            else       launch_gqa8.template operator()<16, Int4Group32>();
        } else {
            if (kv_i8) launch_gqa8.template operator()<0, Int8Group32>();
            else       launch_gqa8.template operator()<0, Int4Group32>();
        }
    } else if (kv_i8) {
        qsa_sparse_flash_split_generic_kernel<Int8Group32><<<dim3(cfg.num_q_heads, num_splits, M), dim3(32), 0, stream>>>(
            d_q, d_page_table, static_cast<const Int8Group32*>(d_k_pages),
            static_cast<const Int8Group32*>(d_v_pages), d_selected_blocks,
            num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
            cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens,
            cfg.indexer_compress_ratio, num_splits);
    } else {
        qsa_sparse_flash_split_generic_kernel<Int4Group32><<<dim3(cfg.num_q_heads, num_splits, M), dim3(32), 0, stream>>>(
            d_q, d_page_table, static_cast<const Int4Group32*>(d_k_pages),
            static_cast<const Int4Group32*>(d_v_pages), d_selected_blocks,
            num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
            cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens,
            cfg.indexer_compress_ratio, num_splits);
    }

    qsa_sparse_flash_merge_kernel<<<dim3(cfg.num_q_heads, M), dim3(256), 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_out, cfg.num_q_heads, num_splits);
    HIP_CHECK(hipGetLastError());
}

}  // namespace

void kv_cache_append_int4_batch(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    void* d_k_pages,
    void* d_v_pages,
    int start_pos,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream,
    bool kv_i8)
{
    launch_kv_cache_append_impl(d_k, d_v, d_page_table, d_k_pages, d_v_pages,
                                start_pos, nullptr, M, cfg, stream, kv_i8);
}

void kv_cache_append_int4_batch_devpos(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    void* d_k_pages,
    void* d_v_pages,
    const QsaStepMeta* d_meta,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream,
    bool kv_i8)
{
    launch_kv_cache_append_impl(d_k, d_v, d_page_table, d_k_pages, d_v_pages,
                                0, d_meta, M, cfg, stream, kv_i8);
}

void qsa_sparse_flash_decode_int4_batch(
    const __half* d_q,
    const int32_t* d_page_table,
    const void* d_k_pages,
    const void* d_v_pages,
    const int32_t* d_selected_blocks,
    int num_selected,
    int start_seq_len,
    int M,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream,
    const __half* d_gate,
    int sel_stride,
    bool kv_i8)
{
    launch_qsa_sparse_flash_impl(d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                                 num_selected, start_seq_len, nullptr, M, d_split_o, d_split_ml,
                                 d_out, cfg, num_splits, stream, d_gate, sel_stride, kv_i8);
}

void qsa_sparse_flash_decode_int4_batch_devpos(
    const __half* d_q,
    const int32_t* d_page_table,
    const void* d_k_pages,
    const void* d_v_pages,
    const int32_t* d_selected_blocks,
    const QsaStepMeta* d_meta,
    int M,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream,
    const __half* d_gate,
    int sel_stride,
    bool kv_i8)
{
    launch_qsa_sparse_flash_impl(d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                                 0, 0, d_meta, M, d_split_o, d_split_ml,
                                 d_out, cfg, num_splits, stream, d_gate, sel_stride, kv_i8);
}

void qsa_prep_qkv_append_fused_fp16(
    const __half* d_q_raw,
    const __half* d_k_in,
    const __half* d_v_in,
    const __half* d_q_norm_w,
    const __half* d_k_norm_w,
    const int32_t* d_pos_ids,
    const int32_t* d_page_table,
    const QsaStepMeta* d_meta,
    int host_start_pos,
    int M,
    __half* d_q_out,
    __half* d_gate_out,
    void* d_k_pages,
    void* d_v_pages,
    const QsaConfig& cfg,
    float eps,
    float rope_theta,
    hipStream_t stream,
    bool kv_i8,
    float* d_rope_table)
{
    if (M <= 0) return;
    dim3 grid(cfg.num_q_heads + 2 * cfg.num_kv_heads, M);
    dim3 block(256);
    if (d_rope_table != nullptr && M >= 32) {
        const int total_heads = cfg.num_q_heads + 2 * cfg.num_kv_heads;
        {
            QProfScope p_rt("qsa_rope_table", stream);
            qsa_prep_mrope_table_kernel<<<dim3(M), dim3(32), 0, stream>>>(
                d_pos_ids, d_rope_table, M, rope_theta);
        }
        QProfScope p_rt("qsa_prep_warp", stream);
        dim3 wgrid((total_heads + 7) / 8, M);
        if (kv_i8) {
            qsa_prep_qkv_append_fused_warp_kernel<Int8Group32><<<wgrid, block, 0, stream>>>(
                d_q_raw, d_k_in, d_v_in, d_q_norm_w, d_k_norm_w, d_page_table,
                d_meta, host_start_pos, d_rope_table, d_q_out, d_gate_out,
                static_cast<Int8Group32*>(d_k_pages), static_cast<Int8Group32*>(d_v_pages),
                cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, eps);
        } else {
            qsa_prep_qkv_append_fused_warp_kernel<Int4Group32><<<wgrid, block, 0, stream>>>(
                d_q_raw, d_k_in, d_v_in, d_q_norm_w, d_k_norm_w, d_page_table,
                d_meta, host_start_pos, d_rope_table, d_q_out, d_gate_out,
                static_cast<Int4Group32*>(d_k_pages), static_cast<Int4Group32*>(d_v_pages),
                cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, eps);
        }
        HIP_CHECK(hipGetLastError());
        return;
    }
    if (kv_i8) {
        qsa_prep_qkv_append_fused_256_kernel<Int8Group32><<<grid, block, 0, stream>>>(
            d_q_raw, d_k_in, d_v_in, d_q_norm_w, d_k_norm_w, d_pos_ids, d_page_table,
            d_meta, host_start_pos, d_q_out, d_gate_out,
            static_cast<Int8Group32*>(d_k_pages), static_cast<Int8Group32*>(d_v_pages),
            cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, eps, rope_theta);
    } else {
        qsa_prep_qkv_append_fused_256_kernel<Int4Group32><<<grid, block, 0, stream>>>(
            d_q_raw, d_k_in, d_v_in, d_q_norm_w, d_k_norm_w, d_pos_ids, d_page_table,
            d_meta, host_start_pos, d_q_out, d_gate_out,
            static_cast<Int4Group32*>(d_k_pages), static_cast<Int4Group32*>(d_v_pages),
            cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, eps, rope_theta);
    }
    HIP_CHECK(hipGetLastError());
}

void qsa_indexer_score_select_batch_gpu(
    const __half* d_idx_q_batch,
    const Int8Vec128* d_idx_k_cache,
    const int32_t* d_page_table,
    const QsaStepMeta* d_meta,
    int host_start_pos,
    int M,
    const QsaConfig& cfg,
    int score_stride,
    float* d_scores_batch_scratch,
    int32_t* d_selected_blocks_batch,
    hipStream_t stream)
{
    if (M <= 0 || score_stride <= 0 || d_scores_batch_scratch == nullptr || d_selected_blocks_batch == nullptr) {
        return;
    }
    const int block_budget = cfg.indexer_block_budget;
    const int sel_stride = block_budget + 1;
    for (int b_start = 0; b_start < M; b_start += QsaConfig::kIdxScoreBatch) {
        const int B = std::min(QsaConfig::kIdxScoreBatch, M - b_start);
        const int num_octs = (B + 7) >> 3;
        // A verification batch has a single query tile. Distribute its key
        // scan across more waves than prefill, which already has multiple tiles.
        const int groups = B <= 4 ? 384 : 64;
        qsa_indexer_score_batch_wmma_kernel<<<dim3(groups, num_octs), dim3(128), 0, stream>>>(
            d_idx_q_batch, d_idx_k_cache, d_page_table, d_meta,
            host_start_pos, b_start, B, block_budget, cfg.page_tokens,
            score_stride, d_scores_batch_scratch);
        qsa_indexer_select_batch_devpos_kernel<<<dim3(B), dim3(512), 0, stream>>>(
            d_scores_batch_scratch, d_meta, host_start_pos, b_start,
            block_budget, score_stride, sel_stride, d_selected_blocks_batch);
    }
    HIP_CHECK(hipGetLastError());
}

namespace {
__global__ __launch_bounds__(256)
void qsa_kv_stage_clear_kernel(int32_t* __restrict__ bt, int n_blocks, int32_t* __restrict__ count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_blocks) bt[i] = -1;
    if (i == 0) *count = 0;
}

// Claim every KV block the current prefill chunk will read: the dense-prefix blocks
// (the first <=2051 tokens) once, plus each query's indexer-selected top-512 blocks.
__global__ __launch_bounds__(256)
void qsa_kv_stage_claim_kernel(
    const int32_t* __restrict__ selected_batch,
    int sel_stride,
    int block_budget,
    int compress_ratio,
    int max_blocks,
    int start_pos,
    const QsaStepMeta* __restrict__ step_meta,
    int M,
    int32_t* __restrict__ stage_bt,
    int32_t* __restrict__ stage_list,
    int32_t* __restrict__ stage_count,
    int stage_cap)
{
    const int sp = step_meta ? step_meta->start_pos : start_pos;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    auto claim = [&](int cb) {
        if (cb < 0 || cb >= max_blocks) return;
        if (atomicCAS(&stage_bt[cb], -1, -2) != -1) return;
        const int slot = atomicAdd(stage_count, 1);
        if (slot < stage_cap) {
            stage_list[slot] = cb;
            stage_bt[cb] = slot;
        } else {
            stage_bt[cb] = -1;  // overflow: kernel falls back to the host mirror for this block
        }
    };
    if (m == 0) {
        const int dense_tokens = min(sp + M, (block_budget + 1) * compress_ratio - 1);
        const int max_dense_cb = dense_tokens > 0 ? ((dense_tokens - 1) / compress_ratio) : -1;
        for (int cb = tid; cb <= max_dense_cb; cb += blockDim.x) claim(cb);
    }
    if (selected_batch == nullptr) return;
    const int seq_len = sp + m + 1;
    const int complete = seq_len / compress_ratio;
    if (complete > block_budget) {
        const int num_sel = block_budget + ((seq_len % compress_ratio) != 0 ? 1 : 0);
        const int max_valid_cb = (seq_len + compress_ratio - 1) / compress_ratio;
        const int32_t* sel_m = selected_batch + static_cast<size_t>(m) * sel_stride;
        for (int i = tid; i < num_sel; i += blockDim.x) {
            const int cb = sel_m[i];
            if (cb >= 0 && cb < max_valid_cb) claim(cb);
        }
    }
}

// Copy staged 4-token KV blocks from the pinned host mirror into the VRAM staging pool.
template <typename Grp>
__global__ __launch_bounds__(256)
void qsa_kv_stage_copy_kernel(
    const int32_t* __restrict__ stage_list,
    const int32_t* __restrict__ stage_count,
    const int32_t* __restrict__ page_table,
    const Grp* __restrict__ host_k,
    const Grp* __restrict__ host_v,
    Grp* __restrict__ stage_k,
    Grp* __restrict__ stage_v,
    int stage_cap,
    int page_tokens,
    int compress_ratio,
    int num_kv_heads)
{
    int total = *stage_count;
    if (total > stage_cap) total = stage_cap;
    const int groups_per_token = num_kv_heads * 8;
    const int groups_per_block = compress_ratio * groups_per_token;
    const int blocks_per_page = page_tokens / compress_ratio;
    for (int s = blockIdx.x; s < total; s += gridDim.x) {
        const int cb = stage_list[s];
        const int lpage = cb / blocks_per_page;
        const int b_in_page = cb % blocks_per_page;
        const int ppage = page_table[lpage];
        if (ppage < 0) continue;
        const size_t src_g =
            (static_cast<size_t>(ppage) * page_tokens + b_in_page * compress_ratio) * groups_per_token;
        const size_t dst_g = static_cast<size_t>(s) * groups_per_block;
        const size_t bytes = static_cast<size_t>(groups_per_block) * sizeof(Grp);
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(host_k + src_g);
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(host_v + src_g);
        uint8_t* dk = reinterpret_cast<uint8_t*>(stage_k + dst_g);
        uint8_t* dv = reinterpret_cast<uint8_t*>(stage_v + dst_g);
        const int chunks = static_cast<int>(bytes >> 4);
        for (int i = threadIdx.x; i < chunks; i += blockDim.x) {
            reinterpret_cast<uint4*>(dk)[i] = reinterpret_cast<const uint4*>(sk)[i];
            reinterpret_cast<uint4*>(dv)[i] = reinterpret_cast<const uint4*>(sv)[i];
        }
        for (int i = (chunks << 4) + threadIdx.x; i < static_cast<int>(bytes); i += blockDim.x) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    }
}
}  // namespace

void qsa_prefill_causal_int4_batch(
    const __half* d_q,
    const __half* d_gate,
    const int32_t* d_page_table,
    const void* d_k_pages,
    const void* d_v_pages,
    bool has_indexer,
    const __half* d_idx_qk,
    const __half* d_idx_q_norm_w,
    const __half* d_idx_k_norm_w,
    const int32_t* d_pos_ids,
    QsaIndexerTailState* d_idx_tail,
    Int8Vec128* d_idx_k_cache,
    __half* d_idx_q_batch_scratch,
    float* d_scores_scratch,
    int32_t* d_selected_blocks_batch,
    int start_pos,
    int M,
    __half* d_out,
    const QsaConfig& cfg,
    float eps,
    float rope_theta,
    hipStream_t stream,
    const QsaStepMeta* d_meta,
    int score_stride,
    bool kv_i8,
    void* d_stage_k,
    void* d_stage_v,
    int32_t* d_stage_bt,
    int32_t* d_stage_list,
    int32_t* d_stage_count,
    int stage_cap_blocks,
    int max_staged_blocks,
    const QsaSparseUnionScratch* union_scratch)
{
    if (M <= 0) return;
    const int block_budget = cfg.indexer_block_budget;
    const int sel_stride = block_budget + 1;

    // 1. Always update QSA indexer group-4 compression tail & idx_k_cache for all M tokens!
    {
    QProfScope p_idx("qsa_indexer", stream);
    if (has_indexer && d_idx_qk != nullptr && d_idx_tail != nullptr && d_idx_k_cache != nullptr) {
        if (M >= 8) {
            const int max_groups = (M + 3) >> 2;
            qsa_indexer_prefill_update_k_parallel_kernel<<<dim3(max_groups), dim3(128), 0, stream>>>(
                d_idx_qk, d_idx_k_norm_w, d_pos_ids, d_page_table,
                d_meta, start_pos, M, d_idx_tail, d_idx_k_cache,
                cfg.page_tokens, eps, rope_theta);
            qsa_indexer_prefill_save_tail_kernel<<<dim3(1), dim3(128), 0, stream>>>(
                d_idx_qk, d_pos_ids, d_meta, start_pos, M, d_idx_tail);
        } else {
            qsa_indexer_prep_qk_update_k_kernel<<<dim3(1), dim3(128), 0, stream>>>(
                d_idx_qk, d_idx_q_norm_w, d_idx_k_norm_w, d_pos_ids, d_page_table,
                d_meta, start_pos, M, d_idx_tail, d_idx_k_cache, d_idx_q_batch_scratch,
                cfg.page_tokens, eps, rope_theta);
        }
        if (score_stride > 0 && d_selected_blocks_batch != nullptr && d_scores_scratch != nullptr) {
            // HIP-Graph safe batched WMMA scorer + dim3(B) parallel top-K selector across ALL context lengths!
            qsa_indexer_prefill_prep_q_batch_kernel<<<dim3(M), dim3(128), 0, stream>>>(
                d_idx_qk, d_idx_q_norm_w, d_pos_ids, d_idx_q_batch_scratch, eps, rope_theta);
            qsa_indexer_score_select_batch_gpu(
                d_idx_q_batch_scratch, d_idx_k_cache, d_page_table, d_meta,
                start_pos, M, cfg, score_stride, d_scores_scratch, d_selected_blocks_batch, stream);
        } else if (d_meta == nullptr && ((start_pos + M) >> 2) > block_budget && d_selected_blocks_batch != nullptr) {
            qsa_indexer_prefill_prep_q_batch_kernel<<<dim3(M), dim3(128), 0, stream>>>(
                d_idx_qk, d_idx_q_norm_w, d_pos_ids, d_idx_q_batch_scratch, eps, rope_theta);
            for (int m = 0; m < M; ++m) {
                const int max_seq_m = start_pos + m + 1;
                const int comp_m = max_seq_m >> 2;
                if (comp_m > block_budget) {
                    qsa_indexer_score_devpos_kernel<<<dim3(128), dim3(256), 0, stream>>>(
                        d_idx_q_batch_scratch + static_cast<size_t>(m) * 512,
                        d_idx_k_cache, d_page_table, nullptr,
                        comp_m, block_budget, cfg.page_tokens, d_scores_scratch);
                    qsa_indexer_select_devpos_kernel<<<dim3(1), dim3(512), 0, stream>>>(
                        d_scores_scratch, nullptr, comp_m, max_seq_m,
                        block_budget, 1,
                        d_selected_blocks_batch + static_cast<size_t>(m) * sel_stride);
                }
            }
        }
    }

    }

    const bool do_stage =
        d_stage_bt != nullptr && d_stage_k != nullptr && d_stage_v != nullptr &&
        d_stage_list != nullptr && d_stage_count != nullptr &&
        stage_cap_blocks > 0 && max_staged_blocks > 0 &&
        has_indexer && d_selected_blocks_batch != nullptr;
    if (do_stage) {
        QProfScope p_stage("qsa_kv_stage", stream);
        qsa_kv_stage_clear_kernel<<<dim3((max_staged_blocks + 255) / 256), dim3(256), 0, stream>>>(
            d_stage_bt, max_staged_blocks, d_stage_count);
        qsa_kv_stage_claim_kernel<<<dim3(M), dim3(256), 0, stream>>>(
            d_selected_blocks_batch, sel_stride, block_budget, cfg.indexer_compress_ratio,
            max_staged_blocks, start_pos, d_meta, M,
            d_stage_bt, d_stage_list, d_stage_count, stage_cap_blocks);
        const int copy_grid = stage_cap_blocks < 2048 ? stage_cap_blocks : 2048;
        if (kv_i8) {
            qsa_kv_stage_copy_kernel<Int8Group32><<<dim3(copy_grid), dim3(256), 0, stream>>>(
                d_stage_list, d_stage_count, d_page_table,
                static_cast<const Int8Group32*>(d_k_pages), static_cast<const Int8Group32*>(d_v_pages),
                static_cast<Int8Group32*>(d_stage_k), static_cast<Int8Group32*>(d_stage_v),
                stage_cap_blocks, cfg.page_tokens, cfg.indexer_compress_ratio, cfg.num_kv_heads);
        } else {
            qsa_kv_stage_copy_kernel<Int4Group32><<<dim3(copy_grid), dim3(256), 0, stream>>>(
                d_stage_list, d_stage_count, d_page_table,
                static_cast<const Int4Group32*>(d_k_pages), static_cast<const Int4Group32*>(d_v_pages),
                static_cast<Int4Group32*>(d_stage_k), static_cast<Int4Group32*>(d_stage_v),
                stage_cap_blocks, cfg.page_tokens, cfg.indexer_compress_ratio, cfg.num_kv_heads);
        }
    }

    {
    const bool use_wmma_dense = (M >= 16) && (cfg.num_q_heads == 16) && (cfg.num_kv_heads == 2);
    static const bool union_disabled = (std::getenv("QWEN4_SPARSE_UNION") != nullptr) &&
                                       (std::atoi(std::getenv("QWEN4_SPARSE_UNION")) == 0);
    const bool use_union = !union_disabled && use_wmma_dense && has_indexer &&
        d_selected_blocks_batch != nullptr && union_scratch != nullptr &&
        union_scratch->bitmap != nullptr && union_scratch->prefix != nullptr &&
        union_scratch->blocks != nullptr && union_scratch->masks != nullptr &&
        union_scratch->counts != nullptr && union_scratch->bitmap_words > 0 &&
        union_scratch->u_cap > 0;
    const int num_tiles = (M + 15) >> 4;
    auto launch_prefill = [&]<typename Grp>() {
        const Grp* kp = static_cast<const Grp*>(d_k_pages);
        const Grp* vp = static_cast<const Grp*>(d_v_pages);
        const Grp* ks = do_stage ? static_cast<const Grp*>(d_stage_k) : nullptr;
        const Grp* vs = do_stage ? static_cast<const Grp*>(d_stage_v) : nullptr;
        const int32_t* sbt = do_stage ? d_stage_bt : nullptr;
        if (use_wmma_dense) {
            QProfScope p_dense("qsa_attn_dense", stream);
            qsa_prefill_causal_wmma_int4_kernel<Grp><<<dim3(cfg.num_q_heads >> 1, num_tiles), dim3(256), 0, stream>>>(
                d_q, d_gate, d_page_table, kp, vp,
                has_indexer && (d_selected_blocks_batch != nullptr),
                block_budget, start_pos, d_meta, M,
                cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, d_out,
                ks, vs, sbt);
        }
        if (use_union) {
            QProfScope p_ub("qsa_union_build", stream);
            qsa_union_build_kernel<<<dim3(num_tiles), dim3(256), 0, stream>>>(
                d_selected_blocks_batch, sel_stride, block_budget, start_pos, d_meta, M,
                union_scratch->bitmap, union_scratch->prefix, union_scratch->blocks,
                union_scratch->masks, union_scratch->counts, union_scratch->bitmap_words,
                union_scratch->u_cap, num_tiles);
            QProfScope p_union("qsa_attn_union", stream);
            qsa_prefill_sparse_union_wmma_kernel<Grp><<<dim3(cfg.num_q_heads >> 1, num_tiles), dim3(256), 0, stream>>>(
                d_q, d_gate, d_page_table, kp, vp,
                union_scratch->blocks, union_scratch->masks, union_scratch->counts,
                union_scratch->u_cap, start_pos, d_meta, M,
                cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, d_out,
                ks, vs, sbt);
        }
        if (!use_wmma_dense || (has_indexer && d_selected_blocks_batch != nullptr)) {
            QProfScope p_sparse("qsa_attn_sparse", stream);
            qsa_prefill_causal_gqa8_int4_kernel<Grp><<<dim3(cfg.num_kv_heads, M), dim3(256), 0, stream>>>(
                d_q, d_gate, d_page_table, kp, vp,
                (has_indexer ? d_selected_blocks_batch : nullptr),
                sel_stride, block_budget, start_pos, d_meta,
                cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, d_out,
                M, use_wmma_dense, ks, vs, sbt,
                use_union ? union_scratch->counts : nullptr);
        }
    };
    if (kv_i8) launch_prefill.template operator()<Int8Group32>();
    else       launch_prefill.template operator()<Int4Group32>();
    }
    HIP_CHECK(hipGetLastError());
}

void qsa_indexer_step_devpos(
    const __half* d_idx_qk,
    const __half* d_q_norm_w,
    const __half* d_k_norm_w,
    const int32_t* d_pos_ids,
    const int32_t* d_page_table,
    const QsaStepMeta* d_meta,
    int host_start_pos,
    int M,
    QsaIndexerTailState* d_tail,
    Int8Vec128* d_idx_k_cache,
    __half* d_idx_q_scratch,
    float* d_scores_scratch,
    int32_t* d_selected_blocks,
    const QsaConfig& cfg,
    float eps,
    float rope_theta,
    hipStream_t stream,
    int score_stride)
{
    if (M <= 0) return;
    if (M > 1 && score_stride > 0) {
        qsa_indexer_prep_qk_update_k_kernel<<<dim3(1), dim3(128), 0, stream>>>(
            d_idx_qk, d_q_norm_w, d_k_norm_w, d_pos_ids, d_page_table,
            d_meta, host_start_pos, M, d_tail, d_idx_k_cache, nullptr,
            cfg.page_tokens, eps, rope_theta);
        qsa_indexer_prefill_prep_q_batch_kernel<<<dim3(M), dim3(128), 0, stream>>>(
            d_idx_qk, d_q_norm_w, d_pos_ids, d_idx_q_scratch, eps, rope_theta);
        qsa_indexer_score_select_batch_gpu(
            d_idx_q_scratch, d_idx_k_cache, d_page_table, d_meta,
            host_start_pos, M, cfg, score_stride, d_scores_scratch, d_selected_blocks, stream);
        HIP_CHECK(hipGetLastError());
        return;
    }

    qsa_indexer_prep_qk_update_k_kernel<<<dim3(1), dim3(128), 0, stream>>>(
        d_idx_qk, d_q_norm_w, d_k_norm_w, d_pos_ids, d_page_table,
        d_meta, host_start_pos, M, d_tail, d_idx_k_cache, d_idx_q_scratch,
        cfg.page_tokens, eps, rope_theta);

    const int host_max_seq = host_start_pos + M;
    const int host_complete = host_max_seq >> 2;
    qsa_indexer_score_devpos_kernel<<<dim3(128), dim3(256), 0, stream>>>(
        d_idx_q_scratch, d_idx_k_cache, d_page_table, d_meta,
        host_complete, cfg.indexer_block_budget, cfg.page_tokens, d_scores_scratch);

    qsa_indexer_select_devpos_kernel<<<dim3(1), dim3(512), 0, stream>>>(
        d_scores_scratch, d_meta, host_complete, host_max_seq,
        cfg.indexer_block_budget, M, d_selected_blocks);
    HIP_CHECK(hipGetLastError());
}

void qsa_indexer_update_k_only(
    const __half* d_idx_qk,
    const __half* d_k_norm_w,
    const int32_t* d_pos_ids,
    const int32_t* d_page_table,
    const QsaStepMeta* d_meta,
    int host_start_pos,
    int M,
    QsaIndexerTailState* d_tail,
    Int8Vec128* d_idx_k_cache,
    const QsaConfig& cfg,
    float eps,
    float rope_theta,
    hipStream_t stream)
{
    if (M <= 0) return;
    if (M >= 8) {
        const int max_groups = (M + 3) >> 2;
        qsa_indexer_prefill_update_k_parallel_kernel<<<dim3(max_groups), dim3(128), 0, stream>>>(
            d_idx_qk, d_k_norm_w, d_pos_ids, d_page_table,
            d_meta, host_start_pos, M, d_tail, d_idx_k_cache,
            cfg.page_tokens, eps, rope_theta);
        qsa_indexer_prefill_save_tail_kernel<<<dim3(1), dim3(128), 0, stream>>>(
            d_idx_qk, d_pos_ids, d_meta, host_start_pos, M, d_tail);
    } else {
        qsa_indexer_prep_qk_update_k_kernel<<<dim3(1), dim3(128), 0, stream>>>(
            d_idx_qk, nullptr, d_k_norm_w, d_pos_ids, d_page_table,
            d_meta, host_start_pos, M, d_tail, d_idx_k_cache, nullptr,
            cfg.page_tokens, eps, rope_theta);
    }
    HIP_CHECK(hipGetLastError());
}

void kv_copy_page_all_layers_gpu(
    void* const* d_k_ptrs,
    void* const* d_v_ptrs,
    Int8Vec128* const* d_idx_ptrs,
    int num_layers,
    int32_t src_phys,
    int32_t dst_phys,
    size_t kv_page_bytes,
    int idx_blocks_per_page,
    hipStream_t stream)
{
    if (num_layers <= 0 || src_phys == dst_phys || d_k_ptrs == nullptr || d_v_ptrs == nullptr) return;
    kv_copy_page_all_layers_kernel<<<dim3(num_layers), dim3(256), 0, stream>>>(
        d_k_ptrs, d_v_ptrs, d_idx_ptrs, num_layers, src_phys, dst_phys,
        kv_page_bytes, idx_blocks_per_page);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
