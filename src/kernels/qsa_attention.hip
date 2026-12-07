#include "kernels/qsa_attention.hpp"
#include "core/hip_utils.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace qwen4 {

namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));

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
__device__ __forceinline__ void quantize_group32_wave32(
    float val, int lane, Int4Group32* dst)
{
    float amax = warp_max(fabsf(val));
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
}

__global__ __launch_bounds__(256)
void kv_cache_append_int4_batch_kernel(
    const __half* __restrict__ k_batch,
    const __half* __restrict__ v_batch,
    const int32_t* __restrict__ page_table,
    Int4Group32* __restrict__ k_pages,
    Int4Group32* __restrict__ v_pages,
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
    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * pair) / 64.0f);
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

    __shared__ float s_q[4][128];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_q[i >> 7][i & 127] = __half2float(idx_q[i]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int base = lane << 2;
    const int warp_start = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int warp_stride = gridDim.x * (blockDim.x >> 5);

    const float4 q0v = *reinterpret_cast<const float4*>(&s_q[0][base]);
    const float4 q1v = *reinterpret_cast<const float4*>(&s_q[1][base]);
    const float4 q2v = *reinterpret_cast<const float4*>(&s_q[2][base]);
    const float4 q3v = *reinterpret_cast<const float4*>(&s_q[3][base]);

    for (int g = warp_start; g < complete_groups; g += warp_stride) {
        int phys_g = g;
        if (page_table != nullptr && page_tokens == 16) {
            phys_g = (page_table[g >> 2] << 2) | (g & 3);
        }
        const Int8Vec128* kb = &idx_k[phys_g];
        const float k_scale = __half2float(kb->scale);
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(kb->q + base);
        const uint16_t p0 = q16[0];
        const uint16_t p1 = q16[1];
        const float k0 = static_cast<float>(static_cast<int8_t>(p0 & 0xFFu)) * k_scale;
        const float k1 = static_cast<float>(static_cast<int8_t>(p0 >> 8))    * k_scale;
        const float k2 = static_cast<float>(static_cast<int8_t>(p1 & 0xFFu)) * k_scale;
        const float k3 = static_cast<float>(static_cast<int8_t>(p1 >> 8))    * k_scale;

        float d0 = fmaf(q0v.x, k0, fmaf(q0v.y, k1, fmaf(q0v.z, k2, q0v.w * k3)));
        float d1 = fmaf(q1v.x, k0, fmaf(q1v.y, k1, fmaf(q1v.z, k2, q1v.w * k3)));
        float d2 = fmaf(q2v.x, k0, fmaf(q2v.y, k1, fmaf(q2v.z, k2, q2v.w * k3)));
        float d3 = fmaf(q3v.x, k0, fmaf(q3v.y, k1, fmaf(q3v.z, k2, q3v.w * k3)));
        d0 = warp_sum(d0) * 0.08838834764831845f;
        d1 = warp_sum(d1) * 0.08838834764831845f;
        d2 = warp_sum(d2) * 0.08838834764831845f;
        d3 = warp_sum(d3) * 0.08838834764831845f;
        if (lane == 0) {
            scores[g] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
        }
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
    constexpr int kThreads = 512;
    constexpr int kWarps = kThreads >> 5;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int max_seq = (step_meta != nullptr) ? (step_meta->start_pos + M) : host_max_seq;
    const int complete_groups = (step_meta != nullptr) ? step_meta->complete_groups : host_complete_groups;
    const bool has_tail = ((max_seq & 3) != 0);

    // Fast path: all blocks fit within budget -> select [0, 1, ..., complete_groups (+ tail)]
    if (complete_groups <= block_budget) {
        const int total_blks = complete_groups + (has_tail ? 1 : 0);
        for (int i = tid; i < total_blks; i += kThreads) {
            selected_blocks[i] = i;
        }
        return;
    }

    const int k_sel = block_budget;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_rem_k;
    __shared__ uint32_t s_warp_sums[kWarps];

    if (tid == 0) {
        s_prefix = 0u;
        s_prefix_mask = 0u;
        s_rem_k = k_sel;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask = s_prefix_mask;
        for (int i = tid; i < complete_groups; i += kThreads) {
            const uint32_t key = float_to_ordered_u32(scores[i]);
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

    const uint32_t threshold = s_prefix;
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

    // Int8Vec128 is alignas(2) (130 bytes), so q[base..base+3] is always 2-byte aligned.
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(kb->q + base);
    const uint16_t p0 = q16[0];
    const uint16_t p1 = q16[1];
    const float k0 = static_cast<float>(static_cast<int8_t>(p0 & 0xFFu)) * k_scale;
    const float k1 = static_cast<float>(static_cast<int8_t>(p0 >> 8))    * k_scale;
    const float k2 = static_cast<float>(static_cast<int8_t>(p1 & 0xFFu)) * k_scale;
    const float k3 = static_cast<float>(static_cast<int8_t>(p1 >> 8))    * k_scale;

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
    __shared__ uint32_t s_warp_sums[kWarps];

    if (tid == 0) {
        s_prefix = 0u;
        s_prefix_mask = 0u;
        s_rem_k = k_sel;
    }
    __syncthreads();

    // 4-pass 8-bit MSB-first radix select finds the exact K-th largest ordered key.
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask = s_prefix_mask;
        for (int i = tid; i < num_compressed; i += kThreads) {
            const uint32_t key = float_to_ordered_u32(scores[i]);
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

__device__ __forceinline__ void load_dequant_int4_vec256_wave32(
    const Int4Group32* __restrict__ vec_ptr,
    int lane,
    uint4* __restrict__ dst_lds_u4)
{
    const int g = lane >> 2;
    const int sub = lane & 3;
    const uint16_t* gp = reinterpret_cast<const uint16_t*>(vec_ptr + g);
    dequant_int4_vec256_from_u16(gp[0], gp[1 + (sub << 1)], gp[2 + (sub << 1)], lane, dst_lds_u4);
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
// ============================================================================
template <int M_BATCH, int PAGE_TOKENS_STATIC>
__global__ __launch_bounds__(512)
void qsa_sparse_flash_split_gqa8_kernel(
    const __half* __restrict__ q_batch,           // [M, num_q_heads, 256]
    const int32_t* __restrict__ page_table,
    const Int4Group32* __restrict__ k_pages,
    const Int4Group32* __restrict__ v_pages,
    const int32_t* __restrict__ selected_blocks,
    int num_selected,
    int start_seq_len,
    const QsaStepMeta* __restrict__ step_meta,
    float* __restrict__ split_o_batch,            // [M, num_q_heads, num_splits, 256]
    float* __restrict__ split_ml_batch,           // [M, num_q_heads, num_splits, 2]
    int num_q_heads,
    int num_kv_heads,
    int page_tokens_rt,
    int num_splits)
{
    if (step_meta != nullptr) {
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

    auto issue_raw_load = [&](int bi_idx, int& out_tok_start, int& out_valid_any,
                              uint16_t& out_sc, uint16_t& out_lo, uint16_t& out_hi) {
        if (bi_idx >= b_end) {
            out_tok_start = max_seq_len;
            out_valid_any = 0;
            out_sc = 0u; out_lo = 0u; out_hi = 0u;
            return;
        }
        const int comp_block = selected_blocks[bi_idx];
        out_tok_start = comp_block << 2;
        if (out_tok_start >= max_seq_len) {
            out_valid_any = 0;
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
            const Int4Group32* src_ptr = is_v_loader ? (v_pages + base_g) : (k_pages + base_g);
            const uint16_t* gp = reinterpret_cast<const uint16_t*>(src_ptr + g_lane);
            out_sc = gp[0];
            out_lo = gp[1 + (sub_lane << 1)];
            out_hi = gp[2 + (sub_lane << 1)];
        } else {
            out_sc = 0u; out_lo = 0u; out_hi = 0u;
        }
    };

    if (n_iters > 0) {
        // Prologue: load & dequant iteration 0 into buf 0
        int cur_tok_start = 0, cur_valid_any = 0;
        uint16_t cur_sc = 0u, cur_lo = 0u, cur_hi = 0u;
        issue_raw_load(b_begin + sub_id, cur_tok_start, cur_valid_any, cur_sc, cur_lo, cur_hi);
        if (load_t < cur_valid_any) {
            uint4* dst_lds = is_v_loader ? smem.kv.v[sub_id][0][load_t] : smem.kv.k[sub_id][0][load_t];
            dequant_int4_vec256_from_u16(cur_sc, cur_lo, cur_hi, lane, dst_lds);
        }
        qsa_lds_barrier();

        for (int it = 0; it < n_iters; ++it) {
            const int buf = it & 1;

            // Software prefetch: issue global loads for it + 1 BEFORE computing it!
            int nxt_tok_start = 0, nxt_valid_any = 0;
            uint16_t nxt_sc = 0u, nxt_lo = 0u, nxt_hi = 0u;
            const bool has_next = (it + 1 < n_iters);
            if (has_next) {
                const int nxt_bi = b_begin + ((it + 1) << 1) + sub_id;
                issue_raw_load(nxt_bi, nxt_tok_start, nxt_valid_any, nxt_sc, nxt_lo, nxt_hi);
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
                    dequant_int4_vec256_from_u16(nxt_sc, nxt_lo, nxt_hi, lane, dst_lds);
                }
                cur_tok_start = nxt_tok_start;
                cur_valid_any = nxt_valid_any;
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
__global__ __launch_bounds__(32)
void qsa_sparse_flash_split_generic_kernel(
    const __half* __restrict__ q_batch,
    const int32_t* __restrict__ page_table,
    const Int4Group32* __restrict__ k_pages,
    const Int4Group32* __restrict__ v_pages,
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

            load_dequant_int4_vec256_wave32(k_pages + base_g, lane, s_tmp);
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

            load_dequant_int4_vec256_wave32(v_pages + base_g, lane, s_tmp);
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
        out[hq * 256 + d] = __float2half_rn(acc);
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
        out[hq * 256 + d] = __float2half_rn(g_l > 0.0f ? (acc / g_l) : 0.0f);
    }
}

}  // namespace

void kv_cache_append_int4(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    Int4Group32* d_k_pages,
    Int4Group32* d_v_pages,
    int token_pos,
    const QsaConfig& cfg,
    hipStream_t stream)
{
    kv_cache_append_int4_batch(d_k, d_v, d_page_table, d_k_pages, d_v_pages, token_pos, 1, cfg, stream);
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
    const Int4Group32* d_k_pages,
    const Int4Group32* d_v_pages,
    const int32_t* d_selected_blocks,
    int num_selected,
    int seq_len,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream)
{
    qsa_sparse_flash_decode_int4_batch(
        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
        num_selected, seq_len, 1, d_split_o, d_split_ml, d_out, cfg, num_splits, stream);
}

namespace {

void launch_kv_cache_append_impl(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    Int4Group32* d_k_pages,
    Int4Group32* d_v_pages,
    int start_pos,
    const QsaStepMeta* d_meta,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream)
{
    if (M <= 0) return;
    const int total_waves = cfg.num_kv_heads * (cfg.head_dim >> 5);
    const int blocks = (total_waves + 7) >> 3;
    kv_cache_append_int4_batch_kernel<<<dim3(blocks, M), dim3(256), 0, stream>>>(
        d_k, d_v, d_page_table, d_k_pages, d_v_pages, start_pos, d_meta,
        cfg.num_kv_heads, cfg.head_dim, cfg.page_tokens);
    HIP_CHECK(hipGetLastError());
}

void launch_qsa_sparse_flash_impl(
    const __half* d_q,
    const int32_t* d_page_table,
    const Int4Group32* d_k_pages,
    const Int4Group32* d_v_pages,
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
    hipStream_t stream)
{
    const bool use_gqa8 = (cfg.head_dim == 256) &&
                          (cfg.num_q_heads == cfg.num_kv_heads * 8) &&
                          (cfg.indexer_compress_ratio == 4) &&
                          (M >= 1 && M <= 4);

    if (use_gqa8) {
        const dim3 grid(cfg.num_kv_heads, num_splits);
        const dim3 block(512);
        auto launch_gqa8 = [&]<int PT>() {
            switch (M) {
                case 1:
                    qsa_sparse_flash_split_gqa8_kernel<1, PT><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
                case 2:
                    qsa_sparse_flash_split_gqa8_kernel<2, PT><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
                case 3:
                    qsa_sparse_flash_split_gqa8_kernel<3, PT><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
                case 4:
                    qsa_sparse_flash_split_gqa8_kernel<4, PT><<<grid, block, 0, stream>>>(
                        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                        num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
                        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens, num_splits);
                    break;
            }
        };
        if (cfg.page_tokens == 16) {
            launch_gqa8.template operator()<16>();
        } else {
            launch_gqa8.template operator()<0>();
        }
    } else {
        qsa_sparse_flash_split_generic_kernel<<<dim3(cfg.num_q_heads, num_splits, M), dim3(32), 0, stream>>>(
            d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
            num_selected, start_seq_len, d_meta, d_split_o, d_split_ml,
            cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens,
            cfg.indexer_compress_ratio, num_splits);
    }

    qsa_sparse_flash_merge_kernel<<<dim3(cfg.num_q_heads, M), dim3(256), 0, stream>>>(
        d_split_o, d_split_ml, d_out, cfg.num_q_heads, num_splits);
    HIP_CHECK(hipGetLastError());
}

}  // namespace

void kv_cache_append_int4_batch(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    Int4Group32* d_k_pages,
    Int4Group32* d_v_pages,
    int start_pos,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream)
{
    launch_kv_cache_append_impl(d_k, d_v, d_page_table, d_k_pages, d_v_pages,
                                start_pos, nullptr, M, cfg, stream);
}

void kv_cache_append_int4_batch_devpos(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    Int4Group32* d_k_pages,
    Int4Group32* d_v_pages,
    const QsaStepMeta* d_meta,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream)
{
    launch_kv_cache_append_impl(d_k, d_v, d_page_table, d_k_pages, d_v_pages,
                                0, d_meta, M, cfg, stream);
}

void qsa_sparse_flash_decode_int4_batch(
    const __half* d_q,
    const int32_t* d_page_table,
    const Int4Group32* d_k_pages,
    const Int4Group32* d_v_pages,
    const int32_t* d_selected_blocks,
    int num_selected,
    int start_seq_len,
    int M,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream)
{
    launch_qsa_sparse_flash_impl(d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                                 num_selected, start_seq_len, nullptr, M, d_split_o, d_split_ml,
                                 d_out, cfg, num_splits, stream);
}

void qsa_sparse_flash_decode_int4_batch_devpos(
    const __half* d_q,
    const int32_t* d_page_table,
    const Int4Group32* d_k_pages,
    const Int4Group32* d_v_pages,
    const int32_t* d_selected_blocks,
    const QsaStepMeta* d_meta,
    int M,
    float* d_split_o,
    float* d_split_ml,
    __half* d_out,
    const QsaConfig& cfg,
    int num_splits,
    hipStream_t stream)
{
    launch_qsa_sparse_flash_impl(d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
                                 0, 0, d_meta, M, d_split_o, d_split_ml,
                                 d_out, cfg, num_splits, stream);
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
    hipStream_t stream)
{
    if (M <= 0) return;
    qsa_indexer_prep_qk_update_k_kernel<<<dim3(1), dim3(128), 0, stream>>>(
        d_idx_qk, d_q_norm_w, d_k_norm_w, d_pos_ids, d_page_table,
        d_meta, host_start_pos, M, d_tail, d_idx_k_cache, d_idx_q_scratch,
        cfg.page_tokens, eps, rope_theta);

    const int host_max_seq = host_start_pos + M;
    const int host_complete = host_max_seq >> 2;
    qsa_indexer_score_devpos_kernel<<<dim3(64), dim3(256), 0, stream>>>(
        d_idx_q_scratch, d_idx_k_cache, d_page_table, d_meta,
        host_complete, cfg.indexer_block_budget, cfg.page_tokens, d_scores_scratch);

    qsa_indexer_select_devpos_kernel<<<dim3(1), dim3(512), 0, stream>>>(
        d_scores_scratch, d_meta, host_complete, host_max_seq,
        cfg.indexer_block_budget, M, d_selected_blocks);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
