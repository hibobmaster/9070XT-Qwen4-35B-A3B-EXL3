#include "kernels/sampling.hpp"
#include "core/hip_utils.hpp"

#include <cfloat>
#include <cmath>

namespace qwen4 {

namespace {

__device__ __forceinline__ void samp_lds_barrier() {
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

__device__ __forceinline__ uint32_t samp_warp_prefix_sum_u32(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t samp_warp_find_bin_desc_256(
    const uint32_t* __restrict__ s_hist,
    int lane,
    int& io_rem)
{
    uint32_t chosen = 0u;
    for (int chunk_hi = 255; chunk_hi >= 0; chunk_hi -= 32) {
        const int b = chunk_hi - lane;
        const uint32_t c = s_hist[b];
        const uint32_t inc = samp_warp_prefix_sum_u32(c, lane);
        const uint32_t chunk_sum = __shfl(inc, 31, 32);
        if (static_cast<int>(chunk_sum) >= io_rem) {
            const uint32_t prev = inc - c;
            const bool match = (static_cast<int>(prev) < io_rem) &&
                               (static_cast<int>(inc) >= io_rem);
            const uint64_t ballot = __ballot(match);
            const int win_lane = (ballot != 0ULL) ? (__ffsll(static_cast<long long>(ballot)) - 1) : 0;
            io_rem -= static_cast<int>(__shfl(prev, win_lane, 32));
            chosen = static_cast<uint32_t>(chunk_hi - win_lane);
            break;
        }
        io_rem -= static_cast<int>(chunk_sum);
    }
    return chosen;
}

__global__ __launch_bounds__(256)
void argmax_stage1_kernel(
    const __half* __restrict__ logits_batch,
    int vocab_size,
    float* __restrict__ block_vals_batch,
    int32_t* __restrict__ block_ids_batch)
{
    const int m = blockIdx.y;
    const __half* logits = logits_batch + static_cast<size_t>(m) * vocab_size;
    float* block_vals = block_vals_batch + static_cast<size_t>(m) * gridDim.x;
    int32_t* block_ids = block_ids_batch + static_cast<size_t>(m) * gridDim.x;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = gridDim.x * blockDim.x;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = blockIdx.x * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = __half2float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Wave32 warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        best_i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = best_v;
            block_ids[blockIdx.x] = best_i;
        }
    }
}

__global__ __launch_bounds__(256)
void argmax_stage2_kernel(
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
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        best_i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_tokens[m] = best_i;
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float adjust_logit(
    float v, uint8_t seen, float presence_penalty, float repetition_penalty)
{
    if (!seen) return v;
    if (repetition_penalty != 1.0f && repetition_penalty > 0.0f) {
        v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
    }
    if (presence_penalty != 0.0f) {
        v -= presence_penalty;
    }
    return v;
}

__device__ __forceinline__ float rng_uniform01(uint64_t seed, uint64_t salt) {
    uint64_t x = seed + (salt + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    // Use top 24 bits for clean [0, 1) float
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(32)
void sampling_mark_seen_kernel(uint8_t* __restrict__ seen_mask, int32_t token_id, int vocab_size) {
    if (threadIdx.x == 0 && token_id >= 0 && token_id < vocab_size) {
        seen_mask[token_id] = 1u;
    }
}

__global__ __launch_bounds__(32)
void sampling_mark_seen_batch_kernel(
    uint8_t* __restrict__ seen_mask,
    int32_t t0, int32_t t1, int32_t t2, int32_t t3,
    int count,
    int vocab_size)
{
    const int tid = threadIdx.x;
    if (tid >= count) return;
    int32_t tok = -1;
    if (tid == 0) tok = t0;
    else if (tid == 1) tok = t1;
    else if (tid == 2) tok = t2;
    else if (tid == 3) tok = t3;
    if (tok >= 0 && tok < vocab_size) {
        seen_mask[tok] = 1u;
    }
}

__global__ __launch_bounds__(32)
void sampling_suppress_token_kernel(__half* __restrict__ logits, int32_t token_id, int vocab_size) {
    if (threadIdx.x == 0 && token_id >= 0 && token_id < vocab_size) {
        logits[token_id] = __float2half(-65504.0f);
    }
}

struct ExtraCand4 {
    int32_t c0, c1, c2, c3;
    int cnt;
};

__device__ __forceinline__ bool is_token_seen(
    int32_t tok_id, const uint8_t* seen_mask, ExtraCand4 ec)
{
    if (seen_mask != nullptr && seen_mask[tok_id] != 0u) return true;
    if (ec.cnt > 0 && tok_id == ec.c0) return true;
    if (ec.cnt > 1 && tok_id == ec.c1) return true;
    if (ec.cnt > 2 && tok_id == ec.c2) return true;
    if (ec.cnt > 3 && tok_id == ec.c3) return true;
    return false;
}

__device__ __forceinline__ float eval_logit(
    const __half* logits, int i, const uint8_t* seen_mask,
    ExtraCand4 ec,
    bool use_pen, float pres_pen, float rep_pen, int32_t suppress_tok)
{
    float v = (i == suppress_tok) ? -65504.0f : __half2float(logits[i]);
    if (use_pen && is_token_seen(i, seen_mask, ec)) {
        v = adjust_logit(v, 1u, pres_pen, rep_pen);
    }
    return v;
}

__device__ __forceinline__ int sample_from_probs(const float* probs, int valid_n, float u01) {
    float acc = 0.0f;
    int chosen = valid_n - 1;
    for (int i = 0; i < valid_n; ++i) {
        acc += probs[i];
        if (u01 <= acc) {
            chosen = i;
            break;
        }
    }
    return chosen;
}

__device__ __forceinline__ int resolve_extra_cnt(
    const SamplingStepMeta& meta, int cand_offset, int row_m)
{
    int c = 0;
    if (cand_offset == -2) {
        c = min(row_m + 1, max(0, meta.num_cand_tokens));
    } else if (cand_offset < 0) {
        c = max(0, meta.num_cand_tokens);
    } else {
        c = min(cand_offset, max(0, meta.num_cand_tokens));
    }
    if (c > 4) c = 4;
    if (c < 0) c = 0;
    return c;
}

template <int Warps>
__device__ __forceinline__ void block_argmax_reduce(float& best_v, int32_t& best_i) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_wv[Warps];
    __shared__ int32_t s_wi[Warps];
    if (lane == 0) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    samp_lds_barrier();
    if (warp == 0) {
        best_v = (lane < Warps) ? s_wv[lane] : -FLT_MAX;
        best_i = (lane < Warps) ? s_wi[lane] : INT32_MAX;
        #pragma unroll
        for (int off = (Warps >> 1); off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
    }
}

template <int MAX_C>
__device__ __forceinline__ int block_radix_topk_regs(
    const float rv[MAX_C],
    const int32_t ri[MAX_C],
    const uint32_t rk[MAX_C],
    int cnt,
    int k_sel,
    float* out_vals,
    int32_t* out_ids)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int s_rem_k;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_pmask = 0u;
        s_rem_k = k_sel;
    }
    samp_lds_barrier();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        if (tid < 256) s_hist[tid] = 0u;
        samp_lds_barrier();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_pmask;
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cnt && ri[c] >= 0) {
                const uint32_t key = rk[c];
                if ((key & pmask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        }
        samp_lds_barrier();

        if (warp == 0) {
            int rem = s_rem_k;
            const uint32_t chosen = samp_warp_find_bin_desc_256(s_hist, lane, rem);
            if (lane == 0) {
                s_rem_k = rem;
                s_prefix = prefix | (chosen << shift);
                s_pmask  = pmask  | (0xFFu << shift);
            }
        }
        samp_lds_barrier();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_out_cnt = 0u;
        s_eq_cnt  = 0u;
    }
    samp_lds_barrier();

    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        if (c < cnt && ri[c] >= 0 && rk[c] > thresh) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(k_sel)) {
                out_vals[pos] = rv[c];
                out_ids[pos]  = ri[c];
            }
        }
    }
    samp_lds_barrier();

    const uint32_t gt_cnt = min(s_out_cnt, static_cast<uint32_t>(k_sel));
    if (gt_cnt < static_cast<uint32_t>(k_sel)) {
        const uint32_t need = static_cast<uint32_t>(k_sel) - gt_cnt;
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cnt && ri[c] >= 0 && rk[c] == thresh) {
                uint32_t slot = atomicAdd(&s_eq_cnt, 1u);
                if (slot < need) {
                    out_vals[gt_cnt + slot] = rv[c];
                    out_ids[gt_cnt + slot]  = ri[c];
                }
            }
        }
    }
    samp_lds_barrier();
    return min(k_sel, static_cast<int>(gt_cnt + s_eq_cnt));
}

__device__ __forceinline__ int block_finalize_cand_dist(
    const SamplingStepMeta& meta,
    int n,
    float* s_cand_val,
    int32_t* s_cand_id,
    float* s_cand_prob)
{
    constexpr int kMaxK = kSampleStageMaxK;
    __shared__ int s_valid_n;
    __shared__ float s_probs[kMaxK];
    if (threadIdx.x == 0) {
        if (n <= 0) {
            s_cand_id[0] = 0;
            s_cand_prob[0] = 1.0f;
            s_valid_n = 1;
        } else {
            for (int i = 1; i < n; ++i) {
                float kv = s_cand_val[i];
                int32_t ki = s_cand_id[i];
                int j = i - 1;
                while (j >= 0 && (s_cand_val[j] < kv || (s_cand_val[j] == kv && s_cand_id[j] > ki))) {
                    s_cand_val[j + 1] = s_cand_val[j];
                    s_cand_id[j + 1]  = s_cand_id[j];
                    --j;
                }
                s_cand_val[j + 1] = kv;
                s_cand_id[j + 1]  = ki;
            }

            if (n == 1) {
                s_cand_prob[0] = 1.0f;
                s_valid_n = 1;
            } else {
                const float inv_temp = 1.0f / meta.temperature;
                const float max_v = s_cand_val[0];
                float sum_p = 0.0f;
                for (int i = 0; i < n; ++i) {
                    float p = expf((s_cand_val[i] - max_v) * inv_temp);
                    s_probs[i] = p;
                    sum_p += p;
                }
                const float inv_sum = 1.0f / (sum_p + 1e-20f);
                for (int i = 0; i < n; ++i) s_probs[i] *= inv_sum;

                int valid_n = n;
                if (meta.min_p > 0.0f) {
                    const float p_thresh = s_probs[0] * meta.min_p;
                    valid_n = 1;
                    for (int i = 1; i < n; ++i) {
                        if (s_probs[i] >= p_thresh) valid_n = i + 1;
                        else break;
                    }
                }
                if (meta.top_p > 0.0f && meta.top_p < 1.0f) {
                    float cum = 0.0f;
                    int keep = 1;
                    for (int i = 0; i < valid_n; ++i) {
                        cum += s_probs[i];
                        keep = i + 1;
                        if (cum >= meta.top_p) break;
                    }
                    valid_n = keep;
                }

                float kept_sum = 0.0f;
                for (int i = 0; i < valid_n; ++i) kept_sum += s_probs[i];
                if (kept_sum > 0.0f) {
                    const float inv_kept = 1.0f / kept_sum;
                    for (int i = 0; i < valid_n; ++i) s_cand_prob[i] = s_probs[i] * inv_kept;
                    s_valid_n = valid_n;
                } else {
                    s_cand_prob[0] = 1.0f;
                    s_valid_n = 1;
                }
            }
        }
    }
    samp_lds_barrier();
    return s_valid_n;
}

// Single-workgroup (512 threads) top-K (<= 64) + temperature + min_p + top_p distribution builder.
// Writes normalized probabilities over [0..valid_n-1] to s_cand_id/s_cand_prob and returns valid_n
// across ALL threads in the block.
__device__ __forceinline__ int block_build_cand_dist(
    const __half* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    const SamplingStepMeta& meta,
    int extra_cnt,
    int vocab_size,
    int32_t* s_cand_id,
    float* s_cand_prob)
{
    constexpr int kThreads = 512;
    constexpr int kMaxK = kSampleStageMaxK;
    const int tid = threadIdx.x;
    const ExtraCand4 ec{
        meta.cand_tokens[0], meta.cand_tokens[1], meta.cand_tokens[2], meta.cand_tokens[3], extra_cnt
    };
    const bool use_pen = (seen_mask != nullptr || extra_cnt > 0) &&
                         (meta.presence_penalty != 0.0f || meta.repetition_penalty != 1.0f);

    __shared__ int s_valid_n;

    // Fast 1-pass deterministic argmax path when temperature <= 0
    if (meta.temperature <= 0.0f) {
        float best_v = -FLT_MAX;
        int32_t best_i = INT32_MAX;
        for (int i = tid; i < vocab_size; i += kThreads) {
            float v = eval_logit(logits, i, seen_mask, ec,
                                 use_pen, meta.presence_penalty, meta.repetition_penalty,
                                 meta.suppress_token);
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        block_argmax_reduce<16>(best_v, best_i);
        if (tid == 0) {
            s_cand_id[0] = (best_i >= 0 && best_i < vocab_size) ? best_i : 0;
            s_cand_prob[0] = 1.0f;
            s_valid_n = 1;
        }
        samp_lds_barrier();
        return s_valid_n;
    }

    int k_sel = (meta.top_k > 0) ? meta.top_k : kMaxK;
    if (k_sel > kMaxK) k_sel = kMaxK;
    if (k_sel > vocab_size) k_sel = vocab_size;
    if (k_sel <= 0) k_sel = 1;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int s_rem_k;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ float s_cand_val[kMaxK];

    if (tid == 0) {
        s_prefix = 0u;
        s_pmask = 0u;
        s_rem_k = k_sel;
    }
    samp_lds_barrier();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        if (tid < 256) s_hist[tid] = 0u;
        samp_lds_barrier();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_pmask;
        for (int i = tid; i < vocab_size; i += kThreads) {
            float v = eval_logit(logits, i, seen_mask, ec,
                                 use_pen, meta.presence_penalty, meta.repetition_penalty,
                                 meta.suppress_token);
            const uint32_t key = float_to_ordered_u32(v);
            if ((key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        samp_lds_barrier();

        if ((tid >> 5) == 0) {
            int rem = s_rem_k;
            const uint32_t chosen = samp_warp_find_bin_desc_256(s_hist, tid & 31, rem);
            if ((tid & 31) == 0) {
                s_rem_k = rem;
                s_prefix = prefix | (chosen << shift);
                s_pmask  = pmask  | (0xFFu << shift);
            }
        }
        samp_lds_barrier();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_out_cnt = 0u;
        s_eq_cnt  = 0u;
    }
    samp_lds_barrier();

    for (int i = tid; i < vocab_size; i += kThreads) {
        float v = eval_logit(logits, i, seen_mask, ec,
                             use_pen, meta.presence_penalty, meta.repetition_penalty,
                             meta.suppress_token);
        const uint32_t key = float_to_ordered_u32(v);
        if (key > thresh) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(k_sel)) {
                s_cand_val[pos] = v;
                s_cand_id[pos]  = i;
            }
        }
    }
    samp_lds_barrier();

    const uint32_t gt_cnt = min(s_out_cnt, static_cast<uint32_t>(k_sel));
    if (gt_cnt < static_cast<uint32_t>(k_sel)) {
        const uint32_t need = static_cast<uint32_t>(k_sel) - gt_cnt;
        for (int i = tid; i < vocab_size; i += kThreads) {
            float v = eval_logit(logits, i, seen_mask, ec,
                                 use_pen, meta.presence_penalty, meta.repetition_penalty,
                                 meta.suppress_token);
            const uint32_t key = float_to_ordered_u32(v);
            if (key == thresh) {
                uint32_t slot = atomicAdd(&s_eq_cnt, 1u);
                if (slot < need) {
                    s_cand_val[gt_cnt + slot] = v;
                    s_cand_id[gt_cnt + slot]  = i;
                }
            }
        }
    }
    samp_lds_barrier();

    const int n = min(k_sel, static_cast<int>(gt_cnt + s_eq_cnt));
    return block_finalize_cand_dist(meta, n, s_cand_val, s_cand_id, s_cand_prob);
}

// Stage 1: 128 blocks/row x 256 threads, single coalesced global pass into registers -> top-K per block.
__global__ __launch_bounds__(256)
void topk_stage1_devmeta_kernel(
    const __half* __restrict__ logits_batch,
    const uint8_t* __restrict__ seen_mask,
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    int cand_offset_mode,
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_ids)
{
    constexpr int kS1Threads = 256;
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const SamplingStepMeta meta = *d_meta;
    const __half* logits = logits_batch + static_cast<size_t>(m) * vocab_size;

    const int extra_cnt = resolve_extra_cnt(meta, cand_offset_mode, m);
    const ExtraCand4 ec{
        meta.cand_tokens[0], meta.cand_tokens[1], meta.cand_tokens[2], meta.cand_tokens[3], extra_cnt
    };
    const bool use_pen = (seen_mask != nullptr || extra_cnt > 0) &&
                         (meta.presence_penalty != 0.0f || meta.repetition_penalty != 1.0f);

    const int chunk = (vocab_size + kSampleStageBlocks - 1) / kSampleStageBlocks;
    const int start = b * chunk;
    const int end   = min(vocab_size, start + chunk);
    const int block_len = max(0, end - start);
    const size_t row_base = static_cast<size_t>(m) * kSampleStageBlocks * kSampleStageMaxK;

    if (meta.temperature <= 0.0f) {
        float best_v = -FLT_MAX;
        int32_t best_i = INT32_MAX;
        for (int idx = start + tid; idx < end; idx += kS1Threads) {
            float v = eval_logit(logits, idx, seen_mask, ec,
                                 use_pen, meta.presence_penalty, meta.repetition_penalty,
                                 meta.suppress_token);
            if (v > best_v) {
                best_v = v;
                best_i = idx;
            }
        }
        block_argmax_reduce<8>(best_v, best_i);
        if (tid == 0) {
            stage_vals[row_base + b] = best_v;
            stage_ids[row_base + b]  = (best_i < vocab_size) ? best_i : vocab_size;
        }
        return;
    }

    int k_sel = (meta.top_k > 0) ? meta.top_k : kSampleStageMaxK;
    if (k_sel > kSampleStageMaxK) k_sel = kSampleStageMaxK;
    if (k_sel > vocab_size) k_sel = vocab_size;
    if (k_sel <= 0) k_sel = 1;

    float rv[8];
    int32_t ri[8];
    uint32_t rk[8];
    int cnt = 0;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int idx = start + tid + c * kS1Threads;
        if (idx < end) {
            float v = eval_logit(logits, idx, seen_mask, ec,
                                 use_pen, meta.presence_penalty, meta.repetition_penalty,
                                 meta.suppress_token);
            rv[c] = v;
            ri[c] = idx;
            rk[c] = float_to_ordered_u32(v);
            cnt = c + 1;
        } else {
            rv[c] = -FLT_MAX;
            ri[c] = vocab_size;
            rk[c] = 0u;
        }
    }

    float* out_v = stage_vals + row_base + static_cast<size_t>(b) * k_sel;
    int32_t* out_i = stage_ids + row_base + static_cast<size_t>(b) * k_sel;

    if (block_len <= k_sel) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) {
                int pos = tid + c * kS1Threads;
                out_v[pos] = rv[c];
                out_i[pos] = ri[c];
            }
        }
        if (tid >= block_len && tid < k_sel) {
            out_v[tid] = -FLT_MAX;
            out_i[tid] = vocab_size;
        }
        return;
    }

    (void)block_radix_topk_regs<8>(rv, ri, rk, cnt, k_sel, out_v, out_i);
}

// Stage 2: 1 block per row (512 threads) merging Stage 1 outputs in L2 -> normalized candidate dist.
__device__ __forceinline__ int stage2_build_cand_dist(
    int m,
    int vocab_size,
    const SamplingStepMeta& meta,
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    int32_t* s_cand_id,
    float* s_cand_prob)
{
    const int tid = threadIdx.x;
    const size_t row_base = static_cast<size_t>(m) * kSampleStageBlocks * kSampleStageMaxK;

    if (meta.temperature <= 0.0f) {
        __shared__ int s_valid_n;
        float best_v = -FLT_MAX;
        int32_t best_i = INT32_MAX;
        if (tid < kSampleStageBlocks) {
            int32_t id = stage_ids[row_base + tid];
            if (id >= 0 && id < vocab_size) {
                best_v = stage_vals[row_base + tid];
                best_i = id;
            }
        }
        block_argmax_reduce<16>(best_v, best_i);
        if (tid == 0) {
            s_cand_id[0] = (best_i >= 0 && best_i < vocab_size) ? best_i : 0;
            s_cand_prob[0] = 1.0f;
            s_valid_n = 1;
        }
        __syncthreads();
        return s_valid_n;
    }

    int k_sel = (meta.top_k > 0) ? meta.top_k : kSampleStageMaxK;
    if (k_sel > kSampleStageMaxK) k_sel = kSampleStageMaxK;
    if (k_sel > vocab_size) k_sel = vocab_size;
    if (k_sel <= 0) k_sel = 1;

    const int total_cands = kSampleStageBlocks * k_sel;  // <= 8192
    const float* row_sv = stage_vals + row_base;
    const int32_t* row_si = stage_ids + row_base;

    float rv[16];
    int32_t ri[16];
    uint32_t rk[16];
    int cnt = 0;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int g = tid + c * 512;
        if (g < total_cands) {
            int32_t id = row_si[g];
            if (id >= 0 && id < vocab_size) {
                float v = row_sv[g];
                rv[c] = v;
                ri[c] = id;
                rk[c] = float_to_ordered_u32(v);
            } else {
                rv[c] = -FLT_MAX;
                ri[c] = -1;
                rk[c] = 0u;
            }
            cnt = c + 1;
        } else {
            rv[c] = -FLT_MAX;
            ri[c] = -1;
            rk[c] = 0u;
        }
    }

    __shared__ float s_cand_val[kSampleStageMaxK];
    const int n = block_radix_topk_regs<16>(rv, ri, rk, cnt, k_sel, s_cand_val, s_cand_id);
    return block_finalize_cand_dist(meta, n, s_cand_val, s_cand_id, s_cand_prob);
}

__device__ __forceinline__ void finish_sample_logits_devmeta(
    const SamplingStepMeta& meta,
    const int32_t* s_cand_id,
    const float* s_cand_prob,
    int valid_n,
    int32_t* out_token)
{
    if (threadIdx.x == 0) {
        if (meta.temperature <= 0.0f || valid_n == 1) {
            *out_token = s_cand_id[0];
        } else {
            const float u = rng_uniform01(meta.seed, meta.rng_salt);
            *out_token = s_cand_id[sample_from_probs(s_cand_prob, valid_n, u)];
        }
    }
}

__device__ __forceinline__ void finish_export_draft_dist(
    const SamplingStepMeta& meta,
    int cand_offset,
    const int32_t* s_cand_id,
    const float* s_cand_prob,
    int valid_n,
    SpecDraftDist* out_draft,
    int32_t* out_token)
{
    const int tid = threadIdx.x;
    if (tid < valid_n) {
        out_draft->ids[tid]   = s_cand_id[tid];
        out_draft->probs[tid] = s_cand_prob[tid];
    }
    if (tid == 0) {
        int chosen = 0;
        if (meta.temperature > 0.0f && valid_n > 1) {
            // Distinct RNG stream for MTP draft selection (does not alias target RNG salts)
            const uint64_t draft_salt = meta.rng_salt ^ 0x517cc1b727220a95ULL;
            const float u = rng_uniform01(meta.seed, draft_salt + static_cast<uint64_t>(max(0, cand_offset)));
            chosen = sample_from_probs(s_cand_prob, valid_n, u);
        }
        const int32_t tok = s_cand_id[chosen];
        out_draft->draft_token = tok;
        out_draft->count       = valid_n;
        out_draft->p_draft     = s_cand_prob[chosen];
        out_draft->pad0        = 0;
        if (out_token != nullptr) *out_token = tok;
    }
}

__device__ __forceinline__ void finish_spec_verify_row(
    int m,
    int K,
    const SamplingStepMeta& meta,
    const SpecDraftDist* __restrict__ drafts,
    const int32_t* s_cand_id,
    const float* s_cand_prob,
    int valid_n,
    SpecVerifyResult* __restrict__ out_res)
{
    if (threadIdx.x != 0) return;

    if (m == K) {
        int chosen = 0;
        if (meta.temperature > 0.0f && valid_n > 1) {
            const float u = rng_uniform01(meta.seed, meta.rng_salt + static_cast<uint64_t>(K));
            chosen = sample_from_probs(s_cand_prob, valid_n, u);
        }
        out_res->row_accept[m] = 1;
        out_res->row_token[m]  = s_cand_id[chosen];
        return;
    }

    const SpecDraftDist& q = drafts[m];
    const int32_t d_tok = q.draft_token;

    if (meta.temperature <= 0.0f) {
        const bool acc = (d_tok == s_cand_id[0]);
        out_res->row_accept[m] = acc ? 1 : 0;
        out_res->row_token[m]  = acc ? d_tok : s_cand_id[0];
        return;
    }

    float p_d = 0.0f;
    for (int i = 0; i < valid_n; ++i) {
        if (s_cand_id[i] == d_tok) {
            p_d = s_cand_prob[i];
            break;
        }
    }
    const float q_d = q.p_draft;
    const float ratio = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : 0.0f;
    const float u = rng_uniform01(meta.seed, meta.rng_salt + static_cast<uint64_t>(m));

    if (u < ratio) {
        out_res->row_accept[m] = 1;
        out_res->row_token[m]  = d_tok;
        return;
    }

    // Rejected: sample correction token from residual max(0, p(x) - q(x)) / sum
    __shared__ float s_res_w[kSampleStageMaxK];
    float res_sum = 0.0f;
    const int q_cnt = min(SpecDraftDist::kMaxK, max(0, q.count));
    for (int i = 0; i < valid_n; ++i) {
        const int32_t tid_i = s_cand_id[i];
        float qi = 0.0f;
        for (int j = 0; j < q_cnt; ++j) {
            if (q.ids[j] == tid_i) {
                qi = q.probs[j];
                break;
            }
        }
        float rw = s_cand_prob[i] - qi;
        if (rw < 0.0f) rw = 0.0f;
        s_res_w[i] = rw;
        res_sum += rw;
    }

    const float u2 = rng_uniform01(
        meta.seed, meta.rng_salt + static_cast<uint64_t>(m) + 0x9e3779b97f4a7c15ULL);
    if (res_sum > 1e-12f) {
        const float inv_rs = 1.0f / res_sum;
        for (int i = 0; i < valid_n; ++i) s_res_w[i] *= inv_rs;
        out_res->row_accept[m] = 0;
        out_res->row_token[m]  = s_cand_id[sample_from_probs(s_res_w, valid_n, u2)];
    } else {
        out_res->row_accept[m] = 0;
        out_res->row_token[m]  = s_cand_id[sample_from_probs(s_cand_prob, valid_n, u2)];
    }
}

__global__ __launch_bounds__(512)
void sample_radix_topk_topp_kernel(
    const __half* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int vocab_size,
    SamplingStepMeta meta,
    int32_t* __restrict__ out_token)
{
    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int valid_n = block_build_cand_dist(logits, seen_mask, meta, 0, vocab_size, s_cand_id, s_cand_prob);
    finish_sample_logits_devmeta(meta, s_cand_id, s_cand_prob, valid_n, out_token);
}

__global__ __launch_bounds__(512)
void sample_logits_devmeta_kernel(
    const __half* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    int32_t* __restrict__ out_token)
{
    const SamplingStepMeta meta = *d_meta;
    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int extra_cnt = resolve_extra_cnt(meta, -1, 0);
    const int valid_n = block_build_cand_dist(logits, seen_mask, meta, extra_cnt, vocab_size, s_cand_id, s_cand_prob);
    finish_sample_logits_devmeta(meta, s_cand_id, s_cand_prob, valid_n, out_token);
}

__global__ __launch_bounds__(512)
void sample_logits_devmeta_stage2_kernel(
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    int32_t* __restrict__ out_token)
{
    const SamplingStepMeta meta = *d_meta;
    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int valid_n = stage2_build_cand_dist(0, vocab_size, meta, stage_vals, stage_ids, s_cand_id, s_cand_prob);
    finish_sample_logits_devmeta(meta, s_cand_id, s_cand_prob, valid_n, out_token);
}

__global__ __launch_bounds__(512)
void sample_and_export_draft_dist_kernel(
    const __half* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    int cand_offset,
    SpecDraftDist* __restrict__ out_draft,
    int32_t* __restrict__ out_token)
{
    const SamplingStepMeta meta = *d_meta;
    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int extra_cnt = resolve_extra_cnt(meta, cand_offset, 0);
    const int valid_n = block_build_cand_dist(logits, seen_mask, meta, extra_cnt, vocab_size, s_cand_id, s_cand_prob);
    finish_export_draft_dist(meta, cand_offset, s_cand_id, s_cand_prob, valid_n, out_draft, out_token);
}

__global__ __launch_bounds__(512)
void sample_and_export_draft_dist_stage2_kernel(
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    int cand_offset,
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    SpecDraftDist* __restrict__ out_draft,
    int32_t* __restrict__ out_token)
{
    const SamplingStepMeta meta = *d_meta;
    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int valid_n = stage2_build_cand_dist(0, vocab_size, meta, stage_vals, stage_ids, s_cand_id, s_cand_prob);
    finish_export_draft_dist(meta, cand_offset, s_cand_id, s_cand_prob, valid_n, out_draft, out_token);
}

__global__ __launch_bounds__(512)
void spec_verify_batch_kernel(
    const __half* __restrict__ logits_batch,
    int K,
    const uint8_t* __restrict__ seen_mask,
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    const SpecDraftDist* __restrict__ drafts,
    SpecVerifyResult* __restrict__ out_res)
{
    const int m = blockIdx.x;  // 0..K (M = K + 1 rows)
    const SamplingStepMeta meta = *d_meta;
    const __half* row_logits = logits_batch + static_cast<size_t>(m) * vocab_size;
    const int extra_cnt = resolve_extra_cnt(meta, -2, m);

    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int valid_n = block_build_cand_dist(row_logits, seen_mask, meta, extra_cnt, vocab_size,
                                              s_cand_id, s_cand_prob);
    finish_spec_verify_row(m, K, meta, drafts, s_cand_id, s_cand_prob, valid_n, out_res);
}

__global__ __launch_bounds__(512)
void spec_verify_batch_stage2_kernel(
    int K,
    int vocab_size,
    const SamplingStepMeta* __restrict__ d_meta,
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    const SpecDraftDist* __restrict__ drafts,
    SpecVerifyResult* __restrict__ out_res)
{
    const int m = blockIdx.x;  // 0..K
    const SamplingStepMeta meta = *d_meta;
    __shared__ int32_t s_cand_id[kSampleStageMaxK];
    __shared__ float s_cand_prob[kSampleStageMaxK];
    const int valid_n = stage2_build_cand_dist(m, vocab_size, meta, stage_vals, stage_ids,
                                               s_cand_id, s_cand_prob);
    finish_spec_verify_row(m, K, meta, drafts, s_cand_id, s_cand_prob, valid_n, out_res);
}

__global__ __launch_bounds__(32)
void spec_verify_reduce_kernel(int K, SpecVerifyResult* __restrict__ out_res) {
    if (threadIdx.x != 0) return;
    int acc = 0;
    for (int j = 0; j < K; ++j) {
        if (out_res->row_accept[j] != 0) ++acc;
        else break;
    }
    out_res->accepted   = acc;
    out_res->next_token = out_res->row_token[acc];
}

}  // namespace

void argmax_fp16(
    const __half* d_logits,
    int vocab_size,
    int32_t* d_out_token,
    float* d_block_vals,
    int32_t* d_block_ids,
    hipStream_t stream)
{
    argmax_fp16_batch(d_logits, 1, vocab_size, d_out_token, d_block_vals, d_block_ids, stream);
}

void argmax_fp16_batch(
    const __half* d_logits,
    int M,
    int vocab_size,
    int32_t* d_out_tokens,
    float* d_block_vals,
    int32_t* d_block_ids,
    hipStream_t stream)
{
    if (M <= 0) return;
    const int num_blocks = 256;
    argmax_stage1_kernel<<<dim3(num_blocks, M), dim3(256), 0, stream>>>(
        d_logits, vocab_size, d_block_vals, d_block_ids);
    argmax_stage2_kernel<<<dim3(M), dim3(256), 0, stream>>>(
        d_block_vals, d_block_ids, num_blocks, d_out_tokens);
    HIP_CHECK(hipGetLastError());
}

void sampling_mark_seen_token(
    uint8_t* d_seen_mask,
    int32_t token_id,
    int vocab_size,
    hipStream_t stream)
{
    if (!d_seen_mask || token_id < 0 || token_id >= vocab_size) return;
    sampling_mark_seen_kernel<<<dim3(1), dim3(32), 0, stream>>>(d_seen_mask, token_id, vocab_size);
    HIP_CHECK(hipGetLastError());
}

void sampling_mark_seen_batch(
    uint8_t* d_seen_mask,
    int32_t t0,
    int32_t t1,
    int32_t t2,
    int32_t t3,
    int count,
    int vocab_size,
    hipStream_t stream)
{
    if (!d_seen_mask || count <= 0) return;
    if (count > 4) count = 4;
    sampling_mark_seen_batch_kernel<<<dim3(1), dim3(32), 0, stream>>>(
        d_seen_mask, t0, t1, t2, t3, count, vocab_size);
    HIP_CHECK(hipGetLastError());
}

void sampling_suppress_token_fp16(
    __half* d_logits,
    int32_t token_id,
    int vocab_size,
    hipStream_t stream)
{
    if (!d_logits || token_id < 0 || token_id >= vocab_size) return;
    sampling_suppress_token_kernel<<<dim3(1), dim3(32), 0, stream>>>(d_logits, token_id, vocab_size);
    HIP_CHECK(hipGetLastError());
}

void sample_logits_fp16(
    const __half* d_logits,
    const uint8_t* d_seen_mask,
    int vocab_size,
    const SamplingParams& params,
    uint64_t step_rng_salt,
    int32_t* d_out_token,
    float* d_block_vals,
    int32_t* d_block_ids,
    hipStream_t stream)
{
    const bool use_pen = (d_seen_mask != nullptr) &&
                         (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    if (params.temperature <= 0.0f && !use_pen) {
        argmax_fp16(d_logits, vocab_size, d_out_token, d_block_vals, d_block_ids, stream);
        return;
    }
    SamplingStepMeta meta;
    meta.temperature = params.temperature;
    meta.top_p = params.top_p;
    meta.top_k = params.top_k;
    meta.min_p = params.min_p;
    meta.presence_penalty = params.presence_penalty;
    meta.repetition_penalty = params.repetition_penalty;
    meta.seed = params.seed;
    meta.rng_salt = step_rng_salt;
    meta.suppress_token = -1;
    meta.greedy_only = (params.temperature <= 0.0f) ? 1 : 0;
    sample_radix_topk_topp_kernel<<<dim3(1), dim3(512), 0, stream>>>(
        d_logits, d_seen_mask, vocab_size, meta, d_out_token);
    HIP_CHECK(hipGetLastError());
}

void sample_logits_devmeta_fp16(
    const __half* d_logits,
    const uint8_t* d_seen_mask,
    int vocab_size,
    const SamplingStepMeta* d_meta,
    int32_t* d_out_token,
    hipStream_t stream,
    float* d_stage_vals,
    int32_t* d_stage_ids)
{
    if (d_stage_vals != nullptr && d_stage_ids != nullptr &&
        vocab_size > 0 && vocab_size <= kSampleStageBlocks * 256 * 8) {
        topk_stage1_devmeta_kernel<<<dim3(kSampleStageBlocks, 1), dim3(256), 0, stream>>>(
            d_logits, d_seen_mask, vocab_size, d_meta, -1, d_stage_vals, d_stage_ids);
        sample_logits_devmeta_stage2_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            vocab_size, d_meta, d_stage_vals, d_stage_ids, d_out_token);
    } else {
        sample_logits_devmeta_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            d_logits, d_seen_mask, vocab_size, d_meta, d_out_token);
    }
    HIP_CHECK(hipGetLastError());
}

void sample_and_export_draft_dist_fp16(
    const __half* d_logits,
    const uint8_t* d_seen_mask,
    int vocab_size,
    const SamplingStepMeta* d_meta,
    int cand_offset,
    SpecDraftDist* d_out_draft,
    int32_t* d_out_token,
    hipStream_t stream,
    float* d_stage_vals,
    int32_t* d_stage_ids)
{
    if (d_stage_vals != nullptr && d_stage_ids != nullptr &&
        vocab_size > 0 && vocab_size <= kSampleStageBlocks * 256 * 8) {
        const int mode = (cand_offset >= 0) ? cand_offset : -1;
        topk_stage1_devmeta_kernel<<<dim3(kSampleStageBlocks, 1), dim3(256), 0, stream>>>(
            d_logits, d_seen_mask, vocab_size, d_meta, mode, d_stage_vals, d_stage_ids);
        sample_and_export_draft_dist_stage2_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            vocab_size, d_meta, cand_offset, d_stage_vals, d_stage_ids, d_out_draft, d_out_token);
    } else {
        sample_and_export_draft_dist_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            d_logits, d_seen_mask, vocab_size, d_meta, cand_offset, d_out_draft, d_out_token);
    }
    HIP_CHECK(hipGetLastError());
}

void spec_verify_batch_fp16(
    const __half* d_logits_batch,
    int K,
    const uint8_t* d_seen_mask,
    int vocab_size,
    const SamplingStepMeta* d_meta,
    const SpecDraftDist* d_drafts,
    SpecVerifyResult* d_out_result,
    hipStream_t stream,
    float* d_stage_vals,
    int32_t* d_stage_ids)
{
    if (K <= 0 || K > 3) return;
    if (d_stage_vals != nullptr && d_stage_ids != nullptr &&
        vocab_size > 0 && vocab_size <= kSampleStageBlocks * 256 * 8) {
        topk_stage1_devmeta_kernel<<<dim3(kSampleStageBlocks, K + 1), dim3(256), 0, stream>>>(
            d_logits_batch, d_seen_mask, vocab_size, d_meta, -2, d_stage_vals, d_stage_ids);
        spec_verify_batch_stage2_kernel<<<dim3(K + 1), dim3(512), 0, stream>>>(
            K, vocab_size, d_meta, d_stage_vals, d_stage_ids, d_drafts, d_out_result);
    } else {
        spec_verify_batch_kernel<<<dim3(K + 1), dim3(512), 0, stream>>>(
            d_logits_batch, K, d_seen_mask, vocab_size, d_meta, d_drafts, d_out_result);
    }
    spec_verify_reduce_kernel<<<dim3(1), dim3(32), 0, stream>>>(K, d_out_result);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
