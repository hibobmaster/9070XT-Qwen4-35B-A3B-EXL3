#include "kernels/sampling.hpp"
#include "core/hip_utils.hpp"

#include <cfloat>
#include <cmath>

namespace qwen4 {

namespace {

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
void sampling_suppress_token_kernel(__half* __restrict__ logits, int32_t token_id, int vocab_size) {
    if (threadIdx.x == 0 && token_id >= 0 && token_id < vocab_size) {
        logits[token_id] = __float2half(-65504.0f);
    }
}

// Single-workgroup (512 threads) exact Top-K (1 <= K <= 64) + Temperature + Min-P + Top-P sampler.
// Uses 4-pass 8-bit MSB radix select to locate the exact K-th largest adjusted logit over 248K vocab,
// compacts top-K into LDS, sorts descending, applies temperature/min_p/top_p, and draws 1 sample.
__global__ __launch_bounds__(512)
void sample_radix_topk_topp_kernel(
    const __half* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int vocab_size,
    int k_sel,
    float temperature,
    float top_p,
    float min_p,
    float presence_penalty,
    float repetition_penalty,
    uint64_t seed,
    uint64_t salt,
    int32_t* __restrict__ out_token)
{
    constexpr int kThreads = 512;
    constexpr int kMaxK = 64;
    const int tid = threadIdx.x;
    const bool use_pen = (seen_mask != nullptr) &&
                         (presence_penalty != 0.0f || repetition_penalty != 1.0f);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int s_rem_k;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ float s_cand_val[kMaxK];
    __shared__ int32_t s_cand_id[kMaxK];

    if (tid == 0) {
        s_prefix = 0u;
        s_pmask = 0u;
        s_rem_k = k_sel;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_pmask;
        for (int i = tid; i < vocab_size; i += kThreads) {
            float v = __half2float(logits[i]);
            if (use_pen) v = adjust_logit(v, seen_mask[i], presence_penalty, repetition_penalty);
            const uint32_t key = float_to_ordered_u32(v);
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
            s_pmask  = pmask  | (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_out_cnt = 0u;
        s_eq_cnt  = 0u;
    }
    __syncthreads();

    // Pass A: collect strictly greater than threshold
    for (int i = tid; i < vocab_size; i += kThreads) {
        float v = __half2float(logits[i]);
        if (use_pen) v = adjust_logit(v, seen_mask[i], presence_penalty, repetition_penalty);
        const uint32_t key = float_to_ordered_u32(v);
        if (key > thresh) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(k_sel)) {
                s_cand_val[pos] = v;
                s_cand_id[pos]  = i;
            }
        }
    }
    __syncthreads();

    // Pass B: fill remaining slots with entries equal to threshold
    const uint32_t gt_cnt = s_out_cnt;
    if (gt_cnt < static_cast<uint32_t>(k_sel)) {
        const uint32_t need = static_cast<uint32_t>(k_sel) - gt_cnt;
        for (int i = tid; i < vocab_size; i += kThreads) {
            float v = __half2float(logits[i]);
            if (use_pen) v = adjust_logit(v, seen_mask[i], presence_penalty, repetition_penalty);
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
    __syncthreads();

    // Thread 0 sorts <= 64 candidates descending, applies temperature/min_p/top_p, and samples!
    if (tid == 0) {
        const int n = min(k_sel, static_cast<int>(gt_cnt + s_eq_cnt));
        if (n <= 0) {
            *out_token = 0;
            return;
        }
        // Insertion sort descending by value (tie-break by smaller id for determinism)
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

        if (temperature <= 0.0f || n == 1) {
            *out_token = s_cand_id[0];
            return;
        }

        const float inv_temp = 1.0f / temperature;
        const float max_v = s_cand_val[0];
        float probs[kMaxK];
        float sum_p = 0.0f;
        for (int i = 0; i < n; ++i) {
            float p = expf((s_cand_val[i] - max_v) * inv_temp);
            probs[i] = p;
            sum_p += p;
        }
        const float inv_sum = 1.0f / (sum_p + 1e-20f);
        for (int i = 0; i < n; ++i) probs[i] *= inv_sum;

        // Apply min_p cutoff (relative to top probability)
        int valid_n = n;
        if (min_p > 0.0f) {
            const float p_thresh = probs[0] * min_p;
            valid_n = 1;
            for (int i = 1; i < n; ++i) {
                if (probs[i] >= p_thresh) valid_n = i + 1;
                else break;
            }
        }

        // Apply top_p nucleus cutoff (keep smallest prefix whose cumulative prob >= top_p)
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            int keep = 1;
            for (int i = 0; i < valid_n; ++i) {
                cum += probs[i];
                keep = i + 1;
                if (cum >= top_p) break;
            }
            valid_n = keep;
        }

        float kept_sum = 0.0f;
        for (int i = 0; i < valid_n; ++i) kept_sum += probs[i];
        const float u = rng_uniform01(seed, salt) * kept_sum;

        float acc = 0.0f;
        int chosen = valid_n - 1;
        for (int i = 0; i < valid_n; ++i) {
            acc += probs[i];
            if (u <= acc) {
                chosen = i;
                break;
            }
        }
        *out_token = s_cand_id[chosen];
    }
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
    int k_sel = (params.temperature <= 0.0f) ? 1 : (params.top_k > 0 ? params.top_k : 64);
    if (k_sel > 64) k_sel = 64;
    if (k_sel > vocab_size) k_sel = vocab_size;
    sample_radix_topk_topp_kernel<<<dim3(1), dim3(512), 0, stream>>>(
        d_logits, d_seen_mask, vocab_size, k_sel,
        params.temperature, params.top_p, params.min_p,
        params.presence_penalty, params.repetition_penalty,
        params.seed, step_rng_salt, d_out_token);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
