#include "kernels/qsa_attention.hpp"
#include "core/hip_utils.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

namespace qwen4 {

namespace {

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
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
void kv_cache_append_int4_kernel(
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    const int32_t* __restrict__ page_table,
    Int4Group32* __restrict__ k_pages,
    Int4Group32* __restrict__ v_pages,
    int token_pos,
    int num_kv_heads,
    int head_dim,
    int page_tokens)
{
    // 1 Wave32 per (kv_head, group32). For 2 heads x 8 groups = 16 waves = 2 blocks of 256.
    const int groups_per_head = head_dim >> 5;
    const int wave_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int total_waves = num_kv_heads * groups_per_head;
    if (wave_global >= total_waves) return;

    const int lane = threadIdx.x & 31;
    const int h = wave_global / groups_per_head;
    const int g = wave_global % groups_per_head;

    const int logical_page = token_pos / page_tokens;
    const int offset_in_page = token_pos % page_tokens;
    const int phys_page = page_table[logical_page];

    const size_t dst_idx =
        ((static_cast<size_t>(phys_page) * page_tokens + offset_in_page) * num_kv_heads + h) *
            groups_per_head + g;

    const int elem_idx = h * head_dim + g * 32 + lane;
    quantize_group32_wave32(__half2float(k[elem_idx]), lane, &k_pages[dst_idx]);
    quantize_group32_wave32(__half2float(v[elem_idx]), lane, &v_pages[dst_idx]);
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

// Score every compressed indexer block in parallel (1 Wave32 per compressed block).
__global__ __launch_bounds__(256)
void qsa_indexer_score_kernel(
    const __half* __restrict__ idx_q,        // [4, 128]
    const Int8Vec128* __restrict__ idx_k,    // [num_compressed]
    float* __restrict__ scores,              // [num_compressed]
    int num_compressed,
    int indexer_n_heads)
{
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= num_compressed) return;
    const int lane = threadIdx.x & 31;

    const Int8Vec128* kb = &idx_k[warp_global];
    const float k_scale = __half2float(kb->scale);
    const int base = lane << 2;

    const float k0 = static_cast<float>(kb->q[base + 0]) * k_scale;
    const float k1 = static_cast<float>(kb->q[base + 1]) * k_scale;
    const float k2 = static_cast<float>(kb->q[base + 2]) * k_scale;
    const float k3 = static_cast<float>(kb->q[base + 3]) * k_scale;

    // Sum ReLU(q_h . k) across all 4 indexer Q heads (standard QSA importance score)
    float total_score = 0.0f;
    for (int h = 0; h < indexer_n_heads; ++h) {
        const __half* qh = idx_q + h * 128 + base;
        float dot = __half2float(qh[0]) * k0 + __half2float(qh[1]) * k1 +
                    __half2float(qh[2]) * k2 + __half2float(qh[3]) * k3;
        dot = warp_sum(dot) * 0.08838834764831845f;  // / sqrt(128)
        total_score += fmaxf(dot, 0.0f);
    }
    if (lane == 0) scores[warp_global] = total_score;
}

// Stage 2A: Split-K Sparse FlashDecoding on INT4 Paged KV Cache (3D grid for M in 1..4).
// Grid: (num_q_heads = 16, num_splits = 32, M) -> keeps INT4 KV pages hot in L2 across all M tokens!
__global__ __launch_bounds__(32)
void qsa_sparse_flash_split_kernel(
    const __half* __restrict__ q_batch,
    const int32_t* __restrict__ page_table,
    const Int4Group32* __restrict__ k_pages,
    const Int4Group32* __restrict__ v_pages,
    const int32_t* __restrict__ selected_blocks,
    int num_selected,
    int start_seq_len,
    float* __restrict__ split_o_batch,    // [M, num_q_heads, num_splits, 256]
    float* __restrict__ split_ml_batch,   // [M, num_q_heads, num_splits, 2]
    int num_q_heads,
    int num_kv_heads,
    int page_tokens,
    int compress_ratio,
    int num_splits)
{
    const int m = blockIdx.z;
    const int hq = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;   // 0..31
    const int hkv = (hq * num_kv_heads) / num_q_heads;
    const int seq_len = start_seq_len + m;
    const float inv_sqrt_d = 0.0625f;  // 1 / sqrt(256)

    const __half* q = q_batch + static_cast<size_t>(m) * num_q_heads * 256;
    float* split_o = split_o_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 256;
    float* split_ml = split_ml_batch + static_cast<size_t>(m) * num_q_heads * num_splits * 2;

    // Load Q[hq, 0..255] into 8 registers (lane holds element `lane` of each of the 8 groups)
    float q_reg[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        q_reg[g] = __half2float(q[hq * 256 + g * 32 + lane]) * inv_sqrt_d;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    const int b_begin = (num_selected * sp) / num_splits;
    const int b_end   = (num_selected * (sp + 1)) / num_splits;
    const int byte_idx = lane >> 1;
    const int nibble_shift = (lane & 1) << 2;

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

            // Dot Q . dequant(K) directly in registers
            float dot = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const Int4Group32& kg = k_pages[base_g + g];
                const int qn = ((kg.q[byte_idx] >> nibble_shift) & 0xF) - 8;
                const float kv = static_cast<float>(qn) * __half2float(kg.scale);
                dot = fmaf(q_reg[g], kv, dot);
            }
            dot = warp_sum(dot);

            // Online softmax update
            const float new_max = fmaxf(m_max, dot);
            const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
            const float exp_cur = expf(dot - new_max);
            l_sum = l_sum * exp_old + exp_cur;
            m_max = new_max;

            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const Int4Group32& vg = v_pages[base_g + g];
                const int qn = ((vg.q[byte_idx] >> nibble_shift) & 0xF) - 8;
                const float vv = static_cast<float>(qn) * __half2float(vg.scale);
                acc[g] = fmaf(exp_cur, vv, acc[g] * exp_old);
            }
        }
    }

    // Write split partial
    float* dst_o = split_o + (static_cast<size_t>(hq) * num_splits + sp) * 256;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        dst_o[g * 32 + lane] = acc[g];
    }
    if (lane == 0) {
        float* dst_ml = split_ml + (static_cast<size_t>(hq) * num_splits + sp) * 2;
        dst_ml[0] = m_max;
        dst_ml[1] = l_sum;
    }
}

// Stage 2B: Merge Split-K partials across num_splits for each (m, Q head).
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

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < num_splits; ++sp) {
        float m = split_ml[(hq * num_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }

    float acc = 0.0f;
    float g_l = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float m = split_ml[(hq * num_splits + sp) * 2 + 0];
        const float l = split_ml[(hq * num_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            const float w = expf(m - g_max);
            g_l += l * w;
            acc += split_o[(static_cast<size_t>(hq) * num_splits + sp) * 256 + d] * w;
        }
    }
    out[hq * 256 + d] = __float2half_rn(g_l > 0.0f ? (acc / g_l) : 0.0f);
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
    const int total_waves = cfg.num_kv_heads * (cfg.head_dim >> 5);
    const int blocks = (total_waves + 7) >> 3;
    kv_cache_append_int4_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        d_k, d_v, d_page_table, d_k_pages, d_v_pages, token_pos,
        cfg.num_kv_heads, cfg.head_dim, cfg.page_tokens);
    HIP_CHECK(hipGetLastError());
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

    if (num_compressed <= cfg.indexer_budget) {
        // Fast path: select all blocks without scoring/sorting
        std::vector<int32_t> all_idx(k_sel);
        for (int i = 0; i < k_sel; ++i) all_idx[i] = i;
        HIP_CHECK(hipMemcpyAsync(d_selected_blocks, all_idx.data(),
                                 k_sel * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        return;
    }

    const int blocks = (num_compressed + 7) >> 3;
    qsa_indexer_score_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        d_idx_q, d_idx_k_cache, d_scores_scratch, num_compressed, cfg.indexer_n_heads);
    HIP_CHECK(hipGetLastError());

    // Partial top-k selection on host for Phase 2 reference (will move to hipcub radix top-k in Phase 3)
    std::vector<float> h_scores(num_compressed);
    HIP_CHECK(hipMemcpyAsync(h_scores.data(), d_scores_scratch,
                             num_compressed * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<int32_t> idx(num_compressed);
    for (int i = 0; i < num_compressed; ++i) idx[i] = i;
    std::nth_element(idx.begin(), idx.begin() + k_sel, idx.end(),
                     [&](int32_t a, int32_t b) { return h_scores[a] > h_scores[b]; });
    idx.resize(k_sel);
    std::sort(idx.begin(), idx.end());

    HIP_CHECK(hipMemcpyAsync(d_selected_blocks, idx.data(),
                             k_sel * sizeof(int32_t), hipMemcpyHostToDevice, stream));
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
    const size_t kv_stride = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;
    for (int m = 0; m < M; ++m) {
        kv_cache_append_int4(d_k + m * kv_stride, d_v + m * kv_stride,
                             d_page_table, d_k_pages, d_v_pages,
                             start_pos + m, cfg, stream);
    }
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
    qsa_sparse_flash_split_kernel<<<dim3(cfg.num_q_heads, num_splits, M), dim3(32), 0, stream>>>(
        d_q, d_page_table, d_k_pages, d_v_pages, d_selected_blocks,
        num_selected, start_seq_len, d_split_o, d_split_ml,
        cfg.num_q_heads, cfg.num_kv_heads, cfg.page_tokens,
        cfg.indexer_compress_ratio, num_splits);

    qsa_sparse_flash_merge_kernel<<<dim3(cfg.num_q_heads, M), dim3(256), 0, stream>>>(
        d_split_o, d_split_ml, d_out, cfg.num_q_heads, num_splits);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
