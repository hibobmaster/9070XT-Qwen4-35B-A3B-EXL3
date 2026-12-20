#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

// Group-32 symmetric INT4 KV block (18 bytes per 32 elements = 0.5625 B/elem):
// 256K tokens across 11 full-attn layers (2 KV heads x 256 dim) = 1.547 GiB!
struct alignas(2) Int4Group32 {
    __half scale;        // max_abs / 7.0f
    uint8_t q[16];       // 32 signed int4 values biased by +8 (range [1..15] -> [-7..+7])
};
static_assert(sizeof(Int4Group32) == 18, "Int4Group32 must be 18 bytes");

// Group-32 symmetric INT8 KV block (36 bytes per 32 elements = 1.125 B/elem).
// scale = max_abs / 127.0f, q[32] signed int8 in [-127..127].
// q[] is 4-byte aligned (2-byte scale + 2-byte pad), 8 groups = 288 B per 256-dim head.
struct alignas(4) Int8Group32 {
    __half scale;
    uint16_t pad;
    int8_t q[32];
};
static_assert(sizeof(Int8Group32) == 36, "Int8Group32 must be 36 bytes");

// Compressed QSA Indexer Key (1 head x 128 dim, 1 entry per 4 tokens, 16B-aligned INT8 + scale = 144 bytes)
struct alignas(16) Int8Vec128 {
    int8_t q[128];
    __half scale;
    uint8_t pad[14];
};
static_assert(sizeof(Int8Vec128) == 144, "Int8Vec128 must be 144 bytes (16B aligned)");

struct QsaConfig {
    static constexpr int kIdxScoreBatch = 96;  // mini-batch width for WMMA QSA indexer scoring

    int num_q_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;               // 8 Int4Group32 groups per head
    int page_tokens = 16;             // tokens per KV page
    int indexer_n_heads = 4;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;   // 4 tokens per compressed block
    int indexer_budget = 2048;        // token budget in config.json (also legacy block count for unit tests)
    int indexer_block_budget = 512;   // exact Qwen4 compressed block budget: 2048 / 4 = 512 blocks (+ 1 tail block)
};

// Device-resident per-step position metadata for 100% position-independent HIP Graphs
// (eliminates graph re-capture on every incrementing token position during generation!).
struct alignas(16) QsaStepMeta {
    int32_t start_pos = 0;        // logical token position of m=0 for KV append
    int32_t start_seq_len = 1;    // seq_len for m=0; token m attends up to start_seq_len + m
    int32_t num_selected = 1;     // number of compressed QSA blocks to attend (<= 513)
    int32_t complete_groups = 0;  // complete 4-token blocks in idx_k_cache: (start_pos + M) / 4
};

// Per-layer compression tail state for exact Qwen4 group-4 mean-pool + group-start M-RoPE.
// Sized at 1056 bytes (16B aligned) so it lives directly inside d_recurrent_slab_!
struct alignas(16) QsaIndexerTailState {
    __half raw_k[4 * 128];        // raw (pre-norm, pre-RoPE) indexer keys for current incomplete group
    int32_t group_start_pos[3];   // M-RoPE (T, H, W) of slot 0 in this group
    int32_t pad = 0;
};

// Append one token's K [2, 256] and V [2, 256] into the INT4 paged KV cache at token_pos.
// k_pages / v_pages layout: [num_pages, page_tokens, num_kv_heads, head_dim / 32] of Int4Group32.
void kv_cache_append_int4(
    const __half* d_k,                // [num_kv_heads, head_dim]
    const __half* d_v,                // [num_kv_heads, head_dim]
    const int32_t* d_page_table,      // [max_pages] logical page -> physical page
    void* d_k_pages,
    void* d_v_pages,
    int token_pos,
    const QsaConfig& cfg,
    hipStream_t stream = nullptr,
    bool kv_i8 = false);

// Append/update compressed indexer K vector for block_idx = token_pos / 4.
void qsa_indexer_append_k(
    const __half* d_idx_k,            // [128]
    Int8Vec128* d_idx_k_cache,        // [max_compressed_blocks]
    int compressed_idx,
    hipStream_t stream = nullptr);

// Fused single-launch Copy-on-Write copy of one physical page (K, V, and compressed indexer blocks)
// across all full-attention layers on GPU.
void kv_copy_page_all_layers_gpu(
    void* const* d_k_ptrs,     // [num_layers] device pointer array
    void* const* d_v_ptrs,     // [num_layers] device pointer array
    Int8Vec128* const* d_idx_ptrs,    // [num_layers] device pointer array (nullable)
    int num_layers,
    int32_t src_phys,
    int32_t dst_phys,
    size_t kv_page_bytes,
    int idx_blocks_per_page,
    hipStream_t stream = nullptr);

// Stage 1: Score all compressed indexer blocks [0..num_compressed-1] against idx_q [4, 128]
// and select top-K (K = min(num_compressed, indexer_budget)) block indices.
void qsa_indexer_score_and_select(
    const __half* d_idx_q,            // [4, 128]
    const Int8Vec128* d_idx_k_cache,  // [num_compressed]
    float* d_scores_scratch,          // [num_compressed]
    int32_t* d_selected_blocks,       // [indexer_budget] output compressed block indices
    int num_compressed,
    int* out_num_selected,
    const QsaConfig& cfg,
    hipStream_t stream = nullptr);

// Pure-GPU, zero-host-sync (HIP Graph safe!) QSA indexer scoring + exact top-K block selection.
// Selects top min(num_compressed, cfg.indexer_budget) compressed block indices in ascending order.
void qsa_indexer_topk_gpu(
    const __half* d_idx_q,            // [indexer_n_heads, 128]
    const Int8Vec128* d_idx_k_cache,  // [num_compressed]
    float* d_scores_scratch,          // [num_compressed]
    int32_t* d_selected_blocks,       // [indexer_budget] output compressed block indices
    int num_compressed,
    const QsaConfig& cfg,
    hipStream_t stream = nullptr);

// Stage 2: Sparse FlashDecoding over ONLY the selected compressed blocks (each = 4 tokens)
// from the INT4 paged KV cache, using Split-K across RX 9070 XT's 64 CUs.
// Scratch required: d_split_o [num_q_heads, num_splits, head_dim] float,
//                   d_split_ml [num_q_heads, num_splits, 2] float (max, lse).
void qsa_sparse_flash_decode_int4(
    const __half* d_q,                // [num_q_heads, head_dim]
    const int32_t* d_page_table,      // [max_pages]
    const void* d_k_pages,
    const void* d_v_pages,
    const int32_t* d_selected_blocks, // [num_selected] compressed block indices
    int num_selected,
    int seq_len,                      // total valid tokens (clamps last compressed block)
    float* d_split_o,                 // [num_q_heads, num_splits, head_dim]
    float* d_split_ml,                // [num_q_heads, num_splits, 2]
    __half* d_out,                    // [num_q_heads, head_dim]
    const QsaConfig& cfg,
    int num_splits = 8,
    hipStream_t stream = nullptr,
    bool kv_i8 = false);

// Batched M-token (M in 1..4) INT4 KV append + causal Sparse FlashDecoding (for MTP verification).
void kv_cache_append_int4_batch(
    const __half* d_k,                // [M, num_kv_heads, head_dim]
    const __half* d_v,                // [M, num_kv_heads, head_dim]
    const int32_t* d_page_table,
    void* d_k_pages,
    void* d_v_pages,
    int start_pos,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream = nullptr,
    bool kv_i8 = false);

void qsa_sparse_flash_decode_int4_batch(
    const __half* d_q,                // [M, num_q_heads, head_dim]
    const int32_t* d_page_table,
    const void* d_k_pages,
    const void* d_v_pages,
    const int32_t* d_selected_blocks,
    int num_selected,
    int start_seq_len,                // seq_len for m=0; token m attends up to start_seq_len + m
    int M,
    float* d_split_o,                 // [M, num_q_heads, num_splits, head_dim]
    float* d_split_ml,                // [M, num_q_heads, num_splits, 2]
    __half* d_out,                    // [M, num_q_heads, head_dim]
    const QsaConfig& cfg,
    int num_splits = 32,
    hipStream_t stream = nullptr,
    const __half* d_gate = nullptr,   // optional [M, num_q_heads, head_dim] for fused sigmoid gate
    int sel_stride = 0,               // > 0 => per-token selected_blocks[m * sel_stride]
    bool kv_i8 = false);

// Position-independent (HIP Graph safe!) variants reading start_pos/seq_len/num_selected from d_meta.
void kv_cache_append_int4_batch_devpos(
    const __half* d_k,
    const __half* d_v,
    const int32_t* d_page_table,
    void* d_k_pages,
    void* d_v_pages,
    const QsaStepMeta* d_meta,
    int M,
    const QsaConfig& cfg,
    hipStream_t stream = nullptr,
    bool kv_i8 = false);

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
    int num_splits = 32,
    hipStream_t stream = nullptr,
    const __half* d_gate = nullptr,   // optional [M, num_q_heads, head_dim] for fused sigmoid gate
    int sel_stride = 0,               // > 0 => per-token selected_blocks[m * sel_stride]
    bool kv_i8 = false);

// Fused Qwen4 Full-Attention Q+Gate Split + Centered Q/K RMSNorm + Partial Interleaved M-RoPE
// + INT4 Paged KV Cache Append (collapses 5 kernel launches into 1, HIP-Graph safe via d_meta!):
void qsa_prep_qkv_append_fused_fp16(
    const __half* d_q_raw,            // [M, num_q_heads, 2 * head_dim] (head_dim = 256)
    const __half* d_k_in,             // [M, num_kv_heads, head_dim]
    const __half* d_v_in,             // [M, num_kv_heads, head_dim]
    const __half* d_q_norm_w,         // [head_dim] centered (1+w)
    const __half* d_k_norm_w,         // [head_dim] centered (1+w)
    const int32_t* d_pos_ids,         // [M, 3]
    const int32_t* d_page_table,      // [max_pages]
    const QsaStepMeta* d_meta,        // nullable -> uses host_start_pos
    int host_start_pos,
    int M,
    __half* d_q_out,                  // [M, num_q_heads, head_dim]
    __half* d_gate_out,               // [M, num_q_heads, head_dim]
    void* d_k_pages,
    void* d_v_pages,
    const QsaConfig& cfg,
    float eps = 1e-6f,
    float rope_theta = 10000000.0f,
    hipStream_t stream = nullptr,
    bool kv_i8 = false,
    float* d_rope_table = nullptr);   // [M, 64] FP32 precomputed mRoPE cos/sin (prefill fast path)

// Scratch for the sparse-union prefill attention path: per-16-query-tile union of
// the indexer-selected 4-token KV blocks, with a 16-bit per-query membership mask.
struct QsaSparseUnionScratch {
    int32_t* bitmap = nullptr;   // [num_tiles * bitmap_words]
    int32_t* prefix = nullptr;   // [num_tiles * bitmap_words]
    int32_t* blocks = nullptr;   // [num_tiles * u_cap]
    uint32_t* masks = nullptr;   // [num_tiles * u_cap]
    int32_t* counts = nullptr;   // [num_tiles]
    int bitmap_words = 0;
    int u_cap = 0;
};

// Zero-scratch GQA-8 Batched Causal Prefill QSA Attention (M in 1..256, all context lengths 0..384K):
//   - Updates group-4 QSA indexer tail & idx_k_cache across all M tokens
//   - Computes exact causal INT4 paged GQA-8 attention (full causal when pos < budget, exact per-token
//     top-512 QSA sparse blocks when pos >= budget) with 8-token cooperative LDS KV reuse
//   - Fuses output sigmoid(d_gate) in-place!
void qsa_prefill_causal_int4_batch(
    const __half* d_q,                // [M, 16, 256]
    const __half* d_gate,             // [M, 16, 256] (nullable)
    const int32_t* d_page_table,      // [max_pages]
    const void* d_k_pages,
    const void* d_v_pages,
    bool has_indexer,
    const __half* d_idx_qk,           // [M, 640] (nullable if !has_indexer)
    const __half* d_idx_q_norm_w,     // [128]
    const __half* d_idx_k_norm_w,     // [128]
    const int32_t* d_pos_ids,         // [M, 3]
    QsaIndexerTailState* d_idx_tail,  // [1]
    Int8Vec128* d_idx_k_cache,        // [max_compressed_blocks]
    __half* d_idx_q_batch_scratch,    // [M * 4 * 128] FP16 scratch
    float* d_scores_scratch,          // [kIdxScoreBatch * score_stride] FP32 scratch
    int32_t* d_selected_blocks_batch, // [M * (indexer_block_budget + 1)]
    int start_pos,
    int M,
    __half* d_out,                    // [M, 16, 256]
    const QsaConfig& cfg,
    float eps = 1e-6f,
    float rope_theta = 10000000.0f,
    hipStream_t stream = nullptr,
    const QsaStepMeta* d_meta = nullptr,
    int score_stride = 0,             // compressed block stride per token in d_scores_scratch
    bool kv_i8 = false,
    // Optional prefill KV staging (kvmem host KV): gather indexer-selected 4-token KV
    // blocks into a VRAM staging pool once per layer/chunk before attention. Null = off.
    void* d_stage_k = nullptr,
    void* d_stage_v = nullptr,
    int32_t* d_stage_bt = nullptr,
    int32_t* d_stage_list = nullptr,
    int32_t* d_stage_count = nullptr,
    int stage_cap_blocks = 0,
    int max_staged_blocks = 0,
    // Optional sparse-union scratch (null = legacy per-query sparse kernel only).
    const QsaSparseUnionScratch* union_scratch = nullptr);

// Batched WMMA QSA Indexer Scoring + Parallel Top-K selection (public for direct parity/bench testing).
void qsa_indexer_score_select_batch_gpu(
    const __half* d_idx_q_batch,      // [M, 4, 128]
    const Int8Vec128* d_idx_k_cache,  // [max_compressed_blocks]
    const int32_t* d_page_table,      // [max_pages] (nullable)
    const QsaStepMeta* d_meta,        // nullable -> uses host_start_pos
    int host_start_pos,
    int M,
    const QsaConfig& cfg,
    int score_stride,
    float* d_scores_batch_scratch,    // [kIdxScoreBatch * score_stride]
    int32_t* d_selected_blocks_batch, // [M * (indexer_block_budget + 1)]
    hipStream_t stream = nullptr);

// Exact Qwen4MoeTextQSAIndexer end-to-end GPU step (100% HIP Graph safe, zero host sync!):
//   1. Centered RMSNorm (1+w) + partial interleaved M-RoPE (64/128 dims) on idx_q [4, 128]
//   2. Group-4 mean-pool + centered RMSNorm (1+w) + group-start M-RoPE + INT8 quantize -> d_idx_k_cache
//   3. Score all complete_groups blocks & radix-select top indexer_block_budget (512) blocks
//      in ascending order, always appending the unfinished tail block if (max_seq % 4 != 0)!
void qsa_indexer_step_devpos(
    const __half* d_idx_qk,           // [M, 640] raw output of index_qk_proj ([4*128 Q | 128 K])
    const __half* d_q_norm_w,         // [128] indexer.q_layernorm.weight (centered 1+w)
    const __half* d_k_norm_w,         // [128] indexer.k_layernorm.weight (centered 1+w)
    const int32_t* d_pos_ids,         // [M, 3] M-RoPE positions
    const int32_t* d_page_table,      // [max_pages] (nullable -> linear indexing)
    const QsaStepMeta* d_meta,        // device step metadata (if nullptr, uses host start_pos)
    int host_start_pos,               // used only when d_meta == nullptr
    int M,                            // 1..4
    QsaIndexerTailState* d_tail,      // [1] per-layer compression tail (updated in-place)
    Int8Vec128* d_idx_k_cache,        // [max_compressed_blocks] (updated in-place)
    __half* d_idx_q_scratch,          // [4 * 128] (or [M * 4 * 128] when score_stride > 0) FP16 scratch
    float* d_scores_scratch,          // [max_compressed_blocks] (or [kIdxScoreBatch * score_stride]) FP32 scratch
    int32_t* d_selected_blocks,       // [indexer_block_budget + 1] (or [M * (budget + 1)]) output block indices
    const QsaConfig& cfg,
    float eps = 1e-6f,
    float rope_theta = 10000000.0f,
    hipStream_t stream = nullptr,
    int score_stride = 0);            // > 0 & M > 1 => per-token WMMA score+select

// K-only QSA indexer compression update (updates tail state + completed group-4 INT8 blocks
// without running Q norm/RoPE, scoring, or top-K selection). Used for fast MTP KV sync!
void qsa_indexer_update_k_only(
    const __half* d_idx_qk,           // [M, 640] ([4*128 ignored | 128 K])
    const __half* d_k_norm_w,         // [128] indexer.k_layernorm.weight (centered 1+w)
    const int32_t* d_pos_ids,         // [M, 3]
    const int32_t* d_page_table,      // [max_pages] (nullable -> linear indexing)
    const QsaStepMeta* d_meta,        // nullable -> uses host_start_pos
    int host_start_pos,
    int M,
    QsaIndexerTailState* d_tail,
    Int8Vec128* d_idx_k_cache,
    const QsaConfig& cfg,
    float eps = 1e-6f,
    float rope_theta = 10000000.0f,
    hipStream_t stream = nullptr);

}  // namespace qwen4
