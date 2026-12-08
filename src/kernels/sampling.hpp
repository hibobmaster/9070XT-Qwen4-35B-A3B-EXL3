#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

struct SamplingParams {
    float temperature = 0.0f;         // <= 0.0 => deterministic greedy argmax
    float top_p = 1.0f;               // nucleus probability threshold (0 < top_p <= 1)
    int top_k = 0;                    // <= 0 => disabled (or capped at 64 in fast GPU sampler)
    float min_p = 0.0f;               // relative min probability threshold
    float presence_penalty = 0.0f;    // OpenAI/Qwen4 presence penalty (subtracted if token appeared)
    float repetition_penalty = 1.0f;  // HF repetition penalty (> 1.0 penalizes seen tokens)
    uint64_t seed = 42ULL;            // deterministic RNG seed per request
};

// Device-staged per-step sampling metadata for HIP-Graph-safe in-graph sampling & spec verify.
struct alignas(16) SamplingStepMeta {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint64_t seed = 42ULL;
    uint64_t rng_salt = 0ULL;
    int32_t suppress_token = -1;
    int32_t greedy_only = 1;
    int32_t num_cand_tokens = 0;        // up to 4 candidate tokens for transient per-row seen masking
    int32_t cand_tokens[4] = {-1, -1, -1, -1};
};

// Sparse top-K draft token probability distribution used by lossless stochastic spec verify.
struct alignas(16) SpecDraftDist {
    static constexpr int kMaxK = 64;
    int32_t draft_token = 0;
    int32_t count = 0;                  // number of active entries in ids[] / probs[] (1..kMaxK)
    float p_draft = 1.0f;               // q(draft_token)
    int32_t pad0 = 0;
    int32_t ids[kMaxK] = {};
    float probs[kMaxK] = {};
};

// Device-resolved result of M = K + 1 parallel target verification (K in 1..3).
struct alignas(16) SpecVerifyResult {
    int32_t accepted = 0;               // 0..K drafts accepted
    int32_t next_token = 0;             // correction token (if accepted < K) or bonus token (if accepted == K)
    int32_t row_accept[4] = {0, 0, 0, 0};
    int32_t row_token[4] = {0, 0, 0, 0};
};

// Fast Wave32 argmax over [vocab_size] FP16 logits (248,320 vocab in ~10 us on RX 9070 XT).
// Writes winning token_id to d_out_token (can be pinned host memory or GPU memory).
void argmax_fp16(
    const __half* d_logits,
    int vocab_size,
    int32_t* d_out_token,
    float* d_block_vals,      // scratch [256]
    int32_t* d_block_ids,     // scratch [256]
    hipStream_t stream = nullptr);

// Batched Wave32 argmax over [M, vocab_size] FP16 logits -> M winning token IDs.
void argmax_fp16_batch(
    const __half* d_logits,
    int M,
    int vocab_size,
    int32_t* d_out_tokens,    // [M]
    float* d_block_vals,      // [M * 256]
    int32_t* d_block_ids,     // [M * 256]
    hipStream_t stream = nullptr);

// Mark token_id as seen in d_seen_mask [vocab_size] (uint8_t) for presence/repetition penalties.
void sampling_mark_seen_token(
    uint8_t* d_seen_mask,
    int32_t token_id,
    int vocab_size,
    hipStream_t stream = nullptr);

// Mark up to 4 token IDs as seen in d_seen_mask [vocab_size] in a single kernel launch.
void sampling_mark_seen_batch(
    uint8_t* d_seen_mask,
    int32_t t0,
    int32_t t1,
    int32_t t2,
    int32_t t3,
    int count,
    int vocab_size,
    hipStream_t stream = nullptr);

// Suppress a specific token_id in d_logits [vocab_size] (sets logit to -65504.0h).
void sampling_suppress_token_fp16(
    __half* d_logits,
    int32_t token_id,
    int vocab_size,
    hipStream_t stream = nullptr);

// Exact GPU Top-K / Top-P / Min-P / Temperature / Presence+Repetition Penalty sampler.
// Uses single-workgroup 4-pass radix-select top-K on d_logits [vocab_size] FP16 (~25 us on gfx1201).
// Writes sampled token_id to d_out_token (pinned host or device pointer).
void sample_logits_fp16(
    const __half* d_logits,
    const uint8_t* d_seen_mask,  // [vocab_size] (nullable if penalties are off)
    int vocab_size,
    const SamplingParams& params,
    uint64_t step_rng_salt,
    int32_t* d_out_token,
    float* d_block_vals,         // scratch [256] (used when temperature <= 0)
    int32_t* d_block_ids,        // scratch [256] (used when temperature <= 0)
    hipStream_t stream = nullptr);

// 2-stage parallel radix sampling scratch dimensions (supports vocab_size <= 262,144;
// allocating M * kSampleStageBlocks * kSampleStageMaxK floats+int32s = 256 KiB for M<=4).
constexpr int kSampleStageBlocks = 128;
constexpr int kSampleStageMaxK   = 64;

// HIP-Graph-safe M=1 in-graph sampler reading runtime SamplingStepMeta from GPU memory (*d_meta).
// Supports temperature <= 0 (with penalties / suppress_token) as well as Top-K / Top-P / Min-P sampling.
// When d_stage_vals and d_stage_ids are provided (size >= kSampleStageBlocks * kSampleStageMaxK),
// uses 2-stage parallel reduction across all CUs.
void sample_logits_devmeta_fp16(
    const __half* d_logits,
    const uint8_t* d_seen_mask,  // [vocab_size] (nullable if penalties are off)
    int vocab_size,
    const SamplingStepMeta* d_meta,
    int32_t* d_out_token,
    hipStream_t stream = nullptr,
    float* d_stage_vals = nullptr,
    int32_t* d_stage_ids = nullptr);

// Sample 1 draft token from d_logits [vocab_size] and export its exact sparse top-K distribution
// into d_out_draft (device or pinned) for lossless stochastic speculative verification.
// Also honors d_meta->cand_tokens[0..cand_offset] for transient penalty tracking.
void sample_and_export_draft_dist_fp16(
    const __half* d_logits,
    const uint8_t* d_seen_mask,
    int vocab_size,
    const SamplingStepMeta* d_meta,
    int cand_offset,
    SpecDraftDist* d_out_draft,
    int32_t* d_out_token,
    hipStream_t stream = nullptr,
    float* d_stage_vals = nullptr,
    int32_t* d_stage_ids = nullptr);

// Lossless GPU speculative verification across M = K + 1 parallel target rows d_logits_batch [K+1, vocab_size].
// Works identically for deterministic greedy (temp <= 0) and stochastic/penalized sampling.
// Per-row seen mask transiently includes d_meta->cand_tokens[0..min(m, num_cand_tokens-1)].
// When d_stage_vals and d_stage_ids are provided (size >= (K+1) * kSampleStageBlocks * kSampleStageMaxK),
// Stage 1 fans out across (K+1) * kSampleStageBlocks workgroups.
void spec_verify_batch_fp16(
    const __half* d_logits_batch,
    int K,                       // 1..3
    const uint8_t* d_seen_mask,
    int vocab_size,
    const SamplingStepMeta* d_meta,
    const SpecDraftDist* d_drafts,   // [K]
    SpecVerifyResult* d_out_result,
    hipStream_t stream = nullptr,
    float* d_stage_vals = nullptr,
    int32_t* d_stage_ids = nullptr);

}  // namespace qwen4
