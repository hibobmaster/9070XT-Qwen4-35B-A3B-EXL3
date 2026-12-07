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

}  // namespace qwen4
