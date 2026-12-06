#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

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

}  // namespace qwen4
