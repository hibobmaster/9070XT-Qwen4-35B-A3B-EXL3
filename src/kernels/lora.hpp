#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace qwen4 {

// Low-rank delta of a linear layer.
struct LoraGpu {
    const float* a = nullptr;   // [rank, K]
    const __half* b = nullptr;  // [rank, N], with the scale applied
    int rank = 0;               // 0 = no adapter
    int K = 0;
    int N = 0;
};

// y += (x A^T) B for M rows (1..4). x is the input of the layer, before the EXL3 rotation.
// d_proj is scratch of [M, rank]. An entry of y that is -inf stays -inf.
void lora_add(const LoraGpu& w, const __half* d_x, float* d_proj, __half* d_y, int M, hipStream_t stream = nullptr);

// Edit of what a layer writes to the residual stream: y += (y C^T) V.
struct OutputEditGpu {
    const float* c = nullptr;  // [rank, N]
    const float* v = nullptr;  // [rank, N]
    int rank = 0;              // 0 = no edit, at most 4
    int N = 0;
};

// Applies the edit to M rows. Does nothing without one.
void output_edit(const OutputEditGpu& e, __half* d_y, int M, hipStream_t stream = nullptr);

}  // namespace qwen4
