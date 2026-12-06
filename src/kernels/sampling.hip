#include "kernels/sampling.hpp"
#include "core/hip_utils.hpp"

#include <cfloat>

namespace qwen4 {

namespace {

__global__ __launch_bounds__(256)
void argmax_stage1_kernel(
    const __half* __restrict__ logits,
    int vocab_size,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids)
{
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
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int num_blocks,
    int32_t* __restrict__ out_token)
{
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
        if (lane == 0) *out_token = best_i;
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
    const int num_blocks = 256;
    argmax_stage1_kernel<<<dim3(num_blocks), dim3(256), 0, stream>>>(
        d_logits, vocab_size, d_block_vals, d_block_ids);
    argmax_stage2_kernel<<<dim3(1), dim3(256), 0, stream>>>(
        d_block_vals, d_block_ids, num_blocks, d_out_token);
    HIP_CHECK(hipGetLastError());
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
    for (int m = 0; m < M; ++m) {
        argmax_fp16(d_logits + static_cast<size_t>(m) * vocab_size,
                    vocab_size, d_out_tokens + m,
                    d_block_vals + m * 256, d_block_ids + m * 256, stream);
    }
}

}  // namespace qwen4
