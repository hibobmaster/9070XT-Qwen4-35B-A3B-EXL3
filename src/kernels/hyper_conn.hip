#include "kernels/hyper_conn.hpp"
#include "core/hip_utils.hpp"

#include <cmath>
#include <stdexcept>

namespace qwen4 {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__global__ __launch_bounds__(256)
void rmsnorm_fp16_kernel(
    const __half* __restrict__ in,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int D,
    float eps)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const __half* row_in = in + static_cast<size_t>(row) * D;
    __half* row_out = out + static_cast<size_t>(row) * D;

    float sum_sq = 0.0f;
    for (int i = tid * 2; i < D; i += blockDim.x * 2) {
        __half2 v = *reinterpret_cast<const __half2*>(row_in + i);
        float f0 = __half2float(__low2half(v));
        float f1 = __half2float(__high2half(v));
        sum_sq = fmaf(f0, f0, sum_sq);
        sum_sq = fmaf(f1, f1, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        total = (lane < num_warps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int i = tid * 2; i < D; i += blockDim.x * 2) {
        __half2 v = *reinterpret_cast<const __half2*>(row_in + i);
        __half2 w = *reinterpret_cast<const __half2*>(weight + i);
        float f0 = __half2float(__low2half(v)) * inv_rms * __half2float(__low2half(w));
        float f1 = __half2float(__high2half(v)) * inv_rms * __half2float(__high2half(w));
        *reinterpret_cast<__half2*>(row_out + i) = __floats2half2_rn(f0, f1);
    }
}

// Qwen4 interleaved M-RoPE with section [11, 11, 10] (sum = 32 pairs = 64 rotary dims).
// Interleaved assignment: pair p in [0..31] uses axis:
//   p % 3 == 0 -> T (first 11), p % 3 == 1 -> H (first 11), p % 3 == 2 -> W (10)
__global__ __launch_bounds__(256)
void mrope_interleaved_partial_kernel(
    __half* __restrict__ q,
    __half* __restrict__ k,
    const int32_t* __restrict__ pos_ids,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int total_heads = num_q_heads + num_kv_heads;
    const int h = blockIdx.x;
    if (h >= total_heads) return;

    const int pair = threadIdx.x;
    const int half_rot = rotary_dim >> 1;
    if (pair >= half_rot) return;

    // Interleaved axis selection matching Qwen4 mrope_section [11, 11, 10]
    int axis = pair % 3;
    if (axis == 2 && (pair / 3) >= 10) axis = 0;
    const float pos = static_cast<float>(pos_ids[m * 3 + axis]);

    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * pair) / static_cast<float>(rotary_dim));
    const float angle = pos * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    __half* ptr = (h < num_q_heads)
        ? (q + (static_cast<size_t>(m) * num_q_heads + h) * head_dim)
        : (k + (static_cast<size_t>(m) * num_kv_heads + (h - num_q_heads)) * head_dim);

    const float x0 = __half2float(ptr[pair]);
    const float x1 = __half2float(ptr[pair + half_rot]);
    ptr[pair]            = __float2half_rn(x0 * c - x1 * s);
    ptr[pair + half_rot] = __float2half_rn(x1 * c + x0 * s);
}

__global__ __launch_bounds__(256)
void hyper_conn_mix_in_kernel(
    const __half* __restrict__ streams,
    const float* __restrict__ alpha,
    __half* __restrict__ out,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= D) return;

    const float a0 = alpha[m * 4 + 0];
    const float a1 = alpha[m * 4 + 1];
    const float a2 = alpha[m * 4 + 2];
    const float a3 = alpha[m * 4 + 3];

    const __half* base = streams + static_cast<size_t>(m) * 4 * D + idx;
    const __half2 h0 = *reinterpret_cast<const __half2*>(base + 0 * D);
    const __half2 h1 = *reinterpret_cast<const __half2*>(base + 1 * D);
    const __half2 h2 = *reinterpret_cast<const __half2*>(base + 2 * D);
    const __half2 h3 = *reinterpret_cast<const __half2*>(base + 3 * D);

    float r0 = a0 * __half2float(__low2half(h0)) + a1 * __half2float(__low2half(h1)) +
               a2 * __half2float(__low2half(h2)) + a3 * __half2float(__low2half(h3));
    float r1 = a0 * __half2float(__high2half(h0)) + a1 * __half2float(__high2half(h1)) +
               a2 * __half2float(__high2half(h2)) + a3 * __half2float(__high2half(h3));

    *reinterpret_cast<__half2*>(out + static_cast<size_t>(m) * D + idx) = __floats2half2_rn(r0, r1);
}

__global__ __launch_bounds__(256)
void hyper_conn_inject_out_kernel(
    __half* __restrict__ streams,
    const __half* __restrict__ sub_out,
    const __half* __restrict__ beta,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= D) return;

    const __half2 y = *reinterpret_cast<const __half2*>(sub_out + static_cast<size_t>(m) * D + idx);
    const float y0 = __half2float(__low2half(y));
    const float y1 = __half2float(__high2half(y));

    __half* base = streams + static_cast<size_t>(m) * 4 * D + idx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float b = __half2float(beta[c]);
        __half2 h = *reinterpret_cast<__half2*>(base + c * D);
        float r0 = fmaf(b, y0, __half2float(__low2half(h)));
        float r1 = fmaf(b, y1, __half2float(__high2half(h)));
        *reinterpret_cast<__half2*>(base + c * D) = __floats2half2_rn(r0, r1);
    }
}

}  // namespace

void rmsnorm_fp16(
    const __half* d_in,
    const __half* d_weight,
    __half* d_out,
    int M,
    int D,
    float eps,
    hipStream_t stream)
{
    if ((D & 1) != 0) throw std::invalid_argument("rmsnorm_fp16: D must be even");
    int threads = (D / 2 >= 256) ? 256 : ((D / 2 >= 128) ? 128 : 64);
    rmsnorm_fp16_kernel<<<dim3(M), dim3(threads), 0, stream>>>(d_in, d_weight, d_out, D, eps);
    HIP_CHECK(hipGetLastError());
}

void mrope_interleaved_partial_fp16(
    __half* d_q,
    __half* d_k,
    const int32_t* d_pos_ids,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    hipStream_t stream)
{
    dim3 grid(num_q_heads + num_kv_heads, M);
    dim3 block(rotary_dim >> 1);
    mrope_interleaved_partial_kernel<<<grid, block, 0, stream>>>(
        d_q, d_k, d_pos_ids, M, num_q_heads, num_kv_heads, head_dim, rotary_dim, rope_theta);
    HIP_CHECK(hipGetLastError());
}

void hyper_conn_mix_in_fp16(
    const __half* d_streams,
    const float* d_alpha,
    __half* d_out,
    int M,
    int D,
    hipStream_t stream)
{
    dim3 block(256);
    dim3 grid(((D / 2) + 255) / 256, M);
    hyper_conn_mix_in_kernel<<<grid, block, 0, stream>>>(d_streams, d_alpha, d_out, D);
    HIP_CHECK(hipGetLastError());
}

void hyper_conn_inject_out_fp16(
    __half* d_streams,
    const __half* d_sub_out,
    const __half* d_beta,
    int M,
    int D,
    hipStream_t stream)
{
    dim3 block(256);
    dim3 grid(((D / 2) + 255) / 256, M);
    hyper_conn_inject_out_kernel<<<grid, block, 0, stream>>>(d_streams, d_sub_out, d_beta, D);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
