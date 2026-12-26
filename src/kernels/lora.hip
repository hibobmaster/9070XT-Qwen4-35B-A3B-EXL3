#include "kernels/lora.hpp"

#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {
namespace {

// One workgroup per (rank row, input row).
__global__ void lora_down_kernel(const float* __restrict__ a, const __half* __restrict__ x, float* __restrict__ proj,
                                 int rank, int K) {
    __shared__ float sum[256];
    const int r = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    float acc = 0.0f;
    for (int k = t; k < K; k += 256) {
        acc += a[static_cast<size_t>(r) * K + k] * __half2float(x[static_cast<size_t>(m) * K + k]);
    }
    sum[t] = acc;
    for (int half = 128; half > 0; half >>= 1) {
        __syncthreads();
        if (t < half) sum[t] += sum[t + half];
    }
    if (t == 0) proj[m * rank + r] = sum[0];
}

// One thread per output column. All rows share the read of b.
template <int M>
__global__ void lora_up_add_kernel(const __half* __restrict__ b, const float* __restrict__ proj, __half* __restrict__ y,
                                   int rank, int N) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = __half2float(y[static_cast<size_t>(m) * N + n]);
    for (int r = 0; r < rank; ++r) {
        const float w = __half2float(b[static_cast<size_t>(r) * N + n]);
        for (int m = 0; m < M; ++m) acc[m] += w * proj[m * rank + r];
    }
    for (int m = 0; m < M; ++m) y[static_cast<size_t>(m) * N + n] = __float2half(acc[m]);
}

// One workgroup per row.
__global__ void output_edit_kernel(const float* __restrict__ c, const float* __restrict__ v, __half* __restrict__ y,
                                   int rank, int N) {
    __shared__ float sum[4][256];
    const int t = threadIdx.x;
    y += static_cast<size_t>(blockIdx.x) * N;
    for (int r = 0; r < rank; ++r) {
        float acc = 0.0f;
        for (int n = t; n < N; n += 256) acc += c[r * N + n] * __half2float(y[n]);
        sum[r][t] = acc;
    }
    for (int half = 128; half > 0; half >>= 1) {
        __syncthreads();
        if (t < half) {
            for (int r = 0; r < rank; ++r) sum[r][t] += sum[r][t + half];
        }
    }
    __syncthreads();
    for (int n = t; n < N; n += 256) {
        float acc = __half2float(y[n]);
        for (int r = 0; r < rank; ++r) acc += v[r * N + n] * sum[r][0];
        y[n] = __float2half(acc);
    }
}

}  // namespace

void output_edit(const OutputEditGpu& e, __half* d_y, int M, hipStream_t stream) {
    if (e.rank < 0 || e.rank > 4) throw std::invalid_argument("output_edit: the rank must be in [0..4]");
    if (e.rank == 0 || M <= 0) return;
    output_edit_kernel<<<dim3(M), dim3(256), 0, stream>>>(e.c, e.v, d_y, e.rank, e.N);
    HIP_CHECK(hipGetLastError());
}

void lora_add(const LoraGpu& w, const __half* d_x, float* d_proj, __half* d_y, int M, hipStream_t stream) {
    if (w.rank < 0) throw std::invalid_argument("lora_add: the rank must not be negative");
    if (w.rank == 0) return;
    if (M < 1 || M > 4) throw std::invalid_argument("lora_add: M must be in [1..4]");
    lora_down_kernel<<<dim3(w.rank, M), dim3(256), 0, stream>>>(w.a, d_x, d_proj, w.rank, w.K);
    const dim3 grid((w.N + 255) / 256), block(256);
    switch (M) {
        case 1: lora_up_add_kernel<1><<<grid, block, 0, stream>>>(w.b, d_proj, d_y, w.rank, w.N); break;
        case 2: lora_up_add_kernel<2><<<grid, block, 0, stream>>>(w.b, d_proj, d_y, w.rank, w.N); break;
        case 3: lora_up_add_kernel<3><<<grid, block, 0, stream>>>(w.b, d_proj, d_y, w.rank, w.N); break;
        case 4: lora_up_add_kernel<4><<<grid, block, 0, stream>>>(w.b, d_proj, d_y, w.rank, w.N); break;
    }
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
