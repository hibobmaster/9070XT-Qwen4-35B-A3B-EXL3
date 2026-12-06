#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)

// Wave32 32-element Walsh-Hadamard butterfly on 4 floats per lane (= 128 elements total).
__device__ __forceinline__ void wht_32_f4(
    float& h0, float& h1, float& h2, float& h3, int lane_id)
{
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float p0 = __shfl_xor(h0, stride, 32);
        float p1 = __shfl_xor(h1, stride, 32);
        float p2 = __shfl_xor(h2, stride, 32);
        float p3 = __shfl_xor(h3, stride, 32);
        float sign = (lane_id & stride) ? -1.0f : 1.0f;
        h0 = sign * h0 + p0;
        h1 = sign * h1 + p1;
        h2 = sign * h2 + p2;
        h3 = sign * h3 + p3;
    }
}

// 4-element + 32-element = 128-element normalized WHT across one Wave32.
__device__ __forceinline__ void wht_128_wave32_f4(
    float& v0, float& v1, float& v2, float& v3, int lane_id)
{
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    wht_32_f4(h0, h1, h2, h3, lane_id);
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

// ============================================================================
// 1. Standalone WHT-128 Kernel (with optional pre_scale / post_scale)
// ============================================================================
template <bool PRE_SCALE, bool POST_SCALE>
__global__ __launch_bounds__(256)
void wht_128_kernel(
    const __half* __restrict__ in,
    __half* __restrict__ out,
    const __half* __restrict__ pre_scale,
    const __half* __restrict__ post_scale,
    int M,
    int D)
{
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int chunk = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int chunks_per_row = D >> 7;
    if (chunk >= chunks_per_row) return;
    const int row = blockIdx.y;
    if (row >= M) return;

    const int base = row * D + (chunk << 7) + (lane_id << 2);
    const int scale_base = (chunk << 7) + (lane_id << 2);

    const __half2* in2 = reinterpret_cast<const __half2*>(in + base);
    __half2 x01 = in2[0];
    __half2 x23 = in2[1];

    if constexpr (PRE_SCALE) {
        const __half2* s2 = reinterpret_cast<const __half2*>(pre_scale + scale_base);
        x01 = __hmul2(x01, s2[0]);
        x23 = __hmul2(x23, s2[1]);
    }

    float v0 = __half2float(__low2half(x01));
    float v1 = __half2float(__high2half(x01));
    float v2 = __half2float(__low2half(x23));
    float v3 = __half2float(__high2half(x23));

    wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

    __half2 y01 = __floats2half2_rn(v0, v1);
    __half2 y23 = __floats2half2_rn(v2, v3);

    if constexpr (POST_SCALE) {
        const __half2* s2 = reinterpret_cast<const __half2*>(post_scale + scale_base);
        y01 = __hmul2(y01, s2[0]);
        y23 = __hmul2(y23, s2[1]);
    }

    __half2* out2 = reinterpret_cast<__half2*>(out + base);
    out2[0] = y01;
    out2[1] = y23;
}

// ============================================================================
// 2. EXL3 Reconstruct Kernel (for bit-exact parity testing)
// ============================================================================
template <int BITS>
__global__ __launch_bounds__(256)
void reconstruct_mcg_kernel(
    const uint16_t* __restrict__ trellis,
    __half* __restrict__ out,
    int K,
    int N)
{
    constexpr int kWordsPerTile = BITS * 8;
    const int lane_id = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int kb = blockIdx.y;
    const int nb = blockIdx.x * 8 + warp_id;
    const int tiles_n = N >> 4;
    if (nb >= tiles_n) return;

    const uint32_t* tile_ptr = reinterpret_cast<const uint32_t*>(
        trellis + (static_cast<size_t>(kb) * tiles_n + nb) * (16 * BITS));

    __half2 f00, f01, f10, f11;
    dq8_mcg_tile<BITS>(tile_ptr, lane_id, f00, f01, f10, f11);

    const int r0 = kb * 16 + ((lane_id & 3) << 1);
    const int c0 = nb * 16 + (lane_id >> 2);

    out[static_cast<size_t>(r0 + 0) * N + c0]     = __low2half(f00);
    out[static_cast<size_t>(r0 + 1) * N + c0]     = __high2half(f00);
    out[static_cast<size_t>(r0 + 8) * N + c0]     = __low2half(f01);
    out[static_cast<size_t>(r0 + 9) * N + c0]     = __high2half(f01);
    out[static_cast<size_t>(r0 + 0) * N + c0 + 8] = __low2half(f10);
    out[static_cast<size_t>(r0 + 1) * N + c0 + 8] = __high2half(f10);
    out[static_cast<size_t>(r0 + 8) * N + c0 + 8] = __low2half(f11);
    out[static_cast<size_t>(r0 + 9) * N + c0 + 8] = __high2half(f11);
    (void)kWordsPerTile;
}

// ============================================================================
// 3. RDNA 4 (gfx1201) Wave32 EXL3 GEMV Kernel
//    - 1 Workgroup = 8 Wave32s (256 threads) = 8 N-tiles = 128 output columns
//      (= 1 exact WHT-128 block, enabling fused output WHT + svh with zero
//      global memory round-trip when K_SPLITS == 1!).
//    - Zero LDS traffic in the inner K loop: pure VGPR trellis decode + FMA.
//    - Supports M in [1..4] per launch (loops over M in registers to reuse
//      decoded weights across speculative MTP tokens!).
// ============================================================================
template <int BITS, int M_BATCH, bool FUSE_OUT_WHT>
__global__ __launch_bounds__(256)
void exl3_gemv_single_split_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M_BATCH, K]
    __half* __restrict__ y_out,         // [M_BATCH, N]
    const __half* __restrict__ svh,     // [N] if FUSE_OUT_WHT
    int K,
    int N)
{
    constexpr int kTileU32 = BITS * 8;
    const int lane_id = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;  // 0..7 -> 8 N-tiles = 128 cols
    const int nb_base = blockIdx.x << 3;
    const int nb = nb_base + warp_id;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;
    if (nb >= tiles_n) return;

    const int r_in_tile = (lane_id & 3) << 1;  // 0, 2, 4, 6
    const int c_in_tile = lane_id >> 2;        // 0..7

    float acc_lo[M_BATCH];
    float acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const uint32_t* tile_ptr = trellis_u32 + static_cast<size_t>(nb) * kTileU32;

    #pragma unroll 2
    for (int kb = 0; kb < tiles_k; ++kb) {
        __half2 f00, f01, f10, f11;
        dq8_mcg_tile<BITS>(tile_ptr, lane_id, f00, f01, f10, f11);
        tile_ptr += k_stride_u32;

        const float w00_0 = __half2float(__low2half(f00));
        const float w00_1 = __half2float(__high2half(f00));
        const float w01_0 = __half2float(__low2half(f01));
        const float w01_1 = __half2float(__high2half(f01));
        const float w10_0 = __half2float(__low2half(f10));
        const float w10_1 = __half2float(__high2half(f10));
        const float w11_0 = __half2float(__low2half(f11));
        const float w11_1 = __half2float(__high2half(f11));

        const int k_base = (kb << 4) + r_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const __half* xm = x_rot + static_cast<size_t>(m) * K + k_base;
            const __half2 x0 = *reinterpret_cast<const __half2*>(xm);
            const __half2 x1 = *reinterpret_cast<const __half2*>(xm + 8);
            const float x0_0 = __half2float(__low2half(x0));
            const float x0_1 = __half2float(__high2half(x0));
            const float x1_0 = __half2float(__low2half(x1));
            const float x1_1 = __half2float(__high2half(x1));

            acc_lo[m] = fmaf(x0_0, w00_0, acc_lo[m]);
            acc_lo[m] = fmaf(x0_1, w00_1, acc_lo[m]);
            acc_lo[m] = fmaf(x1_0, w01_0, acc_lo[m]);
            acc_lo[m] = fmaf(x1_1, w01_1, acc_lo[m]);

            acc_hi[m] = fmaf(x0_0, w10_0, acc_hi[m]);
            acc_hi[m] = fmaf(x0_1, w10_1, acc_hi[m]);
            acc_hi[m] = fmaf(x1_0, w11_0, acc_hi[m]);
            acc_hi[m] = fmaf(x1_1, w11_1, acc_hi[m]);
        }
    }

    // 4-lane reduction across the 16 K rows inside each column group.
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] += __shfl_xor(acc_lo[m], 1, 32);
        acc_lo[m] += __shfl_xor(acc_lo[m], 2, 32);
        acc_hi[m] += __shfl_xor(acc_hi[m], 1, 32);
        acc_hi[m] += __shfl_xor(acc_hi[m], 2, 32);
    }

    if constexpr (!FUSE_OUT_WHT) {
        if ((lane_id & 3) == 0) {
            const int col = nb * 16 + c_in_tile;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                y_out[static_cast<size_t>(m) * N + col]     = __float2half_rn(acc_lo[m]);
                y_out[static_cast<size_t>(m) * N + col + 8] = __float2half_rn(acc_hi[m]);
            }
        }
    } else {
        // Fuse 128-point WHT + svh scaling directly in LDS (zero extra global memory pass).
        __shared__ float s_out[M_BATCH][128];
        if ((lane_id & 3) == 0) {
            const int local_col = warp_id * 16 + c_in_tile;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                s_out[m][local_col]     = acc_lo[m];
                s_out[m][local_col + 8] = acc_hi[m];
            }
        }
        __syncthreads();

        // First M_BATCH warps each perform WHT-128 for one row m (128 elems = 4/lane).
        if (warp_id < M_BATCH) {
            const int m = warp_id;
            const int c4 = lane_id << 2;
            float v0 = s_out[m][c4 + 0];
            float v1 = s_out[m][c4 + 1];
            float v2 = s_out[m][c4 + 2];
            float v3 = s_out[m][c4 + 3];
            wht_128_wave32_f4(v0, v1, v2, v3, lane_id);

            const int global_col = nb_base * 16 + c4;
            const __half2* svh2 = reinterpret_cast<const __half2*>(svh + global_col);
            __half2 y01 = __hmul2(__floats2half2_rn(v0, v1), svh2[0]);
            __half2 y23 = __hmul2(__floats2half2_rn(v2, v3), svh2[1]);
            __half2* dst2 = reinterpret_cast<__half2*>(y_out + static_cast<size_t>(m) * N + global_col);
            dst2[0] = y01;
            dst2[1] = y23;
        }
    }
}

// ============================================================================
// 4. Split-K EXL3 GEMV Kernel (for small N like 512 / 2048 so all 64 CUs stay busy)
// ============================================================================
template <int BITS, int M_BATCH>
__global__ __launch_bounds__(256)
void exl3_gemv_splitk_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M_BATCH, K]
    float* __restrict__ partial_out,    // [M_BATCH, k_splits, N]
    int K,
    int N,
    int k_splits)
{
    constexpr int kTileU32 = BITS * 8;
    const int lane_id = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int nb = (blockIdx.x << 3) + warp_id;
    const int split_id = blockIdx.y;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;
    if (nb >= tiles_n) return;

    const int kb_begin = (tiles_k * split_id) / k_splits;
    const int kb_end   = (tiles_k * (split_id + 1)) / k_splits;

    const int r_in_tile = (lane_id & 3) << 1;
    const int c_in_tile = lane_id >> 2;

    float acc_lo[M_BATCH];
    float acc_hi[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const uint32_t* tile_ptr =
        trellis_u32 + (static_cast<size_t>(kb_begin) * tiles_n + nb) * kTileU32;

    #pragma unroll 2
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        __half2 f00, f01, f10, f11;
        dq8_mcg_tile<BITS>(tile_ptr, lane_id, f00, f01, f10, f11);
        tile_ptr += k_stride_u32;

        const float w00_0 = __half2float(__low2half(f00));
        const float w00_1 = __half2float(__high2half(f00));
        const float w01_0 = __half2float(__low2half(f01));
        const float w01_1 = __half2float(__high2half(f01));
        const float w10_0 = __half2float(__low2half(f10));
        const float w10_1 = __half2float(__high2half(f10));
        const float w11_0 = __half2float(__low2half(f11));
        const float w11_1 = __half2float(__high2half(f11));

        const int k_base = (kb << 4) + r_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const __half* xm = x_rot + static_cast<size_t>(m) * K + k_base;
            const __half2 x0 = *reinterpret_cast<const __half2*>(xm);
            const __half2 x1 = *reinterpret_cast<const __half2*>(xm + 8);
            const float x0_0 = __half2float(__low2half(x0));
            const float x0_1 = __half2float(__high2half(x0));
            const float x1_0 = __half2float(__low2half(x1));
            const float x1_1 = __half2float(__high2half(x1));

            acc_lo[m] = fmaf(x0_0, w00_0, acc_lo[m]);
            acc_lo[m] = fmaf(x0_1, w00_1, acc_lo[m]);
            acc_lo[m] = fmaf(x1_0, w01_0, acc_lo[m]);
            acc_lo[m] = fmaf(x1_1, w01_1, acc_lo[m]);

            acc_hi[m] = fmaf(x0_0, w10_0, acc_hi[m]);
            acc_hi[m] = fmaf(x0_1, w10_1, acc_hi[m]);
            acc_hi[m] = fmaf(x1_0, w11_0, acc_hi[m]);
            acc_hi[m] = fmaf(x1_1, w11_1, acc_hi[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_lo[m] += __shfl_xor(acc_lo[m], 1, 32);
        acc_lo[m] += __shfl_xor(acc_lo[m], 2, 32);
        acc_hi[m] += __shfl_xor(acc_hi[m], 1, 32);
        acc_hi[m] += __shfl_xor(acc_hi[m], 2, 32);
    }

    if ((lane_id & 3) == 0) {
        const int col = nb * 16 + c_in_tile;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float* dst = partial_out + (static_cast<size_t>(m) * k_splits + split_id) * N + col;
            dst[0] = acc_lo[m];
            dst[8] = acc_hi[m];
        }
    }
}

// Reduce split-K partials and optionally fuse WHT-128 + svh scaling.
template <bool FUSE_OUT_WHT>
__global__ __launch_bounds__(256)
void splitk_reduce_wht_kernel(
    const float* __restrict__ partial,  // [M, k_splits, N]
    __half* __restrict__ y_out,         // [M, N]
    const __half* __restrict__ svh,     // [N]
    int M,
    int N,
    int k_splits)
{
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int chunk = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (chunk >= (N >> 7)) return;
    const int m = blockIdx.y;
    if (m >= M) return;

    const int col = (chunk << 7) + (lane_id << 2);
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const float* base = partial + static_cast<size_t>(m) * k_splits * N + col;
    for (int s = 0; s < k_splits; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(base + static_cast<size_t>(s) * N);
        v0 += p.x;
        v1 += p.y;
        v2 += p.z;
        v3 += p.w;
    }

    if constexpr (FUSE_OUT_WHT) {
        wht_128_wave32_f4(v0, v1, v2, v3, lane_id);
        const __half2* svh2 = reinterpret_cast<const __half2*>(svh + col);
        __half2 y01 = __hmul2(__floats2half2_rn(v0, v1), svh2[0]);
        __half2 y23 = __hmul2(__floats2half2_rn(v2, v3), svh2[1]);
        __half2* dst2 = reinterpret_cast<__half2*>(y_out + static_cast<size_t>(m) * N + col);
        dst2[0] = y01;
        dst2[1] = y23;
    } else {
        __half2* dst2 = reinterpret_cast<__half2*>(y_out + static_cast<size_t>(m) * N + col);
        dst2[0] = __floats2half2_rn(v0, v1);
        dst2[1] = __floats2half2_rn(v2, v3);
    }
}

// Heuristic tuned for RX 9070 XT (64 CUs): keep >= 128 workgroups in flight.
inline int choose_k_splits(int K, int N) {
    const int n_blocks = N >> 7;
    if (n_blocks >= 128) return 1;
    int target = 128 / (n_blocks > 0 ? n_blocks : 1);
    int max_k = K >> 6;  // at least 4 K-tiles (64 elems) per split
    int splits = 1;
    while (splits * 2 <= target && splits * 2 <= max_k && splits < 16) {
        splits <<= 1;
    }
    return splits;
}

template <int BITS, int M_BATCH>
void launch_gemv_typed(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_out,
    const __half* d_svh,
    float* d_partial,
    int K,
    int N,
    bool fuse_out_wht,
    hipStream_t stream)
{
    const int n_blocks = N >> 7;
    const int k_splits = (d_partial != nullptr) ? choose_k_splits(K, N) : 1;

    if (k_splits == 1) {
        if (fuse_out_wht) {
            exl3_gemv_single_split_kernel<BITS, M_BATCH, true>
                <<<dim3(n_blocks), dim3(256), 0, stream>>>(
                    d_trellis, d_x_rot, d_y_out, d_svh, K, N);
        } else {
            exl3_gemv_single_split_kernel<BITS, M_BATCH, false>
                <<<dim3(n_blocks), dim3(256), 0, stream>>>(
                    d_trellis, d_x_rot, d_y_out, nullptr, K, N);
        }
    } else {
        exl3_gemv_splitk_kernel<BITS, M_BATCH>
            <<<dim3(n_blocks, k_splits), dim3(256), 0, stream>>>(
                d_trellis, d_x_rot, d_partial, K, N, k_splits);
        const int reduce_blocks_x = (n_blocks + 7) >> 3;
        if (fuse_out_wht) {
            splitk_reduce_wht_kernel<true>
                <<<dim3(reduce_blocks_x, M_BATCH), dim3(256), 0, stream>>>(
                    d_partial, d_y_out, d_svh, M_BATCH, N, k_splits);
        } else {
            splitk_reduce_wht_kernel<false>
                <<<dim3(reduce_blocks_x, M_BATCH), dim3(256), 0, stream>>>(
                    d_partial, d_y_out, nullptr, M_BATCH, N, k_splits);
        }
    }
    HIP_CHECK(hipGetLastError());
}

template <int BITS>
void dispatch_m(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_out,
    const __half* d_svh,
    float* d_partial,
    int M, int K, int N,
    bool fuse_out_wht,
    hipStream_t stream)
{
    switch (M) {
        case 1: launch_gemv_typed<BITS, 1>(d_trellis, d_x_rot, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        case 2: launch_gemv_typed<BITS, 2>(d_trellis, d_x_rot, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        case 3: launch_gemv_typed<BITS, 3>(d_trellis, d_x_rot, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        case 4: launch_gemv_typed<BITS, 4>(d_trellis, d_x_rot, d_y_out, d_svh, d_partial, K, N, fuse_out_wht, stream); break;
        default:
            throw std::invalid_argument("exl3_gemv_raw: M must be in [1..4] for Phase 1 GEMV");
    }
}

}  // namespace

void exl3_reconstruct_mcg(
    const uint16_t* d_trellis,
    __half* d_out,
    int K,
    int N,
    int bpw,
    hipStream_t stream)
{
    if ((K & 15) != 0 || (N & 15) != 0) {
        throw std::invalid_argument("exl3_reconstruct_mcg: K and N must be multiples of 16");
    }
    dim3 grid(((N >> 4) + 7) >> 3, K >> 4);
    dim3 block(256);
    switch (bpw) {
        case 2: reconstruct_mcg_kernel<2><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
        case 3: reconstruct_mcg_kernel<3><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
        case 4: reconstruct_mcg_kernel<4><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
        case 6: reconstruct_mcg_kernel<6><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
        case 8: reconstruct_mcg_kernel<8><<<grid, block, 0, stream>>>(d_trellis, d_out, K, N); break;
        default: throw std::invalid_argument("Unsupported EXL3 bpw");
    }
    HIP_CHECK(hipGetLastError());
}

void wht_128_fp16(
    const __half* d_in,
    __half* d_out,
    const __half* d_pre_scale,
    const __half* d_post_scale,
    int M,
    int D,
    hipStream_t stream)
{
    if ((D & 127) != 0) {
        throw std::invalid_argument("wht_128_fp16: D must be a multiple of 128");
    }
    const int chunks = D >> 7;
    dim3 grid((chunks + 7) >> 3, M);
    dim3 block(256);
    if (d_pre_scale && d_post_scale) {
        wht_128_kernel<true, true><<<grid, block, 0, stream>>>(d_in, d_out, d_pre_scale, d_post_scale, M, D);
    } else if (d_pre_scale) {
        wht_128_kernel<true, false><<<grid, block, 0, stream>>>(d_in, d_out, d_pre_scale, nullptr, M, D);
    } else if (d_post_scale) {
        wht_128_kernel<false, true><<<grid, block, 0, stream>>>(d_in, d_out, nullptr, d_post_scale, M, D);
    } else {
        wht_128_kernel<false, false><<<grid, block, 0, stream>>>(d_in, d_out, nullptr, nullptr, M, D);
    }
    HIP_CHECK(hipGetLastError());
}

void exl3_gemv_raw(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    const __half* d_svh,
    float* d_partial,
    int M,
    int K,
    int N,
    int bpw,
    bool fuse_out_wht,
    hipStream_t stream)
{
    if ((K & 127) != 0 || (N & 127) != 0) {
        throw std::invalid_argument("exl3_gemv_raw: K and N must be multiples of 128");
    }
    switch (bpw) {
        case 2: dispatch_m<2>(d_trellis, d_x_rot, d_y_rot, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
        case 3: dispatch_m<3>(d_trellis, d_x_rot, d_y_rot, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
        case 4: dispatch_m<4>(d_trellis, d_x_rot, d_y_rot, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
        case 6: dispatch_m<6>(d_trellis, d_x_rot, d_y_rot, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
        case 8: dispatch_m<8>(d_trellis, d_x_rot, d_y_rot, d_svh, d_partial, M, K, N, fuse_out_wht, stream); break;
        default: throw std::invalid_argument("Unsupported EXL3 bpw");
    }
}

void exl3_gemv_forward(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y,
    __half* d_x_rot,
    float* d_partial,
    int M,
    hipStream_t stream)
{
    wht_128_fp16(d_x, d_x_rot, w.suh, nullptr, M, w.K, stream);
    exl3_gemv_raw(w.trellis, d_x_rot, d_y, w.svh, d_partial, M, w.K, w.N, w.bpw, true, stream);
}

}  // namespace qwen4
