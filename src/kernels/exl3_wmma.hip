#include "kernels/exl3_wmma.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {

namespace {

using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using fp32x8 = float __attribute__((ext_vector_type(8)));

// ============================================================================
// RDNA 4 (gfx1201) Native WMMA EXL3 Prefill GEMM
//   - Workgroup: 128 threads (4 Wave32s, arranged 2x2 over a 64x64 output tile)
//   - Each Wave32 computes a 32x32 output tile = 2x2 grid of 16x16x16 WMMA tiles
//     using __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12!
//   - Per K=16 step:
//       * All 4 waves cooperatively load A[64, 16] into LDS (s_A[64][18] padded)
//       * All 4 waves dequantize 4 EXL3 16x16 tiles (1 tile/wave!) into LDS (s_B[16][66] padded)
//       * Each wave issues 4 native gfx12 WMMA instructions (16x16x16 FP16 -> FP32)
// ============================================================================
template <int BITS>
__global__ __launch_bounds__(128)
void exl3_wmma_gemm_64x64_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = BITS * 8;
    const int tid = threadIdx.x;        // 0..127
    const int lane = tid & 31;          // 0..31
    const int warp = tid >> 5;          // 0..3
    const int warp_m = warp >> 1;       // 0..1 (each covers 32 rows)
    const int warp_n = warp & 1;        // 0..1 (each covers 32 cols)

    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    // Padded LDS tiles (zero bank conflicts):
    //   s_A: [64 rows][16+2 cols] of _Float16 (~2.3 KiB)
    //   s_B: [16 rows][64+2 cols] of _Float16 (~2.1 KiB)
    __shared__ _Float16 s_A[64][18];
    __shared__ _Float16 s_B[16][66];

    fp32x8 acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;  // each of the 4 warps dequants 1 of the 4 N-tiles!
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(nb_warp) * kTileU32;

    const int lane_lo = lane & 15;       // 0..15
    const int lane_hi = lane >> 4;       // 0..1 (k_half: 0 -> k=0..7, 1 -> k=8..15)
    const int dq_r0 = (lane & 3) << 1;
    const int dq_c0 = lane >> 2;

    for (int kb = 0; kb < tiles_k; ++kb) {
        const int k_base = kb << 4;

        // 1. Cooperative load of A[bm..bm+63, k_base..k_base+15] into s_A (8 elems/thread)
        {
            const int row = tid >> 1;          // 0..63
            const int col = (tid & 1) << 3;    // 0 or 8
            const _Float16* src = reinterpret_cast<const _Float16*>(
                x_rot + static_cast<size_t>(bm + row) * K + k_base + col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_A[row][col + j] = src[j];
        }

        // 2. Cooperative EXL3 dequant of 4 16x16 tiles (B[k_base..k_base+15, bn..bn+63]) into s_B
        {
            __half2 f00, f01, f10, f11;
            dq8_mcg_tile<BITS>(b_ptr, lane, f00, f01, f10, f11);
            b_ptr += k_stride_u32;

            const int col_off = warp * 16 + dq_c0;
            s_B[dq_r0 + 0][col_off]     = static_cast<_Float16>(__half2float(__low2half(f00)));
            s_B[dq_r0 + 1][col_off]     = static_cast<_Float16>(__half2float(__high2half(f00)));
            s_B[dq_r0 + 8][col_off]     = static_cast<_Float16>(__half2float(__low2half(f01)));
            s_B[dq_r0 + 9][col_off]     = static_cast<_Float16>(__half2float(__high2half(f01)));
            s_B[dq_r0 + 0][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f10)));
            s_B[dq_r0 + 1][col_off + 8] = static_cast<_Float16>(__half2float(__high2half(f10)));
            s_B[dq_r0 + 8][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f11)));
            s_B[dq_r0 + 9][col_off + 8] = static_cast<_Float16>(__half2float(__high2half(f11)));
        }
        __syncthreads();

        // 3. Load gfx12 WMMA fragments (fp16x8 per lane) and issue 2x2 = 4 WMMAs per wave
        fp16x8 a_frag[2];
        fp16x8 b_frag[2];
        const int k_off = lane_hi * 8;

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int m_row = warp_m * 32 + im * 16 + lane_lo;
            #pragma unroll
            for (int k = 0; k < 8; ++k) a_frag[im][k] = s_A[m_row][k_off + k];
        }
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int n_col = warp_n * 32 + in * 16 + lane_lo;
            #pragma unroll
            for (int k = 0; k < 8; ++k) b_frag[in][k] = s_B[k_off + k][n_col];
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    a_frag[im], b_frag[in], acc[im][in]);
            }
        }
        __syncthreads();
    }

    // Store C tiles: gfx12 WMMA output layout for lane in [0..31]:
    //   n = lane & 15, m = (lane >> 4) * 8 + elem_idx (elem_idx in 0..7)
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int out_n = bn + warp_n * 32 + in * 16 + lane_lo;
            const int out_m_base = bm + warp_m * 32 + im * 16 + lane_hi * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                y_rot[static_cast<size_t>(out_m_base + e) * N + out_n] =
                    __float2half_rn(acc[im][in][e]);
            }
        }
    }
}

}  // namespace

void exl3_wmma_gemm_raw(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    int M,
    int K,
    int N,
    int bpw,
    hipStream_t stream)
{
    if ((M & 63) != 0 || (K & 127) != 0 || (N & 63) != 0) {
        throw std::invalid_argument("exl3_wmma_gemm_raw: M and N must be multiples of 64, K multiple of 128");
    }
    dim3 grid(N >> 6, M >> 6);
    dim3 block(128);
    switch (bpw) {
        case 2: exl3_wmma_gemm_64x64_kernel<2><<<grid, block, 0, stream>>>(d_trellis, d_x_rot, d_y_rot, M, K, N); break;
        case 3: exl3_wmma_gemm_64x64_kernel<3><<<grid, block, 0, stream>>>(d_trellis, d_x_rot, d_y_rot, M, K, N); break;
        case 4: exl3_wmma_gemm_64x64_kernel<4><<<grid, block, 0, stream>>>(d_trellis, d_x_rot, d_y_rot, M, K, N); break;
        case 6: exl3_wmma_gemm_64x64_kernel<6><<<grid, block, 0, stream>>>(d_trellis, d_x_rot, d_y_rot, M, K, N); break;
        case 8: exl3_wmma_gemm_64x64_kernel<8><<<grid, block, 0, stream>>>(d_trellis, d_x_rot, d_y_rot, M, K, N); break;
        default: throw std::invalid_argument("exl3_wmma_gemm_raw: unsupported bpw");
    }
    HIP_CHECK(hipGetLastError());
}

void exl3_wmma_forward(
    const Exl3LinearGpu& w,
    const __half* d_x,
    __half* d_y,
    __half* d_x_rot,
    __half* d_y_rot,
    int M,
    hipStream_t stream)
{
    wht_128_fp16(d_x, d_x_rot, w.suh, nullptr, M, w.K, stream);
    exl3_wmma_gemm_raw(w.trellis, d_x_rot, d_y_rot, M, w.K, w.N, w.bpw, stream);
    wht_128_fp16(d_y_rot, d_y, nullptr, w.svh, M, w.N, stream);
}

}  // namespace qwen4
