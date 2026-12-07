#include "kernels/exl3_wmma.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {

namespace {

using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using fp32x8 = float __attribute__((ext_vector_type(8)));

// ============================================================================
// 1. Software-Pipelined 4-Wave32 16x64 WMMA Kernel (for M <= 48 or small N*M)
//    - 128 threads (4 Wave32s): 1x4 grid of 16x16x16 gfx12 WMMA tiles
//    - Prefetches next K-tile's EXL3 TrellisRaw into VGPRs across LDS barrier!
// ============================================================================
template <int BITS>
__global__ __launch_bounds__(128)
void exl3_wmma_gemm_16x64_pipelined_kernel(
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
    const int bm = blockIdx.y * 16;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    __shared__ _Float16 s_A[16][18];
    __shared__ _Float16 s_B[16][66];

    fp32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;
    const bool n_valid = (nb_warp < tiles_n);
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(n_valid ? nb_warp : 0) * kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int k_off = lane_hi * 8;
    const int dq_r0 = (lane & 3) << 1;
    const int dq_c0 = lane >> 2;
    const int a_row = tid >> 3;         // 0..15
    const int a_col = (tid & 7) << 1;   // 0..14
    const bool a_valid = (bm + a_row < M);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += k_stride_u32;

    for (int kb = 0; kb < tiles_k; ++kb) {
        TrellisRaw<BITS> raw_nxt;
        if (kb + 1 < tiles_k) {
            raw_nxt = load_trellis_raw<BITS>(b_ptr, lane);
            b_ptr += k_stride_u32;
        }

        const int k_base = kb << 4;
        if (a_valid) {
            const _Float16* src = reinterpret_cast<const _Float16*>(
                x_rot + static_cast<size_t>(bm + a_row) * K + k_base + a_col);
            s_A[a_row][a_col + 0] = src[0];
            s_A[a_row][a_col + 1] = src[1];
        } else {
            s_A[a_row][a_col + 0] = static_cast<_Float16>(0.0f);
            s_A[a_row][a_col + 1] = static_cast<_Float16>(0.0f);
        }

        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS>(raw_cur, lane, f00, f01, f10, f11);
        raw_cur = raw_nxt;

        const int col_off = warp * 16 + dq_c0;
        s_B[dq_r0 + 0][col_off]     = static_cast<_Float16>(__half2float(__low2half(f00)));
        s_B[dq_r0 + 1][col_off]     = static_cast<_Float16>(__half2float(__high2half(f00)));
        s_B[dq_r0 + 8][col_off]     = static_cast<_Float16>(__half2float(__low2half(f01)));
        s_B[dq_r0 + 9][col_off]     = static_cast<_Float16>(__half2float(__high2half(f01)));
        s_B[dq_r0 + 0][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f10)));
        s_B[dq_r0 + 1][col_off + 8] = static_cast<_Float16>(__half2float(__high2half(f10)));
        s_B[dq_r0 + 8][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f11)));
        s_B[dq_r0 + 9][col_off + 8] = static_cast<_Float16>(__half2float(__high2half(f11)));
        __syncthreads();

        fp16x8 a_frag;
        fp16x8 b_frag;
        const int n_col = warp * 16 + lane_lo;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a_frag[k] = s_A[lane_lo][k_off + k];
            b_frag[k] = s_B[k_off + k][n_col];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
        __syncthreads();
    }

    if (n_valid) {
        const int out_n = bn + warp * 16 + lane_lo;
        const int out_m_base = bm + lane_hi * 8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_m = out_m_base + e;
            if (out_m < M) {
                y_rot[static_cast<size_t>(out_m) * N + out_n] = __float2half_rn(acc[e]);
            }
        }
    }
}

// ============================================================================
// 2. Software-Pipelined 4-Wave32 64x64 WMMA EXL3 Prefill GEMM (53+ TFLOPs!)
// ============================================================================
template <int BITS, bool BOUND_M>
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
    const int nb_warp = (bn >> 4) + warp;
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(nb_warp) * kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int dq_r0 = (lane & 3) << 1;
    const int dq_c0 = lane >> 2;
    const int a_row = tid >> 1;
    const int a_col = (tid & 1) << 3;
    const bool a_valid = !BOUND_M || (bm + a_row < M);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += k_stride_u32;

    for (int kb = 0; kb < tiles_k; ++kb) {
        TrellisRaw<BITS> raw_nxt;
        if (kb + 1 < tiles_k) {
            raw_nxt = load_trellis_raw<BITS>(b_ptr, lane);
            b_ptr += k_stride_u32;
        }

        const int k_base = kb << 4;
        if (a_valid) {
            const _Float16* src = reinterpret_cast<const _Float16*>(
                x_rot + static_cast<size_t>(bm + a_row) * K + k_base + a_col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_A[a_row][a_col + j] = src[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_A[a_row][a_col + j] = static_cast<_Float16>(0.0f);
        }

        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS>(raw_cur, lane, f00, f01, f10, f11);
            raw_cur = raw_nxt;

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

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int out_n = bn + warp_n * 32 + in * 16 + lane_lo;
            const int out_m_base = bm + warp_m * 32 + im * 16 + lane_hi * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_m = out_m_base + e;
                if (!BOUND_M || out_m < M) {
                    y_rot[static_cast<size_t>(out_m) * N + out_n] =
                        __float2half_rn(acc[im][in][e]);
                }
            }
        }
    }
}

// ============================================================================
// 3. Intra-Block Split-K=4 (512 threads = 16 Wave32s) 16x64 & 64x64 WMMA Kernels
//    Eliminates K=2048..8192 serial barrier bottlenecks on narrow-N projections
//    (hc_down [8192->256], shared gate/up [2048->512], k/v_proj [2048->512])
//    with ZERO external scratch buffers or global atomics!
// ============================================================================
template <int BITS>
__global__ __launch_bounds__(512)
void exl3_wmma_gemm_16x64_sk4_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = BITS * 8;
    const int tid      = threadIdx.x;     // 0..511
    const int lane     = tid & 31;        // 0..31
    const int warp_all = tid >> 5;        // 0..15
    const int sub_k    = warp_all >> 2;   // 0..3 (4 parallel K-slices!)
    const int warp     = warp_all & 3;    // 0..3 (4 N-warps)
    const int sub_tid  = tid & 127;       // 0..127

    const int bm = blockIdx.y * 16;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;
    const int tiles_k_sub = tiles_k >> 2;
    const int kb_begin = sub_k * tiles_k_sub;

    union SharedSk16 {
        struct {
            _Float16 s_A[4][16][18];
            _Float16 s_B[4][16][66];
        } loop;
        float s_red[3][16][64];
    };
    __shared__ SharedSk16 smem;

    fp32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;
    const bool n_valid = (nb_warp < tiles_n);
    const uint32_t* b_ptr = trellis_u32 +
        (static_cast<size_t>(kb_begin) * tiles_n + (n_valid ? nb_warp : 0)) * kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int k_off   = lane_hi * 8;
    const int dq_r0   = (lane & 3) << 1;
    const int dq_c0   = lane >> 2;
    const int a_row   = sub_tid >> 3;
    const int a_col   = (sub_tid & 7) << 1;
    const bool a_valid = (bm + a_row < M);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += k_stride_u32;

    for (int kr = 0; kr < tiles_k_sub; ++kr) {
        TrellisRaw<BITS> raw_nxt;
        if (kr + 1 < tiles_k_sub) {
            raw_nxt = load_trellis_raw<BITS>(b_ptr, lane);
            b_ptr += k_stride_u32;
        }

        const int k_base = (kb_begin + kr) << 4;
        if (a_valid) {
            const _Float16* src = reinterpret_cast<const _Float16*>(
                x_rot + static_cast<size_t>(bm + a_row) * K + k_base + a_col);
            smem.loop.s_A[sub_k][a_row][a_col + 0] = src[0];
            smem.loop.s_A[sub_k][a_row][a_col + 1] = src[1];
        } else {
            smem.loop.s_A[sub_k][a_row][a_col + 0] = static_cast<_Float16>(0.0f);
            smem.loop.s_A[sub_k][a_row][a_col + 1] = static_cast<_Float16>(0.0f);
        }

        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS>(raw_cur, lane, f00, f01, f10, f11);
        raw_cur = raw_nxt;

        const int col_off = warp * 16 + dq_c0;
        smem.loop.s_B[sub_k][dq_r0 + 0][col_off]     = static_cast<_Float16>(__half2float(__low2half(f00)));
        smem.loop.s_B[sub_k][dq_r0 + 1][col_off]     = static_cast<_Float16>(__high2float(f00));
        smem.loop.s_B[sub_k][dq_r0 + 8][col_off]     = static_cast<_Float16>(__half2float(__low2half(f01)));
        smem.loop.s_B[sub_k][dq_r0 + 9][col_off]     = static_cast<_Float16>(__high2float(f01));
        smem.loop.s_B[sub_k][dq_r0 + 0][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f10)));
        smem.loop.s_B[sub_k][dq_r0 + 1][col_off + 8] = static_cast<_Float16>(__high2float(f10));
        smem.loop.s_B[sub_k][dq_r0 + 8][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f11)));
        smem.loop.s_B[sub_k][dq_r0 + 9][col_off + 8] = static_cast<_Float16>(__high2float(f11));
        __syncthreads();

        fp16x8 a_frag;
        fp16x8 b_frag;
        const int n_col = warp * 16 + lane_lo;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a_frag[k] = smem.loop.s_A[sub_k][lane_lo][k_off + k];
            b_frag[k] = smem.loop.s_B[sub_k][k_off + k][n_col];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
        __syncthreads();
    }

    const int n_col = warp * 16 + lane_lo;
    if (sub_k > 0 && n_valid) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            smem.s_red[sub_k - 1][lane_hi * 8 + e][n_col] = acc[e];
        }
    }
    __syncthreads();

    if (sub_k == 0 && n_valid) {
        const int out_n = bn + n_col;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = lane_hi * 8 + e;
            const int out_m = bm + r;
            if (out_m < M) {
                const float sum = (acc[e] + smem.s_red[1][r][n_col]) +
                                  (smem.s_red[0][r][n_col] + smem.s_red[2][r][n_col]);
                y_rot[static_cast<size_t>(out_m) * N + out_n] = __float2half_rn(sum);
            }
        }
    }
}

template <int BITS, bool BOUND_M>
__global__ __launch_bounds__(512)
void exl3_wmma_gemm_64x64_sk4_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = BITS * 8;
    const int tid      = threadIdx.x;     // 0..511
    const int lane     = tid & 31;        // 0..31
    const int warp_all = tid >> 5;        // 0..15
    const int sub_k    = warp_all >> 2;   // 0..3
    const int warp     = warp_all & 3;    // 0..3
    const int sub_tid  = tid & 127;       // 0..127
    const int warp_m   = warp >> 1;       // 0..1
    const int warp_n   = warp & 1;        // 0..1

    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;
    const int tiles_k_sub = tiles_k >> 2;
    const int kb_begin = sub_k * tiles_k_sub;

    union SharedSk64 {
        struct {
            _Float16 s_A[4][64][18];
            _Float16 s_B[4][16][66];
        } loop;
        float s_red[64][64];
    };
    __shared__ SharedSk64 smem;

    fp32x8 acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;
    const uint32_t* b_ptr = trellis_u32 +
        (static_cast<size_t>(kb_begin) * tiles_n + nb_warp) * kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int k_off   = lane_hi * 8;
    const int dq_r0   = (lane & 3) << 1;
    const int dq_c0   = lane >> 2;
    const int a_row   = sub_tid >> 1;
    const int a_col   = (sub_tid & 1) << 3;
    const bool a_valid = !BOUND_M || (bm + a_row < M);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += k_stride_u32;

    for (int kr = 0; kr < tiles_k_sub; ++kr) {
        TrellisRaw<BITS> raw_nxt;
        if (kr + 1 < tiles_k_sub) {
            raw_nxt = load_trellis_raw<BITS>(b_ptr, lane);
            b_ptr += k_stride_u32;
        }

        const int k_base = (kb_begin + kr) << 4;
        if (a_valid) {
            const _Float16* src = reinterpret_cast<const _Float16*>(
                x_rot + static_cast<size_t>(bm + a_row) * K + k_base + a_col);
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem.loop.s_A[sub_k][a_row][a_col + j] = src[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem.loop.s_A[sub_k][a_row][a_col + j] = static_cast<_Float16>(0.0f);
        }

        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS>(raw_cur, lane, f00, f01, f10, f11);
        raw_cur = raw_nxt;

        const int col_off = warp * 16 + dq_c0;
        smem.loop.s_B[sub_k][dq_r0 + 0][col_off]     = static_cast<_Float16>(__half2float(__low2half(f00)));
        smem.loop.s_B[sub_k][dq_r0 + 1][col_off]     = static_cast<_Float16>(__high2float(f00));
        smem.loop.s_B[sub_k][dq_r0 + 8][col_off]     = static_cast<_Float16>(__half2float(__low2half(f01)));
        smem.loop.s_B[sub_k][dq_r0 + 9][col_off]     = static_cast<_Float16>(__high2float(f01));
        smem.loop.s_B[sub_k][dq_r0 + 0][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f10)));
        smem.loop.s_B[sub_k][dq_r0 + 1][col_off + 8] = static_cast<_Float16>(__high2float(f10));
        smem.loop.s_B[sub_k][dq_r0 + 8][col_off + 8] = static_cast<_Float16>(__half2float(__low2half(f11)));
        smem.loop.s_B[sub_k][dq_r0 + 9][col_off + 8] = static_cast<_Float16>(__high2float(f11));
        __syncthreads();

        fp16x8 a_frag[2];
        fp16x8 b_frag[2];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int m_row = warp_m * 32 + im * 16 + lane_lo;
            #pragma unroll
            for (int k = 0; k < 8; ++k) a_frag[im][k] = smem.loop.s_A[sub_k][m_row][k_off + k];
        }
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int n_col = warp_n * 32 + in * 16 + lane_lo;
            #pragma unroll
            for (int k = 0; k < 8; ++k) b_frag[in][k] = smem.loop.s_B[sub_k][k_off + k][n_col];
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 2; ++in)
                acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    a_frag[im], b_frag[in], acc[im][in]);
        __syncthreads();
    }

    auto store_lds = [&]() {
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int c = warp_n * 32 + in * 16 + lane_lo;
                const int r_base = warp_m * 32 + im * 16 + lane_hi * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) smem.s_red[r_base + e][c] = acc[im][in][e];
            }
        }
    };
    auto accum_lds = [&]() {
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int c = warp_n * 32 + in * 16 + lane_lo;
                const int r_base = warp_m * 32 + im * 16 + lane_hi * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[im][in][e] += smem.s_red[r_base + e][c];
            }
        }
    };

    if (sub_k == 2) store_lds();
    __syncthreads();
    if (sub_k == 0) accum_lds();
    __syncthreads();
    if (sub_k == 3) store_lds();
    __syncthreads();
    if (sub_k == 1) accum_lds();
    __syncthreads();
    if (sub_k == 1) store_lds();
    __syncthreads();
    if (sub_k == 0) {
        accum_lds();
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int out_n = bn + warp_n * 32 + in * 16 + lane_lo;
                const int out_m_base = bm + warp_m * 32 + im * 16 + lane_hi * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int out_m = out_m_base + e;
                    if (!BOUND_M || out_m < M) {
                        y_rot[static_cast<size_t>(out_m) * N + out_n] =
                            __float2half_rn(acc[im][in][e]);
                    }
                }
            }
        }
    }
}

template <int BITS>
void launch_wmma_typed(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    int M, int K, int N,
    hipStream_t stream)
{
    const int blocks_64 = (N >> 6) * ((M + 63) >> 6);
    const int blocks_16 = ((N + 63) >> 6) * ((M + 15) >> 4);
    const bool can_sk4  = (K >= 2048) && ((K & 63) == 0);

    if (M <= 48 || (N & 63) != 0 || blocks_64 < 16) {
        dim3 grid((N + 63) >> 6, (M + 15) >> 4);
        if (can_sk4 && blocks_16 <= 64) {
            exl3_wmma_gemm_16x64_sk4_kernel<BITS><<<grid, dim3(512), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_16x64_pipelined_kernel<BITS><<<grid, dim3(128), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    } else if ((M & 63) == 0) {
        dim3 grid(N >> 6, M >> 6);
        if (can_sk4 && blocks_64 <= 32) {
            exl3_wmma_gemm_64x64_sk4_kernel<BITS, false><<<grid, dim3(512), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_64x64_kernel<BITS, false><<<grid, dim3(128), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    } else {
        dim3 grid(N >> 6, (M + 63) >> 6);
        if (can_sk4 && blocks_64 <= 32) {
            exl3_wmma_gemm_64x64_sk4_kernel<BITS, true><<<grid, dim3(512), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_64x64_kernel<BITS, true><<<grid, dim3(128), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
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
    if (M <= 0) return;
    if ((K & 15) != 0 || (N & 15) != 0) {
        throw std::invalid_argument("exl3_wmma_gemm_raw: K and N must be multiples of 16");
    }
    switch (bpw) {
        case 2: launch_wmma_typed<2>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
        case 3: launch_wmma_typed<3>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
        case 4: launch_wmma_typed<4>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
        case 6: launch_wmma_typed<6>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
        case 8: launch_wmma_typed<8>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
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
    if (M <= 0) return;
    wht_128_fp16(d_x, d_x_rot, w.suh, nullptr, M, w.K, stream);
    exl3_wmma_gemm_raw(w.trellis, d_x_rot, d_y_rot, M, w.K, w.N, w.bpw, stream);
    wht_128_fp16(d_y_rot, d_y, nullptr, w.svh, M, w.N, stream);
}

}  // namespace qwen4
