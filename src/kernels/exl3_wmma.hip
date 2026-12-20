#include "kernels/exl3_wmma.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {

namespace {

using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using fp32x8 = float __attribute__((ext_vector_type(8)));

// LDS-only workgroup barrier on gfx1201: eliminates global_inv L1D flushes inside WMMA K-loops
// and keeps prefetched global_load_b32/b64/b128 instructions in flight across the barrier.
__device__ __forceinline__ void wmma_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile(
        "s_wait_dscnt 0\n\t"
        "s_barrier_signal -1\n\t"
        "s_barrier_wait -1"
        ::: "memory");
#else
    __syncthreads();
#endif
}

// Store 8 decoded EXL3 weights (4 __half2 pairs) into column-major s_B[64][12] (uint32_t stride 12 = 48B).
// Each __half2 is already packed along K, so this emits 4x 32-bit ds_store_b32 with zero fp16<->fp32 casts!
__device__ __forceinline__ void store_b_tile_colmajor(
    uint32_t s_B[64][12],
    int col_off,
    int r_pair,
    __half2 f00, __half2 f01, __half2 f10, __half2 f11)
{
    s_B[col_off    ][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f00);
    s_B[col_off    ][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f01);
    s_B[col_off + 8][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f10);
    s_B[col_off + 8][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f11);
}

// ============================================================================
// 1. Double-Buffered 4-Wave32 16x64 WMMA Kernel (for M <= 48 or small N*M)
//    - 128 threads (4 Wave32s): 1x4 grid of 16x16x16 gfx12 WMMA tiles
//    - Double-buffered LDS (1 barrier/K-tile) + column-major s_B + 128-bit ds_load_b128!
// ============================================================================
template <int BITS, int CB>
__global__ __launch_bounds__(128)
void exl3_wmma_gemm_16x64_pipelined_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid = threadIdx.x;        // 0..127
    const int lane = tid & 31;          // 0..31
    const int warp = tid >> 5;          // 0..3
    const int bm = blockIdx.y * 16;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    __shared__ uint32_t s_A[2][16][12]; // 16 rows x 12 u32 (stride 48B -> 16B aligned at u32=0,4)
    __shared__ uint32_t s_B[2][64][12]; // 64 cols x 12 u32 (column-major -> 4x ds_store_b32, 1x ds_load_b128!)

    fp32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + warp;
    const bool n_valid = (nb_warp < tiles_n);
    const uint32_t* b_ptr = trellis_u32 + static_cast<size_t>(n_valid ? nb_warp : 0) * kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int r_pair  = lane & 3;
    const int col_off = warp * 16 + (lane >> 2);
    const int n_col   = warp * 16 + lane_lo;
    const int a_row   = tid >> 3;       // 0..15
    const int a_u32   = tid & 7;        // 0..7 (each u32 = 2 halfs)
    const bool a_valid = (bm + a_row < M);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += k_stride_u32;

    if (tiles_k > 0) {
        // Prologue: stage kb = 0 into buf 0
        s_A[0][a_row][a_u32] = a_valid
            ? reinterpret_cast<const uint32_t*>(x_rot + static_cast<size_t>(bm + a_row) * K)[a_u32]
            : 0u;
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
            store_b_tile_colmajor(s_B[0], col_off, r_pair, f00, f01, f10, f11);
        }
        wmma_lds_barrier();

        for (int kb = 0; kb < tiles_k; ++kb) {
            const int buf = kb & 1;
            const int nxt = buf ^ 1;
            if (kb + 1 < tiles_k) {
                raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
                b_ptr += k_stride_u32;
            }

            const uint4 av = *reinterpret_cast<const uint4*>(&s_A[buf][lane_lo][lane_hi * 4]);
            const uint4 bv = *reinterpret_cast<const uint4*>(&s_B[buf][n_col  ][lane_hi * 4]);
            const fp16x8 a_frag = *reinterpret_cast<const fp16x8*>(&av);
            const fp16x8 b_frag = *reinterpret_cast<const fp16x8*>(&bv);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);

            if (kb + 1 < tiles_k) {
                const int k_base = (kb + 1) << 4;
                s_A[nxt][a_row][a_u32] = a_valid
                    ? reinterpret_cast<const uint32_t*>(x_rot + static_cast<size_t>(bm + a_row) * K + k_base)[a_u32]
                    : 0u;
                __half2 f00, f01, f10, f11;
                decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
                store_b_tile_colmajor(s_B[nxt], col_off, r_pair, f00, f01, f10, f11);
                wmma_lds_barrier();
            }
        }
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
// 2. Double-Buffered 4-Wave32 64x64 WMMA EXL3 Prefill GEMM
//    - 1 wmma_lds_barrier() per K-tile (zero global_inv L1D flushes!)
//    - 128-bit global_load_b128 -> ds_store_b128 for s_A, 4x ds_store_b32 for s_B,
//      and 128-bit ds_load_b128 for both a_frag and b_frag!
// ============================================================================
template <int BITS, int CB, bool BOUND_M>
__global__ __launch_bounds__(128)
void exl3_wmma_gemm_64x64_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid = threadIdx.x;        // 0..127
    const int lane = tid & 31;          // 0..31
    const int warp = tid >> 5;          // 0..3
    const int warp_m = warp >> 1;       // 0..1 (each covers 32 rows)
    const int warp_n = warp & 1;        // 0..1 (each covers 32 cols)

    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    __shared__ uint4    s_A[2][64][3];  // 64 rows x 48B (16B aligned for sub=0,1; 0-conflict 8-lane bank stride!)
    __shared__ uint32_t s_B[2][64][12]; // 64 cols x 48B (column-major)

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
    const int r_pair  = lane & 3;
    const int col_off = warp * 16 + (lane >> 2);
    const int a_row   = tid >> 1;       // 0..63
    const int a_sub   = tid & 1;        // 0 or 1 (8 halfs = 16B = uint4)
    const bool a_valid = !BOUND_M || (bm + a_row < M);
    const __half* a_row_ptr = x_rot + static_cast<size_t>(bm + a_row) * K + (a_sub << 3);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += k_stride_u32;

    if (tiles_k > 0) {
        // Prologue: stage kb = 0 into buf 0
        s_A[0][a_row][a_sub] = a_valid
            ? *reinterpret_cast<const uint4*>(a_row_ptr)
            : make_uint4(0u, 0u, 0u, 0u);
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
            store_b_tile_colmajor(s_B[0], col_off, r_pair, f00, f01, f10, f11);
        }
        wmma_lds_barrier();

        for (int kb = 0; kb < tiles_k; ++kb) {
            const int buf = kb & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (kb + 1 < tiles_k);

            // Issue global loads for kb + 1 BEFORE WMMA so GDDR6 latency overlaps compute!
            uint4 a_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (has_nxt) {
                raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
                b_ptr += k_stride_u32;
                if (a_valid) {
                    a_nxt = *reinterpret_cast<const uint4*>(a_row_ptr + ((kb + 1) << 4));
                }
            }

            fp16x8 a_frag[2];
            fp16x8 b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 av = s_A[buf][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                a_frag[im] = *reinterpret_cast<const fp16x8*>(&av);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint4 bv = *reinterpret_cast<const uint4*>(
                    &s_B[buf][warp_n * 32 + in * 16 + lane_lo][lane_hi * 4]);
                b_frag[in] = *reinterpret_cast<const fp16x8*>(&bv);
            }

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
                }
            }

            if (has_nxt) {
                s_A[nxt][a_row][a_sub] = a_nxt;
                __half2 f00, f01, f10, f11;
                decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
                store_b_tile_colmajor(s_B[nxt], col_off, r_pair, f00, f01, f10, f11);
                wmma_lds_barrier();
            }
        }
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
// 2b. 8-Wave32 128x64 K=32 WMMA EXL3 Prefill GEMM (2x B-tile reuse, 0 idle warps!)
//     - 256 threads (8 Wave32s = 4x2 warp grid, each warp computes 32x32 via 2x2 WMMA)
//     - Warps 0..3 decode K-slice 0, Warps 4..7 decode K-slice 1 in parallel!
//     - Every decoded EXL3 weight tile is reused across 128 M-rows (2x arithmetic intensity!).
// ============================================================================
template <int BITS, int CB, bool BOUND_M>
__global__ __launch_bounds__(256)
void exl3_wmma_gemm_128x64_k32_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid    = threadIdx.x;     // 0..255
    const int lane   = tid & 31;        // 0..31
    const int warp   = tid >> 5;        // 0..7
    const int warp_m = warp >> 1;       // 0..3 (each covers 32 rows)
    const int warp_n = warp & 1;        // 0..1 (each covers 32 cols)
    const int b_ks   = warp >> 2;       // 0 or 1 (which K=16 slice this warp decodes)
    const int b_nw   = warp & 3;        // 0..3 (which N=16 tile this warp decodes)

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 64;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    __shared__ uint4    s_A[2][128][3]; // [ks=0..1][row=0..127][sub=0..1] = 12 KiB (18 KiB total -> 3 WGs/CU!)
    __shared__ uint32_t s_B[2][64][12]; // [ks=0..1][col=0..63][u32=0..7]  =  6 KiB

    fp32x8 acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb_warp = (bn >> 4) + b_nw;
    const uint32_t* b_ptr = trellis_u32 +
        (static_cast<size_t>(b_ks) * tiles_n + nb_warp) * kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int r_pair  = lane & 3;
    const int col_off = b_nw * 16 + (lane >> 2);

    const int a_row  = tid >> 1;        // 0..127
    const int a_sub  = tid & 1;         // 0 or 1
    const bool a_valid = !BOUND_M || (bm + a_row < M);
    const __half* a_row_ptr = x_rot + static_cast<size_t>(bm + a_row) * K + (a_sub << 3);

    TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
    b_ptr += 2 * k_stride_u32;
    uint4 a_reg0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_reg1 = make_uint4(0u, 0u, 0u, 0u);
    if (a_valid) {
        a_reg0 = *reinterpret_cast<const uint4*>(a_row_ptr);
        a_reg1 = *reinterpret_cast<const uint4*>(a_row_ptr + 16);
    }

    for (int kb = 0; kb < tiles_k; kb += 2) {
        TrellisRaw<BITS> raw_nxt;
        const bool has_nxt = (kb + 2 < tiles_k);
        if (has_nxt) {
            raw_nxt = load_trellis_raw<BITS>(b_ptr, lane);
            b_ptr += 2 * k_stride_u32;
        }

        s_A[0][a_row][a_sub] = a_reg0;
        s_A[1][a_row][a_sub] = a_reg1;
        if (has_nxt && a_valid) {
            const int k_base_nxt = (kb + 2) << 4;
            a_reg0 = *reinterpret_cast<const uint4*>(a_row_ptr + k_base_nxt);
            a_reg1 = *reinterpret_cast<const uint4*>(a_row_ptr + k_base_nxt + 16);
        } else if (has_nxt) {
            a_reg0 = make_uint4(0u, 0u, 0u, 0u);
            a_reg1 = make_uint4(0u, 0u, 0u, 0u);
        }

        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
            raw_cur = raw_nxt;
            store_b_tile_colmajor(s_B[b_ks], col_off, r_pair, f00, f01, f10, f11);
        }
        wmma_lds_barrier();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            fp16x8 a_frag[2];
            fp16x8 b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 av = s_A[ks][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                a_frag[im] = *reinterpret_cast<const fp16x8*>(&av);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint4 bv = *reinterpret_cast<const uint4*>(
                    &s_B[ks][warp_n * 32 + in * 16 + lane_lo][lane_hi * 4]);
                b_frag[in] = *reinterpret_cast<const fp16x8*>(&bv);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
                }
            }
        }
        wmma_lds_barrier();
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
// 2c. 8-Wave32 128x128 K=32 WMMA EXL3 Prefill GEMM
//     - 256 threads (8 waves = 4 M-groups x 2 N-groups, 32x64 output per wave,
//       8 WMMA accumulator tiles per wave)
//     - Blocks read activation rows once per 128 N columns (halves L2/VRAM A
//       traffic vs the 128x64 tile) while weight decode work per output is unchanged.
// ============================================================================
template <int BITS, int CB, bool BOUND_M>
__global__ __launch_bounds__(256, 2)
void exl3_wmma_gemm_128x128_k32_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,
    __half* __restrict__ y_rot,
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid    = threadIdx.x;     // 0..255
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int warp_m = warp & 3;        // 0..3 -> 32 rows each (128 total)
    const int warp_n = warp >> 2;       // 0..1 -> 64 cols each (128 total)
    const int b_ks   = warp >> 2;       // decode K16 slice 0/1
    const int b_nw0  = (warp & 3) * 2;  // two adjacent N16 tiles per warp

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 128;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;

    __shared__ uint4    s_A[2][128][3];
    __shared__ uint32_t s_B[2][128][12];

    fp32x8 acc[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t k_stride_u32 = static_cast<size_t>(tiles_n) * kTileU32;
    const int nb0 = (bn >> 4) + b_nw0;
    const uint32_t* b_ptr0 = trellis_u32 +
        (static_cast<size_t>(b_ks) * tiles_n + nb0) * kTileU32;
    const uint32_t* b_ptr1 = b_ptr0 + kTileU32;

    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int r_pair  = lane & 3;

    auto store_b = [&](int slot, int n_tile, __half2 f00, __half2 f01, __half2 f10, __half2 f11) {
        const int co = n_tile * 16 + (lane >> 2);
        s_B[slot][co    ][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f00);
        s_B[slot][co    ][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f01);
        s_B[slot][co + 8][r_pair + 0] = *reinterpret_cast<const uint32_t*>(&f10);
        s_B[slot][co + 8][r_pair + 4] = *reinterpret_cast<const uint32_t*>(&f11);
    };

    const int a_q    = tid & 3;
    const int a_slot = a_q >> 1;
    const int a_sub  = a_q & 1;
    const int a_row_stride = blockDim.x >> 2;

    // Prefetch this thread's two activation rows (a_row and a_row+64) one K32
    // step ahead into registers so the global load latency overlaps the WMMA run.
    uint4 a_reg[2];
    auto prefetch_a = [&](int k_off) {
        int ri = 0;
        for (int a_row = tid >> 2; a_row < 128; a_row += a_row_stride) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const int gr = bm + a_row;
            if (!BOUND_M || gr < M) {
                v = *reinterpret_cast<const uint4*>(
                    x_rot + static_cast<size_t>(gr) * K + k_off + a_q * 8);
            }
            a_reg[ri++] = v;
        }
    };

    TrellisRaw<BITS> raw0 = load_trellis_raw<BITS>(b_ptr0, lane);
    TrellisRaw<BITS> raw1 = load_trellis_raw<BITS>(b_ptr1, lane);
    b_ptr0 += 2 * k_stride_u32;
    b_ptr1 += 2 * k_stride_u32;
    prefetch_a(0);

    for (int kb = 0; kb < tiles_k; kb += 2) {
        TrellisRaw<BITS> raw_n0{}, raw_n1{};
        if (kb + 2 < tiles_k) {
            raw_n0 = load_trellis_raw<BITS>(b_ptr0, lane);
            raw_n1 = load_trellis_raw<BITS>(b_ptr1, lane);
            b_ptr0 += 2 * k_stride_u32;
            b_ptr1 += 2 * k_stride_u32;
        }
        {
            int ri = 0;
            for (int a_row = tid >> 2; a_row < 128; a_row += a_row_stride) {
                *reinterpret_cast<uint4*>(&s_A[a_slot][a_row][a_sub]) = a_reg[ri++];
            }
        }
        if (kb + 2 < tiles_k) {
            prefetch_a((kb + 2) << 4);
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw0, lane, f00, f01, f10, f11);
            store_b(b_ks, b_nw0, f00, f01, f10, f11);
        }
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw1, lane, f00, f01, f10, f11);
            store_b(b_ks, b_nw0 + 1, f00, f01, f10, f11);
        }
        raw0 = raw_n0;
        raw1 = raw_n1;
        wmma_lds_barrier();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            fp16x8 a_frag[2];
            fp16x8 b_frag[4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 av = s_A[s][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                a_frag[im] = *reinterpret_cast<const fp16x8*>(&av);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const uint4 bv = *reinterpret_cast<const uint4*>(
                    &s_B[s][warp_n * 64 + in * 16 + lane_lo][lane_hi * 4]);
                b_frag[in] = *reinterpret_cast<const fp16x8*>(&bv);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
                }
            }
        }
        wmma_lds_barrier();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int out_n = bn + warp_n * 64 + in * 16 + lane_lo;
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
//    with ZERO external scratch buffers, ZERO global_inv, and column-major s_B!
// ============================================================================
template <int BITS, int CB>
__global__ __launch_bounds__(512)
void exl3_wmma_gemm_16x64_sk4_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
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
            uint32_t s_A[4][16][12];
            uint32_t s_B[4][64][12];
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
    const int r_pair  = lane & 3;
    const int col_off = warp * 16 + (lane >> 2);
    const int n_col   = warp * 16 + lane_lo;
    const int a_row   = sub_tid >> 3;
    const int a_u32   = sub_tid & 7;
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
        smem.loop.s_A[sub_k][a_row][a_u32] = a_valid
            ? reinterpret_cast<const uint32_t*>(x_rot + static_cast<size_t>(bm + a_row) * K + k_base)[a_u32]
            : 0u;

        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
        raw_cur = raw_nxt;
        store_b_tile_colmajor(smem.loop.s_B[sub_k], col_off, r_pair, f00, f01, f10, f11);
        wmma_lds_barrier();

        const uint4 av = *reinterpret_cast<const uint4*>(&smem.loop.s_A[sub_k][lane_lo][lane_hi * 4]);
        const uint4 bv = *reinterpret_cast<const uint4*>(&smem.loop.s_B[sub_k][n_col  ][lane_hi * 4]);
        const fp16x8 a_frag = *reinterpret_cast<const fp16x8*>(&av);
        const fp16x8 b_frag = *reinterpret_cast<const fp16x8*>(&bv);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
        wmma_lds_barrier();
    }

    if (sub_k > 0 && n_valid) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            smem.s_red[sub_k - 1][lane_hi * 8 + e][n_col] = acc[e];
        }
    }
    wmma_lds_barrier();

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

template <int BITS, int CB, bool BOUND_M>
__global__ __launch_bounds__(512)
void exl3_wmma_gemm_64x64_sk4_kernel(
    const uint16_t* __restrict__ trellis,
    const __half* __restrict__ x_rot,   // [M, K]
    __half* __restrict__ y_rot,         // [M, N]
    int M,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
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
            uint4    s_A[2][4][64][3];  // 24 KiB double-buffered!
            uint32_t s_B[2][4][64][12]; // 24 KiB double-buffered! (48 KiB total <= 64 KiB)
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
    const int r_pair  = lane & 3;
    const int col_off = warp * 16 + (lane >> 2);
    const int a_row   = sub_tid >> 1;
    const int a_sub   = sub_tid & 1;
    const bool a_valid = !BOUND_M || (bm + a_row < M);
    const __half* a_row_ptr = x_rot + static_cast<size_t>(bm + a_row) * K + (a_sub << 3);

    if (tiles_k_sub > 0) {
        TrellisRaw<BITS> raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
        b_ptr += k_stride_u32;
        smem.loop.s_A[0][sub_k][a_row][a_sub] = a_valid
            ? *reinterpret_cast<const uint4*>(a_row_ptr + (kb_begin << 4))
            : make_uint4(0u, 0u, 0u, 0u);
        {
            __half2 f00, f01, f10, f11;
            decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
            store_b_tile_colmajor(smem.loop.s_B[0][sub_k], col_off, r_pair, f00, f01, f10, f11);
        }
        wmma_lds_barrier();

        for (int kr = 0; kr < tiles_k_sub; ++kr) {
            const int buf = kr & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (kr + 1 < tiles_k_sub);

            uint4 a_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (has_nxt) {
                raw_cur = load_trellis_raw<BITS>(b_ptr, lane);
                b_ptr += k_stride_u32;
                if (a_valid) {
                    a_nxt = *reinterpret_cast<const uint4*>(a_row_ptr + ((kb_begin + kr + 1) << 4));
                }
            }

            fp16x8 a_frag[2];
            fp16x8 b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 av = smem.loop.s_A[buf][sub_k][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                a_frag[im] = *reinterpret_cast<const fp16x8*>(&av);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint4 bv = *reinterpret_cast<const uint4*>(
                    &smem.loop.s_B[buf][sub_k][warp_n * 32 + in * 16 + lane_lo][lane_hi * 4]);
                b_frag[in] = *reinterpret_cast<const fp16x8*>(&bv);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im)
                #pragma unroll
                for (int in = 0; in < 2; ++in)
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);

            if (has_nxt) {
                smem.loop.s_A[nxt][sub_k][a_row][a_sub] = a_nxt;
                __half2 f00, f01, f10, f11;
                decode_trellis_raw<BITS, CB>(raw_cur, lane, f00, f01, f10, f11);
                store_b_tile_colmajor(smem.loop.s_B[nxt][sub_k], col_off, r_pair, f00, f01, f10, f11);
                wmma_lds_barrier();
            }
        }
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
    wmma_lds_barrier();
    if (sub_k == 0) accum_lds();
    wmma_lds_barrier();
    if (sub_k == 3) store_lds();
    wmma_lds_barrier();
    if (sub_k == 1) accum_lds();
    wmma_lds_barrier();
    if (sub_k == 1) store_lds();
    wmma_lds_barrier();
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

template <int BITS, int CB>
void launch_wmma_typed(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    int M, int K, int N,
    hipStream_t stream)
{
    const int blocks_128 = (N >> 6) * ((M + 127) >> 7);
    const int blocks_64  = (N >> 6) * ((M + 63) >> 6);
    const int blocks_16  = ((N + 63) >> 6) * ((M + 15) >> 4);
    const bool can_sk4   = (K >= 2048) && ((K & 63) == 0);

    const bool use_128x128 = (M >= 128) && ((N & 127) == 0) && ((K & 31) == 0) && blocks_64 >= 16;
    if (use_128x128) {
        if ((M & 127) == 0) {
            exl3_wmma_gemm_128x128_k32_kernel<BITS, CB, false><<<dim3(N >> 7, M >> 7), dim3(256), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_128x128_k32_kernel<BITS, CB, true><<<dim3(N >> 7, (M + 127) >> 7), dim3(256), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    } else if (M >= 128 && (N & 63) == 0 && (K & 31) == 0 && blocks_128 >= 32) {
        if ((M & 127) == 0) {
            exl3_wmma_gemm_128x64_k32_kernel<BITS, CB, false><<<dim3(N >> 6, M >> 7), dim3(256), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_128x64_k32_kernel<BITS, CB, true><<<dim3(N >> 6, (M + 127) >> 7), dim3(256), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    } else if (M <= 48 || (N & 63) != 0 || blocks_64 < 16) {
        dim3 grid((N + 63) >> 6, (M + 15) >> 4);
        if (can_sk4 && blocks_16 <= 64) {
            exl3_wmma_gemm_16x64_sk4_kernel<BITS, CB><<<grid, dim3(512), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_16x64_pipelined_kernel<BITS, CB><<<grid, dim3(128), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    } else if ((M & 63) == 0) {
        dim3 grid(N >> 6, M >> 6);
        if (can_sk4 && blocks_64 <= 32) {
            exl3_wmma_gemm_64x64_sk4_kernel<BITS, CB, false><<<grid, dim3(512), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_64x64_kernel<BITS, CB, false><<<grid, dim3(128), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    } else {
        dim3 grid(N >> 6, (M + 63) >> 6);
        if (can_sk4 && blocks_64 <= 32) {
            exl3_wmma_gemm_64x64_sk4_kernel<BITS, CB, true><<<grid, dim3(512), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        } else {
            exl3_wmma_gemm_64x64_kernel<BITS, CB, true><<<grid, dim3(128), 0, stream>>>(
                d_trellis, d_x_rot, d_y_rot, M, K, N);
        }
    }
}

template <int CB>
void dispatch_wmma_bpw(
    const uint16_t* d_trellis,
    const __half* d_x_rot,
    __half* d_y_rot,
    int M, int K, int N,
    int bpw,
    hipStream_t stream)
{
    if constexpr (CB == 1) {
        switch (bpw) {
            case kExl3Bpw2_5: launch_wmma_typed<kExl3Bpw2_5, 1>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 3:           launch_wmma_typed<3, 1>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 4:           launch_wmma_typed<4, 1>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 5:           launch_wmma_typed<5, 1>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 6:           launch_wmma_typed<6, 1>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            default: throw std::invalid_argument("exl3_wmma_gemm_raw: unsupported mul1 bpw");
        }
    } else {
        switch (bpw) {
            case 2: launch_wmma_typed<2, 0>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 3: launch_wmma_typed<3, 0>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 4: launch_wmma_typed<4, 0>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 6: launch_wmma_typed<6, 0>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            case 8: launch_wmma_typed<8, 0>(d_trellis, d_x_rot, d_y_rot, M, K, N, stream); break;
            default: throw std::invalid_argument("exl3_wmma_gemm_raw: unsupported mcg bpw");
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
    hipStream_t stream,
    Exl3Codebook codebook)
{
    if (M <= 0) return;
    if ((K & 15) != 0 || (N & 15) != 0) {
        throw std::invalid_argument("exl3_wmma_gemm_raw: K and N must be multiples of 16");
    }
    if (codebook == Exl3Codebook::Mul1) {
        dispatch_wmma_bpw<1>(d_trellis, d_x_rot, d_y_rot, M, K, N, bpw, stream);
    } else {
        dispatch_wmma_bpw<0>(d_trellis, d_x_rot, d_y_rot, M, K, N, bpw, stream);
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
    exl3_wmma_gemm_raw(w.trellis, d_x_rot, d_y_rot, M, w.K, w.N, w.bpw, stream, w.codebook);
    wht_128_fp16(d_y_rot, d_y, nullptr, w.svh, M, w.N, stream);
}

}  // namespace qwen4
