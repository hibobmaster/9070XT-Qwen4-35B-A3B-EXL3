#include "kernels/exl3_wmma_i8.hpp"
#include "kernels/exl3_wmma.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {

namespace {

// ---------------------------------------------------------------------------
// RDNA 4 int8 WMMA helpers (fragment layout per AMD gfx12 16x16x16 WMMA):
//   A frag (lane l = 16*h + c):  8 bytes = A[row = c][k = k0 + 8*h + j]
//   B frag:                      8 bytes = B[k = k0 + 8*h + j][col = c]
//   D acc[t]  = D[row = 8*h + t][col = c]
// where for our GEMM  A = weight W[n][k]  (rows = N, cols = K)
//                     B = activation X[m][k] (n = m)
//                     D = Y[n][m]  (stored transposed as Y[m][n])
// so acc[t] = sum_k W[n0 + 8*h + t][k] * X[m0 + c][k].
// ---------------------------------------------------------------------------

// LDS-only workgroup barrier (gfx1201): keeps prefetched global loads in flight.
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

using i2v = int __attribute__((ext_vector_type(2)));
using i8v = int __attribute__((ext_vector_type(8)));

// NOTE: accumulate and index as i8v (int vector).  On ROCm 10.1 clang, bitcasting the
// WMMA result to a float vector and reading it element-wise miscompiles (all lanes fold
// to slot 0); plain i8v element access lowers correctly.
__device__ __forceinline__ i8v mma_i8(i2v a, i2v b, i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// 32 bytes a thread stages for one weight tile (4 fragments of 8 bytes).
struct Stage8 {
    uint4 v, w;
};

__device__ __forceinline__ Stage8 stage8_load(const int8_t* __restrict__ src) {
    Stage8 r;
    r.v = *reinterpret_cast<const uint4*>(src);
    r.w = *reinterpret_cast<const uint4*>(src + 16);
    return r;
}

__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint2 g[4] = {make_uint2(s.v.x, s.v.y), make_uint2(s.v.z, s.v.w),
                        make_uint2(s.w.x, s.w.y), make_uint2(s.w.z, s.w.w)};
    i2v f;
    f[0] = static_cast<int>(g[t].x);
    f[1] = static_cast<int>(g[t].y);
    return f;
}

// Activation staging LDS pitch: 64-byte staged tile + 8-byte pad so the 16
// fragment rows map to 16 distinct even LDS banks (conflict-free ds_read_b64).
constexpr uint32_t kPitch = 72;

__device__ __forceinline__ void stage8_store(int8_t* __restrict__ lds, uint32_t row, uint32_t k0,
                                             const Stage8& r) {
    const uint2 g[4] = {make_uint2(r.v.x, r.v.y), make_uint2(r.v.z, r.v.w),
                        make_uint2(r.w.x, r.w.y), make_uint2(r.w.z, r.w.w)};
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t k = k0 + i * 8;
        *reinterpret_cast<uint2*>(lds + static_cast<size_t>(row) * kPitch + k) = g[i];
    }
}

__device__ __forceinline__ i2v frag_act(const int8_t* __restrict__ lds, uint32_t row0, uint32_t k0,
                                        uint32_t lane) {
    const uint32_t row = row0 + (lane & 15u);
    const uint32_t k = k0 + (lane >> 4) * 8u;
    const uint2 v = *reinterpret_cast<const uint2*>(lds + static_cast<size_t>(row) * kPitch + k);
    i2v f;
    f[0] = static_cast<int>(v.x);
    f[1] = static_cast<int>(v.y);
    return f;
}

// ---------------------------------------------------------------------------
// 128 (N weight rows) x 128 (M activation rows) int8 prefill GEMM.
// 256 threads = 8 waves: 4 weight groups (ww) x 2 activation groups (wa).
// Each wave: kPTW=2 weight 16-row tiles x kPTA=4 activation 16-row tiles.
// Weight fragments are read straight from the fragment-order plane in VRAM
// (one 32-byte contiguous load per lane per tile per K64), activation staged
// through LDS (double buffered), one LDS-only barrier per K64.
// ---------------------------------------------------------------------------
template <bool BOUND_M>
__global__ __launch_bounds__(256)
void exl3_i8_gemm_128x128_kernel(
    const int8_t* __restrict__ plane,
    const int8_t* __restrict__ qx,
    const float* __restrict__ sx,
    __half* __restrict__ y,
    int M,
    int K,
    int N)
{
    constexpr uint32_t kPTW = 2;
    constexpr uint32_t kGroupM = 8;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t ww = wave & 3u;   // 0..3 weight group (32 rows)
    const uint32_t wa = wave >> 2;   // 0..1 activation group (64 rows)

    // Raster: group activation bands so X stays in L2 across the N sweep.
    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > kGroupM) {
        const uint32_t per = kGroupM * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * kGroupM;
        const uint32_t r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kGroupM);
        bm = first + r % gm;
        bn = r / gm;
    }
    const uint32_t m0 = bm * 128u, n0 = bn * 128u;
    const uint32_t nks = static_cast<uint32_t>(K >> 6);

    // Activation staging: two threads per row, 32 bytes each.
    const uint32_t sr = tid >> 1;
    const uint32_t sc = (tid & 1u) * 32u;
    const uint32_t arow_g = BOUND_M ? min(m0 + sr, static_cast<uint32_t>(M - 1)) : (m0 + sr);
    const int8_t* const asrc = qx + static_cast<size_t>(arow_g) * K + sc;

    const uint32_t wt0 = (n0 >> 4) + ww * kPTW;
    const int8_t* const wsrc =
        plane + (static_cast<size_t>(wt0) * nks) * 1024u + lane * 32u;

    __shared__ __align__(16) int8_t s_a[2][128 * kPitch];
    i8v acc[2][4];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) acc[i][j] = i8v{0, 0, 0, 0, 0, 0, 0, 0};

    Stage8 pa = stage8_load(asrc);
    Stage8 wcur[2], wnxt[2];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i)
        wcur[i] = stage8_load(wsrc + static_cast<size_t>(i) * nks * 1024u);

    const uint32_t arow = wa * 64u;

    for (uint32_t kb = 0; kb < nks; ++kb) {
        const uint32_t buf = kb & 1u;
        stage8_store(s_a[buf], sr, sc, pa);
        wmma_lds_barrier();

        // Prefetch next K64 tile of activations and weights.
        const uint32_t k_next = min((kb + 1u) * 64u, static_cast<uint32_t>(K) - 64u);
        const uint32_t kb_next = min(kb + 1u, nks - 1u);
        pa = stage8_load(asrc + k_next);
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i)
            wnxt[i] = stage8_load(wsrc + (static_cast<size_t>(i) * nks + kb_next) * 1024u);

#pragma unroll
        for (uint32_t ks = 0; ks < 4; ++ks) {
            i2v bf[4];
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) bf[j] = frag_act(s_a[buf], arow + j * 16u, ks * 16u, lane);
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
                const i2v af = frag_of(wcur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) acc[i][j] = mma_i8(af, bf[j], acc[i][j]);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) wcur[i] = wnxt[i];
    }

    // Epilogue: acc[i][j][t] = sum_k W[n0 + (ww*2+i)*16 + 8h + t][k] * X[m0 + wa*64 + j*16 + c][k]
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const float inv_w = kExl3I8WeightScaleInv;
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t n = n0 + (ww * kPTW + i) * 16u + h * 8u;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t m = m0 + wa * 64u + j * 16u + c;
            if (!BOUND_M || m < static_cast<uint32_t>(M)) {
                const float sc = sx[m] * inv_w;
                float v[8];
                const i8v a8 = acc[i][j];
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t)
                    v[t] = static_cast<float>(a8[t]) * sc;
                uint4 out;
                __half2* h2 = reinterpret_cast<__half2*>(&out);
                h2[0] = __floats2half2_rn(v[0], v[1]);
                h2[1] = __floats2half2_rn(v[2], v[3]);
                h2[2] = __floats2half2_rn(v[4], v[5]);
                h2[3] = __floats2half2_rn(v[6], v[7]);
                *reinterpret_cast<uint4*>(y + static_cast<size_t>(m) * N + n) = out;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Activation quantization: [M, K] fp16 -> per-row int8 + fp32 scale (amax/127).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void exl3_i8_quant_act_kernel(
    const __half* __restrict__ x,
    int8_t* __restrict__ qx,
    float* __restrict__ sx,
    int M,
    int K)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const __half* xr = x + static_cast<size_t>(row) * K;
    float amax = 0.0f;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + k);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float s_max[8];
    if (lane == 0) s_max[w] = amax;
    __syncthreads();
    if (w == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        v = fmaxf(v, __shfl_xor(v, 4, 32));
        v = fmaxf(v, __shfl_xor(v, 2, 32));
        v = fmaxf(v, __shfl_xor(v, 1, 32));
        if (lane == 0) {
            float sc = v / 127.0f;
            if (sc < 1e-12f) sc = 1e-12f;
            sx[row] = sc;
            s_max[0] = sc;
        }
    }
    __syncthreads();
    const float inv = 1.0f / s_max[0];
    int8_t* qr = qx + static_cast<size_t>(row) * K;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + k);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        uint32_t lo = 0, hi = 0;
        int q[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            q[2 * i + 0] = __float2int_rn(f.x * inv);
            q[2 * i + 1] = __float2int_rn(f.y * inv);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = max(-127, min(127, q[i]));
            q[i + 4] = max(-127, min(127, q[i + 4]));
            lo |= static_cast<uint32_t>(q[i] & 0xff) << (8 * i);
            hi |= static_cast<uint32_t>(q[i + 4] & 0xff) << (8 * i);
        }
        const uint2 out = make_uint2(lo, hi);
        *reinterpret_cast<uint2*>(qr + k) = out;
    }
}

// ---------------------------------------------------------------------------
// Weight decode: trellis [K/16, N/16, tile_u32] -> int8 fragment-order plane.
// Plane layout per (n16 tile, k64 supertile): 1024 bytes, lane l (0..31)
// holds 32 bytes = 4 fragments t=0..3: W[row = l & 15][k = k64*64 + 16*t +
// (l>>4)*8 + j], j=0..7.
// Block = 4 warps (128 threads); warp w decodes k64 supertile blockIdx.y*4+w.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pack_i8x2(__half2 h, __half2 scale2) {
    const __half2 hs = __hmul2(h, scale2);
    const float2 f = __half22float2(hs);
    const int a = __float2int_rn(f.x);
    const int b = __float2int_rn(f.y);
    return (static_cast<uint32_t>(a) & 0xffu) | ((static_cast<uint32_t>(b) & 0xffu) << 8);
}

template <int BITS>
__global__ __launch_bounds__(128)
void exl3_i8_decode_plane_kernel(
    const uint16_t* __restrict__ trellis,
    int8_t* __restrict__ plane,
    int K,
    int N)
{
    constexpr int kTileU32 = exl3_tile_u32(BITS);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int n16 = blockIdx.x;
    const int nks = K >> 6;
    const int k64 = blockIdx.y * 4 + w;
    if (k64 >= nks) return;

    __shared__ __align__(16) int8_t s_w[4][16][64];
    int8_t* lw = &s_w[w][0][0];
    const int tiles_n = N >> 4;
    const uint32_t* tbase = reinterpret_cast<const uint32_t*>(trellis);
    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const __half2 sc2 = __halves2half2(__float2half(kExl3I8WeightScale),
                                       __float2half(kExl3I8WeightScale));

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int kb = k64 * 4 + t;
        const uint32_t* tp = tbase + (static_cast<size_t>(kb) * tiles_n + n16) * kTileU32;
        const TrellisRaw<BITS> raw = load_trellis_raw<BITS>(tp, lane);
        __half2 f00, f01, f10, f11;
        decode_trellis_raw<BITS, 1>(raw, lane, f00, f01, f10, f11);
        const int koff = t * 16;
        auto store_pair = [&](int col, int krow, __half2 hv) {
            const uint32_t p = pack_i8x2(hv, sc2);
            *reinterpret_cast<uint16_t*>(lw + col * 64 + koff + krow) = static_cast<uint16_t>(p);
        };
        store_pair(c0, r0, f00);
        store_pair(c0, r0 + 8, f01);
        store_pair(c0 + 8, r0, f10);
        store_pair(c0 + 8, r0 + 8, f11);
    }
    __syncwarp();

    uint2 g[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        g[t] = *reinterpret_cast<const uint2*>(lw + (lane & 15) * 64 + (lane >> 4) * 8 + t * 16);
    int8_t* dst = plane + (static_cast<size_t>(n16) * nks + k64) * 1024u + lane * 32u;
    const uint4 a = make_uint4(g[0].x, g[0].y, g[1].x, g[1].y);
    const uint4 b = make_uint4(g[2].x, g[2].y, g[3].x, g[3].y);
    *reinterpret_cast<uint4*>(dst) = a;
    *reinterpret_cast<uint4*>(dst + 16) = b;
}

template <int BITS>
void launch_decode_plane(const uint16_t* d_trellis, int8_t* d_plane, int K, int N, hipStream_t stream) {
    dim3 grid(N >> 4, (K + 255) >> 8);
    exl3_i8_decode_plane_kernel<BITS><<<grid, dim3(128), 0, stream>>>(d_trellis, d_plane, K, N);
    HIP_CHECK(hipGetLastError());
}

void launch_gemm_128x128(const int8_t* d_plane, const int8_t* d_q, const float* d_s, __half* d_y,
                         int M, int K, int N, hipStream_t stream) {
    dim3 grid((M + 127) >> 7, N >> 7);
    if ((M & 127) == 0) {
        exl3_i8_gemm_128x128_kernel<false><<<grid, dim3(256), 0, stream>>>(d_plane, d_q, d_s, d_y, M, K, N);
    } else {
        exl3_i8_gemm_128x128_kernel<true><<<grid, dim3(256), 0, stream>>>(d_plane, d_q, d_s, d_y, M, K, N);
    }
    HIP_CHECK(hipGetLastError());
}

}  // namespace

bool exl3_i8_supported(const Exl3LinearGpu& w, int M) {
    if (w.codebook != Exl3Codebook::Mul1) return false;
    if (!(w.bpw == 3 || w.bpw == 4 || w.bpw == 5 || w.bpw == 6)) return false;
    if (M < 128) return false;
    if ((w.K & 63) != 0 || (w.N & 127) != 0) return false;
    return w.trellis != nullptr && w.suh != nullptr && w.svh != nullptr;
}

void exl3_i8_decode_plane(const uint16_t* d_trellis, int8_t* d_plane, int K, int N, int bpw,
                          hipStream_t stream) {
    switch (bpw) {
        case 3: launch_decode_plane<3>(d_trellis, d_plane, K, N, stream); break;
        case 4: launch_decode_plane<4>(d_trellis, d_plane, K, N, stream); break;
        case 5: launch_decode_plane<5>(d_trellis, d_plane, K, N, stream); break;
        case 6: launch_decode_plane<6>(d_trellis, d_plane, K, N, stream); break;
        default: throw std::invalid_argument("exl3_i8_decode_plane: unsupported bpw");
    }
}

void exl3_i8_quant_act(const __half* d_x, int8_t* d_q, float* d_s, int M, int K, hipStream_t stream) {
    exl3_i8_quant_act_kernel<<<dim3(M), dim3(256), 0, stream>>>(d_x, d_q, d_s, M, K);
    HIP_CHECK(hipGetLastError());
}

void exl3_i8_gemm_plane(const int8_t* d_plane, const int8_t* d_q, const float* d_s, __half* d_y,
                        int M, int K, int N, hipStream_t stream) {
    launch_gemm_128x128(d_plane, d_q, d_s, d_y, M, K, N, stream);
}

void exl3_i8_forward(const Exl3LinearGpu& w, const __half* d_x, __half* d_y, __half* d_x_rot,
                     __half* d_y_rot, int M, int8_t* ws_plane, int8_t* ws_q, float* ws_s,
                     hipStream_t stream) {
    if (!exl3_i8_supported(w, M)) {
        throw std::invalid_argument("exl3_i8_forward: layer shape/bpw not supported");
    }
    wht_128_fp16(d_x, d_x_rot, w.suh, nullptr, M, w.K, stream);
    exl3_i8_decode_plane(w.trellis, ws_plane, w.K, w.N, w.bpw, stream);
    exl3_i8_quant_act(d_x_rot, ws_q, ws_s, M, w.K, stream);
    exl3_i8_gemm_plane(ws_plane, ws_q, ws_s, d_y_rot, M, w.K, w.N, stream);
    wht_128_fp16(d_y_rot, d_y, nullptr, w.svh, M, w.N, stream);
}

}  // namespace qwen4
