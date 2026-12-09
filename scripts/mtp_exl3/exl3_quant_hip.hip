#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

#include "kernels/exl3_codebook.cuh"

namespace {

constexpr int kTileLen = 256;
// K=2 (edges=16384 -> 128 KiB float costs) and K=3 (edges=8192 -> 64 KiB float costs)
// keep cost ping-pong arrays in global scratch to stay well under gfx1201's 64 KiB LDS limit.
constexpr int kSharedFloatCostsMinK = 4;

template <int K>
__host__ __device__ constexpr int qt_num_threads() {
    return (K >= 7) ? (32768 >> K) : 512;
}

__device__ __forceinline__ __half2 decode_mcg_product_2(uint32_t p0, uint32_t p1) {
    uint32_t x0 = (p0 & 0x8fff8fffu) ^ 0x3b603b60u;
    uint32_t x1 = (p1 & 0x8fff8fffu) ^ 0x3b603b60u;
    const uint32_t lo_u32 = __builtin_amdgcn_perm(x1, x0, 0x05040100u);
    const uint32_t hi_u32 = __builtin_amdgcn_perm(x1, x0, 0x07060302u);
    const __half2 lo = *reinterpret_cast<const __half2*>(&lo_u32);
    const __half2 hi = *reinterpret_cast<const __half2*>(&hi_u32);
    return __hadd2(lo, hi);
}

__device__ __forceinline__ __half decode_mcg_single(uint32_t state) {
    uint32_t x = (state & 0xffffu) * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    uint16_t lo_u16 = static_cast<uint16_t>(x & 0xffffu);
    uint16_t hi_u16 = static_cast<uint16_t>(x >> 16);
    __half lo = *reinterpret_cast<const __half*>(&lo_u16);
    __half hi = *reinterpret_cast<const __half*>(&hi_u16);
    return __hadd(lo, hi);
}

__device__ __forceinline__ void warp_argmin_f32(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(val, offset, 32);
        int oi   = __shfl_xor(idx, offset, 32);
        if (ov < val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

template <int K>
__global__ void quantize_tiles_mcg_kernel(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    float* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr)
{
    constexpr int NT = qt_num_threads<K>();
    constexpr int NW = NT / 32;
    constexpr int L = kTileLen;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    constexpr uint32_t kMcgMult = 0xCBAC1FEDu;
    constexpr uint32_t kProductStep = kMcgMult << Kr;

    extern __shared__ uint8_t shbuf[];
    float* sh_input_tile = reinterpret_cast<float*>(shbuf);
    float* sh_min_v      = sh_input_tile + L;
    int*   sh_min_i      = reinterpret_cast<int*>(sh_min_v + 32);
    float* sh_temp_costs = reinterpret_cast<float*>(sh_min_i + 32);

    const int tile_idx = blockIdx.x;
    const int tid = threadIdx.x;

    const float* input_tile = input_tiles_ptr + static_cast<size_t>(L) * tile_idx;
    float* output_tile      = output_tiles_ptr + static_cast<size_t>(L) * tile_idx;
    uint16_t* output_indices = output_indices_ptr + static_cast<size_t>(L) * tile_idx;
    uint16_t* temp_edges    = temp_edges_ptr + static_cast<size_t>(L) * edges * tile_idx;

    float* temp_costs = (K >= kSharedFloatCostsMinK)
        ? sh_temp_costs
        : (temp_costs_ptr + static_cast<size_t>(2) * edges * tile_idx);
    float* temp_costs_inc = temp_costs + edges;

    for (int i = tid; i < L; i += NT) {
        sh_input_tile[i] = input_tile[i];
    }
    __syncthreads();

    auto ring = [&](int i, int roll) -> int {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto forward = [&](int roll, int pre_state) {
        // Step i = 0
        int ri = ring(0, roll);
        float* t = temp_costs;
        temp_costs = temp_costs_inc;
        temp_costs_inc = t;

        {
            const float w_f = sh_input_tile[ri];
            for (int out_edge_idx = 2 * tid; out_edge_idx < edges; out_edge_idx += 2 * NT) {
                uint32_t product0 = static_cast<uint32_t>(out_edge_idx) * kMcgMult;
                uint32_t product1 = product0 + kMcgMult;
                int in_edge_idx = out_edge_idx >> K;

                __half2 dec2 = decode_mcg_product_2(product0, product1);
                float2 decf = __half22float2(dec2);
                float dh0 = decf.x - w_f;
                float dh1 = decf.y - w_f;
                float min_e0 = (pre_state >= 0 && in_edge_idx != pre_state) ? 1e30f : (dh0 * dh0);
                float min_e1 = (pre_state >= 0 && in_edge_idx != pre_state) ? 1e30f : (dh1 * dh1);
                int min_in0 = in_edge_idx;
                int min_in1 = in_edge_idx;

                #pragma unroll
                for (int k = 1; k < max_q; ++k) {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    product0 += kProductStep;
                    product1 += kProductStep;
                    dec2 = decode_mcg_product_2(product0, product1);
                    decf = __half22float2(dec2);
                    dh0 = decf.x - w_f;
                    dh1 = decf.y - w_f;
                    float e0 = (pre_state >= 0 && in_edge_idx != pre_state) ? 1e30f : (dh0 * dh0);
                    float e1 = (pre_state >= 0 && in_edge_idx != pre_state) ? 1e30f : (dh1 * dh1);
                    if (e0 < min_e0) {
                        min_e0 = e0;
                        min_in0 = in_edge_idx;
                    }
                    if (e1 < min_e1) {
                        min_e1 = e1;
                        min_in1 = in_edge_idx;
                    }
                }

                temp_costs[out_edge_idx]     = min_e0;
                temp_costs[out_edge_idx + 1] = min_e1;
                if (pre_state >= 0 || ri < (L / 2)) {
                    temp_edges[edges * ri + out_edge_idx]     = static_cast<uint16_t>(min_in0);
                    temp_edges[edges * ri + out_edge_idx + 1] = static_cast<uint16_t>(min_in1);
                }
            }
            __syncthreads();
        }

        // Steps i = 1 .. L - 1
        for (int i = 1; i < L; ++i) {
            ri = ring(i, roll);
            t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            const float w_f = sh_input_tile[ri];
            for (int out_edge_idx = 2 * tid; out_edge_idx < edges; out_edge_idx += 2 * NT) {
                uint32_t product0 = static_cast<uint32_t>(out_edge_idx) * kMcgMult;
                uint32_t product1 = product0 + kMcgMult;
                int in_edge_idx = out_edge_idx >> K;

                __half2 dec2 = decode_mcg_product_2(product0, product1);
                float2 decf = __half22float2(dec2);
                float base_c = temp_costs_inc[in_edge_idx];
                float dh0 = decf.x - w_f;
                float dh1 = decf.y - w_f;
                float min_e0 = fmaf(dh0, dh0, base_c);
                float min_e1 = fmaf(dh1, dh1, base_c);
                int min_in0 = in_edge_idx;
                int min_in1 = in_edge_idx;

                #pragma unroll
                for (int k = 1; k < max_q; ++k) {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    product0 += kProductStep;
                    product1 += kProductStep;
                    dec2 = decode_mcg_product_2(product0, product1);
                    decf = __half22float2(dec2);
                    base_c = temp_costs_inc[in_edge_idx];
                    dh0 = decf.x - w_f;
                    dh1 = decf.y - w_f;
                    float e0 = fmaf(dh0, dh0, base_c);
                    float e1 = fmaf(dh1, dh1, base_c);
                    if (e0 < min_e0) {
                        min_e0 = e0;
                        min_in0 = in_edge_idx;
                    }
                    if (e1 < min_e1) {
                        min_e1 = e1;
                        min_in1 = in_edge_idx;
                    }
                }

                temp_costs[out_edge_idx]     = min_e0;
                temp_costs[out_edge_idx + 1] = min_e1;
                if (pre_state >= 0 || ri < (L / 2)) {
                    temp_edges[edges * ri + out_edge_idx]     = static_cast<uint16_t>(min_in0);
                    temp_edges[edges * ri + out_edge_idx + 1] = static_cast<uint16_t>(min_in1);
                }
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]() -> int {
        float best_v = 1e38f;
        int best_i = 0;
        for (int e = tid; e < edges; e += NT) {
            float c = temp_costs[e];
            if (isfinite(c) && (c < best_v || (c == best_v && e < best_i))) {
                best_v = c;
                best_i = e;
            }
        }
        warp_argmin_f32(best_v, best_i);
        const int wid = tid >> 5;
        const int lid = tid & 31;
        if (lid == 0) {
            sh_min_v[wid] = best_v;
            sh_min_i[wid] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < NW) ? sh_min_v[tid] : 1e38f;
            int idx = (tid < NW) ? sh_min_i[tid] : 0;
            warp_argmin_f32(v, idx);
            if (tid == 0) {
                sh_min_i[0] = idx;
            }
        }
        __syncthreads();
        return sh_min_i[0];
    };

    auto backward = [&](int roll, bool write, int edge) -> int {
        if (tid == 0) {
            for (int i = L - 1; i >= 0; --i) {
                const int ri = ring(i, roll);
                const int prev_edge = static_cast<int>(temp_edges[edges * ri + edge]);
                const uint32_t encoded = static_cast<uint32_t>((prev_edge << K) | edge);
                edge = prev_edge;
                if (write) {
                    output_indices[ri] = static_cast<uint16_t>(encoded);
                    output_tile[ri]    = __half2float(decode_mcg_single(encoded));
                } else if (ri == 0) {
                    break;
                }
            }
            sh_min_i[0] = edge;
        }
        __syncthreads();
        return sh_min_i[0];
    };

    forward(L / 2, -1);
    const int end_state = backward(L / 2, false, argmin_cost());
    forward(0, end_state);
    (void)backward(0, true, end_state);
}

template <int K>
__global__ __launch_bounds__(128)
void pack_trellis_kernel(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked,
    int num_tiles)
{
    constexpr int packed_size = (256 * K) / 16;  // 16 * K uint16_t
    __shared__ uint16_t s_unpacked[256];
    __shared__ uint16_t s_packed[packed_size];

    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    const int t = threadIdx.x;

    g_packed   += static_cast<size_t>(tile_idx) * packed_size;
    g_unpacked += static_cast<size_t>(tile_idx) * 256;

    reinterpret_cast<uint32_t*>(s_unpacked)[t] = reinterpret_cast<const uint32_t*>(g_unpacked)[t];
    __syncthreads();

    constexpr int spans = 16;
    constexpr int len = 256 / spans;  // 16
    if (t < spans) {
        int i = len * t;
        int j = K * t;
        int k = 32;
        uint32_t buf = 0;
        for (int n = 0; n < len; ++n) {
            uint32_t v = static_cast<uint32_t>(s_unpacked[i]);
            v &= ((1u << K) - 1u);
            k -= K;
            buf |= (v << k);
            if (k <= 16) {
                s_packed[j] = static_cast<uint16_t>(buf >> 16);
                buf <<= 16;
                k += 16;
                j++;
            }
            i++;
        }
    }
    __syncthreads();

    if (t < packed_size / 2) {
        const uint32_t w = reinterpret_cast<const uint32_t*>(s_packed)[t];
        reinterpret_cast<uint32_t*>(g_packed)[t] = (w >> 16) | (w << 16);
    }
}

template <int K>
int launch_quantize(
    const float* d_in_tiles,
    float* d_out_tiles,
    uint16_t* d_out_indices,
    float* d_temp_costs,
    uint16_t* d_temp_edges,
    int num_tiles,
    hipStream_t stream)
{
    constexpr int NT = qt_num_threads<K>();
    constexpr int edges = 65536 >> K;
    size_t smem = kTileLen * sizeof(float) + 32 * sizeof(float) + 32 * sizeof(int);
    if constexpr (K >= kSharedFloatCostsMinK) {
        smem += static_cast<size_t>(2) * edges * sizeof(float);
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(quantize_tiles_mcg_kernel<K>),
        dim3(num_tiles),
        dim3(NT),
        smem,
        stream,
        d_in_tiles,
        d_out_tiles,
        d_out_indices,
        d_temp_costs,
        d_temp_edges);
    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : static_cast<int>(err);
}

template <int K>
int launch_pack(
    uint16_t* d_packed,
    const uint16_t* d_unpacked,
    int num_tiles,
    hipStream_t stream)
{
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(pack_trellis_kernel<K>),
        dim3(num_tiles),
        dim3(128),
        0,
        stream,
        d_packed,
        d_unpacked,
        num_tiles);
    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : static_cast<int>(err);
}

}  // namespace

extern "C" {

int exl3_quantize_tiles_mcg(
    const float* d_in_tiles,
    float* d_out_tiles,
    uint16_t* d_out_indices,
    float* d_temp_costs,
    uint16_t* d_temp_edges,
    int num_tiles,
    int K_bits,
    hipStream_t stream)
{
    if (num_tiles <= 0) return 0;
    switch (K_bits) {
        case 2: return launch_quantize<2>(d_in_tiles, d_out_tiles, d_out_indices, d_temp_costs, d_temp_edges, num_tiles, stream);
        case 3: return launch_quantize<3>(d_in_tiles, d_out_tiles, d_out_indices, d_temp_costs, d_temp_edges, num_tiles, stream);
        case 4: return launch_quantize<4>(d_in_tiles, d_out_tiles, d_out_indices, d_temp_costs, d_temp_edges, num_tiles, stream);
        case 6: return launch_quantize<6>(d_in_tiles, d_out_tiles, d_out_indices, d_temp_costs, d_temp_edges, num_tiles, stream);
        case 8: return launch_quantize<8>(d_in_tiles, d_out_tiles, d_out_indices, d_temp_costs, d_temp_edges, num_tiles, stream);
        default: return -1;
    }
}

int exl3_pack_trellis(
    uint16_t* d_packed,
    const uint16_t* d_unpacked,
    int rows,
    int cols,
    int K_bits,
    hipStream_t stream)
{
    const int num_tiles = rows * cols;
    if (num_tiles <= 0) return 0;
    switch (K_bits) {
        case 2: return launch_pack<2>(d_packed, d_unpacked, num_tiles, stream);
        case 3: return launch_pack<3>(d_packed, d_unpacked, num_tiles, stream);
        case 4: return launch_pack<4>(d_packed, d_unpacked, num_tiles, stream);
        case 6: return launch_pack<6>(d_packed, d_unpacked, num_tiles, stream);
        case 8: return launch_pack<8>(d_packed, d_unpacked, num_tiles, stream);
        default: return -1;
    }
}

int exl3_verify_reconstruct_host(
    const uint16_t* h_packed,
    int K_bits,
    int num_tiles,
    float* h_out_tiles)
{
    if (num_tiles < 0) return -1;
    const size_t stride_u16 = static_cast<size_t>(16) * K_bits;
    for (int t = 0; t < num_tiles; ++t) {
        uint16_t tile[16][16];
        qwen4::reconstruct_tile_mcg_host(h_packed + static_cast<size_t>(t) * stride_u16, K_bits, tile);
        float* dst = h_out_tiles + static_cast<size_t>(t) * 256;
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                dst[r * 16 + c] = qwen4::fp16_bits_to_f32(tile[r][c]);
            }
        }
    }
    return 0;
}

}  // extern "C"
