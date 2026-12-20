#include "kernels/hyper_conn.hpp"
#include "kernels/wave_wmma.cuh"
#include "kernels/qsa_attention.hpp"
#include "kernels/sampling.hpp"
#include "core/hip_utils.hpp"
#include "core/prefill.hpp"
#include "kernels/exl3_i8_common.cuh"

#include <cmath>
#include <stdexcept>

namespace qwen4 {

namespace {

using namespace i8w;

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using hc_fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using hc_fp32x8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void hc_lds_barrier() {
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

__device__ __forceinline__ float hc_fdot2_h2(__half2 a, __half2 b, float acc) {
    fp16x2_t va = *reinterpret_cast<const fp16x2_t*>(&a);
    fp16x2_t vb = *reinterpret_cast<const fp16x2_t*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

constexpr float kHcLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float hc_lane_xor1_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
}
__device__ __forceinline__ float hc_lane_xor2_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
}
__device__ __forceinline__ float hc_lane_xor4_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float hc_lane_xor8_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false));
}
__device__ __forceinline__ float hc_lane_xor16_f32(float v) {
    int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp2f(-x * kHcLog2E));
}

__device__ __forceinline__ float hc_warp_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += hc_lane_xor1_f32(v);
    v += hc_lane_xor2_f32(v);
    v += hc_lane_xor4_f32(v);
    v += hc_lane_xor8_f32(v);
    v += hc_lane_xor16_f32(v);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + exp2f(-x * kHcLog2E));
}

constexpr int kHcCounterBanks = 64;
__device__ float g_hc_inj_part[kHcCounterBanks][kPrefillRows][4][4];
__device__ uint32_t g_hc_inj_done[kHcCounterBanks][kPrefillRows];

__device__ __forceinline__ int hc_ptr_bank(const void* p) {
    uintptr_t u = reinterpret_cast<uintptr_t>(p);
    return static_cast<int>(((u >> 8) ^ (u >> 15)) & (kHcCounterBanks - 1));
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

// Fused Dynamic Hyper-Connections (hc_count = 4, fast path for D % 4 == 0):
// 1 Wave32 (32 threads) per block, 4 halfs (uint2 = 8 bytes) per lane = 256B/wave (exact gfx1201 cacheline!).
// Reads H [M, 4, D] ONCE into registers, computes x_in [M, D] AND updates H in-place with H_res [M, 4, 4].
__global__ __launch_bounds__(32)
void hyper_conn_dynamic_mix_vec4_kernel(
    __half* __restrict__ streams,
    const float* __restrict__ alpha,
    const float* __restrict__ H_res,
    __half* __restrict__ x_in,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx >= D) return;

    const float* a = alpha + static_cast<size_t>(m) * 4;
    const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];

    const float* hr = H_res + static_cast<size_t>(m) * 16;

    __half* base = streams + static_cast<size_t>(m) * 4 * D + idx;
    float f[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint2 raw = *reinterpret_cast<const uint2*>(base + static_cast<size_t>(c) * D);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        f[c][0] = __half2float(__low2half(h2[0]));
        f[c][1] = __half2float(__high2half(h2[0]));
        f[c][2] = __half2float(__low2half(h2[1]));
        f[c][3] = __half2float(__high2half(h2[1]));
    }

    // 1. Sublayer input x_in[m, d] = sum_c alpha[m, c] * H_old[m, c, d]
    float xo[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        xo[k] = fmaf(a3, f[3][k], fmaf(a2, f[2][k], fmaf(a1, f[1][k], a0 * f[0][k])));
    }
    uint2 x_pack;
    __half2* xh2 = reinterpret_cast<__half2*>(&x_pack);
    xh2[0] = __floats2half2_rn(xo[0], xo[1]);
    xh2[1] = __floats2half2_rn(xo[2], xo[3]);
    *reinterpret_cast<uint2*>(x_in + static_cast<size_t>(m) * D + idx) = x_pack;

    // 2. In-place 4x4 residual stream transition: H_new[m, r, d] = sum_c H_res[m, r, c] * H_old[m, c, d]
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float r0 = hr[r * 4 + 0];
        const float r1 = hr[r * 4 + 1];
        const float r2 = hr[r * 4 + 2];
        const float r3 = hr[r * 4 + 3];
        float yo[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            yo[k] = fmaf(r3, f[3][k], fmaf(r2, f[2][k], fmaf(r1, f[1][k], r0 * f[0][k])));
        }
        uint2 y_pack;
        __half2* yh2 = reinterpret_cast<__half2*>(&y_pack);
        yh2[0] = __floats2half2_rn(yo[0], yo[1]);
        yh2[1] = __floats2half2_rn(yo[2], yo[3]);
        *reinterpret_cast<uint2*>(base + static_cast<size_t>(r) * D) = y_pack;
    }
}

__global__ __launch_bounds__(64)
void hyper_conn_dynamic_mix_scalar_kernel(
    __half* __restrict__ streams,
    const float* __restrict__ alpha,
    const float* __restrict__ H_res,
    __half* __restrict__ x_in,
    int D)
{
    const int m = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D) return;

    const float* a = alpha + static_cast<size_t>(m) * 4;
    const float* hr = H_res + static_cast<size_t>(m) * 16;
    __half* base = streams + static_cast<size_t>(m) * 4 * D + idx;

    const float f0 = __half2float(base[0 * D]);
    const float f1 = __half2float(base[1 * D]);
    const float f2 = __half2float(base[2 * D]);
    const float f3 = __half2float(base[3 * D]);

    const float xv = fmaf(a[3], f3, fmaf(a[2], f2, fmaf(a[1], f1, a[0] * f0)));
    x_in[static_cast<size_t>(m) * D + idx] = __float2half_rn(xv);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float yv = fmaf(hr[r * 4 + 3], f3,
                         fmaf(hr[r * 4 + 2], f2,
                         fmaf(hr[r * 4 + 1], f1, hr[r * 4 + 0] * f0)));
        base[static_cast<size_t>(r) * D] = __float2half_rn(yv);
    }
}

// Layer-1 PLE / Engram gated causal depthwise conv1d + norm_conv + SiLU (single-workgroup fused kernel).
// Fast register-resident path for D <= 2048 (512 threads = 16 Wave32s, <= 2 half2 pairs = 4 channels/thread):
// Loads norm weights, conv weights, and conv_state ONCE across all M tokens; stores conv_state ONCE.
__global__ __launch_bounds__(512)
void ple_gate_conv_fuse_reg2k_kernel(
    const __half* __restrict__ query,
    const __half* __restrict__ key,
    const __half* __restrict__ value,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_conv_w,
    const __half* __restrict__ conv_weight,
    __half* __restrict__ conv_state,
    __half* __restrict__ out,
    int M,
    int D,
    float eps)
{
    constexpr int MAX_PAIRS = 2;  // up to 512 * 2 * 2 = 2048 channels
    const int tid = threadIdx.x;  // 0..511
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..15

    __shared__ float s_red[3][16];
    __shared__ float s_gate;
    __shared__ float s_inv_rms_c;

    // Preload per-channel weights and conv_state into registers once for all M tokens
    float nwq[MAX_PAIRS * 2];
    float nwk[MAX_PAIRS * 2];
    float nwc[MAX_PAIRS * 2];
    float cw0[MAX_PAIRS * 2], cw1[MAX_PAIRS * 2], cw2[MAX_PAIRS * 2], cw3[MAX_PAIRS * 2];
    float st0[MAX_PAIRS * 2], st1[MAX_PAIRS * 2], st2[MAX_PAIRS * 2];

    #pragma unroll
    for (int p = 0; p < MAX_PAIRS; ++p) {
        const int c = (p * 512 + tid) * 2;
        if (c < D) {
            const __half2 hq = *reinterpret_cast<const __half2*>(norm_query_w + c);
            const __half2 hk = *reinterpret_cast<const __half2*>(norm_key_w + c);
            const __half2 hc = *reinterpret_cast<const __half2*>(norm_conv_w + c);
            nwq[p * 2 + 0] = __half2float(__low2half(hq));
            nwq[p * 2 + 1] = __half2float(__high2half(hq));
            nwk[p * 2 + 0] = __half2float(__low2half(hk));
            nwk[p * 2 + 1] = __half2float(__high2half(hk));
            nwc[p * 2 + 0] = __half2float(__low2half(hc));
            nwc[p * 2 + 1] = __half2float(__high2half(hc));

            // conv_weight [D, 4]: channels c and c+1 are 8 contiguous halfs = 16B uint4
            const uint4 wv = *reinterpret_cast<const uint4*>(conv_weight + static_cast<size_t>(c) * 4);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            cw0[p * 2 + 0] = __half2float(__low2half(w2[0]));
            cw1[p * 2 + 0] = __half2float(__high2half(w2[0]));
            cw2[p * 2 + 0] = __half2float(__low2half(w2[1]));
            cw3[p * 2 + 0] = __half2float(__high2half(w2[1]));
            cw0[p * 2 + 1] = __half2float(__low2half(w2[2]));
            cw1[p * 2 + 1] = __half2float(__high2half(w2[2]));
            cw2[p * 2 + 1] = __half2float(__low2half(w2[3]));
            cw3[p * 2 + 1] = __half2float(__high2half(w2[3]));

            // conv_state [D, 3]: channels c and c+1 are 6 contiguous halfs = 3 half2s (4B aligned)
            const __half2* st_ptr = reinterpret_cast<const __half2*>(conv_state + static_cast<size_t>(c) * 3);
            const __half2 s_a = st_ptr[0];
            const __half2 s_b = st_ptr[1];
            const __half2 s_c = st_ptr[2];
            st0[p * 2 + 0] = __half2float(__low2half(s_a));
            st1[p * 2 + 0] = __half2float(__high2half(s_a));
            st2[p * 2 + 0] = __half2float(__low2half(s_b));
            st0[p * 2 + 1] = __half2float(__high2half(s_b));
            st1[p * 2 + 1] = __half2float(__low2half(s_c));
            st2[p * 2 + 1] = __half2float(__high2half(s_c));
        }
    }

    const float inv_D = 1.0f / static_cast<float>(D);
    const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

    for (int m = 0; m < M; ++m) {
        const __half* q_m = query + static_cast<size_t>(m) * D;
        const __half* k_m = key   + static_cast<size_t>(m) * D;
        const __half* v_m = value + static_cast<size_t>(m) * D;
        __half* o_m       = out   + static_cast<size_t>(m) * D;

        // Pass 1: single-pass Q_sq, K_sq, and raw (Q*wQ).(K*wK) dot product
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        float qk_dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int c = (p * 512 + tid) * 2;
            if (c < D) {
                const __half2 qh = *reinterpret_cast<const __half2*>(q_m + c);
                const __half2 kh = *reinterpret_cast<const __half2*>(k_m + c);
                const float q0 = __half2float(__low2half(qh));
                const float q1 = __half2float(__high2half(qh));
                const float k0 = __half2float(__low2half(kh));
                const float k1 = __half2float(__high2half(kh));
                q_sq = fmaf(q0, q0, fmaf(q1, q1, q_sq));
                k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
                qk_dot = fmaf(q0 * nwq[p * 2 + 0], k0 * nwk[p * 2 + 0], qk_dot);
                qk_dot = fmaf(q1 * nwq[p * 2 + 1], k1 * nwk[p * 2 + 1], qk_dot);
            }
        }

        q_sq   = warp_reduce_sum(q_sq);
        k_sq   = warp_reduce_sum(k_sq);
        qk_dot = warp_reduce_sum(qk_dot);
        if (lane == 0) {
            s_red[0][warp] = q_sq;
            s_red[1][warp] = k_sq;
            s_red[2][warp] = qk_dot;
        }
        __syncthreads();

        if (warp == 0) {
            float tq  = (lane < 16) ? s_red[0][lane] : 0.0f;
            float tk  = (lane < 16) ? s_red[1][lane] : 0.0f;
            float tqk = (lane < 16) ? s_red[2][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tq  += __shfl_xor(tq, off, 32);
                tk  += __shfl_xor(tk, off, 32);
                tqk += __shfl_xor(tqk, off, 32);
            }
            if (lane == 0) {
                const float inv_rms_q = rsqrtf(tq * inv_D + eps);
                const float inv_rms_k = rsqrtf(tk * inv_D + eps);
                const float scaled_dot = (tqk * inv_rms_q * inv_rms_k) * inv_sqrt_D;
                s_gate = 1.0f / (1.0f + expf(-scaled_dot));
            }
        }
        __syncthreads();
        const float gate = s_gate;

        // Pass 2: gate * V -> causal depthwise conv1d (width 4) + accumulate conv_out^2
        float c_out[MAX_PAIRS * 2];
        float c_sq = 0.0f;
        #pragma unroll
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int c = (p * 512 + tid) * 2;
            if (c < D) {
                const __half2 vh = *reinterpret_cast<const __half2*>(v_m + c);
                const float u0 = gate * __half2float(__low2half(vh));
                const float u1 = gate * __half2float(__high2half(vh));

                const int i0 = p * 2 + 0;
                const int i1 = p * 2 + 1;

                const float y0 = fmaf(u0, cw3[i0], fmaf(st2[i0], cw2[i0], fmaf(st1[i0], cw1[i0], st0[i0] * cw0[i0])));
                const float y1 = fmaf(u1, cw3[i1], fmaf(st2[i1], cw2[i1], fmaf(st1[i1], cw1[i1], st0[i1] * cw0[i1])));
                st0[i0] = st1[i0]; st1[i0] = st2[i0]; st2[i0] = u0;
                st0[i1] = st1[i1]; st1[i1] = st2[i1]; st2[i1] = u1;

                c_out[i0] = y0;
                c_out[i1] = y1;
                c_sq = fmaf(y0, y0, fmaf(y1, y1, c_sq));
            }
        }

        c_sq = warp_reduce_sum(c_sq);
        if (lane == 0) s_red[0][warp] = c_sq;
        __syncthreads();

        if (warp == 0) {
            float tc = (lane < 16) ? s_red[0][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tc += __shfl_xor(tc, off, 32);
            if (lane == 0) s_inv_rms_c = rsqrtf(tc * inv_D + eps);
        }
        __syncthreads();
        const float inv_rms_c = s_inv_rms_c;

        // Pass 3: norm_conv + SiLU -> write residual delta [m, D]
        #pragma unroll
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int c = (p * 512 + tid) * 2;
            if (c < D) {
                const float z0 = c_out[p * 2 + 0] * inv_rms_c * nwc[p * 2 + 0];
                const float z1 = c_out[p * 2 + 1] * inv_rms_c * nwc[p * 2 + 1];
                *reinterpret_cast<__half2*>(o_m + c) = __floats2half2_rn(silu_f32(z0), silu_f32(z1));
            }
        }
    }

    // Store updated conv_state ONCE back to global memory
    #pragma unroll
    for (int p = 0; p < MAX_PAIRS; ++p) {
        const int c = (p * 512 + tid) * 2;
        if (c < D) {
            __half2* st_ptr = reinterpret_cast<__half2*>(conv_state + static_cast<size_t>(c) * 3);
            st_ptr[0] = __floats2half2_rn(st0[p * 2 + 0], st1[p * 2 + 0]);
            st_ptr[1] = __floats2half2_rn(st2[p * 2 + 0], st0[p * 2 + 1]);
            st_ptr[2] = __floats2half2_rn(st1[p * 2 + 1], st2[p * 2 + 1]);
        }
    }
}

// Fast path for 2048 < D <= 8192 (e.g. D = 8192 = 4 * 2048 full HC PLE width!):
// 512 threads = 16 Wave32s, <= 8 half2 pairs = 16 channels/thread, conv_out[16] held in registers.
__global__ __launch_bounds__(512)
void ple_gate_conv_fuse_reg8k_kernel(
    const __half* __restrict__ query,
    const __half* __restrict__ key,
    const __half* __restrict__ value,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_conv_w,
    const __half* __restrict__ conv_weight,
    __half* __restrict__ conv_state,
    __half* __restrict__ out,
    int M,
    int D,
    float eps)
{
    constexpr int MAX_PAIRS = 8;  // up to 512 * 8 * 2 = 8192 channels
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_red[3][16];
    __shared__ float s_gate;
    __shared__ float s_inv_rms_c;

    const float inv_D = 1.0f / static_cast<float>(D);
    const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

    for (int m = 0; m < M; ++m) {
        const __half* q_m = query + static_cast<size_t>(m) * D;
        const __half* k_m = key   + static_cast<size_t>(m) * D;
        const __half* v_m = value + static_cast<size_t>(m) * D;
        __half* o_m       = out   + static_cast<size_t>(m) * D;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        float qk_dot = 0.0f;
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int c = (p * 512 + tid) * 2;
            if (c >= D) break;
            const __half2 qh  = *reinterpret_cast<const __half2*>(q_m + c);
            const __half2 kh  = *reinterpret_cast<const __half2*>(k_m + c);
            const __half2 wqh = *reinterpret_cast<const __half2*>(norm_query_w + c);
            const __half2 wkh = *reinterpret_cast<const __half2*>(norm_key_w + c);
            const float q0 = __half2float(__low2half(qh));
            const float q1 = __half2float(__high2half(qh));
            const float k0 = __half2float(__low2half(kh));
            const float k1 = __half2float(__high2half(kh));
            q_sq = fmaf(q0, q0, fmaf(q1, q1, q_sq));
            k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
            qk_dot = fmaf(q0 * __half2float(__low2half(wqh)),  k0 * __half2float(__low2half(wkh)),  qk_dot);
            qk_dot = fmaf(q1 * __half2float(__high2half(wqh)), k1 * __half2float(__high2half(wkh)), qk_dot);
        }

        q_sq   = warp_reduce_sum(q_sq);
        k_sq   = warp_reduce_sum(k_sq);
        qk_dot = warp_reduce_sum(qk_dot);
        if (lane == 0) {
            s_red[0][warp] = q_sq;
            s_red[1][warp] = k_sq;
            s_red[2][warp] = qk_dot;
        }
        __syncthreads();

        if (warp == 0) {
            float tq  = (lane < 16) ? s_red[0][lane] : 0.0f;
            float tk  = (lane < 16) ? s_red[1][lane] : 0.0f;
            float tqk = (lane < 16) ? s_red[2][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tq  += __shfl_xor(tq, off, 32);
                tk  += __shfl_xor(tk, off, 32);
                tqk += __shfl_xor(tqk, off, 32);
            }
            if (lane == 0) {
                const float inv_rms_q = rsqrtf(tq * inv_D + eps);
                const float inv_rms_k = rsqrtf(tk * inv_D + eps);
                const float scaled_dot = (tqk * inv_rms_q * inv_rms_k) * inv_sqrt_D;
                s_gate = 1.0f / (1.0f + expf(-scaled_dot));
            }
        }
        __syncthreads();
        const float gate = s_gate;

        float c_out[MAX_PAIRS * 2];
        float c_sq = 0.0f;
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int c = (p * 512 + tid) * 2;
            if (c >= D) break;
            const __half2 vh = *reinterpret_cast<const __half2*>(v_m + c);
            const float u0 = gate * __half2float(__low2half(vh));
            const float u1 = gate * __half2float(__high2half(vh));

            const uint4 wv = *reinterpret_cast<const uint4*>(conv_weight + static_cast<size_t>(c) * 4);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);

            __half2* st_ptr = reinterpret_cast<__half2*>(conv_state + static_cast<size_t>(c) * 3);
            const __half2 s_a = st_ptr[0];
            const __half2 s_b = st_ptr[1];
            const __half2 s_c = st_ptr[2];

            const float s0_0 = __half2float(__low2half(s_a));
            const float s1_0 = __half2float(__high2half(s_a));
            const float s2_0 = __half2float(__low2half(s_b));
            const float s0_1 = __half2float(__high2half(s_b));
            const float s1_1 = __half2float(__low2half(s_c));
            const float s2_1 = __half2float(__high2half(s_c));

            const float y0 = fmaf(u0,   __half2float(__high2half(w2[1])),
                             fmaf(s2_0, __half2float(__low2half(w2[1])),
                             fmaf(s1_0, __half2float(__high2half(w2[0])),
                                  s0_0 * __half2float(__low2half(w2[0])))));
            const float y1 = fmaf(u1,   __half2float(__high2half(w2[3])),
                             fmaf(s2_1, __half2float(__low2half(w2[3])),
                             fmaf(s1_1, __half2float(__high2half(w2[2])),
                                  s0_1 * __half2float(__low2half(w2[2])))));

            st_ptr[0] = __floats2half2_rn(s1_0, s2_0);
            st_ptr[1] = __floats2half2_rn(u0,   s1_1);
            st_ptr[2] = __floats2half2_rn(s2_1, u1);

            c_out[p * 2 + 0] = y0;
            c_out[p * 2 + 1] = y1;
            c_sq = fmaf(y0, y0, fmaf(y1, y1, c_sq));
        }

        c_sq = warp_reduce_sum(c_sq);
        if (lane == 0) s_red[0][warp] = c_sq;
        __syncthreads();

        if (warp == 0) {
            float tc = (lane < 16) ? s_red[0][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tc += __shfl_xor(tc, off, 32);
            if (lane == 0) s_inv_rms_c = rsqrtf(tc * inv_D + eps);
        }
        __syncthreads();
        const float inv_rms_c = s_inv_rms_c;

        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int c = (p * 512 + tid) * 2;
            if (c >= D) break;
            const __half2 nwc = *reinterpret_cast<const __half2*>(norm_conv_w + c);
            const float z0 = c_out[p * 2 + 0] * inv_rms_c * __half2float(__low2half(nwc));
            const float z1 = c_out[p * 2 + 1] * inv_rms_c * __half2float(__high2half(nwc));
            *reinterpret_cast<__half2*>(o_m + c) = __floats2half2_rn(silu_f32(z0), silu_f32(z1));
        }
    }
}

// Arbitrary-D fallback (> 8192): two-pass conv1d (pass 1 computes norm, pass 2 updates conv_state + emits out).
__global__ __launch_bounds__(512)
void ple_gate_conv_fuse_generic_kernel(
    const __half* __restrict__ query,
    const __half* __restrict__ key,
    const __half* __restrict__ value,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_conv_w,
    const __half* __restrict__ conv_weight,
    __half* __restrict__ conv_state,
    __half* __restrict__ out,
    int M,
    int D,
    float eps)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_red[3][16];
    __shared__ float s_gate;
    __shared__ float s_inv_rms_c;

    const float inv_D = 1.0f / static_cast<float>(D);
    const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

    for (int m = 0; m < M; ++m) {
        const __half* q_m = query + static_cast<size_t>(m) * D;
        const __half* k_m = key   + static_cast<size_t>(m) * D;
        const __half* v_m = value + static_cast<size_t>(m) * D;
        __half* o_m       = out   + static_cast<size_t>(m) * D;

        float q_sq = 0.0f, k_sq = 0.0f, qk_dot = 0.0f;
        for (int c = tid * 2; c < D; c += 1024) {
            const __half2 qh  = *reinterpret_cast<const __half2*>(q_m + c);
            const __half2 kh  = *reinterpret_cast<const __half2*>(k_m + c);
            const __half2 wqh = *reinterpret_cast<const __half2*>(norm_query_w + c);
            const __half2 wkh = *reinterpret_cast<const __half2*>(norm_key_w + c);
            const float q0 = __half2float(__low2half(qh));
            const float q1 = __half2float(__high2half(qh));
            const float k0 = __half2float(__low2half(kh));
            const float k1 = __half2float(__high2half(kh));
            q_sq = fmaf(q0, q0, fmaf(q1, q1, q_sq));
            k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
            qk_dot = fmaf(q0 * __half2float(__low2half(wqh)),  k0 * __half2float(__low2half(wkh)),  qk_dot);
            qk_dot = fmaf(q1 * __half2float(__high2half(wqh)), k1 * __half2float(__high2half(wkh)), qk_dot);
        }

        q_sq = warp_reduce_sum(q_sq);
        k_sq = warp_reduce_sum(k_sq);
        qk_dot = warp_reduce_sum(qk_dot);
        if (lane == 0) {
            s_red[0][warp] = q_sq;
            s_red[1][warp] = k_sq;
            s_red[2][warp] = qk_dot;
        }
        __syncthreads();

        if (warp == 0) {
            float tq = (lane < 16) ? s_red[0][lane] : 0.0f;
            float tk = (lane < 16) ? s_red[1][lane] : 0.0f;
            float tqk = (lane < 16) ? s_red[2][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tq += __shfl_xor(tq, off, 32);
                tk += __shfl_xor(tk, off, 32);
                tqk += __shfl_xor(tqk, off, 32);
            }
            if (lane == 0) {
                const float inv_rms_q = rsqrtf(tq * inv_D + eps);
                const float inv_rms_k = rsqrtf(tk * inv_D + eps);
                s_gate = 1.0f / (1.0f + expf(-(tqk * inv_rms_q * inv_rms_k) * inv_sqrt_D));
            }
        }
        __syncthreads();
        const float gate = s_gate;

        float c_sq = 0.0f;
        for (int c = tid * 2; c < D; c += 1024) {
            const __half2 vh = *reinterpret_cast<const __half2*>(v_m + c);
            const float u0 = gate * __half2float(__low2half(vh));
            const float u1 = gate * __half2float(__high2half(vh));
            const uint4 wv = *reinterpret_cast<const uint4*>(conv_weight + static_cast<size_t>(c) * 4);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            const __half2* st_ptr = reinterpret_cast<const __half2*>(conv_state + static_cast<size_t>(c) * 3);
            const __half2 s_a = st_ptr[0], s_b = st_ptr[1], s_c = st_ptr[2];
            const float y0 = fmaf(u0, __half2float(__high2half(w2[1])),
                             fmaf(__half2float(__low2half(s_b)), __half2float(__low2half(w2[1])),
                             fmaf(__half2float(__high2half(s_a)), __half2float(__high2half(w2[0])),
                                  __half2float(__low2half(s_a)) * __half2float(__low2half(w2[0])))));
            const float y1 = fmaf(u1, __half2float(__high2half(w2[3])),
                             fmaf(__half2float(__high2half(s_c)), __half2float(__low2half(w2[3])),
                             fmaf(__half2float(__low2half(s_c)), __half2float(__high2half(w2[2])),
                                  __half2float(__high2half(s_b)) * __half2float(__low2half(w2[2])))));
            c_sq = fmaf(y0, y0, fmaf(y1, y1, c_sq));
        }
        c_sq = warp_reduce_sum(c_sq);
        if (lane == 0) s_red[0][warp] = c_sq;
        __syncthreads();
        if (warp == 0) {
            float tc = (lane < 16) ? s_red[0][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tc += __shfl_xor(tc, off, 32);
            if (lane == 0) s_inv_rms_c = rsqrtf(tc * inv_D + eps);
        }
        __syncthreads();
        const float inv_rms_c = s_inv_rms_c;

        for (int c = tid * 2; c < D; c += 1024) {
            const __half2 vh = *reinterpret_cast<const __half2*>(v_m + c);
            const float u0 = gate * __half2float(__low2half(vh));
            const float u1 = gate * __half2float(__high2half(vh));
            const uint4 wv = *reinterpret_cast<const uint4*>(conv_weight + static_cast<size_t>(c) * 4);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            __half2* st_ptr = reinterpret_cast<__half2*>(conv_state + static_cast<size_t>(c) * 3);
            const __half2 s_a = st_ptr[0], s_b = st_ptr[1], s_c = st_ptr[2];
            const float s0_0 = __half2float(__low2half(s_a));
            const float s1_0 = __half2float(__high2half(s_a));
            const float s2_0 = __half2float(__low2half(s_b));
            const float s0_1 = __half2float(__high2half(s_b));
            const float s1_1 = __half2float(__low2half(s_c));
            const float s2_1 = __half2float(__high2half(s_c));
            const float y0 = fmaf(u0, __half2float(__high2half(w2[1])),
                             fmaf(s2_0, __half2float(__low2half(w2[1])),
                             fmaf(s1_0, __half2float(__high2half(w2[0])),
                                  s0_0 * __half2float(__low2half(w2[0])))));
            const float y1 = fmaf(u1, __half2float(__high2half(w2[3])),
                             fmaf(s2_1, __half2float(__low2half(w2[3])),
                             fmaf(s1_1, __half2float(__high2half(w2[2])),
                                  s0_1 * __half2float(__low2half(w2[2])))));
            st_ptr[0] = __floats2half2_rn(s1_0, s2_0);
            st_ptr[1] = __floats2half2_rn(u0,   s1_1);
            st_ptr[2] = __floats2half2_rn(s2_1, u1);
            const __half2 nwc = *reinterpret_cast<const __half2*>(norm_conv_w + c);
            const float z0 = y0 * inv_rms_c * __half2float(__low2half(nwc));
            const float z1 = y1 * inv_rms_c * __half2float(__high2half(nwc));
            *reinterpret_cast<__half2*>(o_m + c) = __floats2half2_rn(silu_f32(z0), silu_f32(z1));
        }
    }
}

__global__ __launch_bounds__(256)
void broadcast_streams_vec8_kernel(
    const __half* __restrict__ in,
    __half* __restrict__ out,
    int num_streams,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx >= D) return;
    const uint4 v = *reinterpret_cast<const uint4*>(in + static_cast<size_t>(m) * D + idx);
    __half* dst_m = out + static_cast<size_t>(m) * num_streams * D + idx;
    for (int s = 0; s < num_streams; ++s) {
        *reinterpret_cast<uint4*>(dst_m + static_cast<size_t>(s) * D) = v;
    }
}

__global__ __launch_bounds__(256)
void broadcast_streams_scalar_kernel(
    const __half* __restrict__ in,
    __half* __restrict__ out,
    int num_streams,
    int D)
{
    const int m = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D) return;
    const __half v = in[static_cast<size_t>(m) * D + idx];
    __half* dst_m = out + static_cast<size_t>(m) * num_streams * D + idx;
    for (int s = 0; s < num_streams; ++s) {
        dst_m[static_cast<size_t>(s) * D] = v;
    }
}

__global__ __launch_bounds__(256)
void residual_add_vec2_kernel(
    __half* __restrict__ dst,
    const __half* __restrict__ src,
    int N)
{
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= N) return;
    const __half2 a = *reinterpret_cast<const __half2*>(dst + idx);
    const __half2 b = *reinterpret_cast<const __half2*>(src + idx);
    const float r0 = __half2float(__low2half(a)) + __half2float(__low2half(b));
    const float r1 = __half2float(__high2half(a)) + __half2float(__high2half(b));
    *reinterpret_cast<__half2*>(dst + idx) = __floats2half2_rn(r0, r1);
}

__global__ __launch_bounds__(256)
void residual_add_scalar_kernel(
    __half* __restrict__ dst,
    const __half* __restrict__ src,
    int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    dst[idx] = __float2half_rn(__half2float(dst[idx]) + __half2float(src[idx]));
}

// ============================================================================
// Exact Qwen4-35B-A3B Forward Kernels
// ============================================================================

template <bool GROUPED>
__global__ __launch_bounds__(256)
void rmsnorm_centered_fp16_kernel(
    const __half* __restrict__ in,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int num_groups,
    int group_size,
    float eps)
{
    const int g = GROUPED ? blockIdx.x : 0;
    const int m = GROUPED ? blockIdx.y : blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const size_t row_off = (static_cast<size_t>(m) * (GROUPED ? num_groups : 1) + g) * group_size;
    const __half* row_in = in + row_off;
    __half* row_out = out + row_off;
    const __half* row_w = GROUPED ? (weight + static_cast<size_t>(g) * group_size) : weight;

    float sum_sq = 0.0f;
    for (int i = tid * 2; i < group_size; i += blockDim.x * 2) {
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

    if (warp == 0) {
        float total = (lane < num_warps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_warp[0] = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int i = tid * 2; i < group_size; i += blockDim.x * 2) {
        __half2 v = *reinterpret_cast<const __half2*>(row_in + i);
        __half2 w = *reinterpret_cast<const __half2*>(row_w + i);
        float f0 = __half2float(__low2half(v)) * inv_rms * (1.0f + __half2float(__low2half(w)));
        float f1 = __half2float(__high2half(v)) * inv_rms * (1.0f + __half2float(__high2half(w)));
        *reinterpret_cast<__half2*>(row_out + i) = __floats2half2_rn(f0, f1);
    }
}

__global__ __launch_bounds__(256)
void silu_scale_inplace_kernel(__half* __restrict__ x, int N, float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = __half2float(x[idx]) * scale;
    x[idx] = __float2half_rn(silu_f32(v));
}

__global__ __launch_bounds__(256)
void hc_gated_mix_mean_kernel(
    const __half* __restrict__ hc_normed,
    const __half* __restrict__ mix_logits,
    __half* __restrict__ out,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= D) return;

    const size_t base = static_cast<size_t>(m) * 4 * D + idx;
    float r0 = 0.0f, r1 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const __half2 hn = *reinterpret_cast<const __half2*>(hc_normed + base + static_cast<size_t>(c) * D);
        const __half2 ml = *reinterpret_cast<const __half2*>(mix_logits + base + static_cast<size_t>(c) * D);
        r0 = fmaf(sigmoid_f32(__half2float(__low2half(ml))),  __half2float(__low2half(hn)),  r0);
        r1 = fmaf(sigmoid_f32(__half2float(__high2half(ml))), __half2float(__high2half(hn)), r1);
    }
    *reinterpret_cast<__half2*>(out + static_cast<size_t>(m) * D + idx) =
        __floats2half2_rn(r0 * 0.25f, r1 * 0.25f);
}

template <int TM>
__global__ __launch_bounds__(256)
void hc_block_inject_proj_kernel(
    const __half* __restrict__ hc_normed,
    const __half* __restrict__ block_inject_w,
    float* __restrict__ inject_w,
    int hc_dim)
{
    const int c = blockIdx.x;  // 0..3
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const __half* w_row = block_inject_w + static_cast<size_t>(c) * hc_dim;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int k = tid * 8; k < hc_dim; k += 256 * 8) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(hc_normed + static_cast<size_t>(m) * hc_dim + k);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            acc[m] = hc_fdot2_h2(x2[0], w2[0], acc[m]);
            acc[m] = hc_fdot2_h2(x2[1], w2[1], acc[m]);
            acc[m] = hc_fdot2_h2(x2[2], w2[2], acc[m]);
            acc[m] = hc_fdot2_h2(x2[3], w2[3], acc[m]);
        }
    }

    __shared__ float s_red[TM][8];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[m][warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float v = (lane < 8) ? s_red[m][lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                inject_w[static_cast<size_t>(m) * 4 + c] = 2.0f * sigmoid_f32(v * 0.25f);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void hc_block_inject_proj_general_kernel(
    const __half* __restrict__ hc_normed,
    const __half* __restrict__ block_inject_w,
    float* __restrict__ inject_w,
    int M,
    int hc_dim)
{
    const int c = blockIdx.x;          // 0..3
    const int m_base = blockIdx.y * 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const __half* w_row = block_inject_w + static_cast<size_t>(c) * hc_dim;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = tid * 8; k < hc_dim; k += 256 * 8) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m_base + m < M) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    hc_normed + static_cast<size_t>(m_base + m) * hc_dim + k);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                acc[m] = hc_fdot2_h2(x2[0], w2[0], acc[m]);
                acc[m] = hc_fdot2_h2(x2[1], w2[1], acc[m]);
                acc[m] = hc_fdot2_h2(x2[2], w2[2], acc[m]);
                acc[m] = hc_fdot2_h2(x2[3], w2[3], acc[m]);
            }
        }
    }

    __shared__ float s_red[4][8];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[m][warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m_base + m < M) {
                float v = (lane < 8) ? s_red[m][lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) {
                    inject_w[static_cast<size_t>(m_base + m) * 4 + c] = 2.0f * sigmoid_f32(v * 0.25f);
                }
            }
        }
    }
}

// Fused [Optional Prior Inject Add] + Grouped Centered RMSNorm (4 x 2048) + Block Inject Weight Projection (M in 1..kPrefillRows)
template <bool FUSE_INJECT>
__global__ __launch_bounds__(256)
void hc_norm_and_inject_proj_2k_kernel(
    __half* __restrict__ streams,              // [M, 4, 2048] (in-place updated if FUSE_INJECT)
    const __half* __restrict__ sub_out,        // [M, 2048] (used if FUSE_INJECT)
    const __half* __restrict__ hc_norm_w,      // [4, 2048]
    const __half* __restrict__ block_inject_w, // [4, 8192]
    __half* __restrict__ hc_normed,            // [M, 4, 2048]
    float* __restrict__ inject_w,              // [M, 4] (read prev if FUSE_INJECT, write next at done==4)
    float eps,
    int8_t* __restrict__ hc_q_out,             // optional [M, 4, 2048] int8 (null = skip)
    float* __restrict__ hc_sx_out)             // optional [M, 4] per-(row, group) scales
{
    constexpr int D = 2048;
    constexpr int HC_DIM = 8192;
    const int g = blockIdx.x;    // 0..3
    const int m = blockIdx.y;    // 0..M-1 (M <= kPrefillRows)
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;   // 0..7
    const int col = tid * 8;     // 0..2040

    const size_t group_off = (static_cast<size_t>(m) * 4 + g) * D + col;
    const size_t w_off     = static_cast<size_t>(g) * D + col;

    const uint4 xv = *reinterpret_cast<const uint4*>(streams + group_off);
    const uint4 wv = *reinterpret_cast<const uint4*>(hc_norm_w + w_off);
    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
    const __half2* w2 = reinterpret_cast<const __half2*>(&wv);

    float xf[8];
    float sum_sq = 0.0f;
    if constexpr (FUSE_INJECT) {
        const float prev_b = inject_w[static_cast<size_t>(m) * 4 + g];
        const uint4 sv = *reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(m) * D + col);
        const __half2* s2 = reinterpret_cast<const __half2*>(&sv);
        uint4 upd_v;
        __half2* upd2 = reinterpret_cast<__half2*>(&upd_v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xp = __half22float2(x2[i]);
            const float2 sp = __half22float2(s2[i]);
            const __half2 h = __floats2half2_rn(fmaf(prev_b, sp.x, xp.x), fmaf(prev_b, sp.y, xp.y));
            upd2[i] = h;
            const float2 hp = __half22float2(h);
            xf[i * 2 + 0] = hp.x;
            xf[i * 2 + 1] = hp.y;
            sum_sq = fmaf(hp.x, hp.x, fmaf(hp.y, hp.y, sum_sq));
        }
        *reinterpret_cast<uint4*>(streams + group_off) = upd_v;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 p = __half22float2(x2[i]);
            xf[i * 2 + 0] = p.x;
            xf[i * 2 + 1] = p.y;
            sum_sq = fmaf(p.x, p.x, fmaf(p.y, p.y, sum_sq));
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_warp[4][8];
    // Projection partials reuse s_warp immediately. A fast first wave can
    // overwrite s_warp[0][0] before another wave has loaded the RMS scale.
    __shared__ float s_inv_rms;
    if (lane == 0) s_warp[0][warp] = sum_sq;
    hc_lds_barrier();

    if (warp == 0) {
        float total = (lane < 8) ? s_warp[0][lane] : 0.0f;
        total += hc_lane_xor1_f32(total);
        total += hc_lane_xor2_f32(total);
        total += hc_lane_xor4_f32(total);
        if (lane == 0) s_inv_rms = rsqrtf(total * (1.0f / static_cast<float>(D)) + eps);
    }
    hc_lds_barrier();
    const float inv_rms = s_inv_rms;

    uint4 out_v;
    __half2* out2 = reinterpret_cast<__half2*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wp = __half22float2(w2[i]);
        const float n0 = xf[i * 2 + 0] * inv_rms * (1.0f + wp.x);
        const float n1 = xf[i * 2 + 1] * inv_rms * (1.0f + wp.y);
        out2[i] = __floats2half2_rn(n0, n1);
    }
    *reinterpret_cast<uint4*>(hc_normed + group_off) = out_v;

    if (hc_q_out != nullptr) {
        // Per-(m, g) INT8 quantization of the normalized group for the int8 HC down GEMM.
        __shared__ float s_qamax[8];
        float qf[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 qp = __half22float2(out2[i]);
            qf[2 * i] = qp.x;
            qf[2 * i + 1] = qp.y;
            amax = fmaxf(amax, fmaxf(fabsf(qp.x), fabsf(qp.y)));
        }
        amax = hc_warp_max(amax);
        if (lane == 0) s_qamax[warp] = amax;
        hc_lds_barrier();
        if (tid == 0) {
            float mx = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_qamax[w]);
            const float sc = fmaxf(mx / 127.0f, 1e-12f);
            s_qamax[0] = sc;
            hc_sx_out[static_cast<size_t>(m) * 4 + g] = sc;
        }
        hc_lds_barrier();
        const float qinv = 1.0f / s_qamax[0];
        uint32_t lo = 0u, hi = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(qf[i] * qinv)))) & 0xffu;
            const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(qf[i + 4] * qinv)))) & 0xffu;
            lo |= q0 << (8 * i);
            hi |= q1 << (8 * i);
        }
        *reinterpret_cast<uint2*>(hc_q_out + (static_cast<size_t>(m) * 4 + g) * 2048 + col) = make_uint2(lo, hi);
    }

    float inj_acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 bwv = *reinterpret_cast<const uint4*>(
            block_inject_w + static_cast<size_t>(c) * HC_DIM + w_off);
        const __half2* bw2 = reinterpret_cast<const __half2*>(&bwv);
        inj_acc[c] = hc_fdot2_h2(out2[0], bw2[0], inj_acc[c]);
        inj_acc[c] = hc_fdot2_h2(out2[1], bw2[1], inj_acc[c]);
        inj_acc[c] = hc_fdot2_h2(out2[2], bw2[2], inj_acc[c]);
        inj_acc[c] = hc_fdot2_h2(out2[3], bw2[3], inj_acc[c]);
        float s = warp_reduce_sum(inj_acc[c]);
        if (lane == 0) s_warp[c][warp] = s;
    }
    hc_lds_barrier();

    const int bank = hc_ptr_bank(inject_w);
    if (warp == 0 && lane < 8) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = s_warp[c][lane];
            v += hc_lane_xor1_f32(v);
            v += hc_lane_xor2_f32(v);
            v += hc_lane_xor4_f32(v);
            if (lane == 0) {
                g_hc_inj_part[bank][m][g][c] = v;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t done = __hip_atomic_fetch_add(
            &g_hc_inj_done[bank][m], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == 4u) {
            __hip_atomic_store(&g_hc_inj_done[bank][m], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sum = 0.0f;
                #pragma unroll
                for (int gg = 0; gg < 4; ++gg) {
                    sum += __hip_atomic_load(&g_hc_inj_part[bank][m][gg][c],
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                inject_w[static_cast<size_t>(m) * 4 + c] = 2.0f * sigmoid_f32(sum * 0.25f);
            }
        }
    }
}

// 1 Wave32 (32 threads) per block, 4 halfs (uint2 = 8B) per lane = 256B exact gfx1201 cacheline!
// For D=2048, grid=(16, M) spreads across 16 WGPs with 4x fewer instructions than scalar half2.
__global__ __launch_bounds__(32)
void hc_inject_add_dynamic_vec4_kernel(
    __half* __restrict__ streams,
    const __half* __restrict__ sub_out,
    const float* __restrict__ inject_w,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * 32 + threadIdx.x) * 4;
    if (idx >= D) return;

    const uint2 yv = *reinterpret_cast<const uint2*>(sub_out + static_cast<size_t>(m) * D + idx);
    const float2 y01 = __half22float2(*reinterpret_cast<const __half2*>(&yv.x));
    const float2 y23 = __half22float2(*reinterpret_cast<const __half2*>(&yv.y));
    const float4 inj = *reinterpret_cast<const float4*>(inject_w + static_cast<size_t>(m) * 4);
    const float bv[4] = {inj.x, inj.y, inj.z, inj.w};

    __half* base = streams + static_cast<size_t>(m) * 4 * D + idx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float b = bv[c];
        const uint2 hv = *reinterpret_cast<const uint2*>(base + static_cast<size_t>(c) * D);
        const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        const __half2 o01 = __floats2half2_rn(fmaf(b, y01.x, h01.x), fmaf(b, y01.y, h01.y));
        const __half2 o23 = __floats2half2_rn(fmaf(b, y23.x, h23.x), fmaf(b, y23.y, h23.y));
        *reinterpret_cast<uint2*>(base + static_cast<size_t>(c) * D) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
    }
}

__global__ __launch_bounds__(256)
void hc_inject_add_dynamic_kernel(
    __half* __restrict__ streams,
    const __half* __restrict__ sub_out,
    const float* __restrict__ inject_w,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= D) return;

    const __half2 y = *reinterpret_cast<const __half2*>(sub_out + static_cast<size_t>(m) * D + idx);
    const float y0 = __half2float(__low2half(y));
    const float y1 = __half2float(__high2half(y));
    const float* inj = inject_w + static_cast<size_t>(m) * 4;

    __half* base = streams + static_cast<size_t>(m) * 4 * D + idx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float b = inj[c];
        __half2 h = *reinterpret_cast<const __half2*>(base + static_cast<size_t>(c) * D);
        float r0 = fmaf(b, y0, __half2float(__low2half(h)));
        float r1 = fmaf(b, y1, __half2float(__high2half(h)));
        *reinterpret_cast<__half2*>(base + static_cast<size_t>(c) * D) = __floats2half2_rn(r0, r1);
    }
}

template <int TM>
__global__ __launch_bounds__(256)
void dense_gemv_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int K,
    int N)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const __half* w_row = w + static_cast<size_t>(n) * K;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            acc[m] = hc_fdot2_h2(x2[0], w2[0], acc[m]);
            acc[m] = hc_fdot2_h2(x2[1], w2[1], acc[m]);
            acc[m] = hc_fdot2_h2(x2[2], w2[2], acc[m]);
            acc[m] = hc_fdot2_h2(x2[3], w2[3], acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y[static_cast<size_t>(m) * N + n] = __float2half_rn(s);
        }
    }
}

// High-occupancy intra-block Split-K=4 FP16 GEMV for narrow-N, large-K (e.g. N=256, K=8192 -> 128 WGs!).
template <int TM>
__global__ __launch_bounds__(256)
void dense_gemv_fp16_sk4_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int K,
    int N)
{
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31
    const int r_loc = warp >> 2;         // 0..1 (2 output rows per WG)
    const int kw    = warp & 3;          // 0..3 (4 parallel K-warps per row)
    const int n = blockIdx.x * 2 + r_loc;
    if (n >= N) return;

    const __half* w_row = w + static_cast<size_t>(n) * K;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int k = kw * 256 + lane * 8; k < K; k += 1024) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            acc[m] = hc_fdot2_h2(x2[0], w2[0], acc[m]);
            acc[m] = hc_fdot2_h2(x2[1], w2[1], acc[m]);
            acc[m] = hc_fdot2_h2(x2[2], w2[2], acc[m]);
            acc[m] = hc_fdot2_h2(x2[3], w2[3], acc[m]);
        }
    }

    __shared__ float s_red[2][4][TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const float s = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[r_loc][kw][m] = s;
    }
    __syncthreads();

    if (kw == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const float tot = (s_red[r_loc][0][m] + s_red[r_loc][1][m]) +
                              (s_red[r_loc][2][m] + s_red[r_loc][3][m]);
            y[static_cast<size_t>(m) * N + n] = __float2half_rn(tot);
        }
    }
}

// Fused FP16 Hyper-Connection Up-Projection (K=256, N=8192) + Scaled SiLU + Gated Stream Mix.
// 128 WGs x 8 warps = 1024 warps (each warp handles 2 output cols d0, d1 and pipelines all 4 streams
// c=0..3 via hoisted global_load_b128 bursts so GDDR6 latency is 100% hidden!).
template <int TM>
__global__ __launch_bounds__(256)
void dense_hc_up_silu_gated_mix_kernel(
    const __half* __restrict__ w_up,       // [4, 2048, 256] FP16
    const __half* __restrict__ hc_mid,     // [TM, 256] FP16
    const __half* __restrict__ hc_normed,  // [TM, 4, 2048] FP16
    __half* __restrict__ x_norm_out,       // [TM, 2048] FP16
    float inv_hc_count)
{
    constexpr int D = 2048;
    constexpr int K = 256;
    constexpr float kLog2E = 1.44269504088896340736f;

    __shared__ __half s_mid[TM][K];
    const int tid = threadIdx.x;  // 0..255
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const float x = __half2float(hc_mid[static_cast<size_t>(m) * K + tid]) * inv_hc_count;
        const float s = x / (1.0f + exp2f(-x * kLog2E));
        s_mid[m][tid] = __float2half_rn(s);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = blockIdx.x * 16 + warp;
    const int d1 = d0 + 8;
    const int k_off = lane * 8;

    uint4 xv[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        xv[m] = *reinterpret_cast<const uint4*>(s_mid[m] + k_off);
    }

    // Hoist all 8 global_load_b128 (4 streams x 2 cols) upfront so all DRAM reads overlap!
    uint4 w0[4], w1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        w0[c] = *reinterpret_cast<const uint4*>(
            w_up + (static_cast<size_t>(c) * D + d0) * K + k_off);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        w1[c] = *reinterpret_cast<const uint4*>(
            w_up + (static_cast<size_t>(c) * D + d1) * K + k_off);
    }

    float out0[TM], out1[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const __half2* w0_2 = reinterpret_cast<const __half2*>(&w0[c]);
        const __half2* w1_2 = reinterpret_cast<const __half2*>(&w1[c]);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv[m]);
            float a0 = 0.0f, a1 = 0.0f;
            a0 = hc_fdot2_h2(x2[0], w0_2[0], a0);
            a0 = hc_fdot2_h2(x2[1], w0_2[1], a0);
            a0 = hc_fdot2_h2(x2[2], w0_2[2], a0);
            a0 = hc_fdot2_h2(x2[3], w0_2[3], a0);
            a1 = hc_fdot2_h2(x2[0], w1_2[0], a1);
            a1 = hc_fdot2_h2(x2[1], w1_2[1], a1);
            a1 = hc_fdot2_h2(x2[2], w1_2[2], a1);
            a1 = hc_fdot2_h2(x2[3], w1_2[3], a1);
            const float l0 = warp_reduce_sum(a0);
            const float l1 = warp_reduce_sum(a1);
            if (lane == 0) {
                const float g0 = 1.0f / (1.0f + exp2f(-l0 * kLog2E));
                const float g1 = 1.0f / (1.0f + exp2f(-l1 * kLog2E));
                const size_t h_base = (static_cast<size_t>(m) * 4 + c) * D;
                out0[m] = fmaf(g0, __half2float(hc_normed[h_base + d0]), out0[m]);
                out1[m] = fmaf(g1, __half2float(hc_normed[h_base + d1]), out1[m]);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const size_t o_base = static_cast<size_t>(m) * D;
            x_norm_out[o_base + d0] = __float2half_rn(out0[m] * 0.25f);
            x_norm_out[o_base + d1] = __float2half_rn(out1[m] * 0.25f);
        }
    }
}

// ============================================================================
// Per-Row Offset-128 INT8 (uint8) Hyper-Connection Quantizer & RDNA 4 Kernels
// ============================================================================

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// Bit-exact RDNA 4 unpack of 4 offset-128 uint8 bytes into 2x __half2 (4x fp16 in [-128..127]):
//   2x v_perm_b32 (0x6400 | b_i = 1024 + b_i) + 2x v_pk_add_f16 (-1152.0) = 1 inst/weight!
__device__ __forceinline__ void unpack_u8x4_to_h2(uint32_t b, __half2& h01, __half2& h23) {
    const uint32_t lo_u32 = __builtin_amdgcn_perm(0x64006400u, b, 0x05010500u);
    const uint32_t hi_u32 = __builtin_amdgcn_perm(0x64006400u, b, 0x05030502u);
    const uint32_t bias_u32 = 0xe480e480u;  // -1152.0f in both FP16 lanes
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_u32);
    h01 = __hadd2(*reinterpret_cast<const __half2*>(&lo_u32), bias);
    h23 = __hadd2(*reinterpret_cast<const __half2*>(&hi_u32), bias);
}

__device__ __forceinline__ uint4 unpack_u8x8_to_uint4(uint2 b) {
    __half2 h0, h1, h2, h3;
    unpack_u8x4_to_h2(b.x, h0, h1);
    unpack_u8x4_to_h2(b.y, h2, h3);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

__global__ __launch_bounds__(256)
void quantize_fp16_to_u8_per_row_kernel(
    const __half* __restrict__ w_fp16,
    uint8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    int N,
    int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const __half* w_row = w_fp16 + static_cast<size_t>(n) * K;
    uint8_t* q_row = q_out + static_cast<size_t>(n) * K;

    float amax = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(w2[i]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / 127.0f);
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) scales_out[n] = scale;

    auto qbyte = [&](float v) -> uint32_t {
        int qi = __float2int_rn(v * inv_scale);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        return static_cast<uint32_t>(qi + 128);
    };

    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        const float2 f0 = __half22float2(w2[0]);
        const float2 f1 = __half22float2(w2[1]);
        const float2 f2 = __half22float2(w2[2]);
        const float2 f3 = __half22float2(w2[3]);
        const uint32_t p0 = qbyte(f0.x) | (qbyte(f0.y) << 8) | (qbyte(f1.x) << 16) | (qbyte(f1.y) << 24);
        const uint32_t p1 = qbyte(f2.x) | (qbyte(f2.y) << 8) | (qbyte(f3.x) << 16) | (qbyte(f3.y) << 24);
        *reinterpret_cast<uint2*>(q_row + k) = make_uint2(p0, p1);
    }
}

// High-occupancy intra-block Split-K=4 INT8 GEMV (128-bit uint4 loads = 16 weights/lane!).
// For N=256, K=8192 -> 128 WGs x 8 warps = 1024 warps, only 4 loop iterations, 2.09 MB total!
template <int TM>
__global__ __launch_bounds__(256)
void dense_gemv_u8_sk4_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ q,
    const float* __restrict__ scales,
    __half* __restrict__ y,
    int K,
    int N)
{
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31
    const int r_loc = warp >> 2;         // 0..1 (2 output rows per WG)
    const int kw    = warp & 3;          // 0..3 (4 parallel K-warps per row)
    const int n = blockIdx.x * 2 + r_loc;
    if (n >= N) return;

    const uint8_t* q_row = q + static_cast<size_t>(n) * K;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int k = kw * 512 + lane * 16; k < K; k += 2048) {
        const uint4 qv = *reinterpret_cast<const uint4*>(q_row + k);
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;
        unpack_u8x4_to_h2(qv.x, w0, w1);
        unpack_u8x4_to_h2(qv.y, w2, w3);
        unpack_u8x4_to_h2(qv.z, w4, w5);
        unpack_u8x4_to_h2(qv.w, w6, w7);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const __half* xm = x + static_cast<size_t>(m) * K + k;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xm);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xm + 8);
            const __half2* x0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xv1);
            acc[m] = hc_fdot2_h2(x0[0], w0, acc[m]);
            acc[m] = hc_fdot2_h2(x0[1], w1, acc[m]);
            acc[m] = hc_fdot2_h2(x0[2], w2, acc[m]);
            acc[m] = hc_fdot2_h2(x0[3], w3, acc[m]);
            acc[m] = hc_fdot2_h2(x1[0], w4, acc[m]);
            acc[m] = hc_fdot2_h2(x1[1], w5, acc[m]);
            acc[m] = hc_fdot2_h2(x1[2], w6, acc[m]);
            acc[m] = hc_fdot2_h2(x1[3], w7, acc[m]);
        }
    }

    __shared__ float s_red[2][4][TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const float s = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[r_loc][kw][m] = s;
    }
    __syncthreads();

    if (kw == 0 && lane == 0) {
        const float sc = scales[n];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const float tot = ((s_red[r_loc][0][m] + s_red[r_loc][1][m]) +
                               (s_red[r_loc][2][m] + s_red[r_loc][3][m])) * sc;
            y[static_cast<size_t>(m) * N + n] = __float2half_rn(tot);
        }
    }
}

template <int TM>
__global__ __launch_bounds__(256)
void dense_gemv_u8_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ q,
    const float* __restrict__ scales,
    __half* __restrict__ y,
    int K,
    int N)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const uint8_t* q_row = q + static_cast<size_t>(n) * K;
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int k = lane * 8; k < K; k += 256) {
        const uint2 qv = *reinterpret_cast<const uint2*>(q_row + k);
        __half2 w0, w1, w2, w3;
        unpack_u8x4_to_h2(qv.x, w0, w1);
        unpack_u8x4_to_h2(qv.y, w2, w3);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            acc[m] = hc_fdot2_h2(x2[0], w0, acc[m]);
            acc[m] = hc_fdot2_h2(x2[1], w1, acc[m]);
            acc[m] = hc_fdot2_h2(x2[2], w2, acc[m]);
            acc[m] = hc_fdot2_h2(x2[3], w3, acc[m]);
        }
    }

    const float sc = scales[n];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float s = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            y[static_cast<size_t>(m) * N + n] = __float2half_rn(s);
        }
    }
}

// Fused Per-Row INT8 Hyper-Connection Up-Projection (K=256, N=8192) + Scaled SiLU + Gated Stream Mix.
// 128 WGs x 8 warps = 1024 warps (2 cols/warp), hoisted 8x uint2 (64B/lane -> 2.1 MB total!).
template <int TM>
__global__ __launch_bounds__(256)
void dense_hc_up_u8_silu_gated_mix_kernel(
    const uint8_t* __restrict__ q_up,      // [4, 2048, 256] uint8 (offset-128)
    const float* __restrict__ scales_up,   // [4, 2048] FP32
    const __half* __restrict__ hc_mid,     // [TM, 256] FP16
    const __half* __restrict__ hc_normed,  // [TM, 4, 2048] FP16
    __half* __restrict__ x_norm_out,       // [TM, 2048] FP16
    float inv_hc_count)
{
    constexpr int D = 2048;
    constexpr int K = 256;
    constexpr float kLog2E = 1.44269504088896340736f;

    __shared__ __half s_mid[TM][K];
    const int tid = threadIdx.x;  // 0..255
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const float x = __half2float(hc_mid[static_cast<size_t>(m) * K + tid]) * inv_hc_count;
        const float s = x / (1.0f + exp2f(-x * kLog2E));
        s_mid[m][tid] = __float2half_rn(s);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = blockIdx.x * 16 + warp;
    const int d1 = d0 + 8;
    const int k_off = lane * 8;

    // Hoist all 8 uint2 weight loads upfront so all DRAM reads overlap!
    uint2 q0[4], q1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const size_t row0 = static_cast<size_t>(c) * D + d0;
        q0[c] = *reinterpret_cast<const uint2*>(q_up + row0 * K + k_off);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const size_t row1 = static_cast<size_t>(c) * D + d1;
        q1[c] = *reinterpret_cast<const uint2*>(q_up + row1 * K + k_off);
    }

    float out0[TM], out1[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        __half2 w0_0, w0_1, w0_2, w0_3;
        __half2 w1_0, w1_1, w1_2, w1_3;
        unpack_u8x4_to_h2(q0[c].x, w0_0, w0_1);
        unpack_u8x4_to_h2(q0[c].y, w0_2, w0_3);
        unpack_u8x4_to_h2(q1[c].x, w1_0, w1_1);
        unpack_u8x4_to_h2(q1[c].y, w1_2, w1_3);
        const float sc0_c = scales_up[static_cast<size_t>(c) * D + d0];
        const float sc1_c = scales_up[static_cast<size_t>(c) * D + d1];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4 xv_m = *reinterpret_cast<const uint4*>(s_mid[m] + k_off);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv_m);
            float a0 = 0.0f, a1 = 0.0f;
            a0 = hc_fdot2_h2(x2[0], w0_0, a0);
            a0 = hc_fdot2_h2(x2[1], w0_1, a0);
            a0 = hc_fdot2_h2(x2[2], w0_2, a0);
            a0 = hc_fdot2_h2(x2[3], w0_3, a0);
            a1 = hc_fdot2_h2(x2[0], w1_0, a1);
            a1 = hc_fdot2_h2(x2[1], w1_1, a1);
            a1 = hc_fdot2_h2(x2[2], w1_2, a1);
            a1 = hc_fdot2_h2(x2[3], w1_3, a1);
            const float l0 = warp_reduce_sum(a0) * sc0_c;
            const float l1 = warp_reduce_sum(a1) * sc1_c;
            if (lane == 0) {
                const float g0 = 1.0f / (1.0f + exp2f(-l0 * kLog2E));
                const float g1 = 1.0f / (1.0f + exp2f(-l1 * kLog2E));
                const size_t h_base = (static_cast<size_t>(m) * 4 + c) * D;
                out0[m] = fmaf(g0, __half2float(hc_normed[h_base + d0]), out0[m]);
                out1[m] = fmaf(g1, __half2float(hc_normed[h_base + d1]), out1[m]);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const size_t o_base = static_cast<size_t>(m) * D;
            x_norm_out[o_base + d0] = __float2half_rn(out0[m] * 0.25f);
            x_norm_out[o_base + d1] = __float2half_rn(out1[m] * 0.25f);
        }
    }
}

__global__ __launch_bounds__(256)
void dense_gemv_u8_general_m_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ q,
    const float* __restrict__ scales,
    __half* __restrict__ y,
    int M,
    int K,
    int N)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int m_base = blockIdx.y * 4;
    if (n >= N) return;

    const uint8_t* q_row = q + static_cast<size_t>(n) * K;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = lane * 8; k < K; k += 256) {
        const uint2 qv = *reinterpret_cast<const uint2*>(q_row + k);
        __half2 w0, w1, w2, w3;
        unpack_u8x4_to_h2(qv.x, w0, w1);
        unpack_u8x4_to_h2(qv.y, w2, w3);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m_base + m < M) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(m_base + m) * K + k);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                acc[m] = hc_fdot2_h2(x2[0], w0, acc[m]);
                acc[m] = hc_fdot2_h2(x2[1], w1, acc[m]);
                acc[m] = hc_fdot2_h2(x2[2], w2, acc[m]);
                acc[m] = hc_fdot2_h2(x2[3], w3, acc[m]);
            }
        }
    }

    const float sc = scales[n];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m_base + m < M) {
            float s = warp_reduce_sum(acc[m]) * sc;
            if (lane == 0) {
                y[static_cast<size_t>(m_base + m) * N + n] = __float2half_rn(s);
            }
        }
    }
}

// Narrow HC down projection, with one or two 16-column tiles per wave.
template <int N_TILES>
__global__ __launch_bounds__(32)
void hc_down_wmma_u8_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ q,
    const float* __restrict__ scales,
    __half* __restrict__ y,
    int M)
{
    wave_wmma_project<8192, N_TILES>(x, M,
        [&](int n, int k) {
            return unpack_u8x8_to_uint4(*reinterpret_cast<const uint2*>(q + n * 8192 + k));
        },
        [&](int m, int n, float value) {
            y[m * 256 + n] = __float2half_rn(value * scales[n]);
        });
}

// General 64x64x16 projection using four waves and double-buffered INT8 weights.
__global__ __launch_bounds__(128)
void dense_gemm_wmma_u8_kernel(
    const __half* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ q,     // [N, K]
    const float* __restrict__ scales,  // [N]
    __half* __restrict__ y,            // [M, N]
    int M,
    int K,
    int N)
{
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    __shared__ uint4 s_A[2][64][3];
    __shared__ uint4 s_B[2][64][3];

    hc_fp32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const int row_idx = tid >> 1;
    const int k_sub   = tid & 1;
    const bool a_in_bounds = (bm + row_idx < M);
    const bool b_in_bounds = (bn + row_idx < N);
    const int tiles_k = K >> 4;
    const __half*  x_ptr = x + static_cast<size_t>(bm + row_idx) * K + (k_sub << 3);
    const uint8_t* q_ptr = q + static_cast<size_t>(bn + row_idx) * K + (k_sub << 3);

    if (tiles_k > 0) {
        s_A[0][row_idx][k_sub] = a_in_bounds ? *reinterpret_cast<const uint4*>(x_ptr) : make_uint4(0u, 0u, 0u, 0u);
        s_B[0][row_idx][k_sub] = b_in_bounds ? unpack_u8x8_to_uint4(*reinterpret_cast<const uint2*>(q_ptr)) : make_uint4(0u, 0u, 0u, 0u);
        hc_lds_barrier();

        for (int kb = 0; kb < tiles_k; ++kb) {
            const int buf = kb & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (kb + 1 < tiles_k);

            uint4 ax = make_uint4(0u, 0u, 0u, 0u);
            uint2 bq = make_uint2(0x80808080u, 0x80808080u);
            if (has_nxt) {
                const int k_off_nxt = (kb + 1) << 4;
                if (a_in_bounds) ax = *reinterpret_cast<const uint4*>(x_ptr + k_off_nxt);
                if (b_in_bounds) bq = *reinterpret_cast<const uint2*>(q_ptr + k_off_nxt);
            }

            hc_fp16x8_t a_frag[2], b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 av = s_A[buf][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                a_frag[im] = *reinterpret_cast<const hc_fp16x8_t*>(&av);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint4 bv = s_B[buf][warp_n * 32 + in * 16 + lane_lo][lane_hi];
                b_frag[in] = *reinterpret_cast<const hc_fp16x8_t*>(&bv);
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
                s_A[nxt][row_idx][k_sub] = ax;
                s_B[nxt][row_idx][k_sub] = b_in_bounds ? unpack_u8x8_to_uint4(bq) : make_uint4(0u, 0u, 0u, 0u);
                hc_lds_barrier();
            }
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int out_n = bn + warp_n * 32 + in * 16 + lane_lo;
            if (out_n < N) {
                const float sc = scales[out_n];
                const int out_m_base = bm + warp_m * 32 + im * 16 + lane_hi * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int out_m = out_m_base + e;
                    if (out_m < M) {
                        y[static_cast<size_t>(out_m) * N + out_n] = __float2half_rn(acc[im][in][e] * sc);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void dense_gemv_general_m_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int M,
    int K,
    int N)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int m_base = blockIdx.y * 4;
    if (n >= N) return;

    const __half* w_row = w + static_cast<size_t>(n) * K;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m_base + m < M) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(m_base + m) * K + k);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                acc[m] = hc_fdot2_h2(x2[0], w2[0], acc[m]);
                acc[m] = hc_fdot2_h2(x2[1], w2[1], acc[m]);
                acc[m] = hc_fdot2_h2(x2[2], w2[2], acc[m]);
                acc[m] = hc_fdot2_h2(x2[3], w2[3], acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m_base + m < M) {
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y[static_cast<size_t>(m_base + m) * N + n] = __float2half_rn(s);
            }
        }
    }
}

// Double-Buffered Native RDNA 4 (gfx1201) 4-Wave32 64x64x16 FP16 WMMA kernel:
// computes Y[M, N] = X[M, K] @ W[N, K]^T with 128-bit LDS loads/stores and 1 hc_lds_barrier/K-tile!
__global__ __launch_bounds__(128)
void dense_gemm_wmma_fp16_kernel(
    const __half* __restrict__ x,  // [M, K]
    const __half* __restrict__ w,  // [N, K]
    __half* __restrict__ y,        // [M, N]
    int M,
    int K,
    int N)
{
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;        // 0..127
    const int warp = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int warp_m = warp >> 1;       // 0..1
    const int warp_n = warp & 1;        // 0..1

    __shared__ uint4 s_A[2][64][3];     // [buf][row][k_sub] (stride 48B)
    __shared__ uint4 s_B[2][64][3];     // [buf][col][k_sub] (W is already [N, K] -> direct uint4 copy!)

    hc_fp32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const int row_idx = tid >> 1;       // 0..63
    const int k_sub   = tid & 1;        // 0 or 1
    const bool a_in_bounds = (bm + row_idx < M);
    const bool b_in_bounds = (bn + row_idx < N);
    const int tiles_k = K >> 4;
    const __half* x_ptr = x + static_cast<size_t>(bm + row_idx) * K + (k_sub << 3);
    const __half* w_ptr = w + static_cast<size_t>(bn + row_idx) * K + (k_sub << 3);

    if (tiles_k > 0) {
        s_A[0][row_idx][k_sub] = a_in_bounds ? *reinterpret_cast<const uint4*>(x_ptr) : make_uint4(0u, 0u, 0u, 0u);
        s_B[0][row_idx][k_sub] = b_in_bounds ? *reinterpret_cast<const uint4*>(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        hc_lds_barrier();

        for (int kb = 0; kb < tiles_k; ++kb) {
            const int buf = kb & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (kb + 1 < tiles_k);

            uint4 ax = make_uint4(0u, 0u, 0u, 0u);
            uint4 bx = make_uint4(0u, 0u, 0u, 0u);
            if (has_nxt) {
                const int k_off_nxt = (kb + 1) << 4;
                if (a_in_bounds) ax = *reinterpret_cast<const uint4*>(x_ptr + k_off_nxt);
                if (b_in_bounds) bx = *reinterpret_cast<const uint4*>(w_ptr + k_off_nxt);
            }

            hc_fp16x8_t a_frag[2], b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 av = s_A[buf][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                a_frag[im] = *reinterpret_cast<const hc_fp16x8_t*>(&av);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint4 bv = s_B[buf][warp_n * 32 + in * 16 + lane_lo][lane_hi];
                b_frag[in] = *reinterpret_cast<const hc_fp16x8_t*>(&bv);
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
                s_A[nxt][row_idx][k_sub] = ax;
                s_B[nxt][row_idx][k_sub] = bx;
                hc_lds_barrier();
            }
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int out_n = bn + warp_n * 32 + in * 16 + lane_lo;
            if (out_n < N) {
                const int out_m_base = bm + warp_m * 32 + im * 16 + lane_hi * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int out_m = out_m_base + e;
                    if (out_m < M) {
                        y[static_cast<size_t>(out_m) * N + out_n] = __float2half_rn(acc[im][in][e]);
                    }
                }
            }
        }
    }
}

// Double-Buffered Native RDNA 4 (gfx1201) 8-Wave32 128x64x32 FP16 WMMA kernel:
// 2x B-tile reuse, 1 hc_lds_barrier per K=32 (half the barriers!), 8 WMMAs/warp/step.
__global__ __launch_bounds__(256)
void dense_gemm_wmma_128x64_k32_fp16_kernel(
    const __half* __restrict__ x,  // [M, K]
    const __half* __restrict__ w,  // [N, K]
    __half* __restrict__ y,        // [M, N]
    int M,
    int K,
    int N)
{
    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;        // 0..255
    const int warp = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int warp_m = warp >> 1;       // 0..3
    const int warp_n = warp & 1;        // 0..1

    __shared__ uint4 s_A[2][2][128][3]; // [buf][ks=0..1][row=0..127][sub=0..1] = 24 KiB
    __shared__ uint4 s_B[2][2][64][3];  // [buf][ks=0..1][col=0..63][sub=0..1]  = 12 KiB

    hc_fp32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int a_row = tid >> 1;         // 0..127
    const int a_sub = tid & 1;          // 0 or 1
    const int b_row = tid >> 2;         // 0..63
    const int b_ks  = (tid >> 1) & 1;   // 0 or 1
    const int b_sub = tid & 1;          // 0 or 1
    const bool a_ok = (bm + a_row < M);
    const bool b_ok = (bn + b_row < N);

    const __half* x_ptr = x + static_cast<size_t>(bm + a_row) * K + (a_sub << 3);
    const __half* w_ptr = w + static_cast<size_t>(bn + b_row) * K + (b_ks << 4) + (b_sub << 3);
    const int n_steps = K >> 5;

    if (n_steps > 0) {
        if (a_ok) {
            s_A[0][0][a_row][a_sub] = *reinterpret_cast<const uint4*>(x_ptr);
            s_A[0][1][a_row][a_sub] = *reinterpret_cast<const uint4*>(x_ptr + 16);
        } else {
            s_A[0][0][a_row][a_sub] = make_uint4(0u, 0u, 0u, 0u);
            s_A[0][1][a_row][a_sub] = make_uint4(0u, 0u, 0u, 0u);
        }
        s_B[0][b_ks][b_row][b_sub] = b_ok ? *reinterpret_cast<const uint4*>(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        hc_lds_barrier();

        for (int step = 0; step < n_steps; ++step) {
            const int buf = step & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (step + 1 < n_steps);

            uint4 ax0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 ax1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 bx  = make_uint4(0u, 0u, 0u, 0u);
            if (has_nxt) {
                const int k_off = (step + 1) << 5;
                if (a_ok) {
                    ax0 = *reinterpret_cast<const uint4*>(x_ptr + k_off);
                    ax1 = *reinterpret_cast<const uint4*>(x_ptr + k_off + 16);
                }
                if (b_ok) {
                    bx = *reinterpret_cast<const uint4*>(w_ptr + k_off);
                }
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                hc_fp16x8_t a_frag[2], b_frag[2];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const uint4 av = s_A[buf][ks][warp_m * 32 + im * 16 + lane_lo][lane_hi];
                    a_frag[im] = *reinterpret_cast<const hc_fp16x8_t*>(&av);
                }
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    const uint4 bv = s_B[buf][ks][warp_n * 32 + in * 16 + lane_lo][lane_hi];
                    b_frag[in] = *reinterpret_cast<const hc_fp16x8_t*>(&bv);
                }
                #pragma unroll
                for (int im = 0; im < 2; ++im)
                    #pragma unroll
                    for (int in = 0; in < 2; ++in)
                        acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            a_frag[im], b_frag[in], acc[im][in]);
            }

            if (has_nxt) {
                s_A[nxt][0][a_row][a_sub] = ax0;
                s_A[nxt][1][a_row][a_sub] = ax1;
                s_B[nxt][b_ks][b_row][b_sub] = bx;
                hc_lds_barrier();
            }
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int out_n = bn + warp_n * 32 + in * 16 + lane_lo;
            if (out_n < N) {
                const int out_m_base = bm + warp_m * 32 + im * 16 + lane_hi * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int out_m = out_m_base + e;
                    if (out_m < M) {
                        y[static_cast<size_t>(out_m) * N + out_n] = __float2half_rn(acc[im][in][e]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void mtp_add_broadcast_vec8_kernel(
    __half* __restrict__ streams,
    const __half* __restrict__ emb_fc,
    int num_streams,
    int D)
{
    const int m = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx >= D) return;
    const uint4 ev = *reinterpret_cast<const uint4*>(emb_fc + static_cast<size_t>(m) * D + idx);
    const __half2* e2 = reinterpret_cast<const __half2*>(&ev);
    __half* dst_m = streams + static_cast<size_t>(m) * num_streams * D + idx;
    for (int s = 0; s < num_streams; ++s) {
        __half* dst = dst_m + static_cast<size_t>(s) * D;
        uint4 sv = *reinterpret_cast<const uint4*>(dst);
        __half2* s2 = reinterpret_cast<__half2*>(&sv);
        s2[0] = __hadd2(s2[0], e2[0]);
        s2[1] = __hadd2(s2[1], e2[1]);
        s2[2] = __hadd2(s2[2], e2[2]);
        s2[3] = __hadd2(s2[3], e2[3]);
        *reinterpret_cast<uint4*>(dst) = sv;
    }
}

__global__ __launch_bounds__(256)
void mtp_add_broadcast_scalar_kernel(
    __half* __restrict__ streams,
    const __half* __restrict__ emb_fc,
    int num_streams,
    int D)
{
    const int m = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D) return;
    const float ev = __half2float(emb_fc[static_cast<size_t>(m) * D + idx]);
    __half* dst_m = streams + static_cast<size_t>(m) * num_streams * D + idx;
    for (int s = 0; s < num_streams; ++s) {
        const float sv = __half2float(dst_m[static_cast<size_t>(s) * D]);
        dst_m[static_cast<size_t>(s) * D] = __float2half_rn(sv + ev);
    }
}

__global__ __launch_bounds__(256)
void qsa_split_q_gate_kernel(
    const __half* __restrict__ q_raw,
    __half* __restrict__ q,
    __half* __restrict__ gate,
    int M,
    int num_heads,
    int head_dim)
{
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int total = M * num_heads * head_dim;
    if (idx >= total) return;

    const int d = idx % head_dim;
    const int mh = idx / head_dim;
    const size_t raw_base = static_cast<size_t>(mh) * (2 * head_dim);

    *reinterpret_cast<__half2*>(q + idx)    = *reinterpret_cast<const __half2*>(q_raw + raw_base + d);
    *reinterpret_cast<__half2*>(gate + idx) = *reinterpret_cast<const __half2*>(q_raw + raw_base + head_dim + d);
}

__global__ __launch_bounds__(256)
void qsa_apply_sigmoid_gate_kernel(
    __half* __restrict__ attn_out,
    const __half* __restrict__ gate,
    int N)
{
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= N) return;
    const __half2 a = *reinterpret_cast<const __half2*>(attn_out + idx);
    const __half2 g = *reinterpret_cast<const __half2*>(gate + idx);
    float r0 = __half2float(__low2half(a))  * sigmoid_f32(__half2float(__low2half(g)));
    float r1 = __half2float(__high2half(a)) * sigmoid_f32(__half2float(__high2half(g)));
    *reinterpret_cast<__half2*>(attn_out + idx) = __floats2half2_rn(r0, r1);
}

// Exact Qwen4MoeTextPLELayer kernel: 1 block (512 threads) per HC stream c in [0..hc_count-1].
// Supports D <= 2048 (4 channels/thread = 2 half2 pairs, all weights + 9-tap dilated-3 state in registers!).
__global__ __launch_bounds__(512)
void ple_qwen4_fuse_kernel(
    __half* __restrict__ streams,
    const __half* __restrict__ key,
    const __half* __restrict__ value,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_conv_w,
    const __half* __restrict__ conv_weight,
    __half* __restrict__ conv_state,
    int M,
    int hc_count,
    int D,
    float eps)
{
    constexpr int MAX_PAIRS = 2;  // 512 * 2 * 2 = 2048 channels per stream
    const int c = blockIdx.x;     // stream index 0..hc_count-1
    const int tid = threadIdx.x;  // 0..511
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..15

    __shared__ float s_red[3][16];
    __shared__ float s_gate;
    __shared__ float s_inv_rms_gv;

    const size_t stream_off = static_cast<size_t>(c) * D;
    const size_t hc_stride  = static_cast<size_t>(hc_count) * D;

    float nwq[4], nwk[4], nwc[4];
    float cw[4][4];
    float st[4][9];

    #pragma unroll
    for (int p = 0; p < MAX_PAIRS; ++p) {
        const int d = (p * 512 + tid) * 2;
        if (d < D) {
            const __half2 hq = *reinterpret_cast<const __half2*>(norm_query_w + stream_off + d);
            const __half2 hk = *reinterpret_cast<const __half2*>(norm_key_w + stream_off + d);
            const __half2 hc = *reinterpret_cast<const __half2*>(norm_conv_w + stream_off + d);
            // Centered Qwen4MoeTextRMSNorm: (1.0 + weight)
            nwq[p * 2 + 0] = 1.0f + __half2float(__low2half(hq));
            nwq[p * 2 + 1] = 1.0f + __half2float(__high2half(hq));
            nwk[p * 2 + 0] = 1.0f + __half2float(__low2half(hk));
            nwk[p * 2 + 1] = 1.0f + __half2float(__high2half(hk));
            nwc[p * 2 + 0] = 1.0f + __half2float(__low2half(hc));
            nwc[p * 2 + 1] = 1.0f + __half2float(__high2half(hc));

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx_l = p * 2 + j;
                const size_t ch = stream_off + d + j;
                const __half* wp = conv_weight + ch * 4;
                cw[idx_l][0] = __half2float(wp[0]);
                cw[idx_l][1] = __half2float(wp[1]);
                cw[idx_l][2] = __half2float(wp[2]);
                cw[idx_l][3] = __half2float(wp[3]);
                const __half* sp = conv_state + ch * 9;
                #pragma unroll
                for (int t = 0; t < 9; ++t) st[idx_l][t] = __half2float(sp[t]);
            }
        }
    }

    const float inv_D = 1.0f / static_cast<float>(D);
    const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

    for (int m = 0; m < M; ++m) {
        __half* q_m       = streams + static_cast<size_t>(m) * hc_stride + stream_off;
        const __half* k_m = key     + static_cast<size_t>(m) * hc_stride + stream_off;
        const __half* v_m = value   + static_cast<size_t>(m) * D;

        // Pass 1: centered RMSNorm on query[c] and key[c], plus dot(norm_q, norm_k)
        float q_sq = 0.0f, k_sq = 0.0f, qk_dot = 0.0f;
        float q_orig[4];
        #pragma unroll
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int d = (p * 512 + tid) * 2;
            if (d < D) {
                const __half2 qh = *reinterpret_cast<const __half2*>(q_m + d);
                const __half2 kh = *reinterpret_cast<const __half2*>(k_m + d);
                const float q0 = __half2float(__low2half(qh));
                const float q1 = __half2float(__high2half(qh));
                const float k0 = __half2float(__low2half(kh));
                const float k1 = __half2float(__high2half(kh));
                q_orig[p * 2 + 0] = q0;
                q_orig[p * 2 + 1] = q1;
                q_sq = fmaf(q0, q0, fmaf(q1, q1, q_sq));
                k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
                qk_dot = fmaf(q0 * nwq[p * 2 + 0], k0 * nwk[p * 2 + 0], qk_dot);
                qk_dot = fmaf(q1 * nwq[p * 2 + 1], k1 * nwk[p * 2 + 1], qk_dot);
            }
        }

        q_sq   = warp_reduce_sum(q_sq);
        k_sq   = warp_reduce_sum(k_sq);
        qk_dot = warp_reduce_sum(qk_dot);
        if (lane == 0) {
            s_red[0][warp] = q_sq;
            s_red[1][warp] = k_sq;
            s_red[2][warp] = qk_dot;
        }
        __syncthreads();

        if (warp == 0) {
            float tq  = (lane < 16) ? s_red[0][lane] : 0.0f;
            float tk  = (lane < 16) ? s_red[1][lane] : 0.0f;
            float tqk = (lane < 16) ? s_red[2][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tq  += __shfl_xor(tq, off, 32);
                tk  += __shfl_xor(tk, off, 32);
                tqk += __shfl_xor(tqk, off, 32);
            }
            if (lane == 0) {
                const float inv_rms_q = rsqrtf(tq * inv_D + eps);
                const float inv_rms_k = rsqrtf(tk * inv_D + eps);
                float g = (tqk * inv_rms_q * inv_rms_k) * inv_sqrt_D;
                float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
                s_gate = sigmoid_f32(g);
            }
        }
        __syncthreads();
        const float gate = s_gate;

        // Pass 2: gated_value = gate * value[m], compute RMS(gated_value) for norm_conv
        float gv[4];
        float gv_sq = 0.0f;
        #pragma unroll
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int d = (p * 512 + tid) * 2;
            if (d < D) {
                const __half2 vh = *reinterpret_cast<const __half2*>(v_m + d);
                const float u0 = gate * __half2float(__low2half(vh));
                const float u1 = gate * __half2float(__high2half(vh));
                gv[p * 2 + 0] = u0;
                gv[p * 2 + 1] = u1;
                gv_sq = fmaf(u0, u0, fmaf(u1, u1, gv_sq));
            }
        }

        gv_sq = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp] = gv_sq;
        __syncthreads();
        if (warp == 0) {
            float tgv = (lane < 16) ? s_red[0][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tgv += __shfl_xor(tgv, off, 32);
            if (lane == 0) s_inv_rms_gv = rsqrtf(tgv * inv_D + eps);
        }
        __syncthreads();
        const float inv_rms_gv = s_inv_rms_gv;

        // Pass 3: norm_conv(gv) -> dilated-3 causal conv1d (t-9, t-6, t-3, t) + SiLU + gv residual -> add into streams!
        #pragma unroll
        for (int p = 0; p < MAX_PAIRS; ++p) {
            const int d = (p * 512 + tid) * 2;
            if (d < D) {
                float out_pair[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i = p * 2 + j;
                    const float x_cur = gv[i] * inv_rms_gv * nwc[i];
                    const float conv_val = fmaf(x_cur, cw[i][3],
                                           fmaf(st[i][6], cw[i][2],
                                           fmaf(st[i][3], cw[i][1], st[i][0] * cw[i][0])));
                    // Shift 9-element state left by 1 and append x_cur
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) st[i][t] = st[i][t + 1];
                    st[i][8] = x_cur;
                    const float ple_out = gv[i] + silu_f32(conv_val);
                    out_pair[j] = q_orig[i] + ple_out;
                }
                *reinterpret_cast<__half2*>(q_m + d) = __floats2half2_rn(out_pair[0], out_pair[1]);
            }
        }
    }

    // Store updated 9-element dilated-3 conv_state ONCE back to GDDR6
    #pragma unroll
    for (int p = 0; p < MAX_PAIRS; ++p) {
        const int d = (p * 512 + tid) * 2;
        if (d < D) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = p * 2 + j;
                __half* sp = conv_state + (stream_off + d + j) * 9;
                #pragma unroll
                for (int t = 0; t < 9; ++t) sp[t] = __float2half_rn(st[i][t]);
            }
        }
    }
}


// ============================================================================
// INT8 WMMA HC mixing kernels (prefill): the u8 offset-128 HC weights are used
// directly as signed int8 (byte XOR 0x80), activations are quantized per row
// (or per 2048-dim group), so both projections run at the int8 WMMA rate.
// ============================================================================

// HC down projection: Y[M, 256] = X_q[M, 8192] @ W_u8[256, 8192]^T with
// per-(row, K/2048 group) activation scales and per-row weight scales.
// Block: 128 N cols x 64 M rows; 8 warps = 4 weight groups x 2 activation groups.
template <bool BOUND_M>
__global__ __launch_bounds__(256)
void hc_down_i8_wmma_kernel(
    const uint8_t* __restrict__ w_u8,    // [256, 8192] offset-128
    const float* __restrict__ w_scales,  // [256]
    const int8_t* __restrict__ x_q,      // [M, 8192]
    const float* __restrict__ x_sx,      // [M, 4]
    __half* __restrict__ y,              // [M, 256]
    int M)
{
    constexpr int K = 8192;
    constexpr int N = 256;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ww = warp & 3;
    const int wa = warp >> 2;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    float out_f[2][2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int t = 0; t < 8; ++t) out_f[i][j][t] = 0.0f;

    int w_off[2], x_off[2], m_row[2];
    float x_sx_l[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        w_off[i] = (n0 + (ww * 2 + i) * 16 + c) * K + h * 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int m = m0 + wa * 32 + j * 16 + c;
        if (BOUND_M && m >= M) m = M - 1;
        m_row[j] = m;
        x_off[j] = m * K + h * 8;
    }

    i8v acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = i8v{0, 0, 0, 0, 0, 0, 0, 0};

    for (int ku = 0; ku < 128; ++ku) {
        const int koff = ku * 64;
        i2v af[2][4], bf[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t* wp = w_u8 + (w_off[i] + koff);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint2 v = *reinterpret_cast<const uint2*>(wp + ks * 16);
                af[i][ks][0] = static_cast<int>(v.x ^ 0x80808080u);
                af[i][ks][1] = static_cast<int>(v.y ^ 0x80808080u);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int8_t* xp = x_q + (x_off[j] + koff);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint2 v = *reinterpret_cast<const uint2*>(xp + ks * 16);
                bf[j][ks][0] = static_cast<int>(v.x);
                bf[j][ks][1] = static_cast<int>(v.y);
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = i8w::mma_i8(af[i][ks], bf[j][ks], acc[i][j]);

        if ((ku & 31) == 31) {
            const int g = ku >> 5;
#pragma unroll
            for (int j = 0; j < 2; ++j) x_sx_l[j] = x_sx[m_row[j] * 4 + g];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int n_base = n0 + (ww * 2 + i) * 16 + h * 8;
                float sw[8];
                *reinterpret_cast<float4*>(&sw[0]) = *reinterpret_cast<const float4*>(w_scales + n_base);
                *reinterpret_cast<float4*>(&sw[4]) = *reinterpret_cast<const float4*>(w_scales + n_base + 4);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        out_f[i][j][t] = fmaf(static_cast<float>(acc[i][j][t]), sw[t] * x_sx_l[j], out_f[i][j][t]);
                    acc[i][j] = i8v{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int n_base = n0 + (ww * 2 + i) * 16 + h * 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int m = m0 + wa * 32 + j * 16 + c;
            if (!BOUND_M || m < M) {
                float v[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) v[t] = out_f[i][j][t];
                uint4 outv;
                __half2* o2 = reinterpret_cast<__half2*>(&outv);
                o2[0] = __floats2half2_rn(v[0], v[1]);
                o2[1] = __floats2half2_rn(v[2], v[3]);
                o2[2] = __floats2half2_rn(v[4], v[5]);
                o2[3] = __floats2half2_rn(v[6], v[7]);
                *reinterpret_cast<uint4*>(y + static_cast<size_t>(m) * N + n_base) = outv;
            }
        }
    }
}

// Fused SiLU(x * 0.25) + per-row int8 quantization of the 256-dim HC mid vector.
__global__ __launch_bounds__(32)
void hc_mid_silu_quant_kernel(
    const __half* __restrict__ mid,   // [M, 256]
    int8_t* __restrict__ q_out,       // [M, 256]
    float* __restrict__ sx_out,       // [M]
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x;
    const __half* row = mid + static_cast<size_t>(m) * 256 + lane * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(row);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __half22float2(h2[i]);
        const float a = __half2float(__float2half_rn(silu_f32(p.x * 0.25f)));
        const float b = __half2float(__float2half_rn(silu_f32(p.y * 0.25f)));
        f[2 * i] = a;
        f[2 * i + 1] = b;
        amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
    }
    amax = hc_warp_max(amax);
    const float sc = fmaxf(amax / 127.0f, 1e-12f);
    const float inv = 1.0f / sc;
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f[i] * inv)))) & 0xffu;
        const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f[i + 4] * inv)))) & 0xffu;
        lo |= q0 << (8 * i);
        hi |= q1 << (8 * i);
    }
    *reinterpret_cast<uint2*>(q_out + static_cast<size_t>(m) * 256 + lane * 8) = make_uint2(lo, hi);
    if (lane == 0) sx_out[m] = sc;
}

// Fused up projection (4 streams x 2048 dims from K=256) + sigmoid gate + gated
// stream mix: x_norm[m, d] = 0.25 * sum_c sigmoid(logit_c[m,d]) * hc_normed[m,c,d].
// Block: 128 d cols x 128 M rows; 8 warps = 4 weight groups x 2 activation groups.
template <bool BOUND_M>
__global__ __launch_bounds__(256)
void hc_up_mix_i8_wmma_kernel(
    const uint8_t* __restrict__ up_u8,    // [8192, 256] offset-128 (rows c*2048 + d)
    const float* __restrict__ up_scales,  // [8192]
    const int8_t* __restrict__ mid_q,     // [M, 256]
    const float* __restrict__ mid_sx,     // [M]
    const __half* __restrict__ hc_normed, // [M, 4, 2048]
    __half* __restrict__ x_norm_out,      // [M, 2048]
    int M)
{
    constexpr int D = 2048;
    constexpr int K = 256;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ww = warp & 3;
    const int wa = warp >> 2;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int d0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;

    float out_f[2][4][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < 8; ++t) out_f[i][j][t] = 0.0f;

    int x_off[4], m_row[4];
    float m_sx[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int m = m0 + wa * 64 + j * 16 + c;
        if (BOUND_M && m >= M) m = M - 1;
        m_row[j] = m;
        x_off[j] = m * K + h * 8;
        m_sx[j] = mid_sx[m];
    }

    for (int cs = 0; cs < 4; ++cs) {
        i8v acc[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = i8v{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
        for (int ku = 0; ku < 4; ++ku) {
            const int koff = ku * 64;
            i2v af[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t* wp = up_u8 +
                    (static_cast<size_t>(cs * D + d0 + (ww * 2 + i) * 16 + c) * K) + koff + h * 8;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint2 v = *reinterpret_cast<const uint2*>(wp + ks * 16);
                    af[i][ks][0] = static_cast<int>(v.x ^ 0x80808080u);
                    af[i][ks][1] = static_cast<int>(v.y ^ 0x80808080u);
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                i2v bf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 v = *reinterpret_cast<const uint2*>(mid_q + (x_off[j] + koff) + ks * 16);
                    bf[j][0] = static_cast<int>(v.x);
                    bf[j][1] = static_cast<int>(v.y);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = i8w::mma_i8(af[i][ks], bf[j], acc[i][j]);
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int dbase = cs * D + d0 + (ww * 2 + i) * 16 + h * 8;
            float sw[8];
            *reinterpret_cast<float4*>(&sw[0]) = *reinterpret_cast<const float4*>(up_scales + dbase);
            *reinterpret_cast<float4*>(&sw[4]) = *reinterpret_cast<const float4*>(up_scales + dbase + 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int m = m_row[j];
                const uint4 hv = *reinterpret_cast<const uint4*>(
                    hc_normed + (static_cast<size_t>(m) * 4 + cs) * D + d0 + (ww * 2 + i) * 16 + h * 8);
                const __half2* h2 = reinterpret_cast<const __half2*>(&hv);
                float hn[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 p = __half22float2(h2[k]);
                    hn[2 * k] = p.x;
                    hn[2 * k + 1] = p.y;
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float logit = static_cast<float>(acc[i][j][t]) * (sw[t] * m_sx[j]);
                    out_f[i][j][t] = fmaf(sigmoid_f32(logit), hn[t], out_f[i][j][t]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d_off = d0 + (ww * 2 + i) * 16 + h * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + wa * 64 + j * 16 + c;
            if (!BOUND_M || m < M) {
                float v[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) v[t] = out_f[i][j][t] * 0.25f;
                uint4 outv;
                __half2* o2 = reinterpret_cast<__half2*>(&outv);
                o2[0] = __floats2half2_rn(v[0], v[1]);
                o2[1] = __floats2half2_rn(v[2], v[3]);
                o2[2] = __floats2half2_rn(v[4], v[5]);
                o2[3] = __floats2half2_rn(v[6], v[7]);
                *reinterpret_cast<uint4*>(x_norm_out + static_cast<size_t>(m) * D + d_off) = outv;
            }
        }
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

void hyper_conn_dynamic_mix_fp16(
    __half* d_streams,
    const float* d_alpha,
    const float* d_H_res,
    __half* d_x_in,
    int M,
    int D,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if ((D & 3) == 0) {
        dim3 block(32);
        dim3 grid(((D / 4) + 31) / 32, M);
        hyper_conn_dynamic_mix_vec4_kernel<<<grid, block, 0, stream>>>(
            d_streams, d_alpha, d_H_res, d_x_in, D);
    } else {
        dim3 block(64);
        dim3 grid((D + 63) / 64, M);
        hyper_conn_dynamic_mix_scalar_kernel<<<grid, block, 0, stream>>>(
            d_streams, d_alpha, d_H_res, d_x_in, D);
    }
    HIP_CHECK(hipGetLastError());
}

void ple_gate_conv_fuse_fp16(
    const __half* d_query,
    const __half* d_key,
    const __half* d_value,
    const __half* d_norm_query_w,
    const __half* d_norm_key_w,
    const __half* d_norm_conv_w,
    const __half* d_conv_weight,
    __half* d_conv_state,
    __half* d_out,
    int M,
    int D,
    float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if ((D & 1) != 0) throw std::invalid_argument("ple_gate_conv_fuse_fp16: D must be even");
    if (D <= 2048) {
        ple_gate_conv_fuse_reg2k_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            d_query, d_key, d_value, d_norm_query_w, d_norm_key_w, d_norm_conv_w,
            d_conv_weight, d_conv_state, d_out, M, D, eps);
    } else if (D <= 8192) {
        ple_gate_conv_fuse_reg8k_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            d_query, d_key, d_value, d_norm_query_w, d_norm_key_w, d_norm_conv_w,
            d_conv_weight, d_conv_state, d_out, M, D, eps);
    } else {
        ple_gate_conv_fuse_generic_kernel<<<dim3(1), dim3(512), 0, stream>>>(
            d_query, d_key, d_value, d_norm_query_w, d_norm_key_w, d_norm_conv_w,
            d_conv_weight, d_conv_state, d_out, M, D, eps);
    }
    HIP_CHECK(hipGetLastError());
}

void broadcast_streams_fp16(
    const __half* d_in,
    __half* d_out,
    int M,
    int num_streams,
    int D,
    hipStream_t stream)
{
    if (M <= 0 || num_streams <= 0 || D <= 0) return;
    dim3 block(256);
    if ((D & 7) == 0) {
        dim3 grid(((D / 8) + 255) / 256, M);
        broadcast_streams_vec8_kernel<<<grid, block, 0, stream>>>(d_in, d_out, num_streams, D);
    } else {
        dim3 grid((D + 255) / 256, M);
        broadcast_streams_scalar_kernel<<<grid, block, 0, stream>>>(d_in, d_out, num_streams, D);
    }
    HIP_CHECK(hipGetLastError());
}

void residual_add_fp16(
    __half* d_dst,
    const __half* d_src,
    int N,
    hipStream_t stream)
{
    if (N <= 0) return;
    dim3 block(256);
    if ((N & 1) == 0) {
        dim3 grid(((N / 2) + 255) / 256);
        residual_add_vec2_kernel<<<grid, block, 0, stream>>>(d_dst, d_src, N);
    } else {
        dim3 grid((N + 255) / 256);
        residual_add_scalar_kernel<<<grid, block, 0, stream>>>(d_dst, d_src, N);
    }
    HIP_CHECK(hipGetLastError());
}

void rmsnorm_centered_fp16(
    const __half* d_in,
    const __half* d_weight,
    __half* d_out,
    int M,
    int D,
    float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if ((D & 1) != 0) throw std::invalid_argument("rmsnorm_centered_fp16: D must be even");
    int threads = (D / 2 >= 256) ? 256 : ((D / 2 >= 128) ? 128 : 64);
    rmsnorm_centered_fp16_kernel<false><<<dim3(M), dim3(threads), 0, stream>>>(
        d_in, d_weight, d_out, 1, D, eps);
    HIP_CHECK(hipGetLastError());
}

void rmsnorm_centered_grouped_fp16(
    const __half* d_in,
    const __half* d_weight,
    __half* d_out,
    int M,
    int num_groups,
    int group_size,
    float eps,
    hipStream_t stream)
{
    if (M <= 0 || num_groups <= 0 || group_size <= 0) return;
    if ((group_size & 1) != 0) throw std::invalid_argument("rmsnorm_centered_grouped_fp16: group_size must be even");
    int threads = (group_size / 2 >= 256) ? 256 : ((group_size / 2 >= 128) ? 128 : 64);
    rmsnorm_centered_fp16_kernel<true><<<dim3(num_groups, M), dim3(threads), 0, stream>>>(
        d_in, d_weight, d_out, num_groups, group_size, eps);
    HIP_CHECK(hipGetLastError());
}

void silu_scale_inplace_fp16(
    __half* d_x,
    int N,
    float scale,
    hipStream_t stream)
{
    if (N <= 0) return;
    silu_scale_inplace_kernel<<<dim3((N + 255) / 256), dim3(256), 0, stream>>>(d_x, N, scale);
    HIP_CHECK(hipGetLastError());
}


void hc_i8_down_up_mix_fp16(
    const uint8_t* d_down_u8,
    const float* d_down_scales,
    const uint8_t* d_up_u8,
    const float* d_up_scales,
    const int8_t* d_hc_q,
    const float* d_hc_sx,
    const __half* d_hc_normed,
    __half* d_hc_mid,
    int8_t* d_mid_q,
    float* d_mid_sx,
    __half* d_x_norm_out,
    int M,
    hipStream_t stream)
{
    if (M <= 0) return;
    const int m_tiles64 = (M + 63) / 64;
    dim3 down_grid(2, m_tiles64);
    if ((M & 63) == 0) {
        hc_down_i8_wmma_kernel<false><<<down_grid, dim3(256), 0, stream>>>(
            d_down_u8, d_down_scales, d_hc_q, d_hc_sx, d_hc_mid, M);
    } else {
        hc_down_i8_wmma_kernel<true><<<down_grid, dim3(256), 0, stream>>>(
            d_down_u8, d_down_scales, d_hc_q, d_hc_sx, d_hc_mid, M);
    }
    hc_mid_silu_quant_kernel<<<dim3(M), dim3(32), 0, stream>>>(d_hc_mid, d_mid_q, d_mid_sx, M);
    dim3 up_grid(16, (M + 127) / 128);
    if ((M & 127) == 0) {
        hc_up_mix_i8_wmma_kernel<false><<<up_grid, dim3(256), 0, stream>>>(
            d_up_u8, d_up_scales, d_mid_q, d_mid_sx, d_hc_normed, d_x_norm_out, M);
    } else {
        hc_up_mix_i8_wmma_kernel<true><<<up_grid, dim3(256), 0, stream>>>(
            d_up_u8, d_up_scales, d_mid_q, d_mid_sx, d_hc_normed, d_x_norm_out, M);
    }
    HIP_CHECK(hipGetLastError());
}

void hc_gated_mix_mean_fp16(
    const __half* d_hc_normed,
    const __half* d_mix_logits,
    __half* d_out,
    int M,
    int D,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(((D / 2) + 255) / 256, M);
    hc_gated_mix_mean_kernel<<<grid, block, 0, stream>>>(d_hc_normed, d_mix_logits, d_out, D);
    HIP_CHECK(hipGetLastError());
}

void hc_block_inject_proj_fp16(
    const __half* d_hc_normed,
    const __half* d_block_inject_w,
    float* d_inject_w,
    int M,
    int hc_dim,
    hipStream_t stream)
{
    if (M <= 0 || hc_dim <= 0) return;
    if (M == 1) {
        hc_block_inject_proj_kernel<1><<<dim3(4), dim3(256), 0, stream>>>(d_hc_normed, d_block_inject_w, d_inject_w, hc_dim);
    } else if (M == 2) {
        hc_block_inject_proj_kernel<2><<<dim3(4), dim3(256), 0, stream>>>(d_hc_normed, d_block_inject_w, d_inject_w, hc_dim);
    } else if (M == 3) {
        hc_block_inject_proj_kernel<3><<<dim3(4), dim3(256), 0, stream>>>(d_hc_normed, d_block_inject_w, d_inject_w, hc_dim);
    } else if (M == 4) {
        hc_block_inject_proj_kernel<4><<<dim3(4), dim3(256), 0, stream>>>(d_hc_normed, d_block_inject_w, d_inject_w, hc_dim);
    } else {
        hc_block_inject_proj_general_kernel<<<dim3(4, (M + 3) / 4), dim3(256), 0, stream>>>(
            d_hc_normed, d_block_inject_w, d_inject_w, M, hc_dim);
    }
    HIP_CHECK(hipGetLastError());
}

static bool cfg_hc_i8_ok(const int8_t* q, const float* sx) { return q != nullptr && sx != nullptr; }

void hc_norm_and_inject_proj_fp16(
    const __half* d_streams,
    const __half* d_hc_norm_w,
    const __half* d_block_inject_w,
    __half* d_hc_normed,
    float* d_inject_w,
    int M,
    int D,
    float eps,
    hipStream_t stream,
    int8_t* d_q_out,
    float* d_sx_out)
{
    if (M <= 0 || D <= 0) return;
    if (D == 2048 && M <= kPrefillRows && (d_q_out == nullptr || cfg_hc_i8_ok(d_q_out, d_sx_out))) {
        hc_norm_and_inject_proj_2k_kernel<false><<<dim3(4, M), dim3(256), 0, stream>>>(
            const_cast<__half*>(d_streams), nullptr, d_hc_norm_w, d_block_inject_w, d_hc_normed, d_inject_w, eps,
            d_q_out, d_sx_out);
        HIP_CHECK(hipGetLastError());
        return;
    }
    rmsnorm_centered_grouped_fp16(d_streams, d_hc_norm_w, d_hc_normed, M, 4, D, eps, stream);
    hc_block_inject_proj_fp16(d_hc_normed, d_block_inject_w, d_inject_w, M, 4 * D, stream);
}

void hc_inject_add_norm_proj_fp16(
    __half* d_streams,
    const __half* d_sub_out,
    const __half* d_hc_norm_w,
    const __half* d_block_inject_w,
    __half* d_hc_normed,
    float* d_inject_w,
    int M,
    int D,
    float eps,
    hipStream_t stream,
    int8_t* d_q_out,
    float* d_sx_out)
{
    if (M <= 0 || D <= 0) return;
    if (D == 2048 && M <= kPrefillRows && (d_q_out == nullptr || cfg_hc_i8_ok(d_q_out, d_sx_out))) {
        hc_norm_and_inject_proj_2k_kernel<true><<<dim3(4, M), dim3(256), 0, stream>>>(
            d_streams, d_sub_out, d_hc_norm_w, d_block_inject_w, d_hc_normed, d_inject_w, eps,
            d_q_out, d_sx_out);
        HIP_CHECK(hipGetLastError());
        return;
    }
    hc_inject_add_dynamic_fp16(d_streams, d_sub_out, d_inject_w, M, D, stream);
    hc_norm_and_inject_proj_fp16(d_streams, d_hc_norm_w, d_block_inject_w, d_hc_normed, d_inject_w, M, D, eps, stream,
                                 nullptr, nullptr);
}

void hc_inject_add_dynamic_fp16(
    __half* d_streams,
    const __half* d_sub_out,
    const float* d_inject_w,
    int M,
    int D,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if ((D & 3) == 0) {
        hc_inject_add_dynamic_vec4_kernel<<<dim3(((D >> 2) + 31) >> 5, M), dim3(32), 0, stream>>>(
            d_streams, d_sub_out, d_inject_w, D);
    } else {
        dim3 block(256);
        dim3 grid(((D / 2) + 255) / 256, M);
        hc_inject_add_dynamic_kernel<<<grid, block, 0, stream>>>(d_streams, d_sub_out, d_inject_w, D);
    }
    HIP_CHECK(hipGetLastError());
}

void dense_gemv_fp16(
    const __half* d_x,
    const __half* d_w,
    __half* d_y,
    int M,
    int K,
    int N,
    hipStream_t stream)
{
    if (M <= 0 || K <= 0 || N <= 0) return;
    dim3 grid((N + 7) / 8);
    dim3 block(256);
    if (M >= 1 && M <= 4 && N <= 512 && K >= 2048 && (K & 7) == 0) {
        dim3 sk_grid((N + 1) / 2);
        if (M == 1)      dense_gemv_fp16_sk4_kernel<1><<<sk_grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
        else if (M == 2) dense_gemv_fp16_sk4_kernel<2><<<sk_grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
        else if (M == 3) dense_gemv_fp16_sk4_kernel<3><<<sk_grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
        else             dense_gemv_fp16_sk4_kernel<4><<<sk_grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
    } else if (M == 1) {
        dense_gemv_fp16_kernel<1><<<grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
    } else if (M == 2) {
        dense_gemv_fp16_kernel<2><<<grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
    } else if (M == 3) {
        dense_gemv_fp16_kernel<3><<<grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
    } else if (M == 4) {
        dense_gemv_fp16_kernel<4><<<grid, block, 0, stream>>>(d_x, d_w, d_y, K, N);
    } else if (M >= 16 && (K & 15) == 0 && (N & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(d_x) & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(d_w) & 15) == 0) {
        if (M >= 128 && (K & 31) == 0 && ((N + 63) / 64) * ((M + 127) / 128) >= 32) {
            dim3 wmma_grid((N + 63) / 64, (M + 127) / 128);
            dense_gemm_wmma_128x64_k32_fp16_kernel<<<wmma_grid, dim3(256), 0, stream>>>(
                d_x, d_w, d_y, M, K, N);
        } else {
            dim3 wmma_grid((N + 63) / 64, (M + 63) / 64);
            dense_gemm_wmma_fp16_kernel<<<wmma_grid, dim3(128), 0, stream>>>(
                d_x, d_w, d_y, M, K, N);
        }
    } else {
        dense_gemv_general_m_kernel<<<dim3((N + 7) / 8, (M + 3) / 4), block, 0, stream>>>(
            d_x, d_w, d_y, M, K, N);
    }
    HIP_CHECK(hipGetLastError());
}

void dense_hc_up_silu_gated_mix_fp16(
    const __half* d_w_up,
    const __half* d_hc_mid,
    const __half* d_hc_normed,
    __half* d_x_norm,
    float inv_hc_count,
    int M,
    hipStream_t stream)
{
    if (M <= 0) return;
    dim3 grid(128);
    dim3 block(256);
    switch (M) {
        case 1: dense_hc_up_silu_gated_mix_kernel<1><<<grid, block, 0, stream>>>(d_w_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 2: dense_hc_up_silu_gated_mix_kernel<2><<<grid, block, 0, stream>>>(d_w_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 3: dense_hc_up_silu_gated_mix_kernel<3><<<grid, block, 0, stream>>>(d_w_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 4: dense_hc_up_silu_gated_mix_kernel<4><<<grid, block, 0, stream>>>(d_w_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        default:
            throw std::invalid_argument("dense_hc_up_silu_gated_mix_fp16: M must be in [1..4]");
    }
    HIP_CHECK(hipGetLastError());
}

void quantize_fp16_to_u8_per_row(
    const __half* d_w_fp16,
    uint8_t* d_q,
    float* d_scales,
    int N,
    int K,
    hipStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if ((K & 7) != 0) {
        throw std::invalid_argument("quantize_fp16_to_u8_per_row: K must be a multiple of 8");
    }
    dim3 grid((N + 7) / 8);
    dim3 block(256);
    quantize_fp16_to_u8_per_row_kernel<<<grid, block, 0, stream>>>(d_w_fp16, d_q, d_scales, N, K);
    HIP_CHECK(hipGetLastError());
}

void dense_gemv_u8(
    const __half* d_x,
    const uint8_t* d_q,
    const float* d_scales,
    __half* d_y,
    int M,
    int K,
    int N,
    hipStream_t stream)
{
    if (M <= 0 || K <= 0 || N <= 0) return;
    dim3 grid((N + 7) / 8);
    dim3 block(256);
    if (M >= 1 && M <= 4 && N <= 512 && K >= 2048 && (K & 15) == 0) {
        dim3 sk_grid((N + 1) / 2);
        if (M == 1)      dense_gemv_u8_sk4_kernel<1><<<sk_grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
        else if (M == 2) dense_gemv_u8_sk4_kernel<2><<<sk_grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
        else if (M == 3) dense_gemv_u8_sk4_kernel<3><<<sk_grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
        else             dense_gemv_u8_sk4_kernel<4><<<sk_grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
    } else if (M == 1) {
        dense_gemv_u8_kernel<1><<<grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
    } else if (M == 2) {
        dense_gemv_u8_kernel<2><<<grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
    } else if (M == 3) {
        dense_gemv_u8_kernel<3><<<grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
    } else if (M == 4) {
        dense_gemv_u8_kernel<4><<<grid, block, 0, stream>>>(d_x, d_q, d_scales, d_y, K, N);
    } else if (M >= 16 && (K & 15) == 0 && (N & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(d_x) & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(d_q) & 7) == 0) {
        if (K == 8192 && N == 256) {
            const int rows = (M + 15) / 16;
            if (M <= 256) {
                hc_down_wmma_u8_kernel<1><<<dim3(16, rows), 32, 0, stream>>>(d_x, d_q, d_scales, d_y, M);
            } else {
                hc_down_wmma_u8_kernel<2><<<dim3(8, rows), 32, 0, stream>>>(d_x, d_q, d_scales, d_y, M);
            }
        } else {
            dim3 wmma_grid((N + 63) / 64, (M + 63) / 64);
            dense_gemm_wmma_u8_kernel<<<wmma_grid, dim3(128), 0, stream>>>(d_x, d_q, d_scales, d_y, M, K, N);
        }
    } else {
        dense_gemv_u8_general_m_kernel<<<dim3((N + 7) / 8, (M + 3) / 4), block, 0, stream>>>(
            d_x, d_q, d_scales, d_y, M, K, N);
    }
    HIP_CHECK(hipGetLastError());
}

void dense_hc_up_u8_silu_gated_mix_fp16(
    const uint8_t* d_q_up,
    const float* d_scales_up,
    const __half* d_hc_mid,
    const __half* d_hc_normed,
    __half* d_x_norm,
    float inv_hc_count,
    int M,
    hipStream_t stream)
{
    if (M <= 0) return;
    dim3 grid(128);
    dim3 block(256);
    switch (M) {
        case 1: dense_hc_up_u8_silu_gated_mix_kernel<1><<<grid, block, 0, stream>>>(d_q_up, d_scales_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 2: dense_hc_up_u8_silu_gated_mix_kernel<2><<<grid, block, 0, stream>>>(d_q_up, d_scales_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 3: dense_hc_up_u8_silu_gated_mix_kernel<3><<<grid, block, 0, stream>>>(d_q_up, d_scales_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        case 4: dense_hc_up_u8_silu_gated_mix_kernel<4><<<grid, block, 0, stream>>>(d_q_up, d_scales_up, d_hc_mid, d_hc_normed, d_x_norm, inv_hc_count); break;
        default:
            throw std::invalid_argument("dense_hc_up_u8_silu_gated_mix_fp16: M must be in [1..4]");
    }
    HIP_CHECK(hipGetLastError());
}

void mtp_add_broadcast_streams_fp16(
    __half* d_streams,
    const __half* d_emb_fc,
    int M,
    int num_streams,
    int D,
    hipStream_t stream)
{
    if (M <= 0 || num_streams <= 0 || D <= 0) return;
    dim3 block(256);
    if ((D & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(d_streams) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(d_emb_fc) & 15) == 0) {
        dim3 grid(((D / 8) + 255) / 256, M);
        mtp_add_broadcast_vec8_kernel<<<grid, block, 0, stream>>>(d_streams, d_emb_fc, num_streams, D);
    } else {
        dim3 grid((D + 255) / 256, M);
        mtp_add_broadcast_scalar_kernel<<<grid, block, 0, stream>>>(d_streams, d_emb_fc, num_streams, D);
    }
    HIP_CHECK(hipGetLastError());
}

void qsa_split_q_gate_fp16(
    const __half* d_q_raw,
    __half* d_q,
    __half* d_gate,
    int M,
    int num_heads,
    int head_dim,
    hipStream_t stream)
{
    const int total = M * num_heads * head_dim;
    if (total <= 0) return;
    qsa_split_q_gate_kernel<<<dim3(((total / 2) + 255) / 256), dim3(256), 0, stream>>>(
        d_q_raw, d_q, d_gate, M, num_heads, head_dim);
    HIP_CHECK(hipGetLastError());
}

void qsa_apply_sigmoid_gate_fp16(
    __half* d_attn_out,
    const __half* d_gate,
    int N,
    hipStream_t stream)
{
    if (N <= 0) return;
    qsa_apply_sigmoid_gate_kernel<<<dim3(((N / 2) + 255) / 256), dim3(256), 0, stream>>>(
        d_attn_out, d_gate, N);
    HIP_CHECK(hipGetLastError());
}

void ple_qwen4_fuse_fp16(
    __half* d_streams,
    const __half* d_key,
    const __half* d_value,
    const __half* d_norm_query_w,
    const __half* d_norm_key_w,
    const __half* d_norm_conv_w,
    const __half* d_conv_weight,
    __half* d_conv_state,
    int M,
    int hc_count,
    int D,
    float eps,
    hipStream_t stream)
{
    if (M <= 0 || hc_count <= 0 || D <= 0) return;
    if (D > 2048 || (D & 1) != 0) {
        throw std::invalid_argument("ple_qwen4_fuse_fp16: D must be even and <= 2048");
    }
    ple_qwen4_fuse_kernel<<<dim3(hc_count), dim3(512), 0, stream>>>(
        d_streams, d_key, d_value, d_norm_query_w,
        d_norm_key_w, d_norm_conv_w, d_conv_weight, d_conv_state,
        M, hc_count, D, eps);
    HIP_CHECK(hipGetLastError());
}

namespace {

__global__ __launch_bounds__(256)
void embed_gather_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ embed_bf16,
    const int32_t* __restrict__ tok_id_ptr,
    int vocab_size,
    int D,
    __half* __restrict__ out_fp16)
{
    int32_t tok = *tok_id_ptr;
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint16_t* src = embed_bf16 + static_cast<size_t>(tok) * D;
    for (int i = threadIdx.x * 2; i + 1 < D; i += blockDim.x * 2) {
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(src + i);
        const float f0 = __uint_as_float((pair & 0xFFFFu) << 16);
        const float f1 = __uint_as_float(pair & 0xFFFF0000u);
        *reinterpret_cast<__half2*>(out_fp16 + i) = __floats2half2_rn(f0, f1);
    }
    if ((D & 1) != 0 && threadIdx.x == 0) {
        const float fl = __uint_as_float(static_cast<uint32_t>(src[D - 1]) << 16);
        out_fp16[D - 1] = __float2half_rn(fl);
    }
}

__global__ __launch_bounds__(32)
void mtp_chain_prep_next_step_kernel(
    QsaStepMeta* __restrict__ step_meta,
    int32_t* __restrict__ pos_ids,
    SamplingStepMeta* __restrict__ samp_meta,
    const int32_t* __restrict__ prev_tok_ptr,
    int next_j,
    int block_budget)
{
    if (threadIdx.x != 0) return;
    if (step_meta != nullptr) {
        const int next_pos = step_meta->start_pos + 1;
        const int next_seq_len = next_pos + 1;
        const int comp_groups = next_seq_len >> 2;
        const bool has_tail = ((next_seq_len & 3) != 0);
        const int num_sel = min(comp_groups, block_budget) + (has_tail ? 1 : 0);
        step_meta->start_pos       = next_pos;
        step_meta->start_seq_len   = next_seq_len;
        step_meta->complete_groups = comp_groups;
        step_meta->num_selected    = num_sel;
    }
    if (pos_ids != nullptr) {
        pos_ids[0] += 1;
        pos_ids[1] += 1;
        pos_ids[2] += 1;
    }
    if (samp_meta != nullptr && prev_tok_ptr != nullptr && next_j >= 0 && next_j < 4) {
        samp_meta->cand_tokens[next_j] = *prev_tok_ptr;
        if (samp_meta->num_cand_tokens < next_j + 1) {
            samp_meta->num_cand_tokens = next_j + 1;
        }
    }
}

__global__ __launch_bounds__(32)
void engram_decode_mul1_k4_kernel(
    const uint16_t* __restrict__ packed_rows,
    const __half* __restrict__ head_bias,
    __half* __restrict__ out_fp16,
    int num_heads)
{
    const int row_idx = static_cast<int>(blockIdx.x);
    const int lane    = static_cast<int>(threadIdx.x);  // 0..31 -> elements [4*lane .. 4*lane+3]
    const int head    = row_idx % num_heads;

    const uint16_t* row_ptr = packed_rows + static_cast<size_t>(row_idx) * 33u;
    const uint16_t scale_u16 = row_ptr[0];
    const __half scale_h = *reinterpret_cast<const __half*>(&scale_u16);
    const __half2 scale2 = __half2half2(scale_h);

    const uint32_t cur  = static_cast<uint32_t>(row_ptr[1 + lane]);
    const uint32_t prev = static_cast<uint32_t>(__shfl(static_cast<int>(cur), (lane - 1) & 31, 32));

    const uint32_t p1 = (prev >> 4) & 0xFu;
    const uint32_t p2 = (prev >> 8) & 0xFu;
    const uint32_t p3 = (prev >> 12) & 0xFu;
    const uint32_t s0 = cur & 0xFu;
    const uint32_t s1 = (cur >> 4) & 0xFu;
    const uint32_t s2 = (cur >> 8) & 0xFu;
    const uint32_t s3 = (cur >> 12) & 0xFu;

    const uint32_t st0 = s0 | (p3 << 4) | (p2 << 8) | (p1 << 12);
    const uint32_t st1 = s1 | (s0 << 4) | (p3 << 8) | (p2 << 12);
    const uint32_t st2 = s2 | (s1 << 4) | (s0 << 8) | (p3 << 12);
    const uint32_t st3 = s3 | (s2 << 4) | (s1 << 8) | (s0 << 12);

    auto dec_mul1_2 = [](uint32_t w0, uint32_t w1) -> __half2 {
        const uint32_t x0 = (w0 & 0xffffu) * 0x83DCD12Du;
        const uint32_t x1 = (w1 & 0xffffu) * 0x83DCD12Du;
        const uint32_t sum0 = __builtin_amdgcn_sad_u8(x0, 0u, 0x6400u);
        const uint32_t sum1 = __builtin_amdgcn_sad_u8(x1, 0u, 0x6400u);
        const uint32_t h01_u32 = __builtin_amdgcn_perm(sum1, sum0, 0x05040100u);
        const uint32_t k_inv_u32 = 0x1eee1eeeu;
        const uint32_t k_bias_u32 = 0xc931c931u;
        const __half2 h01 = *reinterpret_cast<const __half2*>(&h01_u32);
        const __half2 k_inv = *reinterpret_cast<const __half2*>(&k_inv_u32);
        const __half2 k_bias = *reinterpret_cast<const __half2*>(&k_bias_u32);
        return __hfma2(h01, k_inv, k_bias);
    };

    __half2 v01 = dec_mul1_2(st0, st1);
    __half2 v23 = dec_mul1_2(st2, st3);

    if (head_bias != nullptr) {
        const uint2 b_u2 = *reinterpret_cast<const uint2*>(
            head_bias + static_cast<size_t>(head) * 128u + (lane << 2));
        const __half2 b01 = *reinterpret_cast<const __half2*>(&b_u2.x);
        const __half2 b23 = *reinterpret_cast<const __half2*>(&b_u2.y);
        v01 = __hfma2(v01, scale2, b01);
        v23 = __hfma2(v23, scale2, b23);
    } else {
        v01 = __hmul2(v01, scale2);
        v23 = __hmul2(v23, scale2);
    }

    uint2* out_u2 = reinterpret_cast<uint2*>(
        out_fp16 + static_cast<size_t>(row_idx) * 128u + (lane << 2));
    *out_u2 = make_uint2(
        *reinterpret_cast<const uint32_t*>(&v01),
        *reinterpret_cast<const uint32_t*>(&v23));
}

}  // namespace

void engram_decode_mul1_k4_fp16(
    const uint16_t* d_packed_rows,
    const __half* d_head_bias,
    __half* d_out_fp16,
    int M,
    int num_heads,
    hipStream_t stream)
{
    if (!d_packed_rows || !d_out_fp16 || M <= 0 || num_heads <= 0) return;
    engram_decode_mul1_k4_kernel<<<dim3(static_cast<unsigned>(M * num_heads)), dim3(32), 0, stream>>>(
        d_packed_rows, d_head_bias, d_out_fp16, num_heads);
    HIP_CHECK(hipGetLastError());
}

void embed_gather_bf16_to_fp16_gpu(
    const uint16_t* d_embed_bf16,
    const int32_t* d_tok_id,
    int vocab_size,
    int D,
    __half* d_out_fp16,
    hipStream_t stream)
{
    if (!d_embed_bf16 || !d_tok_id || !d_out_fp16 || D <= 0) return;
    embed_gather_bf16_to_fp16_kernel<<<dim3(1), dim3(256), 0, stream>>>(
        d_embed_bf16, d_tok_id, vocab_size, D, d_out_fp16);
    HIP_CHECK(hipGetLastError());
}

void mtp_chain_prep_next_step_gpu(
    QsaStepMeta* d_step_meta,
    int32_t* d_pos_ids,
    SamplingStepMeta* d_samp_meta,
    const int32_t* d_prev_tok,
    int next_j,
    int block_budget,
    hipStream_t stream)
{
    mtp_chain_prep_next_step_kernel<<<dim3(1), dim3(32), 0, stream>>>(
        d_step_meta, d_pos_ids, d_samp_meta, d_prev_tok, next_j, block_budget);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
