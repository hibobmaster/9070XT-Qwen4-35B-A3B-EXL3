#include "vision/qwen4_vision.hpp"
#include "core/hip_utils.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

namespace qwen4::vision_kernels {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float warp_sum_32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max_32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ void patch_spatial_coords(
    int n, int grid_h, int grid_w, int merge_size, int& out_row, int& out_col)
{
    const int patches_per_frame = grid_h * grid_w;
    const int img_idx = (patches_per_frame > 0) ? (n % patches_per_frame) : 0;
    const int merge_area = merge_size * merge_size;
    const int blocks_w = grid_w / merge_size;
    const int blk = img_idx / merge_area;
    const int in_blk = img_idx % merge_area;
    const int bh = blk / blocks_w;
    const int bw = blk % blocks_w;
    const int mh = in_blk / merge_size;
    const int mw = in_blk % merge_size;
    out_row = bh * merge_size + mh;
    out_col = bw * merge_size + mw;
}

__global__ __launch_bounds__(256)
void add_patch_bias_and_pos_embed_kernel(
    uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ pos_embed,
    int N,
    int grid_h,
    int grid_w,
    int merge_size,
    int pos_side,
    int D)
{
    const int n = blockIdx.x;
    if (n >= N) return;

    int r = 0, c = 0;
    patch_spatial_coords(n, grid_h, grid_w, merge_size, r, c);

    const float fy = (grid_h > 1)
        ? (static_cast<float>(r) * static_cast<float>(pos_side - 1) / static_cast<float>(grid_h - 1))
        : 0.0f;
    const float fx = (grid_w > 1)
        ? (static_cast<float>(c) * static_cast<float>(pos_side - 1) / static_cast<float>(grid_w - 1))
        : 0.0f;

    const int y0 = min(pos_side - 1, max(0, static_cast<int>(floorf(fy))));
    const int y1 = min(pos_side - 1, y0 + 1);
    const float dy = fy - static_cast<float>(y0);

    const int x0 = min(pos_side - 1, max(0, static_cast<int>(floorf(fx))));
    const int x1 = min(pos_side - 1, x0 + 1);
    const float dx = fx - static_cast<float>(x0);

    const float w00 = (1.0f - dy) * (1.0f - dx);
    const float w01 = (1.0f - dy) * dx;
    const float w10 = dy * (1.0f - dx);
    const float w11 = dy * dx;

    const uint16_t* pe00 = pos_embed + (static_cast<size_t>(y0) * pos_side + x0) * D;
    const uint16_t* pe01 = pos_embed + (static_cast<size_t>(y0) * pos_side + x1) * D;
    const uint16_t* pe10 = pos_embed + (static_cast<size_t>(y1) * pos_side + x0) * D;
    const uint16_t* pe11 = pos_embed + (static_cast<size_t>(y1) * pos_side + x1) * D;
    uint16_t* row = hidden + static_cast<size_t>(n) * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float pe = w00 * bf16_to_f32(pe00[d]) +
                         w01 * bf16_to_f32(pe01[d]) +
                         w10 * bf16_to_f32(pe10[d]) +
                         w11 * bf16_to_f32(pe11[d]);
        const float v = bf16_to_f32(row[d]) + bf16_to_f32(bias[d]) + pe;
        row[d] = f32_to_bf16(v);
    }
}

__global__ __launch_bounds__(256)
void layernorm_bf16_kernel(
    const uint16_t* __restrict__ in_ptr,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out_ptr,
    int N,
    int D,
    float eps)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint16_t* src = in_ptr + static_cast<size_t>(n) * D;
    uint16_t* dst = out_ptr + static_cast<size_t>(n) * D;

    float reg[16];
    int cnt = 0;
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32(src[d]);
        reg[cnt++] = v;
        sum += v;
    }

    __shared__ float s_warp[8];
    float ws = warp_sum_32(sum);
    if (lane == 0) s_warp[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_sum_32(tot);
        if (lane == 0) s_warp[0] = tot / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_warp[0];

    float vsum = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        float diff = reg[k] - mean;
        vsum += diff * diff;
    }
    float wv = warp_sum_32(vsum);
    if (lane == 0) s_warp[warp] = wv;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_sum_32(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = s_warp[0];

    for (int k = 0, d = tid; d < D; ++k, d += 256) {
        const float y = (reg[k] - mean) * inv_std * bf16_to_f32(weight[d]) + bf16_to_f32(bias[d]);
        dst[d] = f32_to_bf16(y);
    }
}

__global__ __launch_bounds__(64)
void qkv_bias_rope_bf16_kernel(
    const uint16_t* __restrict__ qkv_raw,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    int N,
    int grid_h,
    int grid_w,
    int merge_size,
    int num_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta)
{
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x;
    const int half_hd = head_dim >> 1;
    if (n >= N || h >= num_heads || p >= half_hd) return;

    int row = 0, col = 0;
    patch_spatial_coords(n, grid_h, grid_w, merge_size, row, col);

    const int half_rot = rotary_dim >> 1;
    float s = 0.0f, c = 1.0f;
    if (p < rotary_dim) {
        const int coord = (p < half_rot) ? row : col;
        const int freq_idx = (p < half_rot) ? p : (p - half_rot);
        const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(freq_idx) / static_cast<float>(rotary_dim));
        const float angle = static_cast<float>(coord) * inv_freq;
        sincosf(angle, &s, &c);
    }

    const int D = num_heads * head_dim;
    const size_t raw_base = static_cast<size_t>(n) * (3 * D);
    const size_t dst_base = (static_cast<size_t>(h) * N + n) * head_dim;

    // Q: chunk 0
    {
        const size_t off0 = static_cast<size_t>(h) * head_dim + p;
        const size_t off1 = off0 + half_hd;
        const float x0 = bf16_to_f32(qkv_raw[raw_base + off0]) + bf16_to_f32(bias[off0]);
        const float x1 = bf16_to_f32(qkv_raw[raw_base + off1]) + bf16_to_f32(bias[off1]);
        q_out[dst_base + p]           = f32_to_bf16(x0 * c - x1 * s);
        q_out[dst_base + p + half_hd] = f32_to_bf16(x1 * c + x0 * s);
    }
    // K: chunk 1
    {
        const size_t off0 = static_cast<size_t>(D) + static_cast<size_t>(h) * head_dim + p;
        const size_t off1 = off0 + half_hd;
        const float x0 = bf16_to_f32(qkv_raw[raw_base + off0]) + bf16_to_f32(bias[off0]);
        const float x1 = bf16_to_f32(qkv_raw[raw_base + off1]) + bf16_to_f32(bias[off1]);
        k_out[dst_base + p]           = f32_to_bf16(x0 * c - x1 * s);
        k_out[dst_base + p + half_hd] = f32_to_bf16(x1 * c + x0 * s);
    }
    // V: chunk 2 (no RoPE)
    {
        const size_t off0 = static_cast<size_t>(2 * D) + static_cast<size_t>(h) * head_dim + p;
        const size_t off1 = off0 + half_hd;
        const float v0 = bf16_to_f32(qkv_raw[raw_base + off0]) + bf16_to_f32(bias[off0]);
        const float v1 = bf16_to_f32(qkv_raw[raw_base + off1]) + bf16_to_f32(bias[off1]);
        v_out[dst_base + p]           = f32_to_bf16(v0);
        v_out[dst_base + p + half_hd] = f32_to_bf16(v1);
    }
}

template <int MAX_HD>
__global__ __launch_bounds__(256)
void flash_attn_bidirectional_bf16_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    uint16_t* __restrict__ out_ptr,
    int N,
    int num_heads,
    int head_dim)
{
    constexpr int Br = 8;
    constexpr int Bc = 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int h = blockIdx.y;
    const int q_base = blockIdx.x * Br;
    const int row = q_base + warp;
    if (h >= num_heads) return;

    __shared__ float s_Q[Br][MAX_HD + 1];
    __shared__ float s_K[Bc][MAX_HD + 1];
    __shared__ float s_V[Bc][MAX_HD + 1];
    __shared__ float s_P[Br][Bc + 1];

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const size_t head_stride = static_cast<size_t>(N) * head_dim;
    const uint16_t* Qh = q_ptr + static_cast<size_t>(h) * head_stride;
    const uint16_t* Kh = k_ptr + static_cast<size_t>(h) * head_stride;
    const uint16_t* Vh = v_ptr + static_cast<size_t>(h) * head_stride;

    for (int i = tid; i < Br * head_dim; i += 256) {
        const int qr = i / head_dim;
        const int qd = i % head_dim;
        const int gr = q_base + qr;
        s_Q[qr][qd] = (gr < N) ? bf16_to_f32(Qh[static_cast<size_t>(gr) * head_dim + qd]) : 0.0f;
    }

    constexpr int kMaxRegs = (MAX_HD + 31) / 32;
    float o[kMaxRegs]{};
    float m_i = -1e30f;
    float l_i = 0.0f;

    __syncthreads();

    for (int k_base = 0; k_base < N; k_base += Bc) {
        for (int i = tid; i < Bc * head_dim; i += 256) {
            const int kr = i / head_dim;
            const int kd = i % head_dim;
            const int gk = k_base + kr;
            if (gk < N) {
                const size_t off = static_cast<size_t>(gk) * head_dim + kd;
                s_K[kr][kd] = bf16_to_f32(Kh[off]);
                s_V[kr][kd] = bf16_to_f32(Vh[off]);
            } else {
                s_K[kr][kd] = 0.0f;
                s_V[kr][kd] = 0.0f;
            }
        }
        __syncthreads();

        const bool k_valid = (k_base + lane < N);
        float score = -1e30f;
        if (row < N && k_valid) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < MAX_HD; ++d) {
                if (d < head_dim) {
                    dot = fmaf(s_Q[warp][d], s_K[lane][d], dot);
                }
            }
            score = dot * scale;
        }

        const float tile_max = warp_max_32(score);
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = expf(m_i - m_new);
        const float p = (row < N && k_valid) ? expf(score - m_new) : 0.0f;
        const float p_sum = warp_sum_32(p);
        s_P[warp][lane] = p;
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) {
                float pv = 0.0f;
                #pragma unroll
                for (int j = 0; j < Bc; ++j) {
                    pv = fmaf(s_P[warp][j], s_V[j][d], pv);
                }
                o[r] = fmaf(alpha, o[r], pv);
            }
        }
        l_i = alpha * l_i + p_sum;
        m_i = m_new;
        __syncthreads();
    }

    if (row < N) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* dst = out_ptr + static_cast<size_t>(row) * (num_heads * head_dim) + h * head_dim;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) {
                dst[d] = f32_to_bf16(o[r] * inv_l);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void add_bias_residual_bf16_kernel(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ proj,
    const uint16_t* __restrict__ bias,
    size_t total_elems,
    int D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(D));
    const float v = bf16_to_f32(residual[idx]) + bf16_to_f32(proj[idx]) + bf16_to_f32(bias[d]);
    residual[idx] = f32_to_bf16(v);
}

template <bool TanhApprox>
__global__ __launch_bounds__(256)
void bias_gelu_bf16_kernel(
    uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ bias,
    size_t total_elems,
    int D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(D));
    const float x = bf16_to_f32(hidden[idx]) + bf16_to_f32(bias[d]);
    float y;
    if constexpr (TanhApprox) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        y = 0.5f * x * (1.0f + tanhf(inner));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    }
    hidden[idx] = f32_to_bf16(y);
}

__global__ __launch_bounds__(256)
void add_bias_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ in_bf16,
    const uint16_t* __restrict__ bias,
    __half* __restrict__ out_fp16,
    size_t total_elems,
    int D)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(D));
    const float v = bf16_to_f32(in_bf16[idx]) + bf16_to_f32(bias[d]);
    out_fp16[idx] = __float2half_rn(v);
}

}  // namespace

void add_patch_bias_and_pos_embed_bf16(
    uint16_t* d_hidden,
    const uint16_t* d_bias,
    const uint16_t* d_pos_embed,
    int N,
    int grid_h,
    int grid_w,
    int merge_size,
    int pos_side,
    int D,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    add_patch_bias_and_pos_embed_kernel<<<dim3(N), dim3(256), 0, stream>>>(
        d_hidden, d_bias, d_pos_embed, N, grid_h, grid_w, merge_size, pos_side, D);
}

void layernorm_bf16(
    const uint16_t* d_in,
    const uint16_t* d_weight,
    const uint16_t* d_bias,
    uint16_t* d_out,
    int N,
    int D,
    float eps,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    layernorm_bf16_kernel<<<dim3(N), dim3(256), 0, stream>>>(
        d_in, d_weight, d_bias, d_out, N, D, eps);
}

void qkv_bias_rope_bf16(
    const uint16_t* d_qkv_raw,
    const uint16_t* d_bias,
    uint16_t* d_q,
    uint16_t* d_k,
    uint16_t* d_v,
    int N,
    int grid_h,
    int grid_w,
    int merge_size,
    int num_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    hipStream_t stream)
{
    if (N <= 0 || num_heads <= 0 || head_dim <= 0) return;
    qkv_bias_rope_bf16_kernel<<<dim3(N, num_heads), dim3(64), 0, stream>>>(
        d_qkv_raw, d_bias, d_q, d_k, d_v, N, grid_h, grid_w, merge_size,
        num_heads, head_dim, rotary_dim, rope_theta);
}

void flash_attn_bidirectional_bf16(
    const uint16_t* d_q,
    const uint16_t* d_k,
    const uint16_t* d_v,
    uint16_t* d_out,
    int N,
    int num_heads,
    int head_dim,
    hipStream_t stream)
{
    if (N <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const int q_tiles = (N + 7) / 8;
    if (head_dim <= 72) {
        flash_attn_bidirectional_bf16_kernel<72><<<dim3(q_tiles, num_heads), dim3(256), 0, stream>>>(
            d_q, d_k, d_v, d_out, N, num_heads, head_dim);
    } else {
        flash_attn_bidirectional_bf16_kernel<128><<<dim3(q_tiles, num_heads), dim3(256), 0, stream>>>(
            d_q, d_k, d_v, d_out, N, num_heads, head_dim);
    }
}

void add_bias_residual_bf16(
    uint16_t* d_residual,
    const uint16_t* d_proj,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream)
{
    const size_t tot = static_cast<size_t>(N) * D;
    if (tot == 0) return;
    const int blocks = static_cast<int>((tot + 255) / 256);
    add_bias_residual_bf16_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        d_residual, d_proj, d_bias, tot, D);
}

void bias_gelu_tanh_bf16(
    uint16_t* d_hidden,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream)
{
    const size_t tot = static_cast<size_t>(N) * D;
    if (tot == 0) return;
    const int blocks = static_cast<int>((tot + 255) / 256);
    bias_gelu_bf16_kernel<true><<<dim3(blocks), dim3(256), 0, stream>>>(
        d_hidden, d_bias, tot, D);
}

void bias_gelu_exact_bf16(
    uint16_t* d_hidden,
    const uint16_t* d_bias,
    int N,
    int D,
    hipStream_t stream)
{
    const size_t tot = static_cast<size_t>(N) * D;
    if (tot == 0) return;
    const int blocks = static_cast<int>((tot + 255) / 256);
    bias_gelu_bf16_kernel<false><<<dim3(blocks), dim3(256), 0, stream>>>(
        d_hidden, d_bias, tot, D);
}

void add_bias_bf16_to_fp16(
    const uint16_t* d_in,
    const uint16_t* d_bias,
    uint16_t* d_out_fp16,
    int N,
    int D,
    hipStream_t stream)
{
    const size_t tot = static_cast<size_t>(N) * D;
    if (tot == 0) return;
    const int blocks = static_cast<int>((tot + 255) / 256);
    add_bias_bf16_to_fp16_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        d_in, d_bias, reinterpret_cast<__half*>(d_out_fp16), tot, D);
}

}  // namespace qwen4::vision_kernels
