#include "kernels/deltanet.hpp"
#include "core/hip_utils.hpp"

#include <cmath>

namespace qwen4 {

namespace {

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dn_fdot2_h2(__half2 a, __half2 b, float acc) {
    fp16x2_t va = *reinterpret_cast<const fp16x2_t*>(&a);
    fp16x2_t vb = *reinterpret_cast<const fp16x2_t*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__global__ __launch_bounds__(256)
void deltanet_conv1d_silu_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    __half* __restrict__ qkv_out,
    int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    __half* st = conv_state + static_cast<size_t>(c) * 3;
    const __half* w = conv_w + static_cast<size_t>(c) * 4;

    const float s0 = __half2float(st[0]);
    const float s1 = __half2float(st[1]);
    const float s2 = __half2float(st[2]);
    const float x  = __half2float(qkv_in[c]);

    // Shift ring buffer
    st[0] = st[1];
    st[1] = st[2];
    st[2] = qkv_in[c];

    float acc = s0 * __half2float(w[0]) +
                s1 * __half2float(w[1]) +
                s2 * __half2float(w[2]) +
                x  * __half2float(w[3]);

    qkv_out[c] = __float2half_rn(silu_f(acc));
}

// One 128-thread workgroup (4 Wave32s) per value head (32 heads total).
// Thread i in [0..127] owns row i of S[hv, i, 0..127] (32 float4 loads/stores).
// Single pass over the 2 MiB FP32 state: reads S once, updates in-place, emits normed+gated out.
__global__ __launch_bounds__(128)
void deltanet_recurrent_decode_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    const __half* __restrict__ z,
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ norm_w,
    float* __restrict__ state,
    __half* __restrict__ out,
    int num_k_heads,
    int num_v_heads,
    float rms_eps,
    bool output_gate_sigmoid)
{
    const int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    const int hk = (hv * num_k_heads) / num_v_heads;  // 2:1 GQA key-head mapping
    const int tid = threadIdx.x;                       // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_warp[4];

    // Load & L2-normalize q[hk] and k[hk]
    const float q_raw = __half2float(q[hk * 128 + tid]);
    const float k_raw = __half2float(k[hk * 128 + tid]);

    float q_sq = warp_sum(q_raw * q_raw);
    float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) s_warp[warp] = q_sq;
    __syncthreads();
    float q_norm = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) + 1e-6f) * 0.08838834764831845f;
    __syncthreads();
    if (lane == 0) s_warp[warp] = k_sq;
    __syncthreads();
    float k_norm = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) + 1e-6f);

    s_q[tid] = q_raw * q_norm;
    s_k[tid] = k_raw * k_norm;
    __syncthreads();

    // Compute scalar decay alpha and delta learning rate beta for head hv
    const float g = -expf(A_log[hv]) * softplus_f(__half2float(a[hv]) + dt_bias[hv]);
    const float alpha = expf(g);
    const float beta = 1.0f / (1.0f + expf(-__half2float(b[hv])));
    const float vi = __half2float(v[hv * 128 + tid]);

    float4* s_row = reinterpret_cast<float4*>(state + (static_cast<size_t>(hv) * 128 + tid) * 128);
    const float4* k4 = reinterpret_cast<const float4*>(s_k);
    const float4* q4 = reinterpret_cast<const float4*>(s_q);

    // Pass 1: load row into registers (32 float4 = 128 floats -> fits in 128 VGPRs) and dot with k
    float4 r[32];
    float pred = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        r[j] = s_row[j];
        const float4 kj = k4[j];
        pred = fmaf(r[j].x, kj.x, pred);
        pred = fmaf(r[j].y, kj.y, pred);
        pred = fmaf(r[j].z, kj.z, pred);
        pred = fmaf(r[j].w, kj.w, pred);
    }

    const float delta = beta * (vi - alpha * pred);

    // Update S_new = alpha * S + delta * k^T, store back once, and dot with q in registers
    float o_val = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float4 kj = k4[j];
        const float4 qj = q4[j];
        r[j].x = fmaf(alpha, r[j].x, delta * kj.x);
        r[j].y = fmaf(alpha, r[j].y, delta * kj.y);
        r[j].z = fmaf(alpha, r[j].z, delta * kj.z);
        r[j].w = fmaf(alpha, r[j].w, delta * kj.w);
        s_row[j] = r[j];

        o_val = fmaf(r[j].x, qj.x, o_val);
        o_val = fmaf(r[j].y, qj.y, o_val);
        o_val = fmaf(r[j].z, qj.z, o_val);
        o_val = fmaf(r[j].w, qj.w, o_val);
    }

    // Fused per-head RMSNorm + sigmoid/SiLU(z) output gate
    float o_sq = warp_sum(o_val * o_val);
    if (lane == 0) s_warp[warp] = o_sq;
    __syncthreads();
    const float inv_rms = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) / 128.0f + rms_eps);
    const float zv = __half2float(z[hv * 128 + tid]);
    const float z_gate = output_gate_sigmoid ? sigmoid_f(zv) : silu_f(zv);
    const float gated = o_val * inv_rms * __half2float(norm_w[tid]) * z_gate;
    out[hv * 128 + tid] = __float2half_rn(gated);
}

__global__ __launch_bounds__(256)
void deltanet_conv1d_silu_batch_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    __half* __restrict__ qkv_out,
    int M,
    int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    __half* st = conv_state + static_cast<size_t>(c) * 3;
    const __half* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = __half2float(w[0]);
    const float w1 = __half2float(w[1]);
    const float w2 = __half2float(w[2]);
    const float w3 = __half2float(w[3]);

    float s0 = __half2float(st[0]);
    float s1 = __half2float(st[1]);
    float s2 = __half2float(st[2]);

    for (int m = 0; m < M; ++m) {
        float x = __half2float(qkv_in[static_cast<size_t>(m) * conv_dim + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[static_cast<size_t>(m) * conv_dim + c] = __float2half_rn(silu_f(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    st[0] = __float2half_rn(s0);
    st[1] = __float2half_rn(s1);
    st[2] = __float2half_rn(s2);
}

// Fused DeltaNet a/b projection:
//   a_out[m, hv] = dot(x_norm[m], in_proj_a_w[hv])
//   b_out[m, hv] = dot(x_norm[m], in_proj_b_w[hv])
// Grid: num_v_heads (32) blocks (1 per WGP on RX 9070 XT)
// Block: 64 threads = 2 Wave32s (warp 0 -> a, warp 1 -> b; 64 Wave32s total = 1 per CU!)
// Reads each weight row ONCE across all M tokens using 16B uint4 loads + RDNA 4 v_dot2_f32_f16.
template <int TM>
__global__ __launch_bounds__(64)
void deltanet_proj_ab_fixed_m_kernel(
    const __half* __restrict__ x_norm,
    const __half* __restrict__ in_proj_a_w,
    const __half* __restrict__ in_proj_b_w,
    __half* __restrict__ a_out,
    __half* __restrict__ b_out,
    int K,
    int num_v_heads)
{
    const int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    const int warp = threadIdx.x >> 5;  // 0 -> a, 1 -> b
    const int lane = threadIdx.x & 31;

    const __half* w_row = ((warp == 0) ? in_proj_a_w : in_proj_b_w) + static_cast<size_t>(hv) * K;
    __half* out_ptr = (warp == 0) ? a_out : b_out;

    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if ((K & 7) == 0) {
        // Fast path: 8 halfs (16B uint4) per lane -> 256 halfs per Wave32 step
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x_norm + static_cast<size_t>(m) * K + k);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                acc[m] = dn_fdot2_h2(x2[0], w2[0], acc[m]);
                acc[m] = dn_fdot2_h2(x2[1], w2[1], acc[m]);
                acc[m] = dn_fdot2_h2(x2[2], w2[2], acc[m]);
                acc[m] = dn_fdot2_h2(x2[3], w2[3], acc[m]);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wf = __half2float(w_row[k]);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                acc[m] = fmaf(__half2float(x_norm[static_cast<size_t>(m) * K + k]), wf, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = warp_sum(acc[m]);
        if (lane == 0) {
            out_ptr[static_cast<size_t>(m) * num_v_heads + hv] = __float2half_rn(acc[m]);
        }
    }
}

__global__ __launch_bounds__(64)
void deltanet_proj_ab_general_m_kernel(
    const __half* __restrict__ x_norm,
    const __half* __restrict__ in_proj_a_w,
    const __half* __restrict__ in_proj_b_w,
    __half* __restrict__ a_out,
    __half* __restrict__ b_out,
    int M,
    int K,
    int num_v_heads)
{
    const int hv = blockIdx.x;
    const int m = blockIdx.y;
    if (hv >= num_v_heads || m >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const __half* w_row = ((warp == 0) ? in_proj_a_w : in_proj_b_w) + static_cast<size_t>(hv) * K;
    const __half* x_row = x_norm + static_cast<size_t>(m) * K;
    __half* out_ptr = (warp == 0) ? a_out : b_out;

    float acc = 0.0f;
    if ((K & 7) == 0) {
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            acc = dn_fdot2_h2(x2[0], w2[0], acc);
            acc = dn_fdot2_h2(x2[1], w2[1], acc);
            acc = dn_fdot2_h2(x2[2], w2[2], acc);
            acc = dn_fdot2_h2(x2[3], w2[3], acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__half2float(x_row[k]), __half2float(w_row[k]), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out_ptr[static_cast<size_t>(m) * num_v_heads + hv] = __float2half_rn(acc);
    }
}

// Single-pass M-token (M in 1..4) FP32 DeltaNet: loads S ONCE, updates M times in registers, stores ONCE!
__global__ __launch_bounds__(128)
void deltanet_recurrent_decode_batch_kernel(
    const __half* __restrict__ qkv_conv,  // [M, 8192]
    const __half* __restrict__ z,         // [M, 4096]
    const __half* __restrict__ a,         // [M, num_v_heads]
    const __half* __restrict__ b,         // [M, num_v_heads]
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ norm_w,
    float* __restrict__ state,
    __half* __restrict__ out,             // [M, 4096]
    int M,
    int num_k_heads,
    int num_v_heads,
    float rms_eps,
    bool output_gate_sigmoid)
{
    const int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    const int hk = (hv * num_k_heads) / num_v_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_warp_q[4];
    __shared__ float s_warp_k[4];

    const float neg_exp_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];
    const float nw = __half2float(norm_w[tid]);

    // Load 128-float state row ONCE into registers!
    float4* s_row = reinterpret_cast<float4*>(state + (static_cast<size_t>(hv) * 128 + tid) * 128);
    float4 r[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) r[j] = s_row[j];

    const float4* k4 = reinterpret_cast<const float4*>(s_k);
    const float4* q4 = reinterpret_cast<const float4*>(s_q);

    for (int m = 0; m < M; ++m) {
        const size_t ab_idx = static_cast<size_t>(m) * num_v_heads + hv;
        const float g = neg_exp_A * softplus_f(__half2float(a[ab_idx]) + dt_b);
        const float alpha = expf(g);
        const float beta = 1.0f / (1.0f + expf(-__half2float(b[ab_idx])));

        const __half* qkv_m = qkv_conv + static_cast<size_t>(m) * 8192;
        const float q_raw = __half2float(qkv_m[hk * 128 + tid]);
        const float k_raw = __half2float(qkv_m[2048 + hk * 128 + tid]);
        const float vi    = __half2float(qkv_m[4096 + hv * 128 + tid]);

        float q_sq = warp_sum(q_raw * q_raw);
        float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            s_warp_q[warp] = q_sq;
            s_warp_k[warp] = k_sq;
        }
        __syncthreads();
        float q_norm = rsqrtf((s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3]) + 1e-6f) * 0.08838834764831845f;
        float k_norm = rsqrtf((s_warp_k[0] + s_warp_k[1] + s_warp_k[2] + s_warp_k[3]) + 1e-6f);

        s_q[tid] = q_raw * q_norm;
        s_k[tid] = k_raw * k_norm;
        __syncthreads();

        float pred = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float4 kj = k4[j];
            pred = fmaf(r[j].x, kj.x, pred);
            pred = fmaf(r[j].y, kj.y, pred);
            pred = fmaf(r[j].z, kj.z, pred);
            pred = fmaf(r[j].w, kj.w, pred);
        }
        const float delta = beta * (vi - alpha * pred);

        float o_val = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float4 kj = k4[j];
            const float4 qj = q4[j];
            r[j].x = fmaf(alpha, r[j].x, delta * kj.x);
            r[j].y = fmaf(alpha, r[j].y, delta * kj.y);
            r[j].z = fmaf(alpha, r[j].z, delta * kj.z);
            r[j].w = fmaf(alpha, r[j].w, delta * kj.w);
            o_val = fmaf(r[j].x, qj.x, o_val);
            o_val = fmaf(r[j].y, qj.y, o_val);
            o_val = fmaf(r[j].z, qj.z, o_val);
            o_val = fmaf(r[j].w, qj.w, o_val);
        }

        float o_sq = warp_sum(o_val * o_val);
        if (lane == 0) s_warp_q[warp] = o_sq;
        __syncthreads();
        const float inv_rms = rsqrtf((s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3]) / 128.0f + rms_eps);
        const float zv = __half2float(z[static_cast<size_t>(m) * 4096 + hv * 128 + tid]);
        const float z_gate = output_gate_sigmoid ? sigmoid_f(zv) : silu_f(zv);
        out[static_cast<size_t>(m) * 4096 + hv * 128 + tid] =
            __float2half_rn(o_val * inv_rms * nw * z_gate);
        __syncthreads();
    }

    // Store updated state row ONCE back to GDDR6!
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_row[j] = r[j];
}

// ============================================================================
// High-Occupancy Barrier-Free M-Token (M in 5..256+) DeltaNet Prefill Pipeline:
//   Stage 1: Parallel Q/K L2-norm + alpha/beta prep across all (hk, m) [16 x M blocks]
//   Stage 2: 256-block Wave32-Tiled Recurrence (16 VGPRs/thread for S, 0 barriers, 0 LDS!)
//   Stage 3: Parallel Output RMSNorm + Z-Gate across all (hv, m) [32 x M blocks]
// ============================================================================
__global__ __launch_bounds__(128)
void deltanet_prefill_prep_qkab_kernel(
    const __half* __restrict__ qkv_conv,  // [M, 8192]
    const __half* __restrict__ a,         // [M, num_v_heads]
    const __half* __restrict__ b,         // [M, num_v_heads]
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_norm_out,       // [M, num_k_heads, 128]
    float* __restrict__ k_norm_out,       // [M, num_k_heads, 128]
    float2* __restrict__ ab_out,          // [M, num_v_heads]
    int num_k_heads,
    int num_v_heads)
{
    const int hk = blockIdx.x;
    const int m  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_warp_q[4];
    __shared__ float s_warp_k[4];

    const __half* qkv_m = qkv_conv + static_cast<size_t>(m) * 8192;
    const float q_raw = __half2float(qkv_m[hk * 128 + tid]);
    const float k_raw = __half2float(qkv_m[2048 + hk * 128 + tid]);

    const float q_sq = warp_sum(q_raw * q_raw);
    const float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        s_warp_q[warp] = q_sq;
        s_warp_k[warp] = k_sq;
    }
    __syncthreads();

    const float q_scale = rsqrtf((s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3]) + 1e-6f) * 0.08838834764831845f;
    const float k_scale = rsqrtf((s_warp_k[0] + s_warp_k[1] + s_warp_k[2] + s_warp_k[3]) + 1e-6f);

    const size_t qk_off = (static_cast<size_t>(m) * num_k_heads + hk) * 128 + tid;
    q_norm_out[qk_off] = q_raw * q_scale;
    k_norm_out[qk_off] = k_raw * k_scale;

    if (hk == 0) {
        for (int hv = tid; hv < num_v_heads; hv += 128) {
            const size_t ab_idx = static_cast<size_t>(m) * num_v_heads + hv;
            const float g = -expf(A_log[hv]) * softplus_f(__half2float(a[ab_idx]) + dt_bias[hv]);
            const float alpha = expf(g);
            const float beta  = 1.0f / (1.0f + expf(-__half2float(b[ab_idx])));
            ab_out[ab_idx] = make_float2(alpha, beta);
        }
    }
}

__global__ __launch_bounds__(128)
void deltanet_prefill_recurrent_tile16_kernel(
    const __half* __restrict__ qkv_conv,  // [M, 8192]
    const float* __restrict__ q_norm_in,  // [M, num_k_heads, 128]
    const float* __restrict__ k_norm_in,  // [M, num_k_heads, 128]
    const float2* __restrict__ ab_in,     // [M, num_v_heads]
    float* __restrict__ state,            // [num_v_heads, 128, 128]
    float* __restrict__ o_raw_out,        // [M, num_v_heads, 128]
    int M,
    int num_k_heads,
    int num_v_heads)
{
    const int hv       = blockIdx.x;
    const int row_tile = blockIdx.y;      // 0..7 (16 rows per block)
    const int tid      = threadIdx.x;     // 0..127
    const int hk       = (hv * num_k_heads) / num_v_heads;
    const int row      = row_tile * 16 + (tid >> 3);  // 0..127
    const int col_grp  = tid & 7;                     // 0..7 (16 cols = 4 float4s per lane)

    float4* s_ptr = reinterpret_cast<float4*>(state + (static_cast<size_t>(hv) * 128 + row) * 128) + col_grp * 4;
    float4 r0 = s_ptr[0];
    float4 r1 = s_ptr[1];
    float4 r2 = s_ptr[2];
    float4 r3 = s_ptr[3];

    for (int m = 0; m < M; ++m) {
        const float2 ab = ab_in[static_cast<size_t>(m) * num_v_heads + hv];
        const float alpha = ab.x;
        const float beta  = ab.y;
        const float vi    = __half2float(qkv_conv[static_cast<size_t>(m) * 8192 + 4096 + hv * 128 + row]);

        const size_t qk_base = (static_cast<size_t>(m) * num_k_heads + hk) * 128;
        const float4* k4 = reinterpret_cast<const float4*>(k_norm_in + qk_base) + col_grp * 4;
        const float4* q4 = reinterpret_cast<const float4*>(q_norm_in + qk_base) + col_grp * 4;
        const float4 k0 = k4[0], k1 = k4[1], k2 = k4[2], k3 = k4[3];
        const float4 q0 = q4[0], q1 = q4[1], q2 = q4[2], q3 = q4[3];

        float pred = 0.0f;
        pred = fmaf(r0.x, k0.x, pred); pred = fmaf(r0.y, k0.y, pred);
        pred = fmaf(r0.z, k0.z, pred); pred = fmaf(r0.w, k0.w, pred);
        pred = fmaf(r1.x, k1.x, pred); pred = fmaf(r1.y, k1.y, pred);
        pred = fmaf(r1.z, k1.z, pred); pred = fmaf(r1.w, k1.w, pred);
        pred = fmaf(r2.x, k2.x, pred); pred = fmaf(r2.y, k2.y, pred);
        pred = fmaf(r2.z, k2.z, pred); pred = fmaf(r2.w, k2.w, pred);
        pred = fmaf(r3.x, k3.x, pred); pred = fmaf(r3.y, k3.y, pred);
        pred = fmaf(r3.z, k3.z, pred); pred = fmaf(r3.w, k3.w, pred);
        pred += __shfl_xor(pred, 1, 32);
        pred += __shfl_xor(pred, 2, 32);
        pred += __shfl_xor(pred, 4, 32);

        const float delta = beta * (vi - alpha * pred);

        r0.x = fmaf(alpha, r0.x, delta * k0.x); r0.y = fmaf(alpha, r0.y, delta * k0.y);
        r0.z = fmaf(alpha, r0.z, delta * k0.z); r0.w = fmaf(alpha, r0.w, delta * k0.w);
        r1.x = fmaf(alpha, r1.x, delta * k1.x); r1.y = fmaf(alpha, r1.y, delta * k1.y);
        r1.z = fmaf(alpha, r1.z, delta * k1.z); r1.w = fmaf(alpha, r1.w, delta * k1.w);
        r2.x = fmaf(alpha, r2.x, delta * k2.x); r2.y = fmaf(alpha, r2.y, delta * k2.y);
        r2.z = fmaf(alpha, r2.z, delta * k2.z); r2.w = fmaf(alpha, r2.w, delta * k2.w);
        r3.x = fmaf(alpha, r3.x, delta * k3.x); r3.y = fmaf(alpha, r3.y, delta * k3.y);
        r3.z = fmaf(alpha, r3.z, delta * k3.z); r3.w = fmaf(alpha, r3.w, delta * k3.w);

        float o_val = 0.0f;
        o_val = fmaf(r0.x, q0.x, o_val); o_val = fmaf(r0.y, q0.y, o_val);
        o_val = fmaf(r0.z, q0.z, o_val); o_val = fmaf(r0.w, q0.w, o_val);
        o_val = fmaf(r1.x, q1.x, o_val); o_val = fmaf(r1.y, q1.y, o_val);
        o_val = fmaf(r1.z, q1.z, o_val); o_val = fmaf(r1.w, q1.w, o_val);
        o_val = fmaf(r2.x, q2.x, o_val); o_val = fmaf(r2.y, q2.y, o_val);
        o_val = fmaf(r2.z, q2.z, o_val); o_val = fmaf(r2.w, q2.w, o_val);
        o_val = fmaf(r3.x, q3.x, o_val); o_val = fmaf(r3.y, q3.y, o_val);
        o_val = fmaf(r3.z, q3.z, o_val); o_val = fmaf(r3.w, q3.w, o_val);
        o_val += __shfl_xor(o_val, 1, 32);
        o_val += __shfl_xor(o_val, 2, 32);
        o_val += __shfl_xor(o_val, 4, 32);

        if (col_grp == 0) {
            o_raw_out[(static_cast<size_t>(m) * num_v_heads + hv) * 128 + row] = o_val;
        }
    }

    s_ptr[0] = r0;
    s_ptr[1] = r1;
    s_ptr[2] = r2;
    s_ptr[3] = r3;
}

__global__ __launch_bounds__(128)
void deltanet_prefill_out_norm_gate_kernel(
    const float* __restrict__ o_raw_in,   // [M, num_v_heads, 128]
    const __half* __restrict__ z,         // [M, 4096]
    const __half* __restrict__ norm_w,    // [128]
    __half* __restrict__ out,             // [M, 4096]
    int num_v_heads,
    float rms_eps,
    bool output_gate_sigmoid)
{
    const int hv   = blockIdx.x;
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_warp[4];
    const float o_val = o_raw_in[(static_cast<size_t>(m) * num_v_heads + hv) * 128 + tid];
    const float o_sq  = warp_sum(o_val * o_val);
    if (lane == 0) s_warp[warp] = o_sq;
    __syncthreads();

    const float inv_rms = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) / 128.0f + rms_eps);
    const float nw      = __half2float(norm_w[tid]);
    const float zv      = __half2float(z[static_cast<size_t>(m) * 4096 + hv * 128 + tid]);
    const float z_gate  = output_gate_sigmoid ? sigmoid_f(zv) : silu_f(zv);
    out[static_cast<size_t>(m) * 4096 + hv * 128 + tid] =
        __float2half_rn(o_val * inv_rms * nw * z_gate);
}

}  // namespace

void deltanet_proj_ab_fp16(
    const __half* d_x_norm,
    const __half* d_in_proj_a_w,
    const __half* d_in_proj_b_w,
    __half* d_a_out,
    __half* d_b_out,
    int M,
    int K,
    int num_v_heads,
    hipStream_t stream)
{
    if (M <= 0 || K <= 0 || num_v_heads <= 0) return;
    dim3 block(64);
    if (M == 1) {
        deltanet_proj_ab_fixed_m_kernel<1><<<dim3(num_v_heads), block, 0, stream>>>(
            d_x_norm, d_in_proj_a_w, d_in_proj_b_w, d_a_out, d_b_out, K, num_v_heads);
    } else if (M == 2) {
        deltanet_proj_ab_fixed_m_kernel<2><<<dim3(num_v_heads), block, 0, stream>>>(
            d_x_norm, d_in_proj_a_w, d_in_proj_b_w, d_a_out, d_b_out, K, num_v_heads);
    } else if (M == 3) {
        deltanet_proj_ab_fixed_m_kernel<3><<<dim3(num_v_heads), block, 0, stream>>>(
            d_x_norm, d_in_proj_a_w, d_in_proj_b_w, d_a_out, d_b_out, K, num_v_heads);
    } else if (M == 4) {
        deltanet_proj_ab_fixed_m_kernel<4><<<dim3(num_v_heads), block, 0, stream>>>(
            d_x_norm, d_in_proj_a_w, d_in_proj_b_w, d_a_out, d_b_out, K, num_v_heads);
    } else {
        deltanet_proj_ab_general_m_kernel<<<dim3(num_v_heads, M), block, 0, stream>>>(
            d_x_norm, d_in_proj_a_w, d_in_proj_b_w, d_a_out, d_b_out, M, K, num_v_heads);
    }
    HIP_CHECK(hipGetLastError());
}

void deltanet_conv1d_silu_batch(
    const __half* d_qkv_in,
    const __half* d_conv_weight,
    __half* d_conv_state,
    __half* d_qkv_out,
    int M,
    int conv_dim,
    hipStream_t stream)
{
    dim3 block(256);
    dim3 grid((conv_dim + 255) / 256);
    deltanet_conv1d_silu_batch_kernel<<<grid, block, 0, stream>>>(
        d_qkv_in, d_conv_weight, d_conv_state, d_qkv_out, M, conv_dim);
    HIP_CHECK(hipGetLastError());
}

void deltanet_recurrent_decode_batch(
    const __half* d_qkv_conv,
    const __half* d_z,
    const __half* d_a,
    const __half* d_b,
    const float* d_A_log,
    const float* d_dt_bias,
    const __half* d_norm_w,
    float* d_state,
    __half* d_out,
    int M,
    const DeltaNetConfig& cfg,
    hipStream_t stream,
    float* d_qk_norm_scratch,
    float* d_o_scratch,
    float* d_ab_scratch)
{
    if (M <= 0) return;
    if (M > 4 && cfg.head_dim == 128 &&
        d_qk_norm_scratch != nullptr && d_o_scratch != nullptr && d_ab_scratch != nullptr) {
        float* d_q_norm = d_qk_norm_scratch;
        float* d_k_norm = d_qk_norm_scratch + static_cast<size_t>(M) * cfg.num_k_heads * 128;
        float2* d_ab    = reinterpret_cast<float2*>(d_ab_scratch);

        deltanet_prefill_prep_qkab_kernel<<<dim3(cfg.num_k_heads, M), dim3(128), 0, stream>>>(
            d_qkv_conv, d_a, d_b, d_A_log, d_dt_bias,
            d_q_norm, d_k_norm, d_ab, cfg.num_k_heads, cfg.num_v_heads);

        deltanet_prefill_recurrent_tile16_kernel<<<dim3(cfg.num_v_heads, 8), dim3(128), 0, stream>>>(
            d_qkv_conv, d_q_norm, d_k_norm, d_ab,
            d_state, d_o_scratch, M, cfg.num_k_heads, cfg.num_v_heads);

        deltanet_prefill_out_norm_gate_kernel<<<dim3(cfg.num_v_heads, M), dim3(128), 0, stream>>>(
            d_o_scratch, d_z, d_norm_w, d_out,
            cfg.num_v_heads, cfg.rms_eps, cfg.output_gate_sigmoid);
        HIP_CHECK(hipGetLastError());
        return;
    }

    deltanet_recurrent_decode_batch_kernel<<<dim3(cfg.num_v_heads), dim3(128), 0, stream>>>(
        d_qkv_conv, d_z, d_a, d_b, d_A_log, d_dt_bias, d_norm_w,
        d_state, d_out, M, cfg.num_k_heads, cfg.num_v_heads, cfg.rms_eps, cfg.output_gate_sigmoid);
    HIP_CHECK(hipGetLastError());
}

void deltanet_conv1d_silu_step(
    const __half* d_qkv_in,
    const __half* d_conv_weight,
    __half* d_conv_state,
    __half* d_qkv_out,
    int conv_dim,
    hipStream_t stream)
{
    dim3 block(256);
    dim3 grid((conv_dim + 255) / 256);
    deltanet_conv1d_silu_kernel<<<grid, block, 0, stream>>>(
        d_qkv_in, d_conv_weight, d_conv_state, d_qkv_out, conv_dim);
    HIP_CHECK(hipGetLastError());
}

void deltanet_recurrent_decode_step(
    const __half* d_q,
    const __half* d_k,
    const __half* d_v,
    const __half* d_z,
    const __half* d_a,
    const __half* d_b,
    const float* d_A_log,
    const float* d_dt_bias,
    const __half* d_norm_w,
    float* d_state,
    __half* d_out,
    const DeltaNetConfig& cfg,
    hipStream_t stream)
{
    deltanet_recurrent_decode_kernel<<<dim3(cfg.num_v_heads), dim3(128), 0, stream>>>(
        d_q, d_k, d_v, d_z, d_a, d_b, d_A_log, d_dt_bias, d_norm_w,
        d_state, d_out, cfg.num_k_heads, cfg.num_v_heads, cfg.rms_eps, cfg.output_gate_sigmoid);
    HIP_CHECK(hipGetLastError());
}


}  // namespace qwen4
