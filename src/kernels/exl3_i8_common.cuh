// Shared device helpers for the EXL3 mul1 -> int8 WMMA prefill paths (gfx1201).
#pragma once

#include <cstdint>
#include "kernels/exl3_codebook.cuh"

namespace qwen4 {
namespace i8w {

using i2v = int __attribute__((ext_vector_type(2)));
using i8v = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_barrier() {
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

__device__ __forceinline__ i8v mma_i8(i2v a, i2v b, i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// EXL3 mul1 decode of two 16-bit trellis windows -> two int8 packed in the low 16 bits.
// mul1 values are f16bits(0x6400 + bytesum(p)) * k_inv + k_bias, i.e. affine in the
// byte sum s in [0, 1020]; the int8 quantization round(v * 127/3.453125) is matched
// to +-1 by (s * 1018 - 520636) >> 12.
__device__ __forceinline__ uint32_t mul1_i8_pair(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = (w0 & 0xffffu) * 0x83DCD12Du;
    const uint32_t x1 = (w1 & 0xffffu) * 0x83DCD12Du;
    const int s0 = static_cast<int>(__builtin_amdgcn_sad_u8(x0, 0u, 0u));
    const int s1 = static_cast<int>(__builtin_amdgcn_sad_u8(x1, 0u, 0u));
    const int q0 = (s0 * 1018 - 520636) >> 12;
    const int q1 = (s1 * 1018 - 520636) >> 12;
    return (static_cast<uint32_t>(q0) & 0xffu) | ((static_cast<uint32_t>(q1) & 0xffu) << 8);
}

// Decode one 16x16 EXL3 trellis tile (mul1) directly to 4 packed int8 pairs.
// Lane mapping identical to decode_trellis_raw: p00 = rows (r0, r0+1) at col c0,
// p01 = rows (r0+8, r0+9) at c0, p10 / p11 at col c0+8 (r = K, c = N within tile).
template <int BITS>
__device__ __forceinline__ void decode_trellis_i8(const TrellisRaw<BITS>& raw, int lane_id,
                                                  uint16_t& p00, uint16_t& p01,
                                                  uint16_t& p10, uint16_t& p11) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (BITS == 2) {
        const uint32_t u0 = __shfl(raw.u1, (lane_id - 2) & 31, 32);
        const uint32_t s = static_cast<uint32_t>(((~(lane_id << 3)) & 8) << 1);
        const uint32_t v = rshift_pair(u0, raw.u1, s);
        w7 = v; w6 = v >> 2; w5 = v >> 4; w4 = v >> 6;
        w3 = v >> 8; w2 = v >> 10; w1 = v >> 12; w0 = v >> 14;
    } else if constexpr (BITS == kExl3Bpw2_5) {
        const uint32_t lid = static_cast<uint32_t>(lane_id);
        const uint32_t s7 = (12u - 20u * lid) & 31u;
        const uint32_t t7 = rshift_pair(raw.u0, raw.u1, s7);
        const uint32_t t3 = rshift64_u32(raw.u0, raw.u1, s7 + 10u);
        w7 = t7; w6 = t7 >> 3; w5 = t7 >> 5; w4 = t7 >> 8;
        w3 = t3; w2 = t3 >> 3; w1 = t3 >> 5; w0 = t3 >> 8;
    } else if constexpr (BITS == 3) {
        const int b2 = (lane_id * 8 + 257) * 3 + 21;
        const uint32_t s2 = static_cast<uint32_t>((-b2) & 31);
        const uint32_t t7 = rshift_pair(raw.u0, raw.u1, s2);
        const uint32_t t3 = rshift64_u32(raw.u0, raw.u1, s2 + 12u);
        w7 = t7; w6 = t7 >> 3; w5 = t7 >> 6; w4 = t7 >> 9;
        w3 = t3; w2 = t3 >> 3; w1 = t3 >> 6; w0 = t3 >> 9;
    } else if constexpr (BITS == 4) {
        const uint32_t u0 = __shfl(raw.u1, (lane_id - 1) & 31, 32);
        const uint32_t b = raw.u1;
        const uint32_t s = rshift_pair(u0, b, 20u);
        w7 = b; w6 = b >> 4; w5 = b >> 8; w4 = b >> 12; w3 = b >> 16;
        w2 = s; w1 = s >> 4; w0 = s >> 8;
    } else if constexpr (BITS == 5) {
        const uint32_t sh = static_cast<uint32_t>((24 - (lane_id << 3)) & 31);
        const uint32_t lo = rshift_pair(raw.u1, raw.u2, sh);
        const uint32_t mid = rshift_pair(raw.u0, raw.u1, sh);
        const uint32_t m0 = rshift_pair(mid, lo, 20u);
        w7 = lo; w6 = lo >> 5; w5 = lo >> 10; w4 = lo >> 15;
        w3 = m0; w2 = m0 >> 5; w1 = m0 >> 10; w0 = m0 >> 15;
    } else if constexpr (BITS == 6) {
        const uint32_t sh = static_cast<uint32_t>(((lane_id & 1) ^ 1) << 4);
        const uint32_t lo = rshift_pair(raw.u1, raw.u2, sh);
        const uint32_t mid = rshift_pair(raw.u0, raw.u1, sh);
        const uint32_t m0 = rshift_pair(mid, lo, 18u);
        w7 = lo; w6 = lo >> 6; w5 = lo >> 12; w4 = m0;
        w3 = m0 >> 6; w2 = m0 >> 12; w1 = mid >> 4; w0 = mid >> 10;
    } else {
        const uint32_t u0 = __shfl(raw.u2, (lane_id - 1) & 31, 32);
        const uint32_t u1 = raw.u1;
        const uint32_t u2 = raw.u2;
        w7 = u2; w6 = u2 >> 8; w5 = u2 >> 16; w4 = rshift_pair(u1, u2, 24u);
        w3 = u1; w2 = u1 >> 8; w1 = u1 >> 16; w0 = rshift_pair(u0, u1, 24u);
    }
    p00 = static_cast<uint16_t>(mul1_i8_pair(w0, w1));
    p01 = static_cast<uint16_t>(mul1_i8_pair(w2, w3));
    p10 = static_cast<uint16_t>(mul1_i8_pair(w4, w5));
    p11 = static_cast<uint16_t>(mul1_i8_pair(w6, w7));
}

}  // namespace i8w
}  // namespace qwen4
