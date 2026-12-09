#pragma once

#include <cstdint>
#include <cmath>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif

namespace qwen4 {

// ============================================================================
// Host Reference: IEEE-754 binary16 conversion + bit-exact EXL3 mcg decoder
// ============================================================================

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (exp < -14) {
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = mant & (round_bit - 1);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    uint32_t round_bit = 0x1000u;
    uint32_t sticky = mant & 0x0FFFu;
    uint32_t res = mant >> 13;
    if ((mant & round_bit) && (sticky || (res & 1u))) {
        ++res;
        if (res == 0x400u) {
            res = 0;
            h_exp += 0x400u;
        }
    }
    return static_cast<uint16_t>(sign | h_exp | res);
}

// Bit-exact EXL3 mcg codebook (cb == 1) on CPU.
inline uint16_t decode_mcg_u16_host(uint32_t w) {
    uint32_t x = (w & 0xffffu) * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    float lo = fp16_bits_to_f32(static_cast<uint16_t>(x & 0xffffu));
    float hi = fp16_bits_to_f32(static_cast<uint16_t>(x >> 16));
    return f32_to_fp16_bits(lo + hi);
}

// Bit-exact EXL3 trellis bit extraction for any bits in [1..8] and t_offset in [0..255].
inline uint32_t extract_trellis_window_host(const uint32_t* tile_u32, int bits, int t_offset) {
    const int words = bits * 8;
    const int b0 = t_offset * bits + bits - 16 + 256 * bits;
    const int b1 = b0 + 16;
    const int i0 = b0 / 32;
    const int i1 = (b1 - 1) / 32;
    const int s0 = (i1 + 1) * 32 - b1;
    const uint32_t a = tile_u32[i0 % words];
    const uint32_t b = tile_u32[i1 % words];
    const uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    return static_cast<uint32_t>((merged >> (s0 & 31)) & 0xffffu);
}

// Reconstruct a single 16x16 EXL3 tile (row-major [16, 16] fp16 bits) on CPU.
inline void reconstruct_tile_mcg_host(const uint16_t* tile_u16, int bits, uint16_t out_tile[16][16]) {
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tile_u16);
    for (int lane = 0; lane < 32; ++lane) {
        const int r0 = (lane & 3) << 1;
        const int c0 = lane >> 2;
        const int base = lane << 3;

        uint16_t v[8];
        for (int j = 0; j < 8; ++j) {
            uint32_t w = extract_trellis_window_host(tile_u32, bits, base + j);
            v[j] = decode_mcg_u16_host(w);
        }
        out_tile[r0 + 0][c0 + 0] = v[0];
        out_tile[r0 + 1][c0 + 0] = v[1];
        out_tile[r0 + 8][c0 + 0] = v[2];
        out_tile[r0 + 9][c0 + 0] = v[3];
        out_tile[r0 + 0][c0 + 8] = v[4];
        out_tile[r0 + 1][c0 + 8] = v[5];
        out_tile[r0 + 8][c0 + 8] = v[6];
        out_tile[r0 + 9][c0 + 8] = v[7];
    }
}

// ============================================================================
// Device (RDNA 4 / gfx1201 Wave32) Fast EXL3 mcg Decoder + Trellis Extractor
// ============================================================================
#if defined(__HIPCC__)

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));

// RDNA 4 (gfx1201) native 1-cycle v_dot2_f32_f16: acc + a.x*b.x + a.y*b.y
__device__ __forceinline__ float fdot2_h2(__half2 a, __half2 b, float acc) {
    fp16x2_t va = *reinterpret_cast<const fp16x2_t*>(&a);
    fp16x2_t vb = *reinterpret_cast<const fp16x2_t*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

__device__ __forceinline__ uint32_t rshift_pair(uint32_t hi, uint32_t lo, uint32_t shift) {
    // RDNA 4 single-cycle v_alignbit_b32: (((uint64_t)hi << 32) | lo) >> (shift & 31)
    return __builtin_amdgcn_alignbit(hi, lo, shift);
}

__device__ __forceinline__ uint32_t rshift64_u32(uint32_t hi, uint32_t lo, uint32_t shift) {
    uint64_t merged = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(merged >> shift);
}

// Decode two 16-bit mcg trellis states into a packed __half2 (2x v_perm_b32 + v_pk_add_f16).
__device__ __forceinline__ __half2 decode_mcg_2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xffffu) * 0xCBAC1FEDu;
    uint32_t x1 = (w1 & 0xffffu) * 0xCBAC1FEDu;
    x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
    x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
    const uint32_t lo_u32 = __builtin_amdgcn_perm(x1, x0, 0x05040100u);
    const uint32_t hi_u32 = __builtin_amdgcn_perm(x1, x0, 0x07060302u);
    const __half2 lo = *reinterpret_cast<const __half2*>(&lo_u32);
    const __half2 hi = *reinterpret_cast<const __half2*>(&hi_u32);
    return __hadd2(lo, hi);
}

// Raw loaded trellis words per Wave32 lane for software-pipelined prefetching.
template <int BITS>
struct TrellisRaw {
    uint32_t u0;
    uint32_t u1;
};

template <>
struct TrellisRaw<2> {
    uint32_t u1;
};

template <>
struct TrellisRaw<4> {
    uint32_t u1;
};

template <>
struct TrellisRaw<6> {
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
};

template <>
struct TrellisRaw<8> {
    uint32_t u1;
    uint32_t u2;
};

// Direct L1D-coalesced trellis fetch per Wave32 tile.
// For BITS in {2,4,8}, issues only the minimal non-overlapping load per lane so software
// pipelining stays 100% non-blocking; neighbor word u0 is fetched via wave shuffle in decode_trellis_raw.
template <int BITS>
__device__ __forceinline__ TrellisRaw<BITS> load_trellis_raw(
    const uint32_t* __restrict__ ptr,
    int lane_id)
{
    const uint32_t lid = static_cast<uint32_t>(lane_id);
    TrellisRaw<BITS> raw;
    if constexpr (BITS == 2) {
        // 16 uint32 words (64 bytes): 1 load/lane; neighbor u0 comes from lane (lid-2)&31 during decode.
        raw.u1 = ptr[lid >> 1];
    } else if constexpr (BITS == 3) {
        // 24 uint32 words (96 bytes). 8 weights span 37 bits -> 2 words.
        const uint32_t b0 = (lid * 8u + 257u) * 3u - 16u;
        const uint32_t b2 = b0 + 37u;
        const uint32_t i0_raw = b0 >> 5;
        const uint32_t i2_raw = (b2 - 1u) >> 5;
        const uint32_t i0 = i0_raw >= 24u ? i0_raw - 24u : i0_raw;
        const uint32_t i2 = i2_raw >= 24u ? i2_raw - 24u : i2_raw;
        raw.u0 = ptr[i0];
        raw.u1 = ptr[i2];
    } else if constexpr (BITS == 4) {
        // 32 uint32 words (128 bytes): 1 aligned load/lane; neighbor u0 comes from lane (lid-1)&31 during decode.
        raw.u1 = ptr[lid];
    } else if constexpr (BITS == 6) {
        // 48 uint32 words (192 bytes): lane 2k -> (47/3k-1, 3k, 3k+1), lane 2k+1 -> (3k, 3k+1, 3k+2).
        // Keep 3 separate aligned 32-bit loads (avoiding unaligned 64-bit cacheline-split penalty).
        const uint32_t i1 = (lid >> 1) * 3u + (lid & 1u);
        const uint32_t i2 = (i1 == 47u) ? 0u : (i1 + 1u);
        const uint32_t i0 = (i1 == 0u) ? 47u : (i1 - 1u);
        raw.u0 = ptr[i0];
        raw.u1 = ptr[i1];
        raw.u2 = ptr[i2];
    } else if constexpr (BITS == 8) {
        // 64 uint32 words (256 bytes = 1 full cacheline): 1 aligned global_load_b64; u0 comes from lane (lid-1)&31 during decode.
        const uint2 pair = *reinterpret_cast<const uint2*>(ptr + (lid << 1));
        raw.u1 = pair.x;
        raw.u2 = pair.y;
    }
    return raw;
}

// Decode previously loaded raw trellis words into 8 weights (4 __half2 pairs) per lane.
template <int BITS>
__device__ __forceinline__ void decode_trellis_raw(
    const TrellisRaw<BITS>& raw,
    int lane_id,
    __half2& f00, __half2& f01,
    __half2& f10, __half2& f11)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;

    if constexpr (BITS == 2) {
        const uint32_t u0 = __shfl(raw.u1, (lane_id - 2) & 31, 32);
        const uint32_t s = static_cast<uint32_t>(((~(lane_id << 3)) & 8) << 1);
        const uint32_t v = rshift_pair(u0, raw.u1, s);
        w7 = v;
        w6 = v >> 2;
        w5 = v >> 4;
        w4 = v >> 6;
        w3 = v >> 8;
        w2 = v >> 10;
        w1 = v >> 12;
        w0 = v >> 14;
    } else if constexpr (BITS == 3) {
        const int b2 = (lane_id * 8 + 257) * 3 + 21;
        const uint32_t s2 = static_cast<uint32_t>((-b2) & 31);
        const uint32_t t7 = rshift_pair(raw.u0, raw.u1, s2);
        const uint32_t t3 = rshift64_u32(raw.u0, raw.u1, s2 + 12u);
        w7 = t7;
        w6 = t7 >> 3;
        w5 = t7 >> 6;
        w4 = t7 >> 9;
        w3 = t3;
        w2 = t3 >> 3;
        w1 = t3 >> 6;
        w0 = t3 >> 9;
    } else if constexpr (BITS == 4) {
        const uint32_t u0 = __shfl(raw.u1, (lane_id - 1) & 31, 32);
        const uint32_t b = raw.u1;
        const uint32_t s = rshift_pair(u0, b, 20u);
        w7 = b;
        w6 = b >> 4;
        w5 = b >> 8;
        w4 = b >> 12;
        w3 = b >> 16;
        w2 = s;
        w1 = s >> 4;
        w0 = s >> 8;
    } else if constexpr (BITS == 6) {
        const uint32_t sh = static_cast<uint32_t>(((lane_id & 1) ^ 1) << 4);
        const uint32_t lo  = rshift_pair(raw.u1, raw.u2, sh);
        const uint32_t mid = rshift_pair(raw.u0, raw.u1, sh);
        const uint32_t m0  = rshift_pair(mid, lo, 18u);
        w7 = lo;
        w6 = lo >> 6;
        w5 = lo >> 12;
        w4 = m0;
        w3 = m0 >> 6;
        w2 = m0 >> 12;
        w1 = mid >> 4;
        w0 = mid >> 10;
    } else if constexpr (BITS == 8) {
        const uint32_t u0 = __shfl(raw.u2, (lane_id - 1) & 31, 32);
        const uint32_t u1 = raw.u1;
        const uint32_t u2 = raw.u2;
        w7 = u2;
        w6 = u2 >> 8;
        w5 = u2 >> 16;
        w4 = rshift_pair(u1, u2, 24u);
        w3 = u1;
        w2 = u1 >> 8;
        w1 = u1 >> 16;
        w0 = rshift_pair(u0, u1, 24u);
    }

    f00 = decode_mcg_2(w0, w1);
    f01 = decode_mcg_2(w2, w3);
    f10 = decode_mcg_2(w4, w5);
    f11 = decode_mcg_2(w6, w7);
}

// Extract and decode 8 weights (4 __half2 pairs) for one Wave32 lane from a 16x16 tile.
// Output mapping for lane_id in [0..31], r0 = (lane_id & 3) * 2, c0 = lane_id >> 2:
//   f00 = (w[r0+0, c0],   w[r0+1, c0])
//   f01 = (w[r0+8, c0],   w[r0+9, c0])
//   f10 = (w[r0+0, c0+8], w[r0+1, c0+8])
//   f11 = (w[r0+8, c0+8], w[r0+9, c0+8])
template <int BITS>
__device__ __forceinline__ void dq8_mcg_tile(
    const uint32_t* __restrict__ ptr,
    int lane_id,
    __half2& f00, __half2& f01,
    __half2& f10, __half2& f11)
{
    const TrellisRaw<BITS> raw = load_trellis_raw<BITS>(ptr, lane_id);
    decode_trellis_raw<BITS>(raw, lane_id, f00, f01, f10, f11);
}

#endif  // __HIPCC__

}  // namespace qwen4
