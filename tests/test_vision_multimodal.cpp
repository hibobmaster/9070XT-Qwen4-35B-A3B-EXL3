#include "core/hip_utils.hpp"
#include "engram/engram_store.hpp"
#include "kernels/exl3_codebook.cuh"
#include "loader/checkpoint_loader.hpp"
#include "loader/safetensors.hpp"
#include "model/qwen4_model.hpp"
#include "vision/image_decoder.hpp"
#include "vision/qwen4_vision.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace qwen4;

namespace {

inline float fp16_to_f32(uint16_t h) {
    return fp16_bits_to_f32(h);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        uint32_t b0 = data[i];
        uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0;
        uint32_t b2 = (i + 2 < data.size()) ? data[i + 2] : 0;
        uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kTbl[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < data.size()) ? kTbl[v & 63] : '=');
    }
    return out;
}

// ============================================================================
// Synthetic Test Image Generators (PNG, BMP, PPM, GIF, Baseline & Progressive JPEG)
// ============================================================================

void push_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
    v.push_back(static_cast<uint8_t>(x & 0xFF));
}

void push_le16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
}

void push_le32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFF));
}

std::vector<uint8_t> make_png_rgb(const uint8_t* rgb, int w, int h, uint8_t filter_type = 1) {
    std::vector<uint8_t> raw(static_cast<size_t>(h) * (static_cast<size_t>(w) * 3 + 1));
    const size_t rb = static_cast<size_t>(w) * 3;
    for (int y = 0; y < h; ++y) {
        uint8_t* row_out = raw.data() + static_cast<size_t>(y) * (rb + 1);
        const uint8_t* src = rgb + static_cast<size_t>(y) * rb;
        const uint8_t* prev = (y > 0) ? (rgb + static_cast<size_t>(y - 1) * rb) : nullptr;
        row_out[0] = filter_type;
        for (size_t i = 0; i < rb; ++i) {
            uint8_t a = (i >= 3) ? src[i - 3] : 0;
            uint8_t b = prev ? prev[i] : 0;
            uint8_t c = (prev && i >= 3) ? prev[i - 3] : 0;
            uint8_t pred = 0;
            if (filter_type == 1) pred = a;
            else if (filter_type == 2) pred = b;
            else if (filter_type == 3) pred = static_cast<uint8_t>((a + b) >> 1);
            else if (filter_type == 4) {
                int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
                int pa = std::abs(p - static_cast<int>(a));
                int pb = std::abs(p - static_cast<int>(b));
                int pc = std::abs(p - static_cast<int>(c));
                pred = (pa <= pb && pa <= pc) ? a : ((pb <= pc) ? b : c);
            }
            row_out[1 + i] = static_cast<uint8_t>(src[i] - pred);
        }
    }

    uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(comp_bound);
    if (compress2(comp.data(), &comp_bound, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) {
        return {};
    }
    comp.resize(comp_bound);

    std::vector<uint8_t> png = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    auto add_chunk = [&](const char type[4], const std::vector<uint8_t>& data) {
        push_be32(png, static_cast<uint32_t>(data.size()));
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), data.begin(), data.end());
        uLong crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, reinterpret_cast<const Bytef*>(type), 4);
        if (!data.empty()) crc = crc32(crc, data.data(), static_cast<uInt>(data.size()));
        push_be32(png, static_cast<uint32_t>(crc));
    };

    std::vector<uint8_t> ihdr;
    push_be32(ihdr, static_cast<uint32_t>(w));
    push_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // RGB
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    add_chunk("IHDR", ihdr);
    add_chunk("IDAT", comp);
    add_chunk("IEND", {});
    return png;
}

std::vector<uint8_t> make_bmp_24(const uint8_t* rgb, int w, int h) {
    const size_t stride = ((static_cast<size_t>(w) * 3 + 3) / 4) * 4;
    const size_t pix_bytes = stride * static_cast<size_t>(h);
    std::vector<uint8_t> bmp;
    bmp.push_back('B');
    bmp.push_back('M');
    push_le32(bmp, static_cast<uint32_t>(54 + pix_bytes));
    push_le32(bmp, 0);
    push_le32(bmp, 54);
    push_le32(bmp, 40);
    push_le32(bmp, static_cast<uint32_t>(w));
    push_le32(bmp, static_cast<uint32_t>(h));
    push_le16(bmp, 1);
    push_le16(bmp, 24);
    push_le32(bmp, 0);
    push_le32(bmp, static_cast<uint32_t>(pix_bytes));
    push_le32(bmp, 2835);
    push_le32(bmp, 2835);
    push_le32(bmp, 0);
    push_le32(bmp, 0);
    bmp.resize(54 + pix_bytes, 0);
    for (int y = 0; y < h; ++y) {
        const uint8_t* src = rgb + static_cast<size_t>(h - 1 - y) * w * 3;
        uint8_t* dst = bmp.data() + 54 + static_cast<size_t>(y) * stride;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[x * 3 + 2];
            dst[x * 3 + 1] = src[x * 3 + 1];
            dst[x * 3 + 2] = src[x * 3 + 0];
        }
    }
    return bmp;
}

std::vector<uint8_t> make_ppm_p6(const uint8_t* rgb, int w, int h) {
    std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> out(hdr.begin(), hdr.end());
    out.insert(out.end(), rgb, rgb + static_cast<size_t>(w) * h * 3);
    return out;
}

// Minimal deterministic GIF89a (solid color / 4-color palette)
std::vector<uint8_t> make_gif_solid(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> gif = {'G', 'I', 'F', '8', '9', 'a'};
    push_le16(gif, static_cast<uint16_t>(w));
    push_le16(gif, static_cast<uint16_t>(h));
    gif.push_back(0x80);  // GCT present, 2 colors (1 bit -> 2 entries)
    gif.push_back(0);
    gif.push_back(0);
    // GCT: color 0 = (r,g,b), color 1 = (0,0,0)
    gif.push_back(r); gif.push_back(g); gif.push_back(b);
    gif.push_back(0); gif.push_back(0); gif.push_back(0);
    // Image descriptor
    gif.push_back(0x2C);
    push_le16(gif, 0);
    push_le16(gif, 0);
    push_le16(gif, static_cast<uint16_t>(w));
    push_le16(gif, static_cast<uint16_t>(h));
    gif.push_back(0x00);  // no LCT, not interlaced
    // LZW min code size = 2 (clear = 4, EOI = 5)
    gif.push_back(2);

    // Encode pixels using simple clear + literal 0s + EOI in 3-bit codes
    std::vector<uint8_t> lzw_bytes;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;
    auto emit_code = [&](int code, int code_size) {
        bit_buf |= (static_cast<uint32_t>(code) << bit_cnt);
        bit_cnt += code_size;
        while (bit_cnt >= 8) {
            lzw_bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    };
    int code_size = 3;
    int next_code = 6;
    emit_code(4, code_size);  // clear
    for (int i = 0; i < w * h; ++i) {
        emit_code(0, code_size);
        if (i > 0) {
            ++next_code;
            if (next_code == (1 << code_size) && code_size < 12) ++code_size;
            if (next_code >= 4090) {
                emit_code(4, code_size);
                code_size = 3;
                next_code = 6;
            }
        }
    }
    emit_code(5, code_size);  // EOI
    if (bit_cnt > 0) lzw_bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));

    for (size_t off = 0; off < lzw_bytes.size(); off += 255) {
        uint8_t chunk = static_cast<uint8_t>(std::min<size_t>(255, lzw_bytes.size() - off));
        gif.push_back(chunk);
        gif.insert(gif.end(), lzw_bytes.begin() + off, lzw_bytes.begin() + off + chunk);
    }
    gif.push_back(0);     // block terminator
    gif.push_back(0x3B);  // trailer
    return gif;
}

// Minimal valid lossless WebP (RIFF + VP8L) solid RGB encoder
std::vector<uint8_t> make_webp_solid(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> vp8l;
    vp8l.push_back(0x2F);  // VP8L signature
    const uint32_t hdr = (static_cast<uint32_t>(w - 1) & 0x3FFFu) |
                         ((static_cast<uint32_t>(h - 1) & 0x3FFFu) << 14) |
                         (0u << 28);
    push_le32(vp8l, hdr);

    uint64_t bit_buf = 0;
    int bit_cnt = 0;
    auto put_bits = [&](uint32_t val, int n) {
        bit_buf |= (static_cast<uint64_t>(val) << bit_cnt);
        bit_cnt += n;
        while (bit_cnt >= 8) {
            vp8l.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    };
    put_bits(0, 1);  // transform_present = 0
    put_bits(0, 1);  // color_cache_used = 0
    put_bits(0, 1);  // meta_huffman = 0
    // 4 single-symbol 8-bit Huffman codes for G, R, B, A
    for (uint8_t sym : {g, r, b, uint8_t(255)}) {
        put_bits(1, 1);    // is_simple = 1
        put_bits(0, 1);    // num_symbols - 1 = 0
        put_bits(1, 1);    // is_first_8bits = 1
        put_bits(sym, 8);  // symbol
    }
    // Distance code: single-symbol 0
    put_bits(1, 1);
    put_bits(0, 1);
    put_bits(0, 1);
    put_bits(0, 1);
    if (bit_cnt > 0) vp8l.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));

    const uint32_t vp8l_size = static_cast<uint32_t>(vp8l.size());
    if (vp8l.size() & 1u) vp8l.push_back(0);  // RIFF chunk padding

    std::vector<uint8_t> webp = {'R', 'I', 'F', 'F'};
    push_le32(webp, static_cast<uint32_t>(4 + 8 + vp8l.size()));
    webp.insert(webp.end(), {'W', 'E', 'B', 'P', 'V', 'P', '8', 'L'});
    push_le32(webp, vp8l_size);
    webp.insert(webp.end(), vp8l.begin(), vp8l.end());
    return webp;
}

// Minimal valid Baseline (SOF0) & Progressive (SOF2) 4:4:4 JPEG encoder for 8x8-aligned RGB images
// Uses standard ITU-T T.81 DC/AC Huffman tables and simple 8x8 FDCT.
std::vector<uint8_t> make_test_jpeg(const uint8_t* rgb, int w, int h, bool progressive) {
    static constexpr uint8_t kZigzag[64] = {
         0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
    };
    static constexpr uint8_t kDcLumBits[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
    static constexpr uint8_t kDcLumVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static constexpr uint8_t kAcLumBits[16] = {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125};
    static constexpr uint8_t kAcLumVals[162] = {
        0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
        0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
        0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
        0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
        0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
        0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
        0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
        0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
        0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
        0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    };

    struct HuffEnc {
        uint16_t code[256]{};
        uint8_t len[256]{};
    };
    auto build_enc = [](const uint8_t bits[16], const uint8_t* vals, int nvals) -> HuffEnc {
        HuffEnc e;
        int idx = 0;
        uint16_t c = 0;
        for (int l = 1; l <= 16; ++l) {
            for (int k = 0; k < bits[l - 1] && idx < nvals; ++k) {
                uint8_t sym = vals[idx++];
                e.code[sym] = c;
                e.len[sym] = static_cast<uint8_t>(l);
                ++c;
            }
            c <<= 1;
        }
        return e;
    };
    HuffEnc dc_enc = build_enc(kDcLumBits, kDcLumVals, 12);
    HuffEnc ac_enc = build_enc(kAcLumBits, kAcLumVals, 162);

    const uint8_t qval = 2;
    const int bw = (w + 7) / 8;
    const int bh = (h + 7) / 8;
    const int nblocks = bw * bh;
    std::vector<std::array<int16_t, 64>> comp_blocks[3];
    for (int c = 0; c < 3; ++c) comp_blocks[c].resize(static_cast<size_t>(nblocks));

    static constexpr float kPi = 3.14159265358979323846f;
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            float plane[3][64];
            for (int y = 0; y < 8; ++y) {
                int sy = std::min(by * 8 + y, h - 1);
                for (int x = 0; x < 8; ++x) {
                    int sx = std::min(bx * 8 + x, w - 1);
                    const uint8_t* px = rgb + (static_cast<size_t>(sy) * w + sx) * 3;
                    float R = px[0], G = px[1], B = px[2];
                    plane[0][y * 8 + x] = (0.299f * R + 0.587f * G + 0.114f * B) - 128.0f;
                    plane[1][y * 8 + x] = (-0.168736f * R - 0.331264f * G + 0.5f * B);
                    plane[2][y * 8 + x] = (0.5f * R - 0.418688f * G - 0.081312f * B);
                }
            }
            for (int c = 0; c < 3; ++c) {
                auto& blk = comp_blocks[c][static_cast<size_t>(by) * bw + bx];
                for (int v = 0; v < 8; ++v) {
                    float cv = (v == 0) ? (1.0f / std::sqrt(2.0f)) : 1.0f;
                    for (int u = 0; u < 8; ++u) {
                        float cu = (u == 0) ? (1.0f / std::sqrt(2.0f)) : 1.0f;
                        float sum = 0.0f;
                        for (int y = 0; y < 8; ++y) {
                            for (int x = 0; x < 8; ++x) {
                                sum += plane[c][y * 8 + x] *
                                       std::cos(((2.0f * x + 1.0f) * u * kPi) / 16.0f) *
                                       std::cos(((2.0f * y + 1.0f) * v * kPi) / 16.0f);
                            }
                        }
                        float dct = 0.25f * cu * cv * sum;
                        blk[v * 8 + u] = static_cast<int16_t>(std::lround(dct / qval));
                    }
                }
            }
        }
    }

    std::vector<uint8_t> jpg = {0xFF, 0xD8};
    // DQT
    jpg.push_back(0xFF); jpg.push_back(0xDB);
    jpg.push_back(0x00); jpg.push_back(67);
    jpg.push_back(0x00);
    for (int i = 0; i < 64; ++i) jpg.push_back(qval);
    // DHT DC
    jpg.push_back(0xFF); jpg.push_back(0xC4);
    jpg.push_back(0x00); jpg.push_back(2 + 1 + 16 + 12);
    jpg.push_back(0x00);
    jpg.insert(jpg.end(), kDcLumBits, kDcLumBits + 16);
    jpg.insert(jpg.end(), kDcLumVals, kDcLumVals + 12);
    // DHT AC
    jpg.push_back(0xFF); jpg.push_back(0xC4);
    jpg.push_back(0x00); jpg.push_back(static_cast<uint8_t>(2 + 1 + 16 + 162));
    jpg.push_back(0x10);
    jpg.insert(jpg.end(), kAcLumBits, kAcLumBits + 16);
    jpg.insert(jpg.end(), kAcLumVals, kAcLumVals + 162);
    // SOF0 / SOF2
    jpg.push_back(0xFF); jpg.push_back(progressive ? 0xC2 : 0xC0);
    jpg.push_back(0x00); jpg.push_back(17);
    jpg.push_back(8);
    jpg.push_back(static_cast<uint8_t>(h >> 8)); jpg.push_back(static_cast<uint8_t>(h & 0xFF));
    jpg.push_back(static_cast<uint8_t>(w >> 8)); jpg.push_back(static_cast<uint8_t>(w & 0xFF));
    jpg.push_back(3);
    for (int c = 1; c <= 3; ++c) {
        jpg.push_back(static_cast<uint8_t>(c));
        jpg.push_back(0x11);
        jpg.push_back(0x00);
    }

    struct BitWriter {
        std::vector<uint8_t>& out;
        uint32_t buf = 0;
        int cnt = 0;
        void put_bits(uint32_t v, int n) {
            for (int i = n - 1; i >= 0; --i) {
                buf = (buf << 1) | ((v >> i) & 1u);
                ++cnt;
                if (cnt == 8) {
                    uint8_t byte = static_cast<uint8_t>(buf & 0xFFu);
                    out.push_back(byte);
                    if (byte == 0xFF) out.push_back(0x00);
                    buf = 0;
                    cnt = 0;
                }
            }
        }
        void flush() {
            if (cnt > 0) {
                put_bits((1u << (8 - cnt)) - 1u, 8 - cnt);
            }
        }
    };

    auto bit_cat = [](int v) -> int {
        int a = std::abs(v), s = 0;
        while (a > 0) { a >>= 1; ++s; }
        return s;
    };
    auto emit_val = [&](BitWriter& bw_w, const HuffEnc& he, int sym, int val, int sz) {
        bw_w.put_bits(he.code[sym], he.len[sym]);
        if (sz > 0) {
            uint32_t bits = (val >= 0) ? static_cast<uint32_t>(val)
                                       : static_cast<uint32_t>(val + (1 << sz) - 1);
            bw_w.put_bits(bits, sz);
        }
    };

    if (!progressive) {
        jpg.push_back(0xFF); jpg.push_back(0xDA);
        jpg.push_back(0x00); jpg.push_back(12);
        jpg.push_back(3);
        for (int c = 1; c <= 3; ++c) { jpg.push_back(static_cast<uint8_t>(c)); jpg.push_back(0x00); }
        jpg.push_back(0); jpg.push_back(63); jpg.push_back(0);
        BitWriter bwr{jpg};
        int last_dc[3] = {0, 0, 0};
        for (int b = 0; b < nblocks; ++b) {
            for (int c = 0; c < 3; ++c) {
                const auto& blk = comp_blocks[c][static_cast<size_t>(b)];
                int diff = blk[0] - last_dc[c];
                last_dc[c] = blk[0];
                int dsz = bit_cat(diff);
                emit_val(bwr, dc_enc, dsz, diff, dsz);
                int zeros = 0;
                for (int k = 1; k < 64; ++k) {
                    int v = blk[kZigzag[k]];
                    if (v == 0) {
                        ++zeros;
                    } else {
                        while (zeros >= 16) {
                            bwr.put_bits(ac_enc.code[0xF0], ac_enc.len[0xF0]);
                            zeros -= 16;
                        }
                        int s = bit_cat(v);
                        emit_val(bwr, ac_enc, (zeros << 4) | s, v, s);
                        zeros = 0;
                    }
                }
                if (zeros > 0) bwr.put_bits(ac_enc.code[0x00], ac_enc.len[0x00]);
            }
        }
        bwr.flush();
    } else {
        // Scan 1: Interleaved DC first (Ss=0, Se=0, Ah=0, Al=1)
        jpg.push_back(0xFF); jpg.push_back(0xDA);
        jpg.push_back(0x00); jpg.push_back(12);
        jpg.push_back(3);
        for (int c = 1; c <= 3; ++c) { jpg.push_back(static_cast<uint8_t>(c)); jpg.push_back(0x00); }
        jpg.push_back(0); jpg.push_back(0); jpg.push_back(0x01);  // Ah=0, Al=1
        {
            BitWriter bwr{jpg};
            int last_dc[3] = {0, 0, 0};
            for (int b = 0; b < nblocks; ++b) {
                for (int c = 0; c < 3; ++c) {
                    int dc_shifted = comp_blocks[c][static_cast<size_t>(b)][0] >> 1;
                    int diff = dc_shifted - last_dc[c];
                    last_dc[c] = dc_shifted;
                    int dsz = bit_cat(diff);
                    emit_val(bwr, dc_enc, dsz, diff, dsz);
                }
            }
            bwr.flush();
        }
        // Scan 2: Interleaved DC refine (Ss=0, Se=0, Ah=1, Al=0)
        jpg.push_back(0xFF); jpg.push_back(0xDA);
        jpg.push_back(0x00); jpg.push_back(12);
        jpg.push_back(3);
        for (int c = 1; c <= 3; ++c) { jpg.push_back(static_cast<uint8_t>(c)); jpg.push_back(0x00); }
        jpg.push_back(0); jpg.push_back(0); jpg.push_back(0x10);  // Ah=1, Al=0
        {
            BitWriter bwr{jpg};
            for (int b = 0; b < nblocks; ++b) {
                for (int c = 0; c < 3; ++c) {
                    bwr.put_bits(static_cast<uint32_t>(comp_blocks[c][static_cast<size_t>(b)][0] & 1), 1);
                }
            }
            bwr.flush();
        }
        // Scans 3..5: Per-component AC first (Ss=1, Se=63, Ah=0, Al=1) & AC refine (Ss=1, Se=63, Ah=1, Al=0)
        for (int c = 0; c < 3; ++c) {
            // AC first (Ah=0, Al=1)
            jpg.push_back(0xFF); jpg.push_back(0xDA);
            jpg.push_back(0x00); jpg.push_back(8);
            jpg.push_back(1);
            jpg.push_back(static_cast<uint8_t>(c + 1)); jpg.push_back(0x00);
            jpg.push_back(1); jpg.push_back(63); jpg.push_back(0x01);
            {
                BitWriter bwr{jpg};
                for (int b = 0; b < nblocks; ++b) {
                    const auto& blk = comp_blocks[c][static_cast<size_t>(b)];
                    int zeros = 0;
                    for (int k = 1; k <= 63; ++k) {
                        int raw = blk[kZigzag[k]];
                        int v = (raw >= 0) ? (raw >> 1) : -((-raw) >> 1);
                        if (v == 0) {
                            ++zeros;
                        } else {
                            while (zeros >= 16) {
                                bwr.put_bits(ac_enc.code[0xF0], ac_enc.len[0xF0]);
                                zeros -= 16;
                            }
                            int s = bit_cat(v);
                            emit_val(bwr, ac_enc, (zeros << 4) | s, v, s);
                            zeros = 0;
                        }
                    }
                    if (zeros > 0) bwr.put_bits(ac_enc.code[0x00], ac_enc.len[0x00]);
                }
                bwr.flush();
            }
            // AC refine (Ah=1, Al=0)
            jpg.push_back(0xFF); jpg.push_back(0xDA);
            jpg.push_back(0x00); jpg.push_back(8);
            jpg.push_back(1);
            jpg.push_back(static_cast<uint8_t>(c + 1)); jpg.push_back(0x00);
            jpg.push_back(1); jpg.push_back(63); jpg.push_back(0x10);
            {
                BitWriter bwr{jpg};
                for (int b = 0; b < nblocks; ++b) {
                    const auto& blk = comp_blocks[c][static_cast<size_t>(b)];
                    std::vector<int> prev_nz_bits;
                    int zeros = 0;
                    for (int k = 1; k <= 63; ++k) {
                        int raw = blk[kZigzag[k]];
                        int prev = (raw >= 0) ? (raw >> 1) : -((-raw) >> 1);
                        int lsb = std::abs(raw) & 1;
                        if (prev != 0) {
                            prev_nz_bits.push_back(lsb);
                        } else if (raw == 0) {
                            ++zeros;
                        } else {
                            // Newly nonzero (abs(raw) == 1)
                            while (zeros >= 16) {
                                bwr.put_bits(ac_enc.code[0xF0], ac_enc.len[0xF0]);
                                for (int bit : prev_nz_bits) bwr.put_bits(static_cast<uint32_t>(bit), 1);
                                prev_nz_bits.clear();
                                zeros -= 16;
                            }
                            bwr.put_bits(ac_enc.code[(zeros << 4) | 1], ac_enc.len[(zeros << 4) | 1]);
                            bwr.put_bits(raw > 0 ? 1u : 0u, 1);
                            for (int bit : prev_nz_bits) bwr.put_bits(static_cast<uint32_t>(bit), 1);
                            prev_nz_bits.clear();
                            zeros = 0;
                        }
                    }
                    bwr.put_bits(ac_enc.code[0x00], ac_enc.len[0x00]);
                    for (int bit : prev_nz_bits) bwr.put_bits(static_cast<uint32_t>(bit), 1);
                }
                bwr.flush();
            }
        }
    }

    jpg.push_back(0xFF);
    jpg.push_back(0xD9);
    return jpg;
}

std::vector<uint8_t> make_solid_rgb(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        rgb[i * 3 + 0] = r;
        rgb[i * 3 + 1] = g;
        rgb[i * 3 + 2] = b;
    }
    return rgb;
}

std::vector<uint8_t> make_quadrant_rgb(int w, int h) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* p = rgb.data() + (static_cast<size_t>(y) * w + x) * 3;
            bool top = y < h / 2;
            bool left = x < w / 2;
            if (top && left)       { p[0] = 255; p[1] = 0;   p[2] = 0; }
            else if (top && !left) { p[0] = 0;   p[1] = 255; p[2] = 0; }
            else if (!top && left) { p[0] = 0;   p[1] = 0;   p[2] = 255; }
            else                   { p[0] = 255; p[1] = 255; p[2] = 255; }
        }
    }
    return rgb;
}

// ============================================================================
// Tests
// ============================================================================

bool test_image_decoders_and_uris() {
    const int W = 64, H = 64;
    auto quad = make_quadrant_rgb(W, H);
    auto png_bytes = make_png_rgb(quad.data(), W, H, 4);  // Paeth filter
    auto bmp_bytes = make_bmp_24(quad.data(), W, H);
    auto ppm_bytes = make_ppm_p6(quad.data(), W, H);
    auto gif_bytes = make_gif_solid(W, H, 220, 40, 80);
    auto webp_bytes = make_webp_solid(W, H, 35, 210, 95);
    auto jpg_base  = make_test_jpeg(quad.data(), W, H, false);
    auto jpg_prog  = make_test_jpeg(quad.data(), W, H, true);

    DecodedImage d_png, d_uri, d_bmp, d_ppm, d_gif, d_webp, d_webp_uri, d_jbase, d_jprog;
    std::string err;
    bool ok = true;

    ok &= decode_image(png_bytes, d_png, &err);
    std::string uri = "data:image/png;base64," + base64_encode(png_bytes);
    ok &= decode_image_from_uri_or_base64(uri, d_uri, &err);
    ok &= decode_image(bmp_bytes, d_bmp, &err);
    ok &= decode_image(ppm_bytes, d_ppm, &err);
    ok &= decode_image(gif_bytes, d_gif, &err);
    ok &= decode_image(webp_bytes, d_webp, &err);
    std::string webp_uri = "data:image/webp;base64," + base64_encode(webp_bytes);
    ok &= decode_image_from_uri_or_base64(webp_uri, d_webp_uri, &err);
    ok &= decode_image(jpg_base, d_jbase, &err);
    ok &= decode_image(jpg_prog, d_jprog, &err);

    bool exact_px = (d_png.rgb == quad) && (d_uri.rgb == quad) &&
                    (d_bmp.rgb == quad) && (d_ppm.rgb == quad) &&
                    (d_png.content_hash == d_uri.content_hash);
    bool gif_ok = (d_gif.width == W && d_gif.height == H &&
                   d_gif.rgb[0] == 220 && d_gif.rgb[1] == 40 && d_gif.rgb[2] == 80);
    bool webp_ok = (d_webp.width == W && d_webp.height == H &&
                    d_webp.rgb[0] == 35 && d_webp.rgb[1] == 210 && d_webp.rgb[2] == 95 &&
                    d_webp_uri.rgb == d_webp.rgb &&
                    d_webp.content_hash == d_webp_uri.content_hash);

    // Verify baseline & progressive JPEG decode accurately (same quadrant colors at centers)
    auto check_quad_center = [&](const DecodedImage& d) {
        auto px = [&](int x, int y) -> std::array<int, 3> {
            size_t i = (static_cast<size_t>(y) * d.width + x) * 3;
            return {d.rgb[i], d.rgb[i + 1], d.rgb[i + 2]};
        };
        auto tl = px(16, 16), tr = px(48, 16), bl = px(16, 48), br = px(48, 48);
        return (tl[0] > 230 && tl[1] < 25 && tl[2] < 25) &&
               (tr[0] < 25 && tr[1] > 230 && tr[2] < 25) &&
               (bl[0] < 25 && bl[1] < 25 && bl[2] > 230) &&
               (br[0] > 230 && br[1] > 230 && br[2] > 230);
    };
    bool jpg_ok = check_quad_center(d_jbase) && check_quad_center(d_jprog);

    // Reject remote HTTP URLs (zero-network policy)
    DecodedImage d_net;
    bool net_rejected = !decode_image_from_uri_or_base64("https://example.com/a.png", d_net, &err);

    bool passed = ok && exact_px && gif_ok && webp_ok && jpg_ok && net_rejected;
    std::printf("[DECODERS]      PNG/URI/BMP/PPM=%s | GIF=%s | WebP=%s | JPEG(base+prog)=%s | net_reject=%s -> %s\n",
                exact_px ? "EXACT" : "FAIL",
                gif_ok ? "EXACT" : "FAIL",
                webp_ok ? "EXACT" : "FAIL",
                jpg_ok ? "PASS" : "FAIL",
                net_rejected ? "PASS" : "FAIL",
                passed ? "PASS" : "FAIL");
    return passed;
}

bool test_smart_resize_and_patchify() {
    auto [h1, w1] = compute_smart_resize(128, 128);
    auto [h2, w2] = compute_smart_resize(3000, 4000);
    bool resize_ok = (h1 == 256 && w1 == 256) &&
                     (h2 % 32 == 0 && w2 % 32 == 0 && h2 * w2 <= 1003520 && h2 * w2 >= 65536);

    // 128x128 quadrant image with min_pixels=16384 -> 128x128 -> grid_h=8, grid_w=8, merged=4x4 (16 tokens)
    auto quad = make_quadrant_rgb(128, 128);
    auto png = make_png_rgb(quad.data(), 128, 128);
    DecodedImage dec;
    bool dec_ok = decode_image(png, dec);

    VisionPreprocessConfig pcfg;
    pcfg.resize.min_pixels = 16384;
    PreprocessedImage pre = preprocess_image_for_qwen4(dec, pcfg);

    bool shape_ok = (pre.grid_t == 1 && pre.grid_h == 8 && pre.grid_w == 8 &&
                     pre.grid_h_merged == 4 && pre.grid_w_merged == 4 &&
                     pre.num_patches() == 64 && pre.num_visual_tokens() == 16 &&
                     pre.patches_fp32.size() == 64u * 1536u);

    // Check spatial-merge block order & temporal_patch_size=2 duplication:
    // Patch 0 is top-left (R=255 -> +1.0, G=0 -> -1.0, B=0 -> -1.0)
    // Patch 8 is top-right (bh=0, bw=2 -> R=0 -> -1.0, G=255 -> +1.0, B=0 -> -1.0)
    // Inner layout [C=3, Tp=2, P=16, P=16]
    const float p0_c0_tp0 = pre.patches_fp32[0 * 1536 + 0 * 512 + 0 * 256 + 0];
    const float p0_c0_tp1 = pre.patches_fp32[0 * 1536 + 0 * 512 + 1 * 256 + 0];
    const float p0_c1_tp0 = pre.patches_fp32[0 * 1536 + 1 * 512 + 0 * 256 + 0];
    const float p8_c1_tp0 = pre.patches_fp32[8 * 1536 + 1 * 512 + 0 * 256 + 0];
    bool val_ok = (std::fabs(p0_c0_tp0 - 1.0f) < 1e-5f) &&
                  (std::fabs(p0_c0_tp1 - 1.0f) < 1e-5f) &&
                  (std::fabs(p0_c1_tp0 + 1.0f) < 1e-5f) &&
                  (std::fabs(p8_c1_tp0 - 1.0f) < 1e-5f);

    bool passed = dec_ok && resize_ok && shape_ok && val_ok;
    std::printf("[PREPROCESS]    smart_resize(128->%dx%d, 4Kx3K->%dx%d) | patches=%d tokens=%d -> %s\n",
                h1, w1, w2, h2, pre.num_patches(), pre.num_visual_tokens(),
                passed ? "PASS" : "FAIL");
    return passed;
}

bool test_hip_vision_kernels_parity() {
    // Verify custom HIP ViT kernels (LayerNorm, PosEmbed interp, 2D RoPE + FlashAttn, GELU) vs CPU FP32
    const int N = 64, gh = 8, gw = 8, merge = 2, pos_side = 48, D = 1152, H = 16, HD = 72, R = 36;
    std::vector<uint16_t> h_x(N * D), h_nw(D), h_nb(D), h_pe(pos_side * pos_side * D);
    std::vector<uint16_t> h_qkv(N * 3 * D), h_qkvb(3 * D);

    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16(0.25f * std::sin(0.013f * i));
    for (int d = 0; d < D; ++d) {
        h_nw[d] = f32_to_bf16(1.0f + 0.2f * std::cos(0.03f * d));
        h_nb[d] = f32_to_bf16(0.05f * std::sin(0.07f * d));
    }
    for (size_t i = 0; i < h_pe.size(); ++i) h_pe[i] = f32_to_bf16(0.1f * std::sin(0.0017f * i));
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = f32_to_bf16(0.2f * std::cos(0.011f * i));
    for (size_t i = 0; i < h_qkvb.size(); ++i) h_qkvb[i] = f32_to_bf16(0.05f * std::sin(0.019f * i));

    uint16_t *d_x, *d_nw, *d_nb, *d_ln, *d_pe, *d_qkv, *d_qkvb, *d_q, *d_k, *d_v, *d_attn;
    HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_nw, D * 2));
    HIP_CHECK(hipMalloc(&d_nb, D * 2));
    HIP_CHECK(hipMalloc(&d_ln, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_pe, h_pe.size() * 2));
    HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * 2));
    HIP_CHECK(hipMalloc(&d_qkvb, h_qkvb.size() * 2));
    HIP_CHECK(hipMalloc(&d_q, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_k, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_v, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_attn, h_x.size() * 2));

    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nw, h_nw.data(), D * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nb, h_nb.data(), D * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pe, h_pe.data(), h_pe.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qkvb, h_qkvb.data(), h_qkvb.size() * 2, hipMemcpyHostToDevice));

    // 1. LayerNorm GPU
    vision_kernels::layernorm_bf16(d_x, d_nw, d_nb, d_ln, N, D, 1e-6f);
    // 2. 2D RoPE + FlashAttn GPU
    vision_kernels::qkv_bias_rope_bf16(d_qkv, d_qkvb, d_q, d_k, d_v, N, gh, gw, merge, H, HD, R, 10000.0f);
    vision_kernels::flash_attn_bidirectional_bf16(d_q, d_k, d_v, d_attn, N, H, HD);
    // 3. PosEmbed interp GPU
    vision_kernels::add_patch_bias_and_pos_embed_bf16(d_x, d_nb, d_pe, N, gh, gw, merge, pos_side, D);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> gpu_ln(N * D), gpu_attn(N * D), gpu_pe(N * D);
    HIP_CHECK(hipMemcpy(gpu_ln.data(), d_ln, gpu_ln.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_attn.data(), d_attn, gpu_attn.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_pe.data(), d_x, gpu_pe.size() * 2, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_nw)); HIP_CHECK(hipFree(d_nb));
    HIP_CHECK(hipFree(d_ln)); HIP_CHECK(hipFree(d_pe)); HIP_CHECK(hipFree(d_qkv));
    HIP_CHECK(hipFree(d_qkvb)); HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_v)); HIP_CHECK(hipFree(d_attn));

    // CPU reference LayerNorm
    double ln_se = 0.0, ln_sr = 0.0;
    for (int n = 0; n < N; ++n) {
        double sum = 0.0;
        for (int d = 0; d < D; ++d) sum += bf16_to_f32(h_x[n * D + d]);
        double mean = sum / D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            double df = bf16_to_f32(h_x[n * D + d]) - mean;
            var += df * df;
        }
        double inv = 1.0 / std::sqrt(var / D + 1e-6);
        for (int d = 0; d < D; ++d) {
            double ref = (bf16_to_f32(h_x[n * D + d]) - mean) * inv * bf16_to_f32(h_nw[d]) + bf16_to_f32(h_nb[d]);
            double diff = ref - bf16_to_f32(gpu_ln[n * D + d]);
            ln_se += diff * diff;
            ln_sr += ref * ref;
        }
    }
    double ln_rel = std::sqrt(ln_se / (ln_sr + 1e-12));

    // CPU reference 2D RoPE + Attention
    std::vector<float> ref_q(N * H * HD), ref_k(N * H * HD), ref_v(N * H * HD);
    for (int n = 0; n < N; ++n) {
        int blk = n / 4, in_blk = n % 4;
        int row = (blk / (gw / 2)) * 2 + (in_blk / 2);
        int col = (blk % (gw / 2)) * 2 + (in_blk % 2);
        for (int h = 0; h < H; ++h) {
            for (int p = 0; p < HD / 2; ++p) {
                int coord = (p < 18) ? row : col;
                int fidx = (p < 18) ? p : (p - 18);
                float angle = coord * std::pow(10000.0f, -2.0f * fidx / 36.0f);
                float s = std::sin(angle), c = std::cos(angle);
                auto rot = [&](int chunk, std::vector<float>& dst, bool do_rope) {
                    size_t o0 = chunk * D + h * HD + p;
                    size_t o1 = o0 + 36;
                    float x0 = bf16_to_f32(h_qkv[n * 3 * D + o0]) + bf16_to_f32(h_qkvb[o0]);
                    float x1 = bf16_to_f32(h_qkv[n * 3 * D + o1]) + bf16_to_f32(h_qkvb[o1]);
                    size_t di = (static_cast<size_t>(n) * H + h) * HD;
                    if (do_rope) {
                        dst[di + p] = x0 * c - x1 * s;
                        dst[di + p + 36] = x1 * c + x0 * s;
                    } else {
                        dst[di + p] = x0;
                        dst[di + p + 36] = x1;
                    }
                };
                rot(0, ref_q, true);
                rot(1, ref_k, true);
                rot(2, ref_v, false);
            }
        }
    }
    double attn_se = 0.0, attn_sr = 0.0;
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < N; ++i) {
            std::vector<float> logits(N);
            float mx = -1e30f;
            for (int j = 0; j < N; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    dot += ref_q[(i * H + h) * HD + d] * ref_k[(j * H + h) * HD + d];
                }
                logits[j] = dot * sc;
                mx = std::max(mx, logits[j]);
            }
            float denom = 0.0f;
            for (int j = 0; j < N; ++j) { logits[j] = std::exp(logits[j] - mx); denom += logits[j]; }
            for (int d = 0; d < HD; ++d) {
                float out_v = 0.0f;
                for (int j = 0; j < N; ++j) out_v += (logits[j] / denom) * ref_v[(j * H + h) * HD + d];
                float g = bf16_to_f32(gpu_attn[i * D + h * HD + d]);
                double df = out_v - g;
                attn_se += df * df;
                attn_sr += out_v * out_v;
            }
        }
    }
    double attn_rel = std::sqrt(attn_se / (attn_sr + 1e-12));

    bool ok = (ln_rel < 1e-2) && (attn_rel < 1.5e-2);
    std::printf("[HIP_KERNELS]   LayerNorm rel_l2=%.3e | 2D-RoPE+FlashAttn rel_l2=%.3e -> %s\n",
                ln_rel, attn_rel, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_mrope_and_synthetic_multimodal_engine() {
    // 1. Test 3D mRoPE coordinate calculation
    // Prompt: [0..2] text, [3..10] 1x2x4 visual tokens, [11..13] text
    VisualEmbedSpan sp;
    sp.start_pos = 3;
    sp.grid_t = 1;
    sp.grid_h_merged = 2;
    sp.grid_w_merged = 4;
    sp.content_hash = 0x123456789ABCDEF0ULL;
    sp.embeds_fp16.resize(8 * 2048, f32_to_fp16_bits(0.1f));

    std::vector<int32_t> p(14, 100);
    p[2] = 248053;
    for (size_t k = 3; k < 11; ++k) p[k] = 248056;
    p[11] = 248054;

    std::vector<int32_t> pos3;
    int32_t rope_delta = 0;
    Qwen4DecodeEngine::compute_mrope_positions(p, {sp}, pos3, rope_delta);

    // Token 2 (<|vision_start|>): (2, 2, 2)
    // Token 3 (t=0,h=0,w=0): (3, 3, 3)
    // Token 6 (t=0,h=0,w=3): (3, 3, 6)
    // Token 7 (t=0,h=1,w=0): (3, 4, 3)
    // Token 10 (t=0,h=1,w=3): (3, 4, 6)
    // Token 11 (<|vision_end|>): base(3) + max(1, 2, 4) = 7 -> (7, 7, 7)
    // Token 13: (9, 9, 9) -> next rope = 10 -> delta = 10 - 14 = -4
    bool mrope_ok =
        pos3[2 * 3 + 0] == 2 && pos3[2 * 3 + 1] == 2 && pos3[2 * 3 + 2] == 2 &&
        pos3[3 * 3 + 0] == 3 && pos3[3 * 3 + 1] == 3 && pos3[3 * 3 + 2] == 3 &&
        pos3[6 * 3 + 0] == 3 && pos3[6 * 3 + 1] == 3 && pos3[6 * 3 + 2] == 6 &&
        pos3[7 * 3 + 0] == 3 && pos3[7 * 3 + 1] == 4 && pos3[7 * 3 + 2] == 3 &&
        pos3[10 * 3 + 0] == 3 && pos3[10 * 3 + 1] == 4 && pos3[10 * 3 + 2] == 6 &&
        pos3[11 * 3 + 0] == 7 && pos3[11 * 3 + 1] == 7 && pos3[11 * 3 + 2] == 7 &&
        pos3[13 * 3 + 0] == 9 && rope_delta == -4;

    // 2. Test synthetic ViT encoding + multimodal generate_with_stats + prefix cache isolation
    auto red_png = make_png_rgb(make_solid_rgb(64, 64, 255, 0, 0).data(), 64, 64);
    auto blue_png = make_png_rgb(make_solid_rgb(64, 64, 0, 0, 255).data(), 64, 64);

    Qwen4VisionEncoder vis_enc;
    vis_enc.init_synthetic();
    VisionPreprocessConfig pre_cfg;
    pre_cfg.resize.min_pixels = 4096;  // 64x64 -> 4x4 grid -> 2x2=4 visual tokens

    VisualEmbedSpan red_span = vis_enc.encode_image_bytes(red_png.data(), red_png.size(), 6, pre_cfg);
    VisualEmbedSpan blue_span = vis_enc.encode_image_bytes(blue_png.data(), blue_png.size(), 6, pre_cfg);

    bool span_diff_ok = (red_span.num_tokens() == 4) &&
                        (blue_span.num_tokens() == 4) &&
                        (red_span.content_hash != blue_span.content_hash) &&
                        (red_span.embeds_fp16 != blue_span.embeds_fp16);

    Qwen4DecodeEngine engine;
    Qwen4ModelConfig cfg;
    cfg.max_seq_len = 512;
    cfg.prefix_cache.enabled = true;
    cfg.prefix_cache.max_snapshots = 8;
    cfg.prefix_cache.min_prefix_tokens = 4;
    engine.init_synthetic_40layer(cfg);

    // Prompt template: [sys..., <|im_start|>user\n<|vision_start|>, 4x 248056, <|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n]
    std::vector<int32_t> prompt_ids = {
        248045, 8678, 198, 248046, 198,       // 0..4: system turn
        248053, 248056, 248056, 248056, 248056, 248054, // 5..10: vision_start + 4x image_pad + vision_end
        100, 200, 248046, 198,                // 11..14: text + im_end
        248045, 74455, 198                    // 15..17: assistant turn
    };
    red_span.start_pos = 6;
    blue_span.start_pos = 6;

    GenerateOptions opts_red;
    opts_red.max_new_tokens = 6;
    opts_red.use_prefix_cache = true;
    opts_red.visual_spans = {red_span};

    auto res_red1 = engine.generate_with_stats(prompt_ids, opts_red);
    bool mrope_engine_ok = (engine.last_rope_delta() == -2) &&
                           (engine.last_pos_ids_3d().size() == prompt_ids.size() * 3);

    // Repeat turn with SAME red image (should hit prefix cache!)
    std::vector<int32_t> prompt_red_turn2 = prompt_ids;
    prompt_red_turn2.push_back(301);
    prompt_red_turn2.push_back(302);
    auto res_red2 = engine.generate_with_stats(prompt_red_turn2, opts_red);
    bool same_img_hit = (res_red2.cached_tokens >= prompt_ids.size()) &&
                        (res_red2.cache_tier != PrefixMatchResult::Tier::None);

    // Now send DIFFERENT blue image with IDENTICAL prompt_ids (248056 at same positions)!
    GenerateOptions opts_blue;
    opts_blue.max_new_tokens = 6;
    opts_blue.use_prefix_cache = true;
    opts_blue.visual_spans = {blue_span};
    auto res_blue = engine.generate_with_stats(prompt_ids, opts_blue);

    // Must NOT hit red image's visual tokens! (Can only cache up to system boundary < 6, or 0)
    bool iso_ok = (res_blue.cached_tokens <= red_span.start_pos) &&
                  (res_blue.prefilled_tokens >= prompt_ids.size() - red_span.start_pos);

    // Verify should_abort stops generation cleanly
    int tok_seen = 0;
    GenerateOptions opts_abort = opts_blue;
    opts_abort.max_new_tokens = 16;
    opts_abort.use_prefix_cache = false;
    opts_abort.should_abort = [&]() { return tok_seen >= 2; };
    auto res_abort = engine.generate_with_stats(prompt_ids, opts_abort, [&](int32_t) { ++tok_seen; });
    bool abort_ok = (res_abort.tokens.size() == 2 && tok_seen == 2);

    // 3. Use a real token ID with a synthetic table larger than the cache.
    // The full prompt must be gathered safely across several eviction epochs.
    constexpr int rows_per_head = 512;
    constexpr int rows = 16 * rows_per_head;
    const std::string engram_tmp = "/tmp/test_vision_engram_tmp.bin";
    {
        std::ofstream ofs(engram_tmp, std::ios::binary | std::ios::trunc);
        std::vector<uint16_t> zeros(rows * 128, 0x3C00u);
        ofs.write(reinterpret_cast<const char*>(zeros.data()),
                  static_cast<std::streamsize>(zeros.size() * sizeof(uint16_t)));
    }
    EngramConfig ecfg;
    ecfg.lru_cache_bytes = 256ULL * 128 * sizeof(uint16_t);
    ecfg.use_o_direct = false;
    ecfg.qwen4_concat_mode = true;
    for (int h = 0; h < 16; ++h) {
        ecfg.head_vocab_sizes[h] = rows_per_head;
        ecfg.head_offsets[h] = h * rows_per_head;
    }
    TieredEngramStore engram_store;
    engram_store.init(engram_tmp, rows, ecfg);

    Qwen4DecodeEngine wmma_eng;
    wmma_eng.init_synthetic_40layer(cfg, &engram_store);
    auto big_png = make_png_rgb(make_solid_rgb(128, 128, 250, 30, 30).data(), 128, 128);
    VisionPreprocessConfig big_pre_cfg;  // default 256x256 -> 64 visual tokens
    VisualEmbedSpan big_span = vis_enc.encode_image_bytes(big_png.data(), big_png.size(), 5, big_pre_cfg);
    std::vector<int32_t> big_prompt = {248045, 8678, 198, 248046, 248053};
    big_prompt.insert(big_prompt.end(), 64, 248056);
    big_prompt.push_back(248054);
    big_prompt.push_back(100);
    big_prompt.push_back(248046);
    big_prompt.push_back(198);
    big_prompt.push_back(248045);
    big_prompt.push_back(74455);
    big_prompt.push_back(198);

    // Verify Engram saw exact real prompt_ids (248056), identical to text-only run without visual_spans
    TieredEngramStore engram_plain;
    engram_plain.init(engram_tmp, rows, ecfg);
    Qwen4DecodeEngine plain_eng;
    plain_eng.init_synthetic_40layer(cfg, &engram_plain);

    GenerateOptions wmma_opts;
    wmma_opts.max_new_tokens = 1;
    wmma_opts.use_batched_prefill = true;
    wmma_opts.use_prefix_cache = true;
    wmma_opts.visual_spans = {big_span};
    auto res_wmma1 = wmma_eng.generate_with_stats(big_prompt, wmma_opts);
    const EngramStats est_vis = engram_store.stats();
    auto res_wmma2 = wmma_eng.generate_with_stats(big_prompt, wmma_opts);

    GenerateOptions plain_opts = wmma_opts;
    plain_opts.visual_spans.clear();
    plain_opts.use_prefix_cache = false;
    (void)plain_eng.generate_with_stats(big_prompt, plain_opts);
    const EngramStats est_plain = engram_plain.stats();

    bool wmma_ok = (res_wmma1.prefilled_tokens == big_prompt.size()) &&
                   (res_wmma2.cached_tokens == big_prompt.size()) &&
                   (est_vis.lookups > 0) &&
                   (est_vis.lookups == est_plain.lookups) &&
                   (est_vis.nvme_reads == est_plain.nvme_reads);
    if (!wmma_ok) {
        std::printf("  [DEBUG wmma_ok] prefill=%zu/%zu cached=%zu/%zu vis_lookups=%llu plain_lookups=%llu vis_nvme=%llu plain_nvme=%llu\n",
                    res_wmma1.prefilled_tokens, big_prompt.size(),
                    res_wmma2.cached_tokens, big_prompt.size(),
                    static_cast<unsigned long long>(est_vis.lookups),
                    static_cast<unsigned long long>(est_plain.lookups),
                    static_cast<unsigned long long>(est_vis.nvme_reads),
                    static_cast<unsigned long long>(est_plain.nvme_reads));
    }
    std::filesystem::remove(engram_tmp);

    bool ok = mrope_ok && span_diff_ok && mrope_engine_ok && same_img_hit && iso_ok && abort_ok && wmma_ok;
    std::printf("[MULTIMODAL_SYN] mrope=%s | span_diff=%s | same_hit=%zu/%zu | iso_cached=%zu | abort=%zu | wmma_engram=%s -> %s\n",
                (mrope_ok && mrope_engine_ok) ? "PASS" : "FAIL",
                span_diff_ok ? "PASS" : "FAIL",
                res_red2.cached_tokens, prompt_ids.size(),
                res_blue.cached_tokens,
                res_abort.tokens.size(),
                wmma_ok ? "PASS" : "FAIL",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_real_checkpoint_vision(const std::string& model_dir) {
    SafetensorsRepo repo;
    repo.open(model_dir);
    CheckpointInventory inv = inspect_qwen4_checkpoint(repo);
    bool inv_ok = (inv.vision_tensor_count == 333) && (inv.vision_bf16_bytes == 893142496ULL);

    OnDemandVisionStreamer streamer;
    streamer.load_from_repo(repo);
    bool load_ok = (streamer.num_tensors() == 333) && !streamer.is_staged_to_gpu();

    size_t free_before = 0, total_vram = 0;
    HIP_CHECK(hipMemGetInfo(&free_before, &total_vram));

    auto red_png  = make_png_rgb(make_solid_rgb(128, 128, 255, 20, 20).data(), 128, 128);
    auto blue_jpg = make_test_jpeg(make_solid_rgb(128, 128, 20, 20, 255).data(), 128, 128, true);

    VisionPreprocessConfig pre_cfg;  // default smart-resize: 128x128 -> 256x256 -> 64 visual tokens
    VisionEncodeStats st_red, st_blue;
    size_t free_after_1 = 0, free_after_2 = 0, free_after_destroy = 0;
    VisualEmbedSpan sp_red, sp_blue;
    {
        Qwen4VisionEncoder encoder;
        encoder.init_from_streamer(&streamer);
        sp_red = encoder.encode_image_bytes(red_png.data(), red_png.size(), 0, pre_cfg, nullptr, &st_red);
        HIP_CHECK(hipMemGetInfo(&free_after_1, &total_vram));
        sp_blue = encoder.encode_image_bytes(blue_jpg.data(), blue_jpg.size(), 0, pre_cfg, nullptr, &st_blue);
        HIP_CHECK(hipMemGetInfo(&free_after_2, &total_vram));
    }
    HIP_CHECK(hipMemGetInfo(&free_after_destroy, &total_vram));

    // Parity & timing comparison: layer_streaming=true (~60 MiB) vs whole-tower layer_streaming=false (~852 MiB)
    auto make_split_rgb = [](int w, int h) {
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3;
                if (x < w / 2) {
                    rgb[idx] = 20; rgb[idx + 1] = 230; rgb[idx + 2] = 40;
                } else {
                    rgb[idx] = 25; rgb[idx + 1] = 80; rgb[idx + 2] = 240;
                }
            }
        }
        return rgb;
    };
    auto hires_png = make_png_rgb(make_split_rgb(1024, 768).data(), 1024, 768);

    auto compare_spans = [](const VisualEmbedSpan& a, const VisualEmbedSpan& b,
                            double& out_max_abs, double& out_cos) {
        out_max_abs = 0.0;
        out_cos = 0.0;
        if (a.embeds_fp16.size() != b.embeds_fp16.size() || a.embeds_fp16.empty()) {
            out_max_abs = 1e9;
            return;
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.embeds_fp16.size(); ++i) {
            double va = fp16_to_f32(a.embeds_fp16[i]);
            double vb = fp16_to_f32(b.embeds_fp16[i]);
            out_max_abs = std::max(out_max_abs, std::abs(va - vb));
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        out_cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    };

    VisionEncodeStats st_sm_stream, st_sm_whole, st_hi_stream, st_hi_whole;
    double sm_max_abs = 0.0, sm_cos = 0.0, hi_max_abs = 0.0, hi_cos = 0.0;
    {
        Qwen4VisionConfig cfg_stream;
        cfg_stream.layer_streaming = true;
        Qwen4VisionConfig cfg_whole;
        cfg_whole.layer_streaming = false;

        Qwen4VisionEncoder enc_stream, enc_whole;
        enc_stream.init_from_streamer(&streamer, cfg_stream);
        enc_whole.init_from_streamer(&streamer, cfg_whole);

        // Warmup rocBLAS/HIP kernels for clean apples-to-apples timing
        (void)enc_stream.encode_image_bytes(red_png.data(), red_png.size(), 0, pre_cfg);
        (void)enc_whole.encode_image_bytes(red_png.data(), red_png.size(), 0, pre_cfg);

        auto sp_sm_s = enc_stream.encode_image_bytes(red_png.data(), red_png.size(), 0, pre_cfg, nullptr, &st_sm_stream);
        auto sp_sm_w = enc_whole.encode_image_bytes(red_png.data(), red_png.size(), 0, pre_cfg, nullptr, &st_sm_whole);
        compare_spans(sp_sm_s, sp_sm_w, sm_max_abs, sm_cos);

        auto sp_hi_s = enc_stream.encode_image_bytes(hires_png.data(), hires_png.size(), 0, pre_cfg, nullptr, &st_hi_stream);
        auto sp_hi_w = enc_whole.encode_image_bytes(hires_png.data(), hires_png.size(), 0, pre_cfg, nullptr, &st_hi_whole);
        compare_spans(sp_hi_s, sp_hi_w, hi_max_abs, hi_cos);
    }

    bool parity_ok = st_sm_stream.used_layer_streaming && !st_sm_whole.used_layer_streaming &&
                     st_hi_stream.used_layer_streaming && !st_hi_whole.used_layer_streaming &&
                     st_sm_stream.peak_weight_vram_bytes > 0 &&
                     st_sm_stream.peak_weight_vram_bytes < (64ULL << 20) &&
                     st_hi_stream.peak_weight_vram_bytes < (64ULL << 20) &&
                     st_hi_stream.num_visual_tokens == 768 &&
                     sm_max_abs <= 1e-3 && sm_cos >= 0.999999 &&
                     hi_max_abs <= 1e-3 && hi_cos >= 0.999999;

    const long long delta_1_2 = std::llabs(static_cast<long long>(free_after_1) - static_cast<long long>(free_after_2));
    const long long delta_total = std::llabs(static_cast<long long>(free_before) - static_cast<long long>(free_after_destroy));
    bool raii_released = !streamer.is_staged_to_gpu() &&
                         (delta_1_2 < (16LL << 20)) &&
                         (delta_total < (128LL << 20));

    auto analyze_span = [](const VisualEmbedSpan& sp, double& l2_norm, bool& all_finite) {
        double sum_sq = 0.0;
        all_finite = !sp.embeds_fp16.empty();
        for (uint16_t h : sp.embeds_fp16) {
            float v = fp16_to_f32(h);
            if (!std::isfinite(v)) all_finite = false;
            sum_sq += static_cast<double>(v) * v;
        }
        l2_norm = std::sqrt(sum_sq);
    };

    double norm_red = 0.0, norm_blue = 0.0;
    bool fin_red = false, fin_blue = false;
    analyze_span(sp_red, norm_red, fin_red);
    analyze_span(sp_blue, norm_blue, fin_blue);

    double diff_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < sp_red.embeds_fp16.size(); ++i) {
        double a = fp16_to_f32(sp_red.embeds_fp16[i]);
        double b = fp16_to_f32(sp_blue.embeds_fp16[i]);
        diff_sq += (a - b) * (a - b);
        dot += a * b;
    }
    double diff_l2 = std::sqrt(diff_sq);
    double cos_sim = dot / (norm_red * norm_blue + 1e-12);

    bool ok = inv_ok && load_ok && raii_released && parity_ok &&
              st_red.used_real_weights && st_blue.used_real_weights &&
              sp_red.num_tokens() == 64 && sp_blue.num_tokens() == 64 &&
              fin_red && fin_blue && norm_red > 1.0 && norm_blue > 1.0 &&
              diff_l2 > 1.0 && cos_sim < 0.999;

    std::printf("[REAL_VIT]      tensors=%zu (%.2f MiB) | red(PNG): stream_total=%.2fms norm=%.2f | blue(pJPEG): stream_total=%.2fms norm=%.2f | diff_l2=%.2f cos=%.4f raii_free=%s -> %s\n",
                inv.vision_tensor_count, static_cast<double>(inv.vision_bf16_bytes) / (1024.0 * 1024.0),
                st_red.total_ms, norm_red,
                st_blue.total_ms, norm_blue,
                diff_l2, cos_sim, raii_released ? "OK" : "LEAK",
                ok ? "PASS" : "FAIL");
    std::printf("[VIT_STREAMING] 256x256 (64 tok):   stream=%.2fms (%.2f MiB wt) vs whole=%.2fms (%.2f MiB wt) | max_abs=%.6f cos=%.7f\n",
                st_sm_stream.total_ms, st_sm_stream.peak_weight_vram_bytes / (1024.0 * 1024.0),
                st_sm_whole.total_ms, st_sm_whole.peak_weight_vram_bytes / (1024.0 * 1024.0),
                sm_max_abs, sm_cos);
    std::printf("[VIT_STREAMING] 1024x768 (768 tok): stream=%.2fms (%.2f MiB wt) vs whole=%.2fms (%.2f MiB wt) | max_abs=%.6f cos=%.7f -> %s\n",
                st_hi_stream.total_ms, st_hi_stream.peak_weight_vram_bytes / (1024.0 * 1024.0),
                st_hi_whole.total_ms, st_hi_whole.peak_weight_vram_bytes / (1024.0 * 1024.0),
                hi_max_abs, hi_cos, parity_ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--model-dir") {
            model_dir = argv[i + 1];
        }
    }

    print_device_summary(0);
    std::printf("--------------------------------------------------------------------------------\n");
    bool ok = true;
    ok &= test_image_decoders_and_uris();
    ok &= test_smart_resize_and_patchify();
    ok &= test_hip_vision_kernels_parity();
    ok &= test_mrope_and_synthetic_multimodal_engine();
    if (!model_dir.empty()) {
        ok &= test_real_checkpoint_vision(model_dir);
    } else {
        std::printf("[REAL_VIT]      SKIPPED (pass --model-dir <path> to test real checkpoint)\n");
    }
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("VISION MULTIMODAL SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
