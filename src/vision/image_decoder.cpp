#include "vision/image_decoder.hpp"

#include <webp/decode.h>
#include <zlib.h>

#ifdef QWEN4_HAVE_ROCJPEG
#include <hip/hip_runtime.h>
#include <rocjpeg/rocjpeg.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qwen4 {

namespace {

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t read_le32_s(const uint8_t* p) {
    uint32_t u = read_le32(p);
    int32_t s = 0;
    std::memcpy(&s, &u, 4);
    return s;
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline uint8_t clamp_f_u8(float v) {
    int iv = static_cast<int>(std::lround(v));
    return clamp_u8(iv);
}

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// PNG Decoder (uses zlib inflate; supports all bit depths, color types, Adam7)
// ============================================================================

inline uint8_t paeth_predictor(int a, int b, int c) {
    int p = a + b - c;
    int pa = std::abs(p - a);
    int pb = std::abs(p - b);
    int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

bool unfilter_png_pass(const uint8_t* src, int pass_w, int pass_h, int bit_depth, int spp,
                       std::vector<uint8_t>& out, std::string* err) {
    const size_t bits_per_row = static_cast<size_t>(pass_w) * static_cast<size_t>(bit_depth) * static_cast<size_t>(spp);
    const size_t row_bytes = (bits_per_row + 7) / 8;
    const int bpp = std::max(1, (bit_depth * spp + 7) / 8);
    out.assign(static_cast<size_t>(pass_h) * row_bytes, 0);

    for (int y = 0; y < pass_h; ++y) {
        const uint8_t* row_in = src + static_cast<size_t>(y) * (row_bytes + 1);
        const uint8_t filter = row_in[0];
        const uint8_t* filt = row_in + 1;
        uint8_t* cur = out.data() + static_cast<size_t>(y) * row_bytes;
        const uint8_t* prev = (y > 0) ? (out.data() + static_cast<size_t>(y - 1) * row_bytes) : nullptr;

        for (size_t i = 0; i < row_bytes; ++i) {
            int a = (i >= static_cast<size_t>(bpp)) ? cur[i - bpp] : 0;
            int b = prev ? prev[i] : 0;
            int c = (prev && i >= static_cast<size_t>(bpp)) ? prev[i - bpp] : 0;
            uint8_t x = filt[i];
            switch (filter) {
                case 0: cur[i] = x; break;
                case 1: cur[i] = static_cast<uint8_t>((x + a) & 0xFF); break;
                case 2: cur[i] = static_cast<uint8_t>((x + b) & 0xFF); break;
                case 3: cur[i] = static_cast<uint8_t>((x + ((a + b) >> 1)) & 0xFF); break;
                case 4: cur[i] = static_cast<uint8_t>((x + paeth_predictor(a, b, c)) & 0xFF); break;
                default:
                    set_err(err, "PNG: unsupported scanline filter");
                    return false;
            }
        }
    }
    return true;
}

void decode_png_pass_pixels(const uint8_t* unfiltered, int pass_w, int pass_h,
                            int x0, int y0, int dx, int dy,
                            int full_w, int bit_depth, int color_type,
                            const std::vector<uint8_t>& palette,
                            uint8_t* dst_rgb) {
    const int spp = (color_type == 0 || color_type == 3) ? 1
                  : (color_type == 2) ? 3
                  : (color_type == 4) ? 2 : 4;
    const size_t row_bytes = (static_cast<size_t>(pass_w) * bit_depth * spp + 7) / 8;

    auto read_sample = [&](const uint8_t* row, int idx) -> uint8_t {
        if (bit_depth == 8) return row[idx];
        if (bit_depth == 16) return row[idx * 2];  // high byte
        // bit_depth 1, 2, 4 (only valid for color_type 0 and 3, so spp == 1)
        const int ppb = 8 / bit_depth;
        const int byte_idx = idx / ppb;
        const int shift = (ppb - 1 - (idx % ppb)) * bit_depth;
        const uint8_t mask = static_cast<uint8_t>((1u << bit_depth) - 1u);
        uint8_t v = static_cast<uint8_t>((row[byte_idx] >> shift) & mask);
        if (color_type == 0) {
            return static_cast<uint8_t>((static_cast<int>(v) * 255) / mask);
        }
        return v;
    };

    for (int py = 0; py < pass_h; ++py) {
        const uint8_t* row = unfiltered + static_cast<size_t>(py) * row_bytes;
        const int fy = y0 + py * dy;
        for (int px = 0; px < pass_w; ++px) {
            const int fx = x0 + px * dx;
            uint8_t* out = dst_rgb + (static_cast<size_t>(fy) * full_w + fx) * 3;
            if (color_type == 0) {
                uint8_t g = read_sample(row, px);
                out[0] = out[1] = out[2] = g;
            } else if (color_type == 2) {
                out[0] = read_sample(row, px * 3 + 0);
                out[1] = read_sample(row, px * 3 + 1);
                out[2] = read_sample(row, px * 3 + 2);
            } else if (color_type == 3) {
                uint8_t idx = read_sample(row, px);
                if (static_cast<size_t>(idx) * 3 + 2 < palette.size()) {
                    out[0] = palette[idx * 3 + 0];
                    out[1] = palette[idx * 3 + 1];
                    out[2] = palette[idx * 3 + 2];
                } else {
                    out[0] = out[1] = out[2] = 0;
                }
            } else if (color_type == 4) {
                uint8_t g = read_sample(row, px * 2 + 0);
                out[0] = out[1] = out[2] = g;
            } else if (color_type == 6) {
                out[0] = read_sample(row, px * 4 + 0);
                out[1] = read_sample(row, px * 4 + 1);
                out[2] = read_sample(row, px * 4 + 2);
            }
        }
    }
}

bool decode_png(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    static constexpr uint8_t kSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (size < 33 || std::memcmp(data, kSig, 8) != 0) {
        set_err(err, "PNG: invalid signature");
        return false;
    }

    size_t pos = 8;
    bool seen_ihdr = false;
    bool seen_iend = false;
    int width = 0, height = 0;
    int bit_depth = 0, color_type = 0, interlace = 0;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;

    while (pos + 12 <= size) {
        const uint32_t chunk_len = read_be32(data + pos);
        const uint8_t* ctype = data + pos + 4;
        pos += 8;
        if (pos + chunk_len + 4 > size) {
            set_err(err, "PNG: truncated chunk");
            return false;
        }
        const uint8_t* cdata = data + pos;
        pos += chunk_len + 4;  // skip chunk data + CRC

        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (chunk_len != 13) {
                set_err(err, "PNG: invalid IHDR length");
                return false;
            }
            width = static_cast<int>(read_be32(cdata));
            height = static_cast<int>(read_be32(cdata + 4));
            bit_depth = cdata[8];
            color_type = cdata[9];
            const int comp = cdata[10];
            const int filt = cdata[11];
            interlace = cdata[12];
            if (width <= 0 || height <= 0 || width > 32768 || height > 32768 ||
                comp != 0 || filt != 0 || interlace > 1) {
                set_err(err, "PNG: unsupported IHDR parameters");
                return false;
            }
            bool valid_bd = false;
            if (color_type == 0) valid_bd = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8 || bit_depth == 16);
            else if (color_type == 3) valid_bd = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8);
            else if (color_type == 2 || color_type == 4 || color_type == 6) valid_bd = (bit_depth == 8 || bit_depth == 16);
            if (!valid_bd) {
                set_err(err, "PNG: invalid color_type / bit_depth combination");
                return false;
            }
            seen_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            if (chunk_len % 3 != 0 || chunk_len > 256 * 3) {
                set_err(err, "PNG: invalid PLTE chunk");
                return false;
            }
            palette.assign(cdata, cdata + chunk_len);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + chunk_len);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            seen_iend = true;
            break;
        }
    }

    if (!seen_ihdr || idat.empty()) {
        set_err(err, "PNG: missing IHDR or IDAT");
        return false;
    }
    if (color_type == 3 && palette.empty()) {
        set_err(err, "PNG: indexed color missing PLTE");
        return false;
    }
    (void)seen_iend;

    const int spp = (color_type == 0 || color_type == 3) ? 1
                  : (color_type == 2) ? 3
                  : (color_type == 4) ? 2 : 4;

    size_t expected_raw = 0;
    if (interlace == 0) {
        const size_t row_bytes = (static_cast<size_t>(width) * bit_depth * spp + 7) / 8;
        expected_raw = static_cast<size_t>(height) * (row_bytes + 1);
    } else {
        static constexpr int x0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr int dx[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr int y0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr int dy[7] = {8, 8, 8, 4, 4, 2, 2};
        for (int p = 0; p < 7; ++p) {
            if (width > x0[p] && height > y0[p]) {
                int pw = (width - x0[p] + dx[p] - 1) / dx[p];
                int ph = (height - y0[p] + dy[p] - 1) / dy[p];
                size_t rb = (static_cast<size_t>(pw) * bit_depth * spp + 7) / 8;
                expected_raw += static_cast<size_t>(ph) * (rb + 1);
            }
        }
    }

    std::vector<uint8_t> raw(expected_raw);
    z_stream zs{};
    zs.next_in = const_cast<Bytef*>(idat.data());
    zs.avail_in = static_cast<uInt>(idat.size());
    if (inflateInit(&zs) != Z_OK) {
        set_err(err, "PNG: inflateInit failed");
        return false;
    }
    zs.next_out = raw.data();
    zs.avail_out = static_cast<uInt>(raw.size());
    int zret = inflate(&zs, Z_FINISH);
    if (zret != Z_STREAM_END && !(zret == Z_OK && zs.avail_out == 0)) {
        inflateEnd(&zs);
        set_err(err, "PNG: zlib inflate failed");
        return false;
    }
    inflateEnd(&zs);

    out.width = width;
    out.height = height;
    out.channels = 3;
    out.format = "png";
    out.rgb.assign(static_cast<size_t>(width) * height * 3, 0);

    if (interlace == 0) {
        std::vector<uint8_t> unfilt;
        if (!unfilter_png_pass(raw.data(), width, height, bit_depth, spp, unfilt, err)) {
            return false;
        }
        decode_png_pass_pixels(unfilt.data(), width, height, 0, 0, 1, 1, width,
                               bit_depth, color_type, palette, out.rgb.data());
    } else {
        static constexpr int x0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr int dx[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr int y0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr int dy[7] = {8, 8, 8, 4, 4, 2, 2};
        size_t offset = 0;
        for (int p = 0; p < 7; ++p) {
            if (width <= x0[p] || height <= y0[p]) continue;
            const int pw = (width - x0[p] + dx[p] - 1) / dx[p];
            const int ph = (height - y0[p] + dy[p] - 1) / dy[p];
            const size_t rb = (static_cast<size_t>(pw) * bit_depth * spp + 7) / 8;
            std::vector<uint8_t> unfilt;
            if (!unfilter_png_pass(raw.data() + offset, pw, ph, bit_depth, spp, unfilt, err)) {
                return false;
            }
            decode_png_pass_pixels(unfilt.data(), pw, ph, x0[p], y0[p], dx[p], dy[p], width,
                                   bit_depth, color_type, palette, out.rgb.data());
            offset += static_cast<size_t>(ph) * (rb + 1);
        }
    }
    return true;
}

// ============================================================================
// JPEG Decoder (Baseline SOF0, Extended SOF1, Progressive SOF2, DRI, arbitrary subsampling)
// ============================================================================

constexpr uint8_t kJpegZigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

struct JpegHuffTable {
    bool valid = false;
    uint16_t mincode[17]{};
    int32_t maxcode[17]{};
    int32_t valptr[17]{};
    std::vector<uint8_t> huffval;
    int16_t fast_sym[256]{};
    uint8_t fast_len[256]{};
};

void build_huff_table(JpegHuffTable& ht, const uint8_t counts[16], const uint8_t* vals, int num_vals) {
    ht.huffval.assign(vals, vals + num_vals);
    std::fill(std::begin(ht.fast_sym), std::end(ht.fast_sym), -1);
    std::fill(std::begin(ht.fast_len), std::end(ht.fast_len), 0);

    int code = 0;
    int p = 0;
    for (int l = 1; l <= 16; ++l) {
        if (counts[l - 1] == 0) {
            ht.maxcode[l] = -1;
            ht.valptr[l] = 0;
        } else {
            ht.valptr[l] = p;
            ht.mincode[l] = static_cast<uint16_t>(code);
            p += counts[l - 1];
            code += counts[l - 1];
            ht.maxcode[l] = code - 1;
        }
        code <<= 1;
    }

    // Build 8-bit fast lookup
    int idx = 0;
    uint16_t c = 0;
    for (int l = 1; l <= 16; ++l) {
        for (int k = 0; k < counts[l - 1]; ++k) {
            if (l <= 8) {
                int shift = 8 - l;
                int base = static_cast<int>(c) << shift;
                int reps = 1 << shift;
                for (int r = 0; r < reps; ++r) {
                    ht.fast_sym[base + r] = ht.huffval[idx];
                    ht.fast_len[base + r] = static_cast<uint8_t>(l);
                }
            }
            ++c;
            ++idx;
        }
        c <<= 1;
    }
    ht.valid = true;
}

class JpegBitReader {
public:
    JpegBitReader(const uint8_t* data, size_t size, size_t pos)
        : data_(data), size_(size), pos_(pos) {}

    size_t pos() const { return pos_; }
    bool at_marker() const { return marker_ != 0; }
    uint8_t marker() const { return marker_; }

    void reset_for_restart() {
        buf_ = 0;
        bits_ = 0;
        marker_ = 0;
    }

    bool consume_restart_marker(uint8_t expected_rst) {
        // Drop remaining bits in current byte
        buf_ = 0;
        bits_ = 0;
        if (marker_ != 0) {
            uint8_t m = marker_;
            marker_ = 0;
            return m == expected_rst;
        }
        while (pos_ < size_) {
            if (data_[pos_] == 0xFF) {
                if (pos_ + 1 < size_) {
                    uint8_t nxt = data_[pos_ + 1];
                    if (nxt == 0xFF) { ++pos_; continue; }
                    if (nxt == 0x00) { pos_ += 2; continue; }
                    pos_ += 2;
                    return nxt == expected_rst || (nxt >= 0xD0 && nxt <= 0xD7);
                }
                ++pos_;
                return false;
            }
            ++pos_;
        }
        return false;
    }

    void ensure(int n) {
        while (bits_ < n) {
            uint8_t b = 0;
            if (marker_ == 0 && pos_ < size_) {
                b = data_[pos_++];
                if (b == 0xFF) {
                    while (pos_ < size_ && data_[pos_] == 0xFF) ++pos_;
                    if (pos_ < size_) {
                        uint8_t nxt = data_[pos_++];
                        if (nxt != 0x00) {
                            marker_ = nxt;
                            b = 0;
                        }
                    } else {
                        marker_ = 0xD9;
                        b = 0;
                    }
                }
            }
            buf_ = (buf_ << 8) | b;
            bits_ += 8;
        }
    }

    uint32_t get_bits(int n) {
        if (n == 0) return 0;
        ensure(n);
        bits_ -= n;
        return (buf_ >> bits_) & ((1u << n) - 1u);
    }

    int get_bit() {
        ensure(1);
        --bits_;
        return static_cast<int>((buf_ >> bits_) & 1u);
    }

    int decode_huff(const JpegHuffTable& ht) {
        ensure(16);
        uint32_t peek8 = (buf_ >> (bits_ - 8)) & 0xFFu;
        uint8_t fl = ht.fast_len[peek8];
        if (fl > 0) {
            bits_ -= fl;
            return ht.fast_sym[peek8];
        }
        int32_t code = 0;
        for (int l = 1; l <= 16; ++l) {
            code = (code << 1) | get_bit();
            if (ht.maxcode[l] >= 0 && code <= ht.maxcode[l]) {
                int idx = ht.valptr[l] + (code - static_cast<int32_t>(ht.mincode[l]));
                if (idx >= 0 && static_cast<size_t>(idx) < ht.huffval.size()) {
                    return ht.huffval[static_cast<size_t>(idx)];
                }
                return -1;
            }
        }
        return -1;
    }

    static int extend_sign(uint32_t v, int s) {
        if (s == 0) return 0;
        uint32_t vt = 1u << (s - 1);
        if (v < vt) {
            return static_cast<int>(v) - static_cast<int>((1u << s) - 1u);
        }
        return static_cast<int>(v);
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
    uint32_t buf_ = 0;
    int bits_ = 0;
    uint8_t marker_ = 0;
};

void idct_8x8_block(const int16_t coeff_natural[64], const uint16_t quant_natural[64], uint8_t* out, int out_stride) {
    static constexpr float kPi = 3.14159265358979323846f;
    static const struct CosTable {
        float c[8][8];
        CosTable() {
            for (int u = 0; u < 8; ++u) {
                float cu = (u == 0) ? (1.0f / std::sqrt(2.0f)) : 1.0f;
                for (int x = 0; x < 8; ++x) {
                    c[u][x] = 0.5f * cu * std::cos(((2.0f * x + 1.0f) * u * kPi) / 16.0f);
                }
            }
        }
    } tbl;

    float tmp[64];
    // 1D row pass
    for (int y = 0; y < 8; ++y) {
        float d[8];
        for (int u = 0; u < 8; ++u) {
            d[u] = static_cast<float>(coeff_natural[y * 8 + u]) * static_cast<float>(quant_natural[y * 8 + u]);
        }
        for (int x = 0; x < 8; ++x) {
            float s = 0.0f;
            for (int u = 0; u < 8; ++u) s += d[u] * tbl.c[u][x];
            tmp[y * 8 + x] = s;
        }
    }
    // 1D col pass
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            float s = 0.0f;
            for (int v = 0; v < 8; ++v) s += tmp[v * 8 + x] * tbl.c[v][y];
            int val = static_cast<int>(std::lround(s)) + 128;
            out[y * out_stride + x] = clamp_u8(val);
        }
    }
}

bool decode_jpeg(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    if (size < 4 || data[0] != 0xFF || data[1] != 0xD8) {
        set_err(err, "JPEG: invalid SOI");
        return false;
    }

    struct Component {
        uint8_t id = 0;
        int h_samp = 1;
        int v_samp = 1;
        int tq = 0;
        int blocks_w = 0;
        int blocks_h = 0;
        std::vector<int16_t> coeffs;
        std::vector<uint8_t> pixels;
        int pixel_stride = 0;
    };

    uint16_t quant[4][64]{};
    bool quant_valid[4] = {false, false, false, false};
    JpegHuffTable dc_huff[4]{};
    JpegHuffTable ac_huff[4]{};

    int width = 0, height = 0, num_comp = 0;
    int max_h = 1, max_v = 1;
    int mcu_cols = 0, mcu_rows = 0;
    int restart_interval = 0;
    bool is_progressive = false;
    bool seen_sof = false;
    bool has_adobe_transform = false;
    int adobe_transform = 0;
    std::vector<Component> comps;

    size_t pos = 2;
    while (pos < size) {
        while (pos < size && data[pos] != 0xFF) ++pos;
        while (pos < size && data[pos] == 0xFF) ++pos;
        if (pos >= size) break;
        const uint8_t marker = data[pos++];

        if (marker == 0xD9) break;  // EOI
        if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD8)) continue;

        if (pos + 2 > size) {
            set_err(err, "JPEG: truncated marker segment");
            return false;
        }
        const uint16_t seg_len = read_be16(data + pos);
        if (seg_len < 2 || pos + seg_len > size) {
            set_err(err, "JPEG: invalid marker segment length");
            return false;
        }
        const uint8_t* seg = data + pos + 2;
        const size_t payload_len = seg_len - 2;
        pos += seg_len;

        if (marker == 0xDB) {  // DQT
            size_t p = 0;
            while (p < payload_len) {
                uint8_t hdr = seg[p++];
                int pq = hdr >> 4;
                int tq = hdr & 0x0F;
                if (tq > 3) { set_err(err, "JPEG: invalid DQT id"); return false; }
                size_t need = pq ? 128 : 64;
                if (p + need > payload_len) { set_err(err, "JPEG: truncated DQT"); return false; }
                for (int k = 0; k < 64; ++k) {
                    quant[tq][kJpegZigzag[k]] = pq ? read_be16(seg + p + k * 2) : seg[p + k];
                }
                quant_valid[tq] = true;
                p += need;
            }
        } else if (marker == 0xC4) {  // DHT
            size_t p = 0;
            while (p < payload_len) {
                if (p + 17 > payload_len) { set_err(err, "JPEG: truncated DHT"); return false; }
                uint8_t hdr = seg[p++];
                int tc = hdr >> 4;
                int th = hdr & 0x0F;
                if (tc > 1 || th > 3) { set_err(err, "JPEG: invalid DHT id"); return false; }
                const uint8_t* counts = seg + p;
                p += 16;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += counts[i];
                if (p + total > payload_len) { set_err(err, "JPEG: truncated DHT values"); return false; }
                if (tc == 0) build_huff_table(dc_huff[th], counts, seg + p, total);
                else build_huff_table(ac_huff[th], counts, seg + p, total);
                p += total;
            }
        } else if (marker == 0xDD) {  // DRI
            if (payload_len >= 2) {
                restart_interval = read_be16(seg);
            }
        } else if (marker == 0xEE) {  // APP14 Adobe
            if (payload_len >= 12 && std::memcmp(seg, "Adobe", 5) == 0) {
                has_adobe_transform = true;
                adobe_transform = seg[11];
            }
        } else if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) {  // SOF0 / SOF1 / SOF2
            if (payload_len < 6) { set_err(err, "JPEG: truncated SOF"); return false; }
            is_progressive = (marker == 0xC2);
            const int precision = seg[0];
            height = read_be16(seg + 1);
            width = read_be16(seg + 3);
            num_comp = seg[5];
            if (precision != 8 || width <= 0 || height <= 0 ||
                (num_comp != 1 && num_comp != 3 && num_comp != 4) ||
                payload_len < static_cast<size_t>(6 + num_comp * 3)) {
                set_err(err, "JPEG: unsupported SOF parameters");
                return false;
            }
            comps.resize(static_cast<size_t>(num_comp));
            max_h = 1;
            max_v = 1;
            for (int i = 0; i < num_comp; ++i) {
                comps[i].id = seg[6 + i * 3 + 0];
                uint8_t sf = seg[6 + i * 3 + 1];
                comps[i].h_samp = (sf >> 4) & 0x0F;
                comps[i].v_samp = sf & 0x0F;
                comps[i].tq = seg[6 + i * 3 + 2];
                if (comps[i].h_samp <= 0 || comps[i].v_samp <= 0 || comps[i].tq > 3) {
                    set_err(err, "JPEG: invalid component sampling");
                    return false;
                }
                max_h = std::max(max_h, comps[i].h_samp);
                max_v = std::max(max_v, comps[i].v_samp);
            }
            mcu_cols = (width + max_h * 8 - 1) / (max_h * 8);
            mcu_rows = (height + max_v * 8 - 1) / (max_v * 8);
            for (auto& c : comps) {
                c.blocks_w = mcu_cols * c.h_samp;
                c.blocks_h = mcu_rows * c.v_samp;
                c.coeffs.assign(static_cast<size_t>(c.blocks_w) * c.blocks_h * 64, 0);
            }
            seen_sof = true;
        } else if (marker == 0xDA) {  // SOS
            if (!seen_sof || payload_len < 1) { set_err(err, "JPEG: SOS before SOF"); return false; }
            const int ns = seg[0];
            if (ns <= 0 || ns > num_comp || payload_len != static_cast<size_t>(1 + ns * 2 + 3)) {
                set_err(err, "JPEG: invalid SOS header");
                return false;
            }
            int scan_comp[4]{}, scan_td[4]{}, scan_ta[4]{};
            for (int i = 0; i < ns; ++i) {
                const uint8_t cid = seg[1 + i * 2];
                const uint8_t tdta = seg[2 + i * 2];
                int found = -1;
                for (int c = 0; c < num_comp; ++c) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found < 0) { set_err(err, "JPEG: unknown component in SOS"); return false; }
                scan_comp[i] = found;
                scan_td[i] = (tdta >> 4) & 0x0F;
                scan_ta[i] = tdta & 0x0F;
                if (scan_td[i] > 3 || scan_ta[i] > 3) {
                    set_err(err, "JPEG: invalid Huffman selector");
                    return false;
                }
            }
            const int Ss = seg[1 + ns * 2];
            const int Se = seg[2 + ns * 2];
            const int Ah = (seg[3 + ns * 2] >> 4) & 0x0F;
            const int Al = seg[3 + ns * 2] & 0x0F;

            JpegBitReader br(data, size, pos);
            int last_dc[4] = {0, 0, 0, 0};
            int eobrun = 0;
            int mcu_done = 0;
            int next_rst = 0;

            auto maybe_restart = [&]() {
                if (restart_interval > 0 && mcu_done > 0 && (mcu_done % restart_interval) == 0) {
                    br.consume_restart_marker(static_cast<uint8_t>(0xD0 + (next_rst & 7)));
                    ++next_rst;
                    for (int& d : last_dc) d = 0;
                    eobrun = 0;
                }
            };

            auto decode_baseline_block = [&](int ci, int bx, int by, int td, int ta) -> bool {
                if (!dc_huff[td].valid || !ac_huff[ta].valid) {
                    set_err(err, "JPEG: missing baseline Huffman table");
                    return false;
                }
                int16_t* block = comps[ci].coeffs.data() +
                                 (static_cast<size_t>(by) * comps[ci].blocks_w + bx) * 64;
                int s = br.decode_huff(dc_huff[td]);
                if (s < 0 || s > 15) return false;
                int diff = JpegBitReader::extend_sign(br.get_bits(s), s);
                last_dc[ci] += diff;
                block[0] = static_cast<int16_t>(last_dc[ci]);

                for (int k = 1; k < 64;) {
                    int rs = br.decode_huff(ac_huff[ta]);
                    if (rs < 0) return false;
                    int r = rs >> 4;
                    int sz = rs & 0x0F;
                    if (sz == 0) {
                        if (r == 15) {
                            k += 16;
                        } else {
                            break;
                        }
                    } else {
                        k += r;
                        if (k >= 64) break;
                        int val = JpegBitReader::extend_sign(br.get_bits(sz), sz);
                        block[kJpegZigzag[k]] = static_cast<int16_t>(val);
                        ++k;
                    }
                }
                return true;
            };

            auto decode_prog_dc_block = [&](int ci, int bx, int by, int td) -> bool {
                int16_t* block = comps[ci].coeffs.data() +
                                 (static_cast<size_t>(by) * comps[ci].blocks_w + bx) * 64;
                if (Ah == 0) {
                    if (!dc_huff[td].valid) { set_err(err, "JPEG: missing DC table"); return false; }
                    int s = br.decode_huff(dc_huff[td]);
                    if (s < 0 || s > 15) return false;
                    int diff = JpegBitReader::extend_sign(br.get_bits(s), s);
                    last_dc[ci] += diff;
                    block[0] = static_cast<int16_t>(last_dc[ci] << Al);
                } else {
                    if (br.get_bit()) {
                        block[0] = static_cast<int16_t>(block[0] + (1 << Al));
                    }
                }
                return true;
            };

            auto decode_prog_ac_block = [&](int ci, int bx, int by, int ta) -> bool {
                if (!ac_huff[ta].valid) { set_err(err, "JPEG: missing AC table"); return false; }
                int16_t* block = comps[ci].coeffs.data() +
                                 (static_cast<size_t>(by) * comps[ci].blocks_w + bx) * 64;
                if (Ah == 0) {
                    if (eobrun > 0) {
                        --eobrun;
                        return true;
                    }
                    for (int k = Ss; k <= Se;) {
                        int rs = br.decode_huff(ac_huff[ta]);
                        if (rs < 0) return false;
                        int r = rs >> 4;
                        int sz = rs & 0x0F;
                        if (sz == 0) {
                            if (r == 15) {
                                k += 16;
                            } else {
                                eobrun = (1 << r) + static_cast<int>(br.get_bits(r)) - 1;
                                break;
                            }
                        } else {
                            k += r;
                            if (k > Se) break;
                            int val = JpegBitReader::extend_sign(br.get_bits(sz), sz);
                            block[kJpegZigzag[k]] = static_cast<int16_t>(val << Al);
                            ++k;
                        }
                    }
                } else {
                    const int p1 = 1 << Al;
                    const int m1 = -(1 << Al);
                    int k = Ss;
                    if (eobrun == 0) {
                        while (k <= Se) {
                            int rs = br.decode_huff(ac_huff[ta]);
                            if (rs < 0) return false;
                            int r = rs >> 4;
                            int sz = rs & 0x0F;
                            int val = 0;
                            if (sz == 0) {
                                if (r < 15) {
                                    eobrun = (1 << r) + static_cast<int>(br.get_bits(r));
                                    break;
                                }
                            } else {
                                if (sz != 1) return false;
                                val = br.get_bit() ? p1 : m1;
                            }
                            while (k <= Se) {
                                int16_t& c = block[kJpegZigzag[k]];
                                if (c != 0) {
                                    if (br.get_bit() && ((c & p1) == 0)) {
                                        c = static_cast<int16_t>(c + ((c >= 0) ? p1 : m1));
                                    }
                                } else {
                                    if (r == 0) break;
                                    --r;
                                }
                                ++k;
                            }
                            if (sz != 0 && k <= Se) {
                                block[kJpegZigzag[k]] = static_cast<int16_t>(val);
                            }
                            ++k;
                        }
                    }
                    if (eobrun > 0) {
                        for (; k <= Se; ++k) {
                            int16_t& c = block[kJpegZigzag[k]];
                            if (c != 0 && br.get_bit() && ((c & p1) == 0)) {
                                c = static_cast<int16_t>(c + ((c >= 0) ? p1 : m1));
                            }
                        }
                        --eobrun;
                    }
                }
                return true;
            };

            if (!is_progressive) {
                if (ns == 1) {
                    const int ci = scan_comp[0];
                    const int bw = (width * comps[ci].h_samp + max_h * 8 - 1) / (max_h * 8);
                    const int bh = (height * comps[ci].v_samp + max_v * 8 - 1) / (max_v * 8);
                    for (int by = 0; by < bh; ++by) {
                        for (int bx = 0; bx < bw; ++bx) {
                            maybe_restart();
                            if (!decode_baseline_block(ci, bx, by, scan_td[0], scan_ta[0])) {
                                set_err(err, "JPEG: baseline non-interleaved decode error");
                                return false;
                            }
                            ++mcu_done;
                        }
                    }
                } else {
                    for (int my = 0; my < mcu_rows; ++my) {
                        for (int mx = 0; mx < mcu_cols; ++mx) {
                            maybe_restart();
                            for (int s = 0; s < ns; ++s) {
                                const int ci = scan_comp[s];
                                for (int v = 0; v < comps[ci].v_samp; ++v) {
                                    for (int h = 0; h < comps[ci].h_samp; ++h) {
                                        if (!decode_baseline_block(
                                                ci, mx * comps[ci].h_samp + h,
                                                my * comps[ci].v_samp + v,
                                                scan_td[s], scan_ta[s])) {
                                            set_err(err, "JPEG: baseline MCU decode error");
                                            return false;
                                        }
                                    }
                                }
                            }
                            ++mcu_done;
                        }
                    }
                }
            } else {
                // Progressive scan
                const bool is_dc = (Ss == 0 && Se == 0);
                if (ns == 1) {
                    const int ci = scan_comp[0];
                    const int bw = (width * comps[ci].h_samp + max_h * 8 - 1) / (max_h * 8);
                    const int bh = (height * comps[ci].v_samp + max_v * 8 - 1) / (max_v * 8);
                    for (int by = 0; by < bh; ++by) {
                        for (int bx = 0; bx < bw; ++bx) {
                            maybe_restart();
                            bool ok = is_dc
                                ? decode_prog_dc_block(ci, bx, by, scan_td[0])
                                : decode_prog_ac_block(ci, bx, by, scan_ta[0]);
                            if (!ok) {
                                set_err(err, "JPEG: progressive single-component decode error");
                                return false;
                            }
                            ++mcu_done;
                        }
                    }
                } else {
                    if (!is_dc) {
                        set_err(err, "JPEG: interleaved progressive AC scan not allowed");
                        return false;
                    }
                    for (int my = 0; my < mcu_rows; ++my) {
                        for (int mx = 0; mx < mcu_cols; ++mx) {
                            maybe_restart();
                            for (int s = 0; s < ns; ++s) {
                                const int ci = scan_comp[s];
                                for (int v = 0; v < comps[ci].v_samp; ++v) {
                                    for (int h = 0; h < comps[ci].h_samp; ++h) {
                                        if (!decode_prog_dc_block(
                                                ci, mx * comps[ci].h_samp + h,
                                                my * comps[ci].v_samp + v, scan_td[s])) {
                                            set_err(err, "JPEG: progressive DC MCU decode error");
                                            return false;
                                        }
                                    }
                                }
                            }
                            ++mcu_done;
                        }
                    }
                }
            }

            pos = br.pos();
            if (br.at_marker()) {
                // Backtrack 2 bytes so the outer marker loop processes the next marker cleanly
                if (pos >= 2) pos -= 2;
            }
        }
    }

    if (!seen_sof || comps.empty()) {
        set_err(err, "JPEG: missing SOF image data");
        return false;
    }

    // Run IDCT for every component
    for (int c = 0; c < num_comp; ++c) {
        auto& comp = comps[c];
        if (!quant_valid[comp.tq]) {
            set_err(err, "JPEG: missing quantization table");
            return false;
        }
        comp.pixel_stride = comp.blocks_w * 8;
        comp.pixels.assign(static_cast<size_t>(comp.pixel_stride) * comp.blocks_h * 8, 0);
        for (int by = 0; by < comp.blocks_h; ++by) {
            for (int bx = 0; bx < comp.blocks_w; ++bx) {
                const int16_t* blk = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64;
                uint8_t* dst = comp.pixels.data() + (static_cast<size_t>(by) * 8) * comp.pixel_stride + bx * 8;
                idct_8x8_block(blk, quant[comp.tq], dst, comp.pixel_stride);
            }
        }
    }

    out.width = width;
    out.height = height;
    out.channels = 3;
    out.format = "jpeg";
    out.rgb.resize(static_cast<size_t>(width) * height * 3);

    auto sample_comp = [&](int ci, int x, int y) -> float {
        const auto& c = comps[ci];
        if (c.h_samp == max_h && c.v_samp == max_v) {
            return static_cast<float>(c.pixels[static_cast<size_t>(y) * c.pixel_stride + x]);
        }
        // Bilinear upsampling aligned to chroma center
        const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(c.h_samp) / static_cast<float>(max_h) - 0.5f;
        const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(c.v_samp) / static_cast<float>(max_v) - 0.5f;
        const int max_cx = (width * c.h_samp + max_h - 1) / max_h - 1;
        const int max_cy = (height * c.v_samp + max_v - 1) / max_v - 1;
        int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, std::max(0, max_cx));
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, std::max(0, max_cy));
        int x1 = std::min(x0 + 1, std::max(0, max_cx));
        int y1 = std::min(y0 + 1, std::max(0, max_cy));
        float dx = std::clamp(fx - x0, 0.0f, 1.0f);
        float dy = std::clamp(fy - y0, 0.0f, 1.0f);
        float p00 = c.pixels[static_cast<size_t>(y0) * c.pixel_stride + x0];
        float p01 = c.pixels[static_cast<size_t>(y0) * c.pixel_stride + x1];
        float p10 = c.pixels[static_cast<size_t>(y1) * c.pixel_stride + x0];
        float p11 = c.pixels[static_cast<size_t>(y1) * c.pixel_stride + x1];
        return (1.0f - dy) * ((1.0f - dx) * p00 + dx * p01) +
               dy * ((1.0f - dx) * p10 + dx * p11);
    };

    const bool is_rgb_direct = (num_comp == 3 && has_adobe_transform && adobe_transform == 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t* dst = out.rgb.data() + (static_cast<size_t>(y) * width + x) * 3;
            if (num_comp == 1) {
                uint8_t g = clamp_f_u8(sample_comp(0, x, y));
                dst[0] = dst[1] = dst[2] = g;
            } else if (is_rgb_direct) {
                dst[0] = clamp_f_u8(sample_comp(0, x, y));
                dst[1] = clamp_f_u8(sample_comp(1, x, y));
                dst[2] = clamp_f_u8(sample_comp(2, x, y));
            } else if (num_comp == 3) {
                float Y = sample_comp(0, x, y);
                float Cb = sample_comp(1, x, y) - 128.0f;
                float Cr = sample_comp(2, x, y) - 128.0f;
                dst[0] = clamp_f_u8(Y + 1.402f * Cr);
                dst[1] = clamp_f_u8(Y - 0.344136286f * Cb - 0.714136286f * Cr);
                dst[2] = clamp_f_u8(Y + 1.772f * Cb);
            } else {  // 4-component CMYK / Adobe YCCK
                float c0 = sample_comp(0, x, y);
                float c1 = sample_comp(1, x, y);
                float c2 = sample_comp(2, x, y);
                float k = sample_comp(3, x, y);
                float C, M, Y;
                if (has_adobe_transform && adobe_transform == 2) {
                    float cb = c1 - 128.0f;
                    float cr = c2 - 128.0f;
                    C = 255.0f - (c0 + 1.402f * cr);
                    M = 255.0f - (c0 - 0.344136286f * cb - 0.714136286f * cr);
                    Y = 255.0f - (c0 + 1.772f * cb);
                } else {
                    C = 255.0f - c0;
                    M = 255.0f - c1;
                    Y = 255.0f - c2;
                }
                float kk = k / 255.0f;
                dst[0] = clamp_f_u8((255.0f - C) * kk);
                dst[1] = clamp_f_u8((255.0f - M) * kk);
                dst[2] = clamp_f_u8((255.0f - Y) * kk);
            }
        }
    }
    return true;
}

// ============================================================================
// BMP Decoder
// ============================================================================

inline int mask_shift(uint32_t mask) {
    if (mask == 0) return 0;
    int s = 0;
    while ((mask & 1u) == 0) { mask >>= 1; ++s; }
    return s;
}

inline int mask_bits(uint32_t mask) {
    int b = 0;
    while (mask) { b += (mask & 1u); mask >>= 1; }
    return b;
}

inline uint8_t extract_masked(uint32_t px, uint32_t mask) {
    if (mask == 0) return 0;
    int shift = mask_shift(mask);
    int bits = mask_bits(mask);
    uint32_t v = (px & mask) >> shift;
    if (bits >= 8) return static_cast<uint8_t>(v >> (bits - 8));
    if (bits <= 0) return 0;
    return static_cast<uint8_t>((v * 255u) / ((1u << bits) - 1u));
}

bool decode_bmp(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    if (size < 26 || data[0] != 'B' || data[1] != 'M') {
        set_err(err, "BMP: invalid magic");
        return false;
    }
    const uint32_t pixel_off = read_le32(data + 10);
    const uint32_t dib_size = read_le32(data + 14);
    if (pixel_off >= size || 14 + dib_size > size) {
        set_err(err, "BMP: truncated header");
        return false;
    }

    int width = 0, height = 0, bpp = 0;
    uint32_t compression = 0;
    uint32_t colors_used = 0;
    bool top_down = false;
    int palette_entry_size = 4;

    if (dib_size == 12) {  // BITMAPCOREHEADER
        width = read_le16(data + 18);
        height = read_le16(data + 20);
        bpp = read_le16(data + 24);
        palette_entry_size = 3;
    } else if (dib_size >= 40) {
        width = read_le32_s(data + 18);
        int32_t raw_h = read_le32_s(data + 22);
        top_down = (raw_h < 0);
        height = top_down ? -raw_h : raw_h;
        bpp = read_le16(data + 28);
        compression = read_le32(data + 30);
        colors_used = read_le32(data + 46);
    } else {
        set_err(err, "BMP: unsupported DIB header size");
        return false;
    }

    if (width <= 0 || height <= 0 || width > 32768 || height > 32768) {
        set_err(err, "BMP: invalid dimensions");
        return false;
    }
    if (compression != 0 && compression != 3) {
        set_err(err, "BMP: unsupported compression");
        return false;
    }

    uint32_t r_mask = 0x00FF0000u, g_mask = 0x0000FF00u, b_mask = 0x000000FFu;
    if (compression == 3) {
        if (dib_size >= 52) {
            r_mask = read_le32(data + 54);
            g_mask = read_le32(data + 58);
            b_mask = read_le32(data + 62);
        } else if (14 + dib_size + 12 <= size) {
            r_mask = read_le32(data + 14 + dib_size);
            g_mask = read_le32(data + 14 + dib_size + 4);
            b_mask = read_le32(data + 14 + dib_size + 8);
        }
    } else if (bpp == 16) {
        r_mask = 0x7C00u; g_mask = 0x03E0u; b_mask = 0x001Fu;
    }

    const uint8_t* palette = data + 14 + dib_size + ((compression == 3 && dib_size == 40) ? 12 : 0);
    const size_t pal_max = (bpp <= 8) ? (colors_used ? colors_used : (1u << bpp)) : 0;

    const size_t row_stride = ((static_cast<size_t>(width) * bpp + 31) / 32) * 4;
    if (pixel_off + row_stride * static_cast<size_t>(height) > size) {
        set_err(err, "BMP: truncated pixel data");
        return false;
    }

    out.width = width;
    out.height = height;
    out.channels = 3;
    out.format = "bmp";
    out.rgb.resize(static_cast<size_t>(width) * height * 3);

    for (int y = 0; y < height; ++y) {
        const int src_y = top_down ? y : (height - 1 - y);
        const uint8_t* row = data + pixel_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x) {
            if (bpp == 24) {
                dst[x * 3 + 0] = row[x * 3 + 2];
                dst[x * 3 + 1] = row[x * 3 + 1];
                dst[x * 3 + 2] = row[x * 3 + 0];
            } else if (bpp == 32) {
                if (compression == 3) {
                    uint32_t px = read_le32(row + x * 4);
                    dst[x * 3 + 0] = extract_masked(px, r_mask);
                    dst[x * 3 + 1] = extract_masked(px, g_mask);
                    dst[x * 3 + 2] = extract_masked(px, b_mask);
                } else {
                    dst[x * 3 + 0] = row[x * 4 + 2];
                    dst[x * 3 + 1] = row[x * 4 + 1];
                    dst[x * 3 + 2] = row[x * 4 + 0];
                }
            } else if (bpp == 16) {
                uint32_t px = read_le16(row + x * 2);
                dst[x * 3 + 0] = extract_masked(px, r_mask);
                dst[x * 3 + 1] = extract_masked(px, g_mask);
                dst[x * 3 + 2] = extract_masked(px, b_mask);
            } else if (bpp <= 8) {
                uint32_t idx = 0;
                if (bpp == 8) idx = row[x];
                else if (bpp == 4) idx = (x & 1) ? (row[x >> 1] & 0x0Fu) : (row[x >> 1] >> 4);
                else idx = (row[x >> 3] >> (7 - (x & 7))) & 1u;
                if (idx < pal_max && palette + static_cast<size_t>(idx + 1) * palette_entry_size <= data + size) {
                    const uint8_t* pe = palette + static_cast<size_t>(idx) * palette_entry_size;
                    dst[x * 3 + 0] = pe[2];
                    dst[x * 3 + 1] = pe[1];
                    dst[x * 3 + 2] = pe[0];
                } else {
                    dst[x * 3 + 0] = dst[x * 3 + 1] = dst[x * 3 + 2] = 0;
                }
            } else {
                set_err(err, "BMP: unsupported bit depth");
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// PPM / PGM / PBM Decoder
// ============================================================================

bool decode_pnm(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    if (size < 7 || data[0] != 'P' || data[1] < '1' || data[1] > '6') {
        set_err(err, "PPM: invalid magic");
        return false;
    }
    const int ptype = data[1] - '0';
    size_t pos = 2;

    auto skip_ws_comments = [&]() {
        while (pos < size) {
            uint8_t c = data[pos];
            if (c == '#') {
                while (pos < size && data[pos] != '\n') ++pos;
            } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
            } else {
                break;
            }
        }
    };

    auto read_int = [&](int& val) -> bool {
        skip_ws_comments();
        if (pos >= size || !std::isdigit(data[pos])) return false;
        int64_t v = 0;
        while (pos < size && std::isdigit(data[pos])) {
            v = v * 10 + (data[pos++] - '0');
            if (v > 1000000) return false;
        }
        val = static_cast<int>(v);
        return true;
    };

    int width = 0, height = 0, maxval = 255;
    if (!read_int(width) || !read_int(height) || width <= 0 || height <= 0 || width > 32768 || height > 32768) {
        set_err(err, "PPM: invalid dimensions");
        return false;
    }
    if (ptype != 1 && ptype != 4) {
        if (!read_int(maxval) || maxval <= 0 || maxval > 65535) {
            set_err(err, "PPM: invalid maxval");
            return false;
        }
    }
    // Single whitespace byte separates header from binary payload
    if (pos < size && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n')) {
        if (data[pos] == '\r' && pos + 1 < size && data[pos + 1] == '\n') pos += 2;
        else ++pos;
    }

    out.width = width;
    out.height = height;
    out.channels = 3;
    out.format = "ppm";
    out.rgb.resize(static_cast<size_t>(width) * height * 3);

    auto scale_sample = [&](int v) -> uint8_t {
        if (maxval == 255) return clamp_u8(v);
        return clamp_u8((v * 255 + maxval / 2) / maxval);
    };

    if (ptype == 6) {
        const size_t bps = (maxval > 255) ? 2 : 1;
        const size_t need = static_cast<size_t>(width) * height * 3 * bps;
        if (pos + need > size) { set_err(err, "PPM: truncated P6 data"); return false; }
        for (size_t i = 0; i < static_cast<size_t>(width) * height * 3; ++i) {
            int v = (bps == 1) ? data[pos + i] : read_be16(data + pos + i * 2);
            out.rgb[i] = scale_sample(v);
        }
    } else if (ptype == 5) {
        const size_t bps = (maxval > 255) ? 2 : 1;
        const size_t need = static_cast<size_t>(width) * height * bps;
        if (pos + need > size) { set_err(err, "PPM: truncated P5 data"); return false; }
        for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
            int v = (bps == 1) ? data[pos + i] : read_be16(data + pos + i * 2);
            uint8_t g = scale_sample(v);
            out.rgb[i * 3 + 0] = out.rgb[i * 3 + 1] = out.rgb[i * 3 + 2] = g;
        }
    } else if (ptype == 4) {
        const size_t rb = (static_cast<size_t>(width) + 7) / 8;
        if (pos + rb * height > size) { set_err(err, "PPM: truncated P4 data"); return false; }
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint8_t bit = (data[pos + y * rb + (x >> 3)] >> (7 - (x & 7))) & 1u;
                uint8_t g = bit ? 0 : 255;
                size_t idx = (static_cast<size_t>(y) * width + x) * 3;
                out.rgb[idx] = out.rgb[idx + 1] = out.rgb[idx + 2] = g;
            }
        }
    } else if (ptype == 3) {
        for (size_t i = 0; i < static_cast<size_t>(width) * height * 3; ++i) {
            int v = 0;
            if (!read_int(v)) { set_err(err, "PPM: truncated P3 data"); return false; }
            out.rgb[i] = scale_sample(v);
        }
    } else if (ptype == 2) {
        for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
            int v = 0;
            if (!read_int(v)) { set_err(err, "PPM: truncated P2 data"); return false; }
            uint8_t g = scale_sample(v);
            out.rgb[i * 3 + 0] = out.rgb[i * 3 + 1] = out.rgb[i * 3 + 2] = g;
        }
    } else if (ptype == 1) {
        for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
            skip_ws_comments();
            if (pos >= size || (data[pos] != '0' && data[pos] != '1')) {
                set_err(err, "PPM: truncated P1 data");
                return false;
            }
            uint8_t g = (data[pos++] == '1') ? 0 : 255;
            out.rgb[i * 3 + 0] = out.rgb[i * 3 + 1] = out.rgb[i * 3 + 2] = g;
        }
    }
    return true;
}

// ============================================================================
// GIF Decoder (GIF87a / GIF89a first frame, LZW + interlaced support)
// ============================================================================

bool decode_gif(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    if (size < 14 || (std::memcmp(data, "GIF87a", 6) != 0 && std::memcmp(data, "GIF89a", 6) != 0)) {
        set_err(err, "GIF: invalid header");
        return false;
    }
    const int canvas_w = read_le16(data + 6);
    const int canvas_h = read_le16(data + 8);
    const uint8_t packed = data[10];
    const bool has_gct = (packed & 0x80u) != 0;
    const int gct_entries = 1 << ((packed & 0x07u) + 1);
    const uint8_t bg_idx = data[11];

    size_t pos = 13;
    std::vector<uint8_t> gct;
    if (has_gct) {
        size_t gct_bytes = static_cast<size_t>(gct_entries) * 3;
        if (pos + gct_bytes > size) { set_err(err, "GIF: truncated GCT"); return false; }
        gct.assign(data + pos, data + pos + gct_bytes);
        pos += gct_bytes;
    }

    auto skip_subblocks = [&]() -> bool {
        while (pos < size) {
            uint8_t len = data[pos++];
            if (len == 0) return true;
            if (pos + len > size) return false;
            pos += len;
        }
        return false;
    };

    while (pos < size) {
        uint8_t intro = data[pos++];
        if (intro == 0x3B) break;  // Trailer
        if (intro == 0x21) {       // Extension
            if (pos >= size) break;
            ++pos;  // extension label
            if (!skip_subblocks()) { set_err(err, "GIF: truncated extension"); return false; }
            continue;
        }
        if (intro != 0x2C) {
            set_err(err, "GIF: unexpected block introducer");
            return false;
        }
        if (pos + 9 > size) { set_err(err, "GIF: truncated image descriptor"); return false; }
        const int img_x = read_le16(data + pos);
        const int img_y = read_le16(data + pos + 2);
        const int img_w = read_le16(data + pos + 4);
        const int img_h = read_le16(data + pos + 6);
        const uint8_t ipacked = data[pos + 8];
        pos += 9;

        const bool has_lct = (ipacked & 0x80u) != 0;
        const bool interlaced = (ipacked & 0x40u) != 0;
        const int lct_entries = 1 << ((ipacked & 0x07u) + 1);

        std::vector<uint8_t> lct;
        if (has_lct) {
            size_t lct_bytes = static_cast<size_t>(lct_entries) * 3;
            if (pos + lct_bytes > size) { set_err(err, "GIF: truncated LCT"); return false; }
            lct.assign(data + pos, data + pos + lct_bytes);
            pos += lct_bytes;
        }
        const std::vector<uint8_t>& ct = has_lct ? lct : gct;
        if (ct.empty() || canvas_w <= 0 || canvas_h <= 0 || img_w <= 0 || img_h <= 0) {
            set_err(err, "GIF: missing color table or invalid dimensions");
            return false;
        }

        if (pos >= size) { set_err(err, "GIF: missing LZW min code size"); return false; }
        const int min_code_size = data[pos++];
        if (min_code_size < 2 || min_code_size > 11) {
            set_err(err, "GIF: invalid LZW min code size");
            return false;
        }

        std::vector<uint8_t> lzw;
        while (pos < size) {
            uint8_t blk_len = data[pos++];
            if (blk_len == 0) break;
            if (pos + blk_len > size) { set_err(err, "GIF: truncated LZW sub-block"); return false; }
            lzw.insert(lzw.end(), data + pos, data + pos + blk_len);
            pos += blk_len;
        }

        // LZW decode
        const int clear_code = 1 << min_code_size;
        const int eoi_code = clear_code + 1;
        int code_size = min_code_size + 1;
        int next_code = eoi_code + 1;

        std::array<int16_t, 4096> prefix{};
        std::array<uint8_t, 4096> suffix{};
        for (int i = 0; i < clear_code; ++i) {
            prefix[i] = -1;
            suffix[i] = static_cast<uint8_t>(i);
        }

        std::vector<uint8_t> indices;
        indices.reserve(static_cast<size_t>(img_w) * img_h);

        uint32_t bit_buf = 0;
        int bit_cnt = 0;
        size_t lzw_pos = 0;
        auto read_code = [&](int& code) -> bool {
            while (bit_cnt < code_size && lzw_pos < lzw.size()) {
                bit_buf |= static_cast<uint32_t>(lzw[lzw_pos++]) << bit_cnt;
                bit_cnt += 8;
            }
            if (bit_cnt < code_size) return false;
            code = static_cast<int>(bit_buf & ((1u << code_size) - 1u));
            bit_buf >>= code_size;
            bit_cnt -= code_size;
            return true;
        };

        int old_code = -1;
        uint8_t first_char = 0;
        std::vector<uint8_t> stack;
        int code = 0;
        while (read_code(code)) {
            if (code == clear_code) {
                code_size = min_code_size + 1;
                next_code = eoi_code + 1;
                old_code = -1;
                continue;
            }
            if (code == eoi_code) break;

            int cur = code;
            stack.clear();
            if (cur == next_code && old_code >= 0) {
                stack.push_back(first_char);
                cur = old_code;
            } else if (cur > next_code) {
                break;
            }
            while (cur >= clear_code && stack.size() < 4096) {
                stack.push_back(suffix[cur]);
                cur = prefix[cur];
            }
            if (cur < 0 || cur >= clear_code) break;
            first_char = suffix[cur];
            stack.push_back(first_char);
            for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
                if (indices.size() < static_cast<size_t>(img_w) * img_h) {
                    indices.push_back(*it);
                }
            }

            if (old_code >= 0 && next_code < 4096) {
                prefix[next_code] = static_cast<int16_t>(old_code);
                suffix[next_code] = first_char;
                ++next_code;
                if (next_code == (1 << code_size) && code_size < 12) {
                    ++code_size;
                }
            }
            old_code = code;
        }

        out.width = canvas_w;
        out.height = canvas_h;
        out.channels = 3;
        out.format = "gif";
        out.rgb.assign(static_cast<size_t>(canvas_w) * canvas_h * 3, 0);
        if (static_cast<size_t>(bg_idx) * 3 + 2 < ct.size()) {
            for (size_t i = 0; i < static_cast<size_t>(canvas_w) * canvas_h; ++i) {
                out.rgb[i * 3 + 0] = ct[bg_idx * 3 + 0];
                out.rgb[i * 3 + 1] = ct[bg_idx * 3 + 1];
                out.rgb[i * 3 + 2] = ct[bg_idx * 3 + 2];
            }
        }

        auto write_row = [&](int src_row, int dst_local_y) {
            int dy = img_y + dst_local_y;
            if (dy < 0 || dy >= canvas_h) return;
            for (int x = 0; x < img_w; ++x) {
                int dx = img_x + x;
                if (dx < 0 || dx >= canvas_w) continue;
                size_t si = static_cast<size_t>(src_row) * img_w + x;
                if (si >= indices.size()) break;
                uint8_t cidx = indices[si];
                if (static_cast<size_t>(cidx) * 3 + 2 < ct.size()) {
                    size_t di = (static_cast<size_t>(dy) * canvas_w + dx) * 3;
                    out.rgb[di + 0] = ct[cidx * 3 + 0];
                    out.rgb[di + 1] = ct[cidx * 3 + 1];
                    out.rgb[di + 2] = ct[cidx * 3 + 2];
                }
            }
        };

        if (!interlaced) {
            for (int y = 0; y < img_h; ++y) write_row(y, y);
        } else {
            static constexpr int y_start[4] = {0, 4, 2, 1};
            static constexpr int y_step[4] = {8, 8, 4, 2};
            int src_row = 0;
            for (int pass = 0; pass < 4; ++pass) {
                for (int y = y_start[pass]; y < img_h; y += y_step[pass]) {
                    write_row(src_row++, y);
                }
            }
        }
        return true;
    }

    set_err(err, "GIF: no image frame found");
    return false;
}

// ============================================================================
// WebP Decoder (uses libwebpdecoder WebPDecodeRGBInto)
// ============================================================================

bool decode_webp(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    if (size < 12 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WEBP", 4) != 0) {
        set_err(err, "WebP: invalid RIFF/WEBP signature");
        return false;
    }
    int width = 0, height = 0;
    if (!WebPGetInfo(data, size, &width, &height) ||
        width <= 0 || height <= 0 || width > 32768 || height > 32768) {
        set_err(err, "WebP: invalid header or dimensions");
        return false;
    }
    const size_t stride = static_cast<size_t>(width) * 3;
    const size_t rgb_bytes = stride * static_cast<size_t>(height);
    out.width = width;
    out.height = height;
    out.channels = 3;
    out.format = "webp";
    out.rgb.resize(rgb_bytes);
    if (!WebPDecodeRGBInto(data, size, out.rgb.data(), rgb_bytes, static_cast<int>(stride))) {
        out.rgb.clear();
        set_err(err, "WebP: decode failed");
        return false;
    }
    return true;
}

// Catmull-Rom cubic kernel (a = -0.5, matches Pillow BICUBIC)
inline float cubic_weight(float x) {
    constexpr float a = -0.5f;
    x = std::fabs(x);
    if (x < 1.0f) {
        return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    }
    if (x < 2.0f) {
        return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    }
    return 0.0f;
}

}  // namespace

// ============================================================================
// Hashing
// ============================================================================

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) {
    static constexpr uint32_t kRoundK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    auto rotr = [](uint32_t x, int n) -> uint32_t {
        return (x >> n) | (x << (32 - n));
    };

    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    const uint64_t total_bits = static_cast<uint64_t>(len) * 8ULL;
    const size_t pad_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> msg(pad_len, 0);
    if (len > 0 && data != nullptr) {
        std::memcpy(msg.data(), data, len);
    }
    msg[len] = 0x80u;
    for (int i = 0; i < 8; ++i) {
        msg[pad_len - 1 - i] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xFFu);
    }

    for (size_t off = 0; off < pad_len; off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = read_be32(msg.data() + off + i * 4);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + kRoundK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

uint64_t sha256_u64(const uint8_t* data, size_t len) {
    auto d = sha256_bytes(data, len);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v = (v << 8) | static_cast<uint64_t>(d[i]);
    }
    return v;
}

// ============================================================================
// Base64 & Data URI
// ============================================================================

bool base64_decode(std::string_view input, std::vector<uint8_t>& out, std::string* err) {
    out.clear();
    out.reserve((input.size() * 3) / 4);

    auto val_of = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };

    uint32_t acc = 0;
    int bits = 0;
    bool seen_pad = false;
    for (unsigned char c : input) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) {
            set_err(err, "base64: unexpected character after padding");
            return false;
        }
        int v = val_of(c);
        if (v < 0) {
            set_err(err, "base64: invalid character");
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool parse_data_image_uri(std::string_view uri, ParsedImageUri& out, std::string* err) {
    out = {};
    while (!uri.empty() && std::isspace(static_cast<unsigned char>(uri.front()))) uri.remove_prefix(1);
    while (!uri.empty() && std::isspace(static_cast<unsigned char>(uri.back()))) uri.remove_suffix(1);

    if (uri.size() < 5 || !iequals(uri.substr(0, 5), "data:")) {
        set_err(err, "data URI: missing 'data:' prefix");
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        set_err(err, "data URI: missing comma separator");
        return false;
    }

    const std::string_view meta = uri.substr(5, comma - 5);
    const std::string_view payload = uri.substr(comma + 1);

    bool is_b64 = false;
    size_t pos = 0;
    bool first = true;
    while (pos <= meta.size()) {
        size_t semi = meta.find(';', pos);
        std::string_view tok = (semi == std::string_view::npos)
            ? meta.substr(pos)
            : meta.substr(pos, semi - pos);
        if (first) {
            first = false;
            out.mime_type = tok.empty() ? "application/octet-stream" : std::string(tok);
        } else if (iequals(tok, "base64")) {
            is_b64 = true;
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }

    if (!is_b64) {
        set_err(err, "data URI: only base64 data URIs are supported");
        return false;
    }

    out.is_data_uri = true;
    return base64_decode(payload, out.bytes, err);
}

#ifdef QWEN4_HAVE_ROCJPEG
enum class RocJpegMode : uint8_t {
    Disabled = 0,
    Auto = 1,
    Force = 2,
};

RocJpegMode get_rocjpeg_mode() {
    const char* env = std::getenv("QWEN4_ROCJPEG");
    if (!env || env[0] == '\0') return RocJpegMode::Auto;
    std::string_view v(env);
    if (v == "0" || iequals(v, "off") || iequals(v, "false") || iequals(v, "no")) {
        return RocJpegMode::Disabled;
    }
    if (v == "1" || iequals(v, "on") || iequals(v, "true") || iequals(v, "yes")) {
        return RocJpegMode::Force;
    }
    return RocJpegMode::Auto;
}

// Fast zero-allocation JPEG header pre-check so progressive/CMYK/small JPEGs skip VCN entirely.
bool is_baseline_jpeg_eligible_for_vcn(const uint8_t* data, size_t size, size_t min_pixels) {
    if (size < 4 || data[0] != 0xFF || data[1] != 0xD8) return false;
    size_t pos = 2;
    bool has_adobe_rgb = false;
    while (pos < size) {
        while (pos < size && data[pos] != 0xFF) ++pos;
        while (pos < size && data[pos] == 0xFF) ++pos;
        if (pos >= size) return false;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0xDA) return false;  // EOI or SOS before SOF
        if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD8)) continue;
        if (pos + 2 > size) return false;
        const uint16_t seg_len = read_be16(data + pos);
        if (seg_len < 2 || pos + seg_len > size) return false;
        const uint8_t* seg = data + pos + 2;
        const size_t payload_len = seg_len - 2;
        pos += seg_len;
        if (marker == 0xEE && payload_len >= 12 && std::memcmp(seg, "Adobe", 5) == 0) {
            if (seg[11] == 0) has_adobe_rgb = true;
        } else if (marker == 0xC0) {
            if (payload_len < 6) return false;
            const int precision = seg[0];
            const int h = read_be16(seg + 1);
            const int w = read_be16(seg + 3);
            const int ncomp = seg[5];
            if (precision != 8 || w <= 0 || h <= 0 || (ncomp != 1 && ncomp != 3)) return false;
            if (ncomp == 3 && has_adobe_rgb) return false;
            return static_cast<size_t>(w) * static_cast<size_t>(h) >= min_pixels;
        } else if (marker == 0xC1 || marker == 0xC2 || marker == 0xC3) {
            return false;  // Extended, progressive, or lossless -> use CPU decoder
        }
    }
    return false;
}

class RocJpegHwDecoder {
public:
    static RocJpegHwDecoder& instance() {
        static RocJpegHwDecoder inst;
        return inst;
    }

    ~RocJpegHwDecoder() {
        if (stream_) {
            (void)rocJpegStreamDestroy(stream_);
            stream_ = nullptr;
        }
        if (handle_) {
            (void)rocJpegDestroy(handle_);
            handle_ = nullptr;
        }
    }

    bool try_decode(const uint8_t* data, size_t size, DecodedImage& out, RocJpegMode mode) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ensure_init_locked(mode)) return false;

        if (rocJpegStreamParse(data, size, stream_) != ROCJPEG_STATUS_SUCCESS) {
            return false;
        }
        uint8_t ncomp = 0;
        RocJpegChromaSubsampling sub = ROCJPEG_CSS_UNKNOWN;
        uint32_t widths[ROCJPEG_MAX_COMPONENT]{};
        uint32_t heights[ROCJPEG_MAX_COMPONENT]{};
        if (rocJpegGetImageInfo(handle_, stream_, &ncomp, &sub, widths, heights) != ROCJPEG_STATUS_SUCCESS) {
            return false;
        }
        if ((ncomp != 1 && ncomp != 3) || sub == ROCJPEG_CSS_UNKNOWN) {
            return false;
        }
        const uint32_t w = widths[0];
        const uint32_t h = heights[0];
        if (w == 0 || h == 0 || w > 16384 || h > 16384) {
            return false;
        }
#ifdef QWEN4_HAVE_ROCJPEG_CAPS
        if (caps_valid_) {
            if (w < caps_.min_width || h < caps_.min_height ||
                w > caps_.max_width || h > caps_.max_height) {
                return false;
            }
            const uint32_t sub_idx = static_cast<uint32_t>(sub);
            if (sub_idx >= ROCJPEG_NUM_CHROMA_SUBSAMPLINGS ||
                (caps_.subsampling_mask & (1u << sub_idx)) == 0) {
                return false;
            }
        }
#endif

        const size_t rgb_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < rgb_bytes + (64u << 20)) {
            return false;
        }

        void* d_rgb = nullptr;
        if (hipMalloc(&d_rgb, rgb_bytes) != hipSuccess || !d_rgb) {
            (void)hipGetLastError();
            return false;
        }
        struct DevBufGuard {
            void* p;
            ~DevBufGuard() { if (p) (void)hipFree(p); }
        } guard{d_rgb};

        RocJpegImage img{};
        img.channel[0] = static_cast<uint8_t*>(d_rgb);
        img.pitch[0] = w * 3u;
        RocJpegDecodeParams params{};
        params.output_format = ROCJPEG_OUTPUT_RGB;

        if (rocJpegDecode(handle_, stream_, &params, &img) != ROCJPEG_STATUS_SUCCESS) {
            return false;
        }

        out.width = static_cast<int>(w);
        out.height = static_cast<int>(h);
        out.channels = 3;
        out.format = "jpeg";
        out.rgb.resize(rgb_bytes);
        if (hipMemcpy(out.rgb.data(), d_rgb, rgb_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            out.rgb.clear();
            (void)hipGetLastError();
            return false;
        }
        return true;
    }

private:
    bool ensure_init_locked(RocJpegMode mode) {
        if (handle_ && stream_) return true;
        if (init_failed_) return false;

        // Guard VRAM headroom before initializing VCN context (~146 MiB resident once created).
        const size_t min_free = (mode == RocJpegMode::Force) ? (256u << 20) : (512u << 20);
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < min_free) {
            return false;  // Temporary skip (don't latch init_failed_ in case VRAM frees later)
        }

        if (rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0, &handle_) != ROCJPEG_STATUS_SUCCESS || !handle_) {
            handle_ = nullptr;
            init_failed_ = true;
            return false;
        }
#ifdef QWEN4_HAVE_ROCJPEG_CAPS
        if (rocJpegGetDecoderCaps(handle_, &caps_) == ROCJPEG_STATUS_SUCCESS) {
            caps_valid_ = true;
            const bool supports_baseline =
                caps_.is_supported != 0 &&
                (caps_.coding_process_mask & (1u << ROCJPEG_CODING_PROCESS_BASELINE)) != 0 &&
                (caps_.output_format_mask & (1u << ROCJPEG_OUTPUT_RGB)) != 0;
            if (!supports_baseline) {
                (void)rocJpegDestroy(handle_);
                handle_ = nullptr;
                init_failed_ = true;
                return false;
            }
        }
#endif
        if (rocJpegStreamCreate(&stream_) != ROCJPEG_STATUS_SUCCESS || !stream_) {
            stream_ = nullptr;
            (void)rocJpegDestroy(handle_);
            handle_ = nullptr;
            init_failed_ = true;
            return false;
        }
        return true;
    }

    std::mutex mu_;
    RocJpegHandle handle_ = nullptr;
    RocJpegStreamHandle stream_ = nullptr;
#ifdef QWEN4_HAVE_ROCJPEG_CAPS
    RocJpegDecodeCaps caps_{};
    bool caps_valid_ = false;
#endif
    bool init_failed_ = false;
};

bool try_decode_jpeg_rocjpeg(const uint8_t* data, size_t size, DecodedImage& out) {
    const RocJpegMode mode = get_rocjpeg_mode();
    if (mode == RocJpegMode::Disabled) return false;
    const size_t min_pixels = (mode == RocJpegMode::Force) ? 1u : (512u * 512u);
    if (!is_baseline_jpeg_eligible_for_vcn(data, size, min_pixels)) return false;
    return RocJpegHwDecoder::instance().try_decode(data, size, out, mode);
}
#endif

// ============================================================================
// Unified Image Decoding
// ============================================================================

bool decode_image(const uint8_t* data, size_t size, DecodedImage& out, std::string* err) {
    out = {};
    if (!data || size < 4) {
        set_err(err, "decode_image: empty or too short input");
        return false;
    }

    bool ok = false;
    if (size >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47) {
        ok = decode_png(data, size, out, err);
    } else if (data[0] == 0xFF && data[1] == 0xD8) {
#ifdef QWEN4_HAVE_ROCJPEG
        ok = try_decode_jpeg_rocjpeg(data, size, out);
        if (!ok) {
            out = {};
            ok = decode_jpeg(data, size, out, err);
        }
#else
        ok = decode_jpeg(data, size, out, err);
#endif
    } else if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) {
        ok = decode_webp(data, size, out, err);
    } else if (data[0] == 'B' && data[1] == 'M') {
        ok = decode_bmp(data, size, out, err);
    } else if (size >= 6 && (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0)) {
        ok = decode_gif(data, size, out, err);
    } else if (data[0] == 'P' && data[1] >= '1' && data[1] <= '6') {
        ok = decode_pnm(data, size, out, err);
    } else {
        set_err(err, "decode_image: unrecognized image magic bytes");
        return false;
    }

    if (ok) {
        out.fnv1a_hash = fnv1a_64(data, size);
        out.sha256 = sha256_bytes(data, size);
        uint64_t s64 = 0;
        for (int i = 0; i < 8; ++i) s64 = (s64 << 8) | static_cast<uint64_t>(out.sha256[i]);
        out.content_hash = s64 ^ (out.fnv1a_hash * 0x9e3779b97f4a7c15ULL);
        if (out.content_hash == 0) out.content_hash = 1;
    }
    return ok;
}

bool decode_image(const std::vector<uint8_t>& data, DecodedImage& out, std::string* err) {
    return decode_image(data.data(), data.size(), out, err);
}

bool image_bytes_from_uri_or_base64(std::string_view input, std::vector<uint8_t>& out, std::string* err) {
    while (!input.empty() && std::isspace(static_cast<unsigned char>(input.front()))) input.remove_prefix(1);
    if (input.size() >= 5 && iequals(input.substr(0, 5), "data:")) {
        ParsedImageUri parsed;
        if (!parse_data_image_uri(input, parsed, err)) return false;
        out = std::move(parsed.bytes);
        return true;
    }
    if (input.rfind("http://", 0) == 0 || input.rfind("https://", 0) == 0) {
        set_err(err, "decode_image_from_uri_or_base64: remote URLs disallowed (zero-network policy)");
        return false;
    }
    return base64_decode(input, out, err);
}

bool decode_image_from_uri_or_base64(std::string_view input, DecodedImage& out, std::string* err) {
    std::vector<uint8_t> raw;
    return image_bytes_from_uri_or_base64(input, raw, err) && decode_image(raw, out, err);
}

bool decode_image_file(const std::string& path, DecodedImage& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        set_err(err, "decode_image_file: cannot open file: " + path);
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        set_err(err, "decode_image_file: empty file: " + path);
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        set_err(err, "decode_image_file: read failed: " + path);
        return false;
    }
    return decode_image(buf, out, err);
}

// ============================================================================
// Qwen4-VL Smart Resize & Bicubic Preprocess & 3D Patchify
// ============================================================================

std::pair<int, int> compute_smart_resize(int height, int width, const SmartResizeConfig& cfg) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("compute_smart_resize: height and width must be positive");
    }
    const int factor = std::max(1, cfg.factor);
    const double aspect = static_cast<double>(std::max(height, width)) /
                          static_cast<double>(std::min(height, width));
    if (aspect > 200.0) {
        throw std::invalid_argument("compute_smart_resize: aspect ratio exceeds 200:1");
    }

    int h_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(height) / factor)) * factor);
    int w_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(width) / factor)) * factor);

    const double pixels = static_cast<double>(h_bar) * static_cast<double>(w_bar);
    if (pixels > static_cast<double>(cfg.max_pixels)) {
        const double beta = std::sqrt((static_cast<double>(height) * width) / static_cast<double>(cfg.max_pixels));
        h_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
    } else if (pixels < static_cast<double>(cfg.min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(cfg.min_pixels) / (static_cast<double>(height) * width));
        h_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(height) * beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(width) * beta / factor)) * factor);
    }

    return {h_bar, w_bar};
}

std::vector<uint8_t> resize_rgb_bicubic(const uint8_t* src_rgb, int src_w, int src_h, int dst_w, int dst_h) {
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        throw std::invalid_argument("resize_rgb_bicubic: dimensions must be positive");
    }
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(src_rgb, src_rgb + static_cast<size_t>(src_w) * src_h * 3);
    }

    // Separable Catmull-Rom bicubic resize
    std::vector<float> horiz(static_cast<size_t>(src_h) * dst_w * 3, 0.0f);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (int dx = 0; dx < dst_w; ++dx) {
        const float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
        const int ix = static_cast<int>(std::floor(sx));
        const float fx = sx - static_cast<float>(ix);
        float w[4];
        int xs[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            xs[k] = std::clamp(ix - 1 + k, 0, src_w - 1);
            w[k] = cubic_weight(fx - static_cast<float>(k - 1));
            wsum += w[k];
        }
        const float inv_w = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k) w[k] *= inv_w;

        for (int y = 0; y < src_h; ++y) {
            const uint8_t* row = src_rgb + static_cast<size_t>(y) * src_w * 3;
            float* out_px = horiz.data() + (static_cast<size_t>(y) * dst_w + dx) * 3;
            for (int c = 0; c < 3; ++c) {
                out_px[c] = w[0] * row[xs[0] * 3 + c] +
                            w[1] * row[xs[1] * 3 + c] +
                            w[2] * row[xs[2] * 3 + c] +
                            w[3] * row[xs[3] * 3 + c];
            }
        }
    }

    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * dst_h * 3);
    for (int dy = 0; dy < dst_h; ++dy) {
        const float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int iy = static_cast<int>(std::floor(sy));
        const float fy = sy - static_cast<float>(iy);
        float w[4];
        int ys[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            ys[k] = std::clamp(iy - 1 + k, 0, src_h - 1);
            w[k] = cubic_weight(fy - static_cast<float>(k - 1));
            wsum += w[k];
        }
        const float inv_w = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k) w[k] *= inv_w;

        for (int dx = 0; dx < dst_w; ++dx) {
            uint8_t* out_px = dst.data() + (static_cast<size_t>(dy) * dst_w + dx) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = w[0] * horiz[(static_cast<size_t>(ys[0]) * dst_w + dx) * 3 + c] +
                          w[1] * horiz[(static_cast<size_t>(ys[1]) * dst_w + dx) * 3 + c] +
                          w[2] * horiz[(static_cast<size_t>(ys[2]) * dst_w + dx) * 3 + c] +
                          w[3] * horiz[(static_cast<size_t>(ys[3]) * dst_w + dx) * 3 + c];
                out_px[c] = clamp_f_u8(v);
            }
        }
    }
    return dst;
}

PreprocessedImage preprocess_image_for_qwen4(const DecodedImage& img, const VisionPreprocessConfig& cfg) {
    if (img.width <= 0 || img.height <= 0 ||
        img.rgb.size() < static_cast<size_t>(img.width) * img.height * 3) {
        throw std::invalid_argument("preprocess_image_for_qwen4: invalid DecodedImage");
    }

    auto [res_h, res_w] = compute_smart_resize(img.height, img.width, cfg.resize);
    std::vector<uint8_t> resized = resize_rgb_bicubic(img.rgb.data(), img.width, img.height, res_w, res_h);

    const int P = cfg.patch_size;
    const int Tp = cfg.temporal_patch_size;
    const int M = cfg.spatial_merge_size;

    if (res_h % (P * M) != 0 || res_w % (P * M) != 0) {
        throw std::runtime_error("preprocess_image_for_qwen4: resized dims not divisible by patch_size * merge_size");
    }

    PreprocessedImage out;
    out.orig_width = img.width;
    out.orig_height = img.height;
    out.resized_width = res_w;
    out.resized_height = res_h;
    out.grid_t = 1;
    out.grid_h = res_h / P;
    out.grid_w = res_w / P;
    out.grid_h_merged = out.grid_h / M;
    out.grid_w_merged = out.grid_w / M;
    out.patch_dim = 3 * Tp * P * P;  // 1536
    out.content_hash = img.content_hash;
    if (out.content_hash == 0) {
        out.content_hash = fnv1a_64(img.rgb.data(), img.rgb.size());
        if (out.content_hash == 0) out.content_hash = 1;
    }

    const int total_patches = out.num_patches();
    out.patches_fp32.resize(static_cast<size_t>(total_patches) * out.patch_dim);
    out.patches_bf16.resize(static_cast<size_t>(total_patches) * out.patch_dim);

    // Pre-normalize full image into [3, res_h, res_w] float planes
    std::vector<float> planes(static_cast<size_t>(3) * res_h * res_w);
    const float inv_255 = 1.0f / 255.0f;
    for (int y = 0; y < res_h; ++y) {
        for (int x = 0; x < res_w; ++x) {
            const size_t src_i = (static_cast<size_t>(y) * res_w + x) * 3;
            const size_t px_i = static_cast<size_t>(y) * res_w + x;
            for (int c = 0; c < 3; ++c) {
                planes[static_cast<size_t>(c) * res_h * res_w + px_i] =
                    (static_cast<float>(resized[src_i + c]) * inv_255 - cfg.mean[c]) / cfg.std[c];
            }
        }
    }

    // Pack patches in spatial-merge block order: (grid_t=1, bh, bw, mh, mw)
    // Inner layout per patch: [C=3, Tp=2, P_h=16, P_w=16] matching patch_embed.proj.weight [1152, 3, 2, 16, 16]
    size_t patch_idx = 0;
    for (int bh = 0; bh < out.grid_h_merged; ++bh) {
        for (int bw = 0; bw < out.grid_w_merged; ++bw) {
            for (int mh = 0; mh < M; ++mh) {
                for (int mw = 0; mw < M; ++mw) {
                    const int pr = bh * M + mh;
                    const int pc = bw * M + mw;
                    float* dst_f32 = out.patches_fp32.data() + patch_idx * out.patch_dim;
                    uint16_t* dst_bf16 = out.patches_bf16.data() + patch_idx * out.patch_dim;

                    for (int c = 0; c < 3; ++c) {
                        const float* plane = planes.data() + static_cast<size_t>(c) * res_h * res_w;
                        for (int py = 0; py < P; ++py) {
                            const int y = pr * P + py;
                            for (int px = 0; px < P; ++px) {
                                const int x = pc * P + px;
                                const float val = plane[static_cast<size_t>(y) * res_w + x];
                                const uint16_t bval = f32_to_bf16_bits(val);
                                // Duplicate across temporal_patch_size (Tp = 2)
                                for (int tp = 0; tp < Tp; ++tp) {
                                    const size_t inner = ((static_cast<size_t>(c) * Tp + tp) * P + py) * P + px;
                                    dst_f32[inner] = val;
                                    dst_bf16[inner] = bval;
                                }
                            }
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }

    return out;
}

}  // namespace qwen4
