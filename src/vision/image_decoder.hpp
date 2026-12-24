#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwen4 {

struct ParsedImageUri {
    std::string mime_type;
    std::vector<uint8_t> bytes;
    bool is_data_uri = false;
};

struct DecodedImage {
    int width = 0;
    int height = 0;
    int channels = 3;                 // Always decoded to 3-channel RGB8
    std::vector<uint8_t> rgb;         // [height * width * 3] row-major RGB
    uint64_t content_hash = 0;        // 64-bit hash derived from raw encoded image bytes
    uint64_t fnv1a_hash = 0;          // 64-bit FNV-1a of raw encoded image bytes
    std::array<uint8_t, 32> sha256{}; // Full SHA-256 of raw encoded image bytes
    std::string format;               // "png", "jpeg", "bmp", "ppm", "gif"
};

struct SmartResizeConfig {
    int factor = 32;          // patch_size (16) * spatial_merge_size (2)
    int min_pixels = 65536;   // preprocessor_config.json shortest_edge
    int max_pixels = 1003520; // ~1280 * 28 * 28 default cap (configurable up to 16777216)
};

struct VisionPreprocessConfig {
    SmartResizeConfig resize{};
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

// Preprocessed patches ready for Qwen4VisionEncoder:
//   - Patches are ordered in Qwen4 spatial-merge block order:
//       (grid_t, grid_h / merge, grid_w / merge, merge_h, merge_w)
//     so each group of 4 consecutive patches forms one 2x2 merged visual token.
//   - Each patch has patch_dim = 3 * temporal_patch_size * patch_size * patch_size = 1536
//     elements in layout [C=3, T_p=2, P_h=16, P_w=16].
struct PreprocessedImage {
    int orig_width = 0;
    int orig_height = 0;
    int resized_width = 0;
    int resized_height = 0;
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int grid_h_merged = 0;
    int grid_w_merged = 0;
    int patch_dim = 1536;
    uint64_t content_hash = 0;
    std::vector<float> patches_fp32;     // [num_patches() * patch_dim]
    std::vector<uint16_t> patches_bf16;  // [num_patches() * patch_dim]

    int num_patches() const { return grid_t * grid_h * grid_w; }
    int num_visual_tokens() const { return grid_t * grid_h_merged * grid_w_merged; }
};

// Hashing utilities
uint64_t fnv1a_64(const uint8_t* data, size_t len);
std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len);
uint64_t sha256_u64(const uint8_t* data, size_t len);

// Base64 & data URI utilities
bool base64_decode(std::string_view input, std::vector<uint8_t>& out, std::string* err = nullptr);
bool parse_data_image_uri(std::string_view uri, ParsedImageUri& out, std::string* err = nullptr);
// Encoded bytes of a data: URI or of plain base64. Remote URLs are refused.
bool image_bytes_from_uri_or_base64(std::string_view input, std::vector<uint8_t>& out, std::string* err = nullptr);

// Zero-network image decoders (PNG, baseline/progressive JPEG, WebP, BMP, PPM/PGM/PBM, GIF)
bool decode_image(const uint8_t* data, size_t size, DecodedImage& out, std::string* err = nullptr);
bool decode_image(const std::vector<uint8_t>& data, DecodedImage& out, std::string* err = nullptr);
bool decode_image_from_uri_or_base64(std::string_view input, DecodedImage& out, std::string* err = nullptr);
bool decode_image_file(const std::string& path, DecodedImage& out, std::string* err = nullptr);

// Qwen4-VL smart resize + bicubic resize + RGB normalization + 3D spatial-merge patchify
std::pair<int, int> compute_smart_resize(int height, int width, const SmartResizeConfig& cfg = {});
std::vector<uint8_t> resize_rgb_bicubic(const uint8_t* src_rgb, int src_w, int src_h, int dst_w, int dst_h);
PreprocessedImage preprocess_image_for_qwen4(const DecodedImage& img, const VisionPreprocessConfig& cfg = {});

}  // namespace qwen4
