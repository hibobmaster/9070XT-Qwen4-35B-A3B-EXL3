#pragma once

#include "core/hip_utils.hpp"
#include "loader/checkpoint_loader.hpp"
#include "model/qwen4_model.hpp"
#include "vision/image_decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

struct Qwen4VisionConfig {
    int depth = 27;
    int hidden_size = 1152;
    int num_heads = 16;
    int head_dim = 72;
    int rotary_dim = 36;
    int intermediate_size = 4304;
    int in_channels = 3;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int num_position_embeddings = 2304;
    int pos_embed_grid_side = 48;
    int out_hidden_size = 2048;
    float norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool layer_streaming = true;
};

struct VisionEncodeStats {
    float pcie_stage_ms = 0.0f;
    float compute_ms = 0.0f;
    float total_ms = 0.0f;
    int num_patches = 0;
    int num_visual_tokens = 0;
    size_t peak_weight_vram_bytes = 0;
    bool used_real_weights = false;
    bool used_layer_streaming = false;
};

// HIP Vision Transformer kernels (in qwen4_vision_kernels.hip)
namespace vision_kernels {

void add_patch_bias_and_pos_embed_bf16(
    uint16_t* d_hidden,          // [N, D] BF16 (updated in-place)
    const uint16_t* d_bias,      // [D] BF16
    const uint16_t* d_pos_embed, // [pos_side * pos_side, D] BF16
    int N,
    int grid_h,
    int grid_w,
    int merge_size,
    int pos_side,
    int D,
    hipStream_t stream = nullptr);

void layernorm_bf16(
    const uint16_t* d_in,     // [N, D] BF16
    const uint16_t* d_weight, // [D] BF16
    const uint16_t* d_bias,   // [D] BF16
    uint16_t* d_out,          // [N, D] BF16
    int N,
    int D,
    float eps = 1e-6f,
    hipStream_t stream = nullptr);

void qkv_bias_rope_bf16(
    const uint16_t* d_qkv_raw, // [N, 3 * num_heads * head_dim] BF16
    const uint16_t* d_bias,    // [3 * num_heads * head_dim] BF16
    uint16_t* d_q,             // [num_heads, N, head_dim] BF16
    uint16_t* d_k,             // [num_heads, N, head_dim] BF16
    uint16_t* d_v,             // [num_heads, N, head_dim] BF16
    int N,
    int grid_h,
    int grid_w,
    int merge_size,
    int num_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta = 10000.0f,
    hipStream_t stream = nullptr);

void flash_attn_bidirectional_bf16(
    const uint16_t* d_q, // [num_heads, N, head_dim] BF16
    const uint16_t* d_k, // [num_heads, N, head_dim] BF16
    const uint16_t* d_v, // [num_heads, N, head_dim] BF16
    uint16_t* d_out,     // [N, num_heads * head_dim] BF16
    int N,
    int num_heads,
    int head_dim,
    hipStream_t stream = nullptr);

void add_bias_residual_bf16(
    uint16_t* d_residual,    // [N, D] BF16 (updated in-place += d_proj + d_bias)
    const uint16_t* d_proj,  // [N, D] BF16
    const uint16_t* d_bias,  // [D] BF16
    int N,
    int D,
    hipStream_t stream = nullptr);

void bias_gelu_tanh_bf16(
    uint16_t* d_hidden,     // [N, D] BF16 (in-place)
    const uint16_t* d_bias, // [D] BF16
    int N,
    int D,
    hipStream_t stream = nullptr);

void bias_gelu_exact_bf16(
    uint16_t* d_hidden,     // [N, D] BF16 (in-place)
    const uint16_t* d_bias, // [D] BF16
    int N,
    int D,
    hipStream_t stream = nullptr);

void add_bias_bf16_to_fp16(
    const uint16_t* d_in,   // [N, D] BF16
    const uint16_t* d_bias, // [D] BF16
    uint16_t* d_out_fp16,   // [N, D] IEEE FP16
    int N,
    int D,
    hipStream_t stream = nullptr);

}  // namespace vision_kernels

// Qwen4 Vision Transformer Encoder:
//   - Streams BF16 ViT weights (~852 MiB) from pinned host RAM on demand via OnDemandVisionStreamer
//   - Executes full 27-layer ViT + bilinear pos_embed + 2D RoPE + 2x2 spatial merger via rocBLAS & HIP kernels
//   - Releases GPU weights and scratch buffers immediately via RAII after returning VisualEmbedSpan
//   - Supports synthetic deterministic encoding when checkpoint weights are not loaded
class Qwen4VisionEncoder {
public:
    Qwen4VisionEncoder();
    ~Qwen4VisionEncoder();
    Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
    Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

    // Bind an already-loaded OnDemandVisionStreamer (real checkpoint weights in pinned RAM)
    void init_from_streamer(OnDemandVisionStreamer* streamer, const Qwen4VisionConfig& cfg = {});

    // Convenience: open SafetensorsRepo (or use an existing one) and load model.visual.* into owned streamer
    void load_from_repo(const SafetensorsRepo& repo, const Qwen4VisionConfig& cfg = {});
    void load_from_checkpoint(const std::string& model_dir, const Qwen4VisionConfig& cfg = {});

    // Synthetic mode (no checkpoint needed — useful for unit tests)
    void init_synthetic(const Qwen4VisionConfig& cfg = {});

    bool has_real_weights() const {
        return streamer_ != nullptr && streamer_->is_loaded();
    }
    const Qwen4VisionConfig& config() const { return cfg_; }

    // Encode a PreprocessedImage into VisualEmbedSpan ([N/4, 2048] FP16 embeddings).
    // In real-weight mode, stages weights to GPU, runs ViT + Merger, copies FP16 embeddings to host,
    // and immediately releases GPU weights and scratch via RAII before returning.
    VisualEmbedSpan encode(const PreprocessedImage& img,
                           size_t start_pos = 0,
                           hipStream_t stream = nullptr,
                           VisionEncodeStats* stats = nullptr);

    // Convenience end-to-end helpers: decode raw image bytes / data URI -> preprocess -> encode
    VisualEmbedSpan encode_image_bytes(const uint8_t* data, size_t size,
                                       size_t start_pos = 0,
                                       const VisionPreprocessConfig& pre_cfg = {},
                                       hipStream_t stream = nullptr,
                                       VisionEncodeStats* stats = nullptr);

    VisualEmbedSpan encode_image_uri(std::string_view uri_or_b64,
                                     size_t start_pos = 0,
                                     const VisionPreprocessConfig& pre_cfg = {},
                                     hipStream_t stream = nullptr,
                                     VisionEncodeStats* stats = nullptr);

private:
    VisualEmbedSpan encode_real_gpu(const PreprocessedImage& img,
                                    size_t start_pos,
                                    hipStream_t stream,
                                    VisionEncodeStats* stats);

    VisualEmbedSpan encode_synthetic(const PreprocessedImage& img,
                                     size_t start_pos,
                                     VisionEncodeStats* stats);

    void ensure_runtime_resources();

    Qwen4VisionConfig cfg_{};
    OnDemandVisionStreamer* streamer_ = nullptr;
    std::unique_ptr<OnDemandVisionStreamer> owned_streamer_;
    std::unique_ptr<SafetensorsRepo> owned_repo_;
    void* rocblas_handle_ = nullptr;
    hipStream_t compute_stream_ = nullptr;
    hipStream_t dma_stream_ = nullptr;
    hipEvent_t dma_done_ev_[2] = {nullptr, nullptr};
    hipEvent_t compute_done_ev_[2] = {nullptr, nullptr};
};

}  // namespace qwen4
