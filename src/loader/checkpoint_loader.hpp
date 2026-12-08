#pragma once

#include "core/hip_utils.hpp"
#include "loader/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct CheckpointInventory {
    size_t num_shards = 0;
    size_t num_tensors = 0;
    size_t exl3_linear_count = 0;
    size_t gpu_language_bytes = 0;
    size_t vision_bf16_bytes = 0;
    size_t host_embed_bytes = 0;
    size_t host_engram_bytes = 0;
    size_t vision_tensor_count = 0;
};

struct VisionTensorSlice {
    std::string name;
    size_t offset = 0;            // 256-byte aligned byte offset in pinned host slab & GPU buffer
    size_t nbytes = 0;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
};

struct VisionBlockSlices {
    int norm1_w = -1;
    int norm1_b = -1;
    int qkv_w = -1;
    int qkv_b = -1;
    int proj_w = -1;
    int proj_b = -1;
    int norm2_w = -1;
    int norm2_b = -1;
    int fc1_w = -1;
    int fc1_b = -1;
    int fc2_w = -1;
    int fc2_b = -1;
};

struct VisionStageSpan {
    size_t host_offset = 0;
    size_t bytes = 0;
};

struct VisionWeightIndex {
    int patch_embed_w = -1;
    int patch_embed_b = -1;
    int pos_embed_w = -1;
    std::vector<VisionBlockSlices> blocks;
    int merger_norm_w = -1;
    int merger_norm_b = -1;
    int merger_fc1_w = -1;
    int merger_fc1_b = -1;
    int merger_fc2_w = -1;
    int merger_fc2_b = -1;

    VisionStageSpan embed_span{};
    std::vector<VisionStageSpan> block_spans;
    VisionStageSpan merger_span{};
    size_t max_block_span_bytes = 0;
    size_t max_stage_bytes = 0;
};

// Inspect a downloaded Qwen4-35B-A3B-EXL3-16GB directory and classify every tensor's
// placement (GPU VRAM vs Pinned Vision vs Host RAM Embed vs Tiered NVMe Engram).
CheckpointInventory inspect_qwen4_checkpoint(const SafetensorsRepo& repo);

// On-Demand Pinned-RAM Vision Tower Streamer:
//   Keeps model.visual.* (~852 MiB BF16) in pinned host RAM so text-only mode retains
//   the full 1.55 GiB 256K INT4 KV cache on 16 GiB RX 9070 XT. When an image/video arrives,
//   streams weights over PCIe 5.0 x16 (~50 GB/s -> ~17 ms) to a transient GPU buffer and
//   releases VRAM immediately after visual token encoding.
class OnDemandVisionStreamer {
public:
    OnDemandVisionStreamer() = default;
    ~OnDemandVisionStreamer();
    OnDemandVisionStreamer(const OnDemandVisionStreamer&) = delete;
    OnDemandVisionStreamer& operator=(const OnDemandVisionStreamer&) = delete;

    // Allocate pinned host slab of `bytes` (e.g. 850 MiB) for Vision tower weights.
    void init_pinned_host(size_t bytes);

    // Load all model.visual.* tensors from SafetensorsRepo into pinned host RAM with
    // exact 256-byte aligned offsets, shapes, and dtypes indexed in weight_index().
    void load_from_repo(const SafetensorsRepo& repo);

    // Stream Vision weights to GPU over PCIe 5.0 x16 (returns transfer time in ms).
    float stage_to_gpu(hipStream_t stream = nullptr);

    // Copy one contiguous stage span (embed / single ViT block / merger) to a transient GPU buffer.
    void copy_stage_to_gpu_async(const VisionStageSpan& span, void* d_dst, hipStream_t stream) const;

    // Release transient GPU Vision buffer immediately after ViT forward pass.
    void release_gpu();

    // Release GPU and pinned host weights/index cleanly.
    void reset();

    const uint8_t* pinned_host_base() const { return static_cast<const uint8_t*>(h_pinned_); }
    void* gpu_ptr() const { return d_vision_; }
    size_t bytes() const { return total_bytes_; }
    bool is_loaded() const { return h_pinned_ != nullptr && !slices_.empty(); }
    bool is_staged_to_gpu() const { return d_vision_ != nullptr; }

    const std::vector<VisionTensorSlice>& slices() const { return slices_; }
    const VisionWeightIndex& weight_index() const { return weight_index_; }
    size_t num_tensors() const { return slices_.size(); }

    const VisionTensorSlice* find_tensor(const std::string& name) const;
    const void* gpu_tensor_ptr(int slice_idx) const;
    const void* gpu_tensor_ptr(const std::string& name) const;
    const void* host_tensor_ptr(int slice_idx) const;
    const void* host_tensor_ptr(const std::string& name) const;

private:
    void* h_pinned_ = nullptr;
    void* d_vision_ = nullptr;
    size_t total_bytes_ = 0;

    std::vector<VisionTensorSlice> slices_;
    std::unordered_map<std::string, int> name_to_idx_;
    VisionWeightIndex weight_index_{};
};

}  // namespace qwen4
