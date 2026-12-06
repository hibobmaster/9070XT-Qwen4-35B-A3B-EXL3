#pragma once

#include "core/hip_utils.hpp"
#include "loader/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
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
};

// Inspect a downloaded Qwen4-35B-A3B-EXL3-16GB directory and classify every tensor's
// placement (GPU VRAM vs Pinned Vision vs Host RAM Embed vs Tiered NVMe Engram).
CheckpointInventory inspect_qwen4_checkpoint(const SafetensorsRepo& repo);

// On-Demand Pinned-RAM Vision Tower Streamer:
//   Keeps model.visual.* (~0.85 GiB BF16) in pinned host RAM so text-only mode retains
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

    // Load all model.visual.* tensors from SafetensorsRepo into pinned host RAM.
    void load_from_repo(const SafetensorsRepo& repo);

    // Stream Vision weights to GPU over PCIe 5.0 x16 (returns transfer time in ms).
    float stage_to_gpu(hipStream_t stream = nullptr);

    // Release transient GPU Vision buffer immediately after ViT forward pass.
    void release_gpu();

    void* gpu_ptr() const { return d_vision_; }
    size_t bytes() const { return total_bytes_; }

private:
    void* h_pinned_ = nullptr;
    void* d_vision_ = nullptr;
    size_t total_bytes_ = 0;
};

}  // namespace qwen4
