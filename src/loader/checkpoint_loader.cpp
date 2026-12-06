#include "loader/checkpoint_loader.hpp"

#include <cstring>
#include <stdexcept>

namespace qwen4 {

namespace {

bool starts_with(const std::string& s, const char* prefix) {
    size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

}  // namespace

CheckpointInventory inspect_qwen4_checkpoint(const SafetensorsRepo& repo) {
    CheckpointInventory inv;
    inv.num_shards = repo.num_shards();
    inv.num_tensors = repo.num_tensors();
    auto prefixes = repo.list_exl3_prefixes();
    inv.exl3_linear_count = prefixes.size();

    for (const auto& pfx : prefixes) {
        Exl3TensorGroup g;
        if (repo.get_exl3_group(pfx, g)) {
            inv.gpu_language_bytes += g.trellis->nbytes + g.suh->nbytes + g.svh->nbytes;
        }
    }
    if (const auto* emb = repo.find("model.language_model.embed_tokens.weight")) {
        inv.host_embed_bytes += emb->nbytes;
    }
    for (int s = 0; s < 128; ++s) {
        std::string key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                          std::to_string(s) + ".weight";
        if (const auto* sh = repo.find(key)) {
            inv.host_engram_bytes += sh->nbytes;
        }
    }
    // Vision tower estimate if present
    for (int b = 0; b < 27; ++b) {
        std::string base = "model.visual.blocks." + std::to_string(b) + ".";
        const char* suffixes[] = {
            "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
            "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
            "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
            "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"
        };
        for (const char* suf : suffixes) {
            if (const auto* t = repo.find(base + suf)) {
                inv.vision_bf16_bytes += t->nbytes;
            }
        }
    }
    (void)starts_with;
    return inv;
}

OnDemandVisionStreamer::~OnDemandVisionStreamer() {
    release_gpu();
    if (h_pinned_) {
        (void)hipHostFree(h_pinned_);
        h_pinned_ = nullptr;
    }
}

void OnDemandVisionStreamer::init_pinned_host(size_t bytes) {
    release_gpu();
    if (h_pinned_) {
        (void)hipHostFree(h_pinned_);
        h_pinned_ = nullptr;
    }
    total_bytes_ = bytes;
    HIP_CHECK(hipHostMalloc(&h_pinned_, total_bytes_, hipHostMallocDefault));
    std::memset(h_pinned_, 0x3C, total_bytes_);
}

void OnDemandVisionStreamer::load_from_repo(const SafetensorsRepo& repo) {
    auto inv = inspect_qwen4_checkpoint(repo);
    if (inv.vision_bf16_bytes == 0) {
        throw std::runtime_error("OnDemandVisionStreamer: no model.visual.* tensors found");
    }
    init_pinned_host(inv.vision_bf16_bytes);
    size_t offset = 0;
    for (int b = 0; b < 27; ++b) {
        std::string base = "model.visual.blocks." + std::to_string(b) + ".";
        const char* suffixes[] = {
            "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
            "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
            "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
            "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"
        };
        for (const char* suf : suffixes) {
            if (const auto* t = repo.find(base + suf)) {
                std::memcpy(static_cast<uint8_t*>(h_pinned_) + offset, repo.data_ptr(*t), t->nbytes);
                offset += t->nbytes;
            }
        }
    }
}

float OnDemandVisionStreamer::stage_to_gpu(hipStream_t stream) {
    if (!h_pinned_ || total_bytes_ == 0) return 0.0f;
    if (!d_vision_) {
        HIP_CHECK(hipMalloc(&d_vision_, total_bytes_));
    }
    GpuTimer t;
    t.start(stream);
    HIP_CHECK(hipMemcpyAsync(d_vision_, h_pinned_, total_bytes_, hipMemcpyHostToDevice, stream));
    return t.stop_ms(stream);
}

void OnDemandVisionStreamer::release_gpu() {
    if (d_vision_) {
        (void)hipFree(d_vision_);
        d_vision_ = nullptr;
    }
}

}  // namespace qwen4
