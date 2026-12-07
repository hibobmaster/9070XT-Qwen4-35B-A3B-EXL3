#include "loader/checkpoint_loader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace qwen4 {

namespace {

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255);
}

std::vector<const TensorMeta*> collect_visual_tensors(const SafetensorsRepo& repo) {
    std::vector<const TensorMeta*> list;
    auto push_if = [&](const std::string& name) {
        if (const auto* t = repo.find(name)) {
            list.push_back(t);
        }
    };

    push_if("model.visual.patch_embed.proj.weight");
    push_if("model.visual.patch_embed.proj.bias");
    push_if("model.visual.pos_embed.weight");

    for (int b = 0;; ++b) {
        std::string base = "model.visual.blocks." + std::to_string(b) + ".";
        if (repo.find(base + "norm1.weight") == nullptr &&
            repo.find(base + "attn.qkv.weight") == nullptr) {
            break;
        }
        const char* suffixes[] = {
            "norm1.weight", "norm1.bias",
            "attn.qkv.weight", "attn.qkv.bias",
            "attn.proj.weight", "attn.proj.bias",
            "norm2.weight", "norm2.bias",
            "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
            "mlp.linear_fc2.weight", "mlp.linear_fc2.bias"
        };
        for (const char* suf : suffixes) {
            push_if(base + suf);
        }
    }

    const char* merger_names[] = {
        "model.visual.merger.norm.weight",
        "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.weight",
        "model.visual.merger.linear_fc2.bias"
    };
    for (const char* mname : merger_names) {
        push_if(mname);
    }

    return list;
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

    auto vis_tensors = collect_visual_tensors(repo);
    inv.vision_tensor_count = vis_tensors.size();
    for (const TensorMeta* t : vis_tensors) {
        inv.vision_bf16_bytes += t->nbytes;
    }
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
    slices_.clear();
    name_to_idx_.clear();
    weight_index_ = {};
    total_bytes_ = bytes;
    HIP_CHECK(hipHostMalloc(&h_pinned_, total_bytes_, hipHostMallocDefault));
    std::memset(h_pinned_, 0x3C, total_bytes_);
}

void OnDemandVisionStreamer::load_from_repo(const SafetensorsRepo& repo) {
    auto vis_tensors = collect_visual_tensors(repo);
    if (vis_tensors.empty()) {
        throw std::runtime_error("OnDemandVisionStreamer: no model.visual.* tensors found");
    }

    size_t aligned_total = 0;
    for (const TensorMeta* t : vis_tensors) {
        aligned_total = align_up_256(aligned_total);
        aligned_total += t->nbytes;
    }
    aligned_total = align_up_256(aligned_total);

    init_pinned_host(aligned_total);

    slices_.reserve(vis_tensors.size());
    size_t offset = 0;
    for (const TensorMeta* t : vis_tensors) {
        offset = align_up_256(offset);
        std::memcpy(static_cast<uint8_t*>(h_pinned_) + offset, repo.data_ptr(*t), t->nbytes);

        int idx = static_cast<int>(slices_.size());
        VisionTensorSlice s;
        s.name = t->name;
        s.offset = offset;
        s.nbytes = t->nbytes;
        s.dtype = t->dtype;
        s.shape = t->shape;
        slices_.push_back(std::move(s));
        name_to_idx_[t->name] = idx;
        offset += t->nbytes;
    }

    auto find_idx = [&](const std::string& name) -> int {
        auto it = name_to_idx_.find(name);
        return (it != name_to_idx_.end()) ? it->second : -1;
    };
    auto require_idx = [&](const std::string& name) -> int {
        int idx = find_idx(name);
        if (idx < 0) {
            throw std::runtime_error("OnDemandVisionStreamer: missing required tensor " + name);
        }
        return idx;
    };

    weight_index_.patch_embed_w = require_idx("model.visual.patch_embed.proj.weight");
    weight_index_.patch_embed_b = require_idx("model.visual.patch_embed.proj.bias");
    weight_index_.pos_embed_w   = require_idx("model.visual.pos_embed.weight");

    weight_index_.blocks.clear();
    for (int b = 0;; ++b) {
        std::string base = "model.visual.blocks." + std::to_string(b) + ".";
        if (find_idx(base + "norm1.weight") < 0) break;
        VisionBlockSlices bs;
        bs.norm1_w = require_idx(base + "norm1.weight");
        bs.norm1_b = require_idx(base + "norm1.bias");
        bs.qkv_w   = require_idx(base + "attn.qkv.weight");
        bs.qkv_b   = require_idx(base + "attn.qkv.bias");
        bs.proj_w  = require_idx(base + "attn.proj.weight");
        bs.proj_b  = require_idx(base + "attn.proj.bias");
        bs.norm2_w = require_idx(base + "norm2.weight");
        bs.norm2_b = require_idx(base + "norm2.bias");
        bs.fc1_w   = require_idx(base + "mlp.linear_fc1.weight");
        bs.fc1_b   = require_idx(base + "mlp.linear_fc1.bias");
        bs.fc2_w   = require_idx(base + "mlp.linear_fc2.weight");
        bs.fc2_b   = require_idx(base + "mlp.linear_fc2.bias");
        weight_index_.blocks.push_back(bs);
    }

    if (weight_index_.blocks.empty()) {
        throw std::runtime_error("OnDemandVisionStreamer: no ViT blocks loaded");
    }

    weight_index_.merger_norm_w = require_idx("model.visual.merger.norm.weight");
    weight_index_.merger_norm_b = require_idx("model.visual.merger.norm.bias");
    weight_index_.merger_fc1_w  = require_idx("model.visual.merger.linear_fc1.weight");
    weight_index_.merger_fc1_b  = require_idx("model.visual.merger.linear_fc1.bias");
    weight_index_.merger_fc2_w  = require_idx("model.visual.merger.linear_fc2.weight");
    weight_index_.merger_fc2_b  = require_idx("model.visual.merger.linear_fc2.bias");

    auto compute_span = [&](const int* idxs, size_t count) -> VisionStageSpan {
        size_t min_off = SIZE_MAX;
        size_t max_end = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto& sl = slices_[static_cast<size_t>(idxs[i])];
            min_off = std::min(min_off, sl.offset);
            max_end = std::max(max_end, align_up_256(sl.offset + sl.nbytes));
        }
        VisionStageSpan sp;
        sp.host_offset = min_off;
        sp.bytes = (max_end > min_off) ? (max_end - min_off) : 0;
        for (size_t i = 0; i < count; ++i) {
            const auto& sl = slices_[static_cast<size_t>(idxs[i])];
            if (sl.offset < sp.host_offset || sl.offset + sl.nbytes > sp.host_offset + sp.bytes) {
                throw std::runtime_error("OnDemandVisionStreamer: non-contiguous stage span for " + sl.name);
            }
        }
        return sp;
    };

    const int embed_idxs[3] = {
        weight_index_.patch_embed_w,
        weight_index_.patch_embed_b,
        weight_index_.pos_embed_w,
    };
    weight_index_.embed_span = compute_span(embed_idxs, 3);

    weight_index_.block_spans.clear();
    weight_index_.block_spans.reserve(weight_index_.blocks.size());
    weight_index_.max_block_span_bytes = 0;
    for (const auto& bs : weight_index_.blocks) {
        const int b_idxs[12] = {
            bs.norm1_w, bs.norm1_b, bs.qkv_w, bs.qkv_b,
            bs.proj_w, bs.proj_b, bs.norm2_w, bs.norm2_b,
            bs.fc1_w, bs.fc1_b, bs.fc2_w, bs.fc2_b,
        };
        VisionStageSpan bsp = compute_span(b_idxs, 12);
        weight_index_.max_block_span_bytes = std::max(weight_index_.max_block_span_bytes, bsp.bytes);
        weight_index_.block_spans.push_back(bsp);
    }

    const int merger_idxs[6] = {
        weight_index_.merger_norm_w, weight_index_.merger_norm_b,
        weight_index_.merger_fc1_w, weight_index_.merger_fc1_b,
        weight_index_.merger_fc2_w, weight_index_.merger_fc2_b,
    };
    weight_index_.merger_span = compute_span(merger_idxs, 6);

    weight_index_.max_stage_bytes = std::max({
        align_up_256(weight_index_.embed_span.bytes),
        size_t(2) * align_up_256(weight_index_.max_block_span_bytes),
        align_up_256(weight_index_.merger_span.bytes),
    });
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

void OnDemandVisionStreamer::copy_stage_to_gpu_async(
    const VisionStageSpan& span, void* d_dst, hipStream_t stream) const
{
    if (!h_pinned_ || !d_dst || span.bytes == 0 || span.host_offset + span.bytes > total_bytes_) {
        throw std::invalid_argument("OnDemandVisionStreamer::copy_stage_to_gpu_async: invalid stage span");
    }
    HIP_CHECK(hipMemcpyAsync(d_dst,
                             static_cast<const uint8_t*>(h_pinned_) + span.host_offset,
                             span.bytes,
                             hipMemcpyHostToDevice,
                             stream));
}

void OnDemandVisionStreamer::release_gpu() {
    if (d_vision_) {
        (void)hipFree(d_vision_);
        d_vision_ = nullptr;
    }
}

const VisionTensorSlice* OnDemandVisionStreamer::find_tensor(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return &slices_[static_cast<size_t>(it->second)];
}

const void* OnDemandVisionStreamer::gpu_tensor_ptr(int slice_idx) const {
    if (!d_vision_ || slice_idx < 0 || static_cast<size_t>(slice_idx) >= slices_.size()) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(d_vision_) + slices_[static_cast<size_t>(slice_idx)].offset;
}

const void* OnDemandVisionStreamer::gpu_tensor_ptr(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return gpu_tensor_ptr(it->second);
}

const void* OnDemandVisionStreamer::host_tensor_ptr(int slice_idx) const {
    if (!h_pinned_ || slice_idx < 0 || static_cast<size_t>(slice_idx) >= slices_.size()) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(h_pinned_) + slices_[static_cast<size_t>(slice_idx)].offset;
}

const void* OnDemandVisionStreamer::host_tensor_ptr(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return host_tensor_ptr(it->second);
}

}  // namespace qwen4
