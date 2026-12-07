#pragma once

#include "core/hip_utils.hpp"
#include "kernels/qsa_attention.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

struct PrefixCacheConfig {
    bool enabled = true;
    size_t max_snapshots = 8;           // Max pinned-host recurrent state snapshots (~61.5 MiB each)
    size_t checkpoint_interval = 256;   // Periodic checkpoint spacing during long prefills (tokens)
    size_t min_prefix_tokens = 8;       // Minimum prefix length worth snapshotting
    bool preallocate_pinned = true;     // Pre-pin snapshot slots at init (zero hipHostMalloc on API hot path)
};

struct PrefixCacheStats {
    uint64_t total_requests = 0;
    uint64_t prefix_hits = 0;
    uint64_t tier0_live_hits = 0;
    uint64_t tier1_snapshot_hits = 0;
    uint64_t exact_prompt_hits = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_tokens = 0;
    uint64_t snapshots_saved = 0;
    uint64_t snapshots_evicted = 0;
    uint64_t cow_page_copies = 0;
    double total_restore_ms = 0.0;
    double total_save_ms = 0.0;
    size_t active_snapshots = 0;
    size_t max_snapshots = 0;
    size_t kv_pages_used = 0;
    size_t kv_pages_total = 0;

    double request_hit_rate() const {
        return total_requests ? (100.0 * static_cast<double>(prefix_hits) / static_cast<double>(total_requests)) : 0.0;
    }
    double token_hit_rate() const {
        return total_prompt_tokens ? (100.0 * static_cast<double>(total_cached_tokens) / static_cast<double>(total_prompt_tokens)) : 0.0;
    }
};

struct PrefixMatchResult {
    enum class Tier { None, Tier0LiveGpu, Tier1Snapshot };
    Tier tier = Tier::None;
    size_t matched_tokens = 0;
    int snapshot_index = -1;
    bool has_next_tok = false;
    int32_t next_tok = -1;
};

// Hybrid Prefix Cache for Qwen4-35B-A3B (30 Gated DeltaNet + 10 QSA Full-Attn INT4 Paged KV + PLE):
//   - Manages physical VRAM KV pages with refcounting & Copy-on-Write (CoW) for non-page-aligned boundaries.
//   - Tier 0 (Live GPU): 0-ms hit when next API call extends the currently resident GPU sequence.
//   - Tier 1 (Pinned Host RAM): ~1.5 ms PCIe 5.0 x16 DMA restore of the 61.5 MiB contiguous recurrent state
//     slab (30 DeltaNet states + 30 conv states + 1 PLE conv state), while full-attention INT4 KV pages remain
//     zero-copy resident in VRAM!
//   - Priority-aware LRU eviction protects hot shared system prompts / message boundaries from one-off scans.
class HybridPrefixCache {
public:
    HybridPrefixCache() = default;
    ~HybridPrefixCache();

    HybridPrefixCache(const HybridPrefixCache&) = delete;
    HybridPrefixCache& operator=(const HybridPrefixCache&) = delete;

    void init(const PrefixCacheConfig& cfg,
              int max_kv_pages,
              int page_tokens,
              size_t recurrent_slab_bytes,
              size_t kv_page_bytes_per_layer,
              std::vector<Int4Group32*> full_attn_k_pages,
              std::vector<Int4Group32*> full_attn_v_pages);

    void reset();

    bool is_enabled() const { return cfg_.enabled && max_kv_pages_ > 0; }
    const PrefixCacheConfig& config() const { return cfg_; }

    // Find longest cached prefix matching prompt_ids.
    // If allow_exact_match is true and a cached state has a valid greedy next_tok at prompt_ids.size(),
    // matches all prompt_ids.size() tokens (0 prefill tokens!).
    PrefixMatchResult lookup(const std::vector<int32_t>& prompt_ids, bool allow_exact_match = true) const;

    // Prepare GPU state + active page table for a new request starting from `match`.
    //   - Tier0LiveGpu: 0-ms state restore (only CoW tail page if needed).
    //   - Tier1Snapshot: 1 async PCIe 5.0 H2D DMA of recurrent slab + CoW tail page if needed.
    //   - None: 1 async hipMemsetAsync zeroing recurrent slab + fresh page table.
    // Uploads the resulting page table to `d_page_table` and returns the host page table length.
    void restore(const PrefixMatchResult& match,
                 size_t prompt_len,
                 void* d_recurrent_slab,
                 int32_t* d_page_table,
                 hipStream_t stream);

    // Ensure logical pages [0 .. needed_pages-1] are allocated in the active page table
    // and synced to GPU `d_page_table`. Evicts cold snapshots if physical pages run low.
    void ensure_active_pages(int needed_pages, int32_t* d_page_table, hipStream_t stream);

    // Save a Tier 1 pinned-host snapshot of the current GPU recurrent state + active KV pages
    // at prefix `tokens[0..len-1]`. No-op if disabled or an equivalent snapshot already exists.
    void save_snapshot(const int32_t* tokens,
                       size_t len,
                       const void* d_recurrent_slab,
                       bool is_priority_boundary,
                       bool has_next_tok,
                       int32_t next_tok,
                       hipStream_t stream);

    // Update Tier 0 live GPU sequence metadata after prefill / decode finishes.
    void set_live_state(std::vector<int32_t> tokens, bool has_next_tok, int32_t next_tok);

    // Invalidate Tier 0 live state (e.g., after synthetic benchmark steps that mutate state directly).
    void invalidate_live_state();

    // Clear all cached snapshots and reset live state (frees all KV pages back to pool).
    void clear_all();

    PrefixCacheStats stats() const;
    void reset_stats();

private:
    struct Snapshot {
        std::vector<int32_t> tokens;
        std::vector<int32_t> phys_pages;   // refcounted physical KV pages covering tokens
        void* pinned_recurrent = nullptr;  // hipHostMalloc buffer of size recurrent_slab_bytes_
        uint64_t token_hash = 0;
        uint64_t last_used_tick = 0;
        uint64_t hit_count = 0;
        bool is_priority_boundary = false;
        bool has_next_tok = false;
        int32_t next_tok = -1;
    };

    static uint64_t hash_tokens(const int32_t* tokens, size_t len);
    int32_t alloc_phys_page();
    void retain_pages(const std::vector<int32_t>& pages);
    void release_pages(const std::vector<int32_t>& pages);
    bool evict_one_snapshot(int protected_idx = -1);
    void copy_kv_page_gpu(int32_t src_phys, int32_t dst_phys, hipStream_t stream);
    void upload_active_page_table(int32_t* d_page_table, hipStream_t stream);

    PrefixCacheConfig cfg_{};
    int max_kv_pages_ = 0;
    int page_tokens_ = 16;
    size_t recurrent_slab_bytes_ = 0;
    size_t kv_page_bytes_per_layer_ = 0;

    std::vector<Int4Group32*> full_k_pages_;
    std::vector<Int4Group32*> full_v_pages_;

    // Physical KV page allocator with reference counting
    std::vector<uint32_t> page_refcount_;
    std::vector<int32_t> free_pages_;

    // Tier 0: active/live GPU sequence state
    std::vector<int32_t> active_tokens_;
    std::vector<int32_t> active_pages_;
    bool active_has_next_tok_ = false;
    int32_t active_next_tok_ = -1;

    // Tier 1: pinned host snapshots + reusable pinned buffer pool
    std::vector<Snapshot> snapshots_;
    std::vector<void*> free_pinned_bufs_;
    uint64_t tick_ = 0;

    mutable PrefixCacheStats stats_{};
};

}  // namespace qwen4
