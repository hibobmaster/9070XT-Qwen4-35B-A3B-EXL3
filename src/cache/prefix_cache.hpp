#pragma once

#include "core/hip_utils.hpp"
#include "kernels/qsa_attention.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

struct PrefixCacheConfig {
    bool enabled = true;
    size_t max_snapshots = 24;          // Max pinned-host recurrent state snapshots (~61.5 MiB each)
    size_t checkpoint_interval = 512;   // Periodic checkpoint spacing during long prefills (tokens)
    size_t min_prefix_tokens = 6;       // Minimum prefix length worth snapshotting
    bool preallocate_pinned = false;    // Lazily allocate & pool pinned buffers on demand
};

struct PrefixCacheStats {
    uint64_t total_requests = 0;
    uint64_t prefix_hits = 0;
    uint64_t tier0_live_hits = 0;
    uint64_t tier1_snapshot_hits = 0;
    uint64_t exact_prompt_hits = 0;
    uint64_t continuation_replays = 0;
    uint64_t effort_switch_hits = 0;    // Mid-conversation thinking-level switches that hit cache!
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
    size_t matched_tokens = 0;          // Matched tokens in effective (possibly spliced) prompt
    size_t logical_cached_tokens = 0;   // Matched tokens reported against caller's logical prompt
    int snapshot_index = -1;
    bool has_next_tok = false;
    int32_t next_tok = -1;
    bool effort_spliced = false;
    int target_effort_code = -1;        // -1=unchanged/none, 0=off, 1=low, 2=high, 3=xhigh
    bool root_was_off = false;

    // Optional lossless deterministic greedy continuation replay (when temp == 0 && penalties == off)
    std::vector<int32_t> replay_tokens;
    bool replay_complete = false;       // True if replay hit EOS/im_end or covers full generation
};

struct ReconciledPrompt {
    std::vector<int32_t> effective_ids; // Spliced GPU token sequence matching cached prefix
    size_t logical_cached_tokens = 0;   // Number of caller prompt_ids covered by cached prefix
    bool effort_spliced = false;
    int target_effort_code = -1;
    bool root_was_off = false;
};

// Hybrid Prefix Cache for Qwen4-35B-A3B (30 Gated DeltaNet + 10 QSA Full-Attn INT4 Paged KV + PLE):
//   - Manages physical VRAM KV pages with refcounting & Copy-on-Write (CoW) for non-page-aligned boundaries.
//   - Tier 0 (Live GPU): 0-ms hit when next API call extends or replays the resident GPU sequence.
//   - Tier 1 (Pinned Host RAM): ~1.2 ms PCIe 5.0 x16 DMA restore of the 61.5 MiB contiguous recurrent state
//     slab (30 DeltaNet states + 30 conv states + 1 PLE conv state + 10 QSA tails), while full-attention
//     INT4 KV pages remain zero-copy resident in VRAM!
//   - Effort-Invariant Canonical Reconciler: changing thinking level (off/low/high/xhigh) in mid-conversation
//     splices cleanly onto the cached conversation state without invalidating prior turns!
//   - Lossless Deterministic Continuation Cache: instant replay of cached greedy continuations.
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
              std::vector<void*> full_attn_k_pages,
              std::vector<void*> full_attn_v_pages,
              std::vector<Int8Vec128*> full_attn_idx_k_caches = {});

    void reset();

    bool is_enabled() const { return cfg_.enabled && max_kv_pages_ > 0; }
    const PrefixCacheConfig& config() const { return cfg_; }

    // Reconcile incoming prompt_ids against cached conversation states so mid-conversation
    // thinking-level changes (off <-> low <-> high <-> xhigh) splice onto the cached GPU token
    // prefix without breaking the cache. If no effort splice improves match length, returns
    // prompt_ids unchanged.
    ReconciledPrompt reconcile_thinking_effort(const std::vector<int32_t>& prompt_ids) const;

    // Find longest cached prefix matching prompt_ids.
    // If allow_exact_match is true and a cached state has a valid greedy next_tok at prompt_ids.size(),
    // matches all prompt_ids.size() tokens (0 prefill tokens!).
    // If allow_continuation_replay is true, also populates lossless greedy continuation tokens if cached.
    PrefixMatchResult lookup(const std::vector<int32_t>& prompt_ids,
                             bool allow_exact_match = true,
                             bool allow_continuation_replay = false) const;

    // Prepare GPU state + active page table for a new request starting from `match`.
    void restore(const PrefixMatchResult& match,
                 size_t logical_prompt_len,
                 void* d_recurrent_slab,
                 int32_t* d_page_table,
                 hipStream_t stream);

    // Ensure logical pages [0 .. needed_pages-1] are allocated in the active page table
    // and synced to GPU `d_page_table`. Evicts cold snapshots if physical pages run low.
    void ensure_active_pages(int needed_pages, int32_t* d_page_table, hipStream_t stream);

    // A paused decoder holds its own references while the next prompt uses
    // the live state. Reserve capacity at admission but allocate pages lazily.
    std::vector<int32_t> detach_active_pages();
    void grow_pages(std::vector<int32_t>& pages, int needed_pages,
                    int32_t* d_page_table, hipStream_t stream);
    void release_pages(const std::vector<int32_t>& pages);

    // Save a Tier 1 pinned-host snapshot of the current GPU recurrent state + active KV pages
    // at prefix `tokens[0..len-1]`. When `d_recurrent_backup` and `dma_stream` are provided,
    // stages a ~100 us D2D copy on `stream` and overlaps D2H DMA on `dma_stream` without blocking `stream`.
    void save_snapshot(const int32_t* tokens,
                       size_t len,
                       const void* d_recurrent_slab,
                       bool is_priority_boundary,
                       bool has_next_tok,
                       int32_t next_tok,
                       hipStream_t stream,
                       bool is_deterministic = false,
                       void* d_recurrent_backup = nullptr,
                       hipStream_t dma_stream = nullptr);

    // Wait for any in-flight async snapshot D2H DMA on dma_stream to finish before reusing d_recurrent_backup.
    void wait_pending_snapshot_dma();

    // Record lossless deterministic greedy continuation tokens for a prompt prefix.
    void record_deterministic_continuation(const int32_t* prompt_tokens,
                                           size_t prompt_len,
                                           const std::vector<int32_t>& generated_tokens,
                                           bool hit_stop_token);

    // Update Tier 0 live GPU sequence metadata after prefill / decode finishes.
    void set_live_state(std::vector<int32_t> tokens,
                        bool has_next_tok,
                        int32_t next_tok,
                        bool is_deterministic,
                        size_t prompt_len);

    // Invalidate Tier 0 live state.
    void invalidate_live_state();

    // Clear all cached snapshots and reset live state (frees all KV pages back to pool).
    void clear_all();

    PrefixCacheStats stats() const;
    void reset_stats();

private:
    struct CanonicalSeq {
        std::vector<int32_t> canon;         // Effort-stripped canonical tokens
        std::vector<size_t> canon_to_raw;   // Size canon.size() + 1 -> raw token index
        int last_effort_code = -1;          // -1=none, 0=off, 1=low, 2=high, 3=xhigh
        int root_effort_code = -1;          // Effort code at token 0 if present
        bool ends_with_closed_think = false;
    };

    struct Snapshot {
        std::vector<int32_t> tokens;
        CanonicalSeq canonical;
        std::vector<int32_t> phys_pages;   // refcounted physical KV pages covering tokens
        void* pinned_recurrent = nullptr;  // hipHostMalloc buffer of size recurrent_slab_bytes_
        uint64_t token_hash = 0;
        uint64_t last_used_tick = 0;
        uint64_t hit_count = 0;
        bool is_priority_boundary = false;
        bool has_next_tok = false;
        int32_t next_tok = -1;
        bool is_deterministic = false;
        std::vector<int32_t> det_continuation;
        bool det_hit_stop = false;
    };

    static CanonicalSeq build_canonical(const int32_t* tokens, size_t len);
    static void append_effort_directive_tokens(int effort_code, std::vector<int32_t>& out);
    static uint64_t hash_tokens(const int32_t* tokens, size_t len);

    int32_t alloc_phys_page();
    void* alloc_pinned_recurrent_buf();
    void retain_pages(const std::vector<int32_t>& pages);
    void release_page(int32_t page);
    bool evict_one_snapshot();
    bool unshare_tail(size_t tokens, hipStream_t stream);
    void copy_kv_page_gpu(int32_t src_phys, int32_t dst_phys, hipStream_t stream);
    void upload_active_page_table(int32_t* d_page_table, hipStream_t stream);

    PrefixCacheConfig cfg_{};
    int max_kv_pages_ = 0;
    int page_tokens_ = 16;
    size_t recurrent_slab_bytes_ = 0;
    size_t kv_page_bytes_per_layer_ = 0;

    std::vector<void*> full_k_pages_;
    std::vector<void*> full_v_pages_;
    std::vector<Int8Vec128*> full_idx_k_caches_;
    void** d_k_layer_ptrs_ = nullptr;
    void** d_v_layer_ptrs_ = nullptr;
    Int8Vec128** d_idx_layer_ptrs_ = nullptr;
    hipEvent_t snapshot_ready_ev_ = nullptr;
    hipEvent_t snapshot_dma_done_ev_ = nullptr;
    bool snapshot_dma_in_flight_ = false;

    // Physical KV page allocator with reference counting
    std::vector<uint32_t> page_refcount_;
    std::vector<int32_t> free_pages_;

    // Tier 0: active/live GPU sequence state
    std::vector<int32_t> active_tokens_;
    CanonicalSeq active_canonical_;
    std::vector<int32_t> active_pages_;
    bool active_has_next_tok_ = false;
    int32_t active_next_tok_ = -1;
    bool active_is_deterministic_ = false;
    size_t active_prompt_len_ = 0;

    // Tier 1: pinned host snapshots + reusable pinned buffer pool
    std::vector<Snapshot> snapshots_;
    std::vector<void*> free_pinned_bufs_;
    uint64_t tick_ = 0;

    mutable PrefixCacheStats stats_{};
};

}  // namespace qwen4
