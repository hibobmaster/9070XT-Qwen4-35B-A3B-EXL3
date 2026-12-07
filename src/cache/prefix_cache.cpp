#include "cache/prefix_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace qwen4 {

HybridPrefixCache::~HybridPrefixCache() {
    reset();
}

void HybridPrefixCache::reset() {
    for (auto& snap : snapshots_) {
        if (snap.pinned_recurrent) {
            (void)hipHostFree(snap.pinned_recurrent);
            snap.pinned_recurrent = nullptr;
        }
    }
    snapshots_.clear();
    for (void* p : free_pinned_bufs_) {
        if (p) (void)hipHostFree(p);
    }
    free_pinned_bufs_.clear();
    active_tokens_.clear();
    active_pages_.clear();
    page_refcount_.clear();
    free_pages_.clear();
    full_k_pages_.clear();
    full_v_pages_.clear();
    max_kv_pages_ = 0;
    recurrent_slab_bytes_ = 0;
    kv_page_bytes_per_layer_ = 0;
    active_has_next_tok_ = false;
    active_next_tok_ = -1;
    tick_ = 0;
    stats_ = {};
}

void HybridPrefixCache::init(
    const PrefixCacheConfig& cfg,
    int max_kv_pages,
    int page_tokens,
    size_t recurrent_slab_bytes,
    size_t kv_page_bytes_per_layer,
    std::vector<Int4Group32*> full_attn_k_pages,
    std::vector<Int4Group32*> full_attn_v_pages)
{
    reset();
    cfg_ = cfg;
    max_kv_pages_ = max_kv_pages;
    page_tokens_ = page_tokens;
    recurrent_slab_bytes_ = recurrent_slab_bytes;
    kv_page_bytes_per_layer_ = kv_page_bytes_per_layer;
    full_k_pages_ = std::move(full_attn_k_pages);
    full_v_pages_ = std::move(full_attn_v_pages);

    page_refcount_.assign(static_cast<size_t>(max_kv_pages_), 0u);
    free_pages_.resize(static_cast<size_t>(max_kv_pages_));
    for (int i = 0; i < max_kv_pages_; ++i) {
        // Stack order so page 0 is allocated first
        free_pages_[static_cast<size_t>(i)] = max_kv_pages_ - 1 - i;
    }
    if (cfg_.enabled && cfg_.preallocate_pinned && cfg_.max_snapshots > 0 && recurrent_slab_bytes_ > 0) {
        free_pinned_bufs_.reserve(cfg_.max_snapshots);
        for (size_t i = 0; i < cfg_.max_snapshots; ++i) {
            void* p = nullptr;
            HIP_CHECK(hipHostMalloc(&p, recurrent_slab_bytes_, hipHostMallocDefault));
            free_pinned_bufs_.push_back(p);
        }
    }
    stats_.max_snapshots = cfg_.max_snapshots;
    stats_.kv_pages_total = static_cast<size_t>(max_kv_pages_);
}

uint64_t HybridPrefixCache::hash_tokens(const int32_t* tokens, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0x100000001b3ULL;
    }
    return h;
}

void HybridPrefixCache::retain_pages(const std::vector<int32_t>& pages) {
    for (int32_t p : pages) {
        if (p >= 0 && p < max_kv_pages_) {
            ++page_refcount_[static_cast<size_t>(p)];
        }
    }
}

void HybridPrefixCache::release_pages(const std::vector<int32_t>& pages) {
    for (int32_t p : pages) {
        if (p >= 0 && p < max_kv_pages_) {
            auto& rc = page_refcount_[static_cast<size_t>(p)];
            if (rc > 0 && --rc == 0) {
                free_pages_.push_back(p);
            }
        }
    }
}

bool HybridPrefixCache::evict_one_snapshot(int protected_idx) {
    if (snapshots_.empty()) return false;

    // Priority-aware LRU victim selection:
    //   Tier A (evict first): non-priority snapshots with hit_count == 0 (one-off leaf tails)
    //   Tier B (evict second): non-priority snapshots with hit_count > 0
    //   Tier C (evict last): priority boundaries (system prompts / multi-turn anchors)
    int victim = -1;
    int best_tier = 99;
    uint64_t oldest_tick = UINT64_MAX;
    uint64_t lowest_hits = UINT64_MAX;

    for (int i = 0; i < static_cast<int>(snapshots_.size()); ++i) {
        if (i == protected_idx) continue;
        const auto& s = snapshots_[static_cast<size_t>(i)];
        int tier = s.is_priority_boundary ? 2 : (s.hit_count > 0 ? 1 : 0);
        if (tier < best_tier ||
            (tier == best_tier && s.hit_count < lowest_hits) ||
            (tier == best_tier && s.hit_count == lowest_hits && s.last_used_tick < oldest_tick)) {
            best_tier = tier;
            lowest_hits = s.hit_count;
            oldest_tick = s.last_used_tick;
            victim = i;
        }
    }
    if (victim < 0) return false;

    auto& s = snapshots_[static_cast<size_t>(victim)];
    release_pages(s.phys_pages);
    if (s.pinned_recurrent) {
        free_pinned_bufs_.push_back(s.pinned_recurrent);
        s.pinned_recurrent = nullptr;
    }
    snapshots_.erase(snapshots_.begin() + victim);
    ++stats_.snapshots_evicted;
    return true;
}

int32_t HybridPrefixCache::alloc_phys_page() {
    while (free_pages_.empty()) {
        if (!evict_one_snapshot(-1)) {
            throw std::runtime_error("HybridPrefixCache: out of physical KV cache pages");
        }
    }
    int32_t p = free_pages_.back();
    free_pages_.pop_back();
    page_refcount_[static_cast<size_t>(p)] = 1u;
    return p;
}

void HybridPrefixCache::copy_kv_page_gpu(int32_t src_phys, int32_t dst_phys, hipStream_t stream) {
    if (src_phys == dst_phys || kv_page_bytes_per_layer_ == 0) return;
    const size_t src_off = static_cast<size_t>(src_phys) * kv_page_bytes_per_layer_;
    const size_t dst_off = static_cast<size_t>(dst_phys) * kv_page_bytes_per_layer_;
    for (size_t i = 0; i < full_k_pages_.size(); ++i) {
        auto* k_base = reinterpret_cast<uint8_t*>(full_k_pages_[i]);
        auto* v_base = reinterpret_cast<uint8_t*>(full_v_pages_[i]);
        HIP_CHECK(hipMemcpyAsync(k_base + dst_off, k_base + src_off,
                                 kv_page_bytes_per_layer_, hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(v_base + dst_off, v_base + src_off,
                                 kv_page_bytes_per_layer_, hipMemcpyDeviceToDevice, stream));
    }
    ++stats_.cow_page_copies;
}

void HybridPrefixCache::upload_active_page_table(int32_t* d_page_table, hipStream_t stream) {
    if (!d_page_table || active_pages_.empty()) return;
    HIP_CHECK(hipMemcpyAsync(d_page_table, active_pages_.data(),
                             active_pages_.size() * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream));
}

PrefixMatchResult HybridPrefixCache::lookup(
    const std::vector<int32_t>& prompt_ids, bool allow_exact_match) const
{
    PrefixMatchResult best;
    if (!is_enabled() || prompt_ids.empty()) return best;

    const size_t P = prompt_ids.size();

    auto is_prefix_match = [&](const std::vector<int32_t>& cand, bool cand_has_next) -> bool {
        const size_t L = cand.size();
        if (L == 0 || L > P) return false;
        if (L == P && (!allow_exact_match || !cand_has_next)) return false;
        return std::memcmp(cand.data(), prompt_ids.data(), L * sizeof(int32_t)) == 0;
    };

    // 1. Check Tier 0 (Live GPU state — 0 ms restore!)
    if (!active_tokens_.empty() && is_prefix_match(active_tokens_, active_has_next_tok_)) {
        best.tier = PrefixMatchResult::Tier::Tier0LiveGpu;
        best.matched_tokens = active_tokens_.size();
        best.snapshot_index = -1;
        best.has_next_tok = active_has_next_tok_;
        best.next_tok = active_next_tok_;
    }

    // 2. Check Tier 1 (Pinned Host RAM snapshots — pick strictly longest match; tie goes to Tier 0!)
    for (int i = 0; i < static_cast<int>(snapshots_.size()); ++i) {
        const auto& s = snapshots_[static_cast<size_t>(i)];
        if (s.tokens.size() <= best.matched_tokens) continue;
        if (is_prefix_match(s.tokens, s.has_next_tok)) {
            best.tier = PrefixMatchResult::Tier::Tier1Snapshot;
            best.matched_tokens = s.tokens.size();
            best.snapshot_index = i;
            best.has_next_tok = s.has_next_tok;
            best.next_tok = s.next_tok;
        }
    }

    return best;
}

void HybridPrefixCache::restore(
    const PrefixMatchResult& match,
    size_t prompt_len,
    void* d_recurrent_slab,
    int32_t* d_page_table,
    hipStream_t stream)
{
    ++stats_.total_requests;
    stats_.total_prompt_tokens += static_cast<uint64_t>(prompt_len);
    ++tick_;

    if (match.tier == PrefixMatchResult::Tier::Tier0LiveGpu && match.matched_tokens > 0) {
        ++stats_.prefix_hits;
        ++stats_.tier0_live_hits;
        stats_.total_cached_tokens += static_cast<uint64_t>(match.matched_tokens);
        if (match.matched_tokens == prompt_len) ++stats_.exact_prompt_hits;

        // If the partial tail page is ALSO pinned by a saved snapshot (refcount > 1),
        // Copy-on-Write that single 16-token tail page (<2 us) before appending new tokens!
        if (match.matched_tokens < prompt_len &&
            (match.matched_tokens % static_cast<size_t>(page_tokens_)) != 0 &&
            !active_pages_.empty()) {
            int32_t tail_phys = active_pages_.back();
            if (page_refcount_[static_cast<size_t>(tail_phys)] > 1u) {
                int32_t new_tail = alloc_phys_page();
                copy_kv_page_gpu(tail_phys, new_tail, stream);
                release_pages({tail_phys});
                active_pages_.back() = new_tail;
                upload_active_page_table(d_page_table, stream);
            }
        }
        return;
    }

    if (match.tier == PrefixMatchResult::Tier::Tier1Snapshot &&
        match.snapshot_index >= 0 &&
        static_cast<size_t>(match.snapshot_index) < snapshots_.size())
    {
        auto t0 = std::chrono::steady_clock::now();
        auto& snap = snapshots_[static_cast<size_t>(match.snapshot_index)];
        snap.last_used_tick = tick_;
        ++snap.hit_count;

        ++stats_.prefix_hits;
        ++stats_.tier1_snapshot_hits;
        stats_.total_cached_tokens += static_cast<uint64_t>(snap.tokens.size());
        if (snap.tokens.size() == prompt_len) ++stats_.exact_prompt_hits;

        // Retain snapshot's pages BEFORE releasing old active_pages_ (in case they overlap!).
        std::vector<int32_t> new_pages = snap.phys_pages;
        retain_pages(new_pages);
        release_pages(active_pages_);
        active_pages_ = std::move(new_pages);
        active_tokens_ = snap.tokens;
        active_has_next_tok_ = snap.has_next_tok;
        active_next_tok_ = snap.next_tok;

        // Restore 61.5 MiB contiguous recurrent state slab in ONE PCIe 5.0 H2D burst (~1.5 ms)!
        if (d_recurrent_slab && snap.pinned_recurrent && recurrent_slab_bytes_ > 0) {
            HIP_CHECK(hipMemcpyAsync(d_recurrent_slab, snap.pinned_recurrent,
                                     recurrent_slab_bytes_, hipMemcpyHostToDevice, stream));
        }

        // Copy-on-Write partial tail page if extending from a non-16-aligned checkpoint
        if (snap.tokens.size() < prompt_len &&
            (snap.tokens.size() % static_cast<size_t>(page_tokens_)) != 0 &&
            !active_pages_.empty()) {
            int32_t tail_phys = active_pages_.back();
            if (page_refcount_[static_cast<size_t>(tail_phys)] > 1u) {
                int32_t new_tail = alloc_phys_page();
                copy_kv_page_gpu(tail_phys, new_tail, stream);
                release_pages({tail_phys});
                active_pages_.back() = new_tail;
            }
        }

        upload_active_page_table(d_page_table, stream);
        auto t1 = std::chrono::steady_clock::now();
        stats_.total_restore_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return;
    }

    // Cold miss: release previous active pages, zero recurrent state slab cleanly!
    release_pages(active_pages_);
    active_pages_.clear();
    active_tokens_.clear();
    active_has_next_tok_ = false;
    active_next_tok_ = -1;

    if (d_recurrent_slab && recurrent_slab_bytes_ > 0) {
        HIP_CHECK(hipMemsetAsync(d_recurrent_slab, 0, recurrent_slab_bytes_, stream));
    }
}

void HybridPrefixCache::ensure_active_pages(int needed_pages, int32_t* d_page_table, hipStream_t stream) {
    if (needed_pages <= static_cast<int>(active_pages_.size())) return;
    while (static_cast<int>(active_pages_.size()) < needed_pages) {
        active_pages_.push_back(alloc_phys_page());
    }
    upload_active_page_table(d_page_table, stream);
}

void HybridPrefixCache::save_snapshot(
    const int32_t* tokens,
    size_t len,
    const void* d_recurrent_slab,
    bool is_priority_boundary,
    bool has_next_tok,
    int32_t next_tok,
    hipStream_t stream)
{
    if (!is_enabled() || cfg_.max_snapshots == 0 || !tokens || len < cfg_.min_prefix_tokens) {
        return;
    }

    const uint64_t h = hash_tokens(tokens, len);

    // Check if an identical prefix snapshot already exists
    for (auto& s : snapshots_) {
        if (s.tokens.size() == len && s.token_hash == h &&
            std::memcmp(s.tokens.data(), tokens, len * sizeof(int32_t)) == 0) {
            s.last_used_tick = ++tick_;
            if (is_priority_boundary) s.is_priority_boundary = true;
            if (has_next_tok && !s.has_next_tok) {
                s.has_next_tok = true;
                s.next_tok = next_tok;
            }
            return;
        }
    }

    // Ensure capacity (evict cold leaf snapshots before hot shared system prompts)
    while (snapshots_.size() >= cfg_.max_snapshots) {
        if (!evict_one_snapshot(-1)) return;
    }

    void* pinned_buf = nullptr;
    if (!free_pinned_bufs_.empty()) {
        pinned_buf = free_pinned_bufs_.back();
        free_pinned_bufs_.pop_back();
    } else if (recurrent_slab_bytes_ > 0) {
        HIP_CHECK(hipHostMalloc(&pinned_buf, recurrent_slab_bytes_, hipHostMallocDefault));
    }

    auto t0 = std::chrono::steady_clock::now();
    if (d_recurrent_slab && pinned_buf && recurrent_slab_bytes_ > 0) {
        HIP_CHECK(hipMemcpyAsync(pinned_buf, d_recurrent_slab,
                                 recurrent_slab_bytes_, hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    auto t1 = std::chrono::steady_clock::now();
    stats_.total_save_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    const size_t needed_pages = (len + static_cast<size_t>(page_tokens_) - 1) / static_cast<size_t>(page_tokens_);
    Snapshot snap;
    snap.tokens.assign(tokens, tokens + len);
    snap.token_hash = h;
    snap.last_used_tick = ++tick_;
    snap.is_priority_boundary = is_priority_boundary;
    snap.has_next_tok = has_next_tok;
    snap.next_tok = next_tok;
    snap.pinned_recurrent = pinned_buf;

    const size_t copy_pages = std::min(needed_pages, active_pages_.size());
    snap.phys_pages.assign(active_pages_.begin(), active_pages_.begin() + static_cast<std::ptrdiff_t>(copy_pages));
    retain_pages(snap.phys_pages);

    snapshots_.push_back(std::move(snap));
    ++stats_.snapshots_saved;
}

void HybridPrefixCache::set_live_state(std::vector<int32_t> tokens, bool has_next_tok, int32_t next_tok) {
    active_tokens_ = std::move(tokens);
    active_has_next_tok_ = has_next_tok;
    active_next_tok_ = next_tok;
}

void HybridPrefixCache::invalidate_live_state() {
    release_pages(active_pages_);
    active_pages_.clear();
    active_tokens_.clear();
    active_has_next_tok_ = false;
    active_next_tok_ = -1;
}

void HybridPrefixCache::clear_all() {
    invalidate_live_state();
    for (auto& s : snapshots_) {
        release_pages(s.phys_pages);
        if (s.pinned_recurrent) {
            free_pinned_bufs_.push_back(s.pinned_recurrent);
            s.pinned_recurrent = nullptr;
        }
    }
    snapshots_.clear();
}

PrefixCacheStats HybridPrefixCache::stats() const {
    PrefixCacheStats s = stats_;
    s.active_snapshots = snapshots_.size();
    s.max_snapshots = cfg_.max_snapshots;
    s.kv_pages_total = static_cast<size_t>(max_kv_pages_);
    s.kv_pages_used = static_cast<size_t>(max_kv_pages_) - free_pages_.size();
    return s;
}

void HybridPrefixCache::reset_stats() {
    stats_ = {};
    stats_.max_snapshots = cfg_.max_snapshots;
    stats_.kv_pages_total = static_cast<size_t>(max_kv_pages_);
}

}  // namespace qwen4
