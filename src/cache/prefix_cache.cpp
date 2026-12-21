#include "cache/prefix_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace qwen4 {

namespace {

// Exact Qwen4 ChatML & reasoning-effort BPE token IDs (verified against tokenizer.json)
constexpr int32_t kTokImStart       = 248045;  // <|im_start|>
constexpr int32_t kTokImEnd         = 248046;  // <|im_end|>
constexpr int32_t kTokThinkStart    = 248068;  // <think>
constexpr int32_t kTokThinkEnd      = 248069;  // </think>
constexpr int32_t kTokSystem        = 8678;    // system
constexpr int32_t kTokAssistant     = 74455;   // assistant
constexpr int32_t kTokUser          = 846;     // user
constexpr int32_t kTokNewline       = 198;     // \n
constexpr int32_t kTokDoubleNewline = 271;     // \n\n
constexpr int32_t kTokDot           = 13;      // .

// "Reasoning effort is set to" -> ["Reason", "ing", " effort", " is", " set", " to"]
constexpr int32_t kEffortPhrase[6] = {24342, 286, 4879, 369, 716, 310};

constexpr int32_t kTokSpaceOff      = 974;     // " off"
constexpr int32_t kTokSpaceLow      = 3238;    // " low"
constexpr int32_t kTokSpaceHigh     = 1496;    // " high"
constexpr int32_t kTokSpaceX        = 830;     // " x"
constexpr int32_t kTokHighNoSpace   = 11553;   // "high"

// Match "Reasoning effort is set to {off|low|high|xhigh}." starting at tokens[idx].
bool match_effort_sentence(const int32_t* tokens, size_t idx, size_t len,
                           int* out_effort_code, size_t* out_after_dot) {
    if (idx + 8 > len) return false;
    for (size_t k = 0; k < 6; ++k) {
        if (tokens[idx + k] != kEffortPhrase[k]) return false;
    }
    const size_t p = idx + 6;
    if (tokens[p] == kTokSpaceOff && tokens[p + 1] == kTokDot) {
        *out_effort_code = 0;
        *out_after_dot = p + 2;
        return true;
    }
    if (tokens[p] == kTokSpaceLow && tokens[p + 1] == kTokDot) {
        *out_effort_code = 1;
        *out_after_dot = p + 2;
        return true;
    }
    if (tokens[p] == kTokSpaceHigh && tokens[p + 1] == kTokDot) {
        *out_effort_code = 2;
        *out_after_dot = p + 2;
        return true;
    }
    if (p + 2 < len && tokens[p] == kTokSpaceX &&
        tokens[p + 1] == kTokHighNoSpace && tokens[p + 2] == kTokDot) {
        *out_effort_code = 3;
        *out_after_dot = p + 3;
        return true;
    }
    return false;
}

// Match standalone "<|im_start|>system\nReasoning effort is set to {E}.<|im_end|>[\n]" at tokens[idx].
bool match_standalone_effort_block(const int32_t* tokens, size_t idx, size_t len,
                                   int* out_effort_code, size_t* out_end_idx) {
    if (idx + 12 > len) return false;
    if (tokens[idx] != kTokImStart || tokens[idx + 1] != kTokSystem || tokens[idx + 2] != kTokNewline) {
        return false;
    }
    int eff = -1;
    size_t after_dot = 0;
    if (!match_effort_sentence(tokens, idx + 3, len, &eff, &after_dot)) return false;
    if (after_dot >= len || tokens[after_dot] != kTokImEnd) return false;
    size_t end_idx = after_dot + 1;
    if (end_idx < len && tokens[end_idx] == kTokNewline) ++end_idx;
    if (out_effort_code) *out_effort_code = eff;
    if (out_end_idx) *out_end_idx = end_idx;
    return true;
}

size_t common_prefix_len(const int32_t* a, size_t na, const int32_t* b, size_t nb) {
    const size_t n = std::min(na, nb);
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

}  // namespace

HybridPrefixCache::~HybridPrefixCache() {
    reset();
}

void HybridPrefixCache::wait_pending_snapshot_dma() {
    if (snapshot_dma_in_flight_) {
        if (snapshot_dma_done_ev_ != nullptr) {
            HIP_CHECK(hipEventSynchronize(snapshot_dma_done_ev_));
        }
        snapshot_dma_in_flight_ = false;
    }
}

void HybridPrefixCache::reset() {
    wait_pending_snapshot_dma();
    if (snapshot_ready_ev_) {
        (void)hipEventDestroy(snapshot_ready_ev_);
        snapshot_ready_ev_ = nullptr;
    }
    if (snapshot_dma_done_ev_) {
        (void)hipEventDestroy(snapshot_dma_done_ev_);
        snapshot_dma_done_ev_ = nullptr;
    }
    if (d_k_layer_ptrs_) {
        (void)hipFree(d_k_layer_ptrs_);
        d_k_layer_ptrs_ = nullptr;
    }
    if (d_v_layer_ptrs_) {
        (void)hipFree(d_v_layer_ptrs_);
        d_v_layer_ptrs_ = nullptr;
    }
    if (d_idx_layer_ptrs_) {
        (void)hipFree(d_idx_layer_ptrs_);
        d_idx_layer_ptrs_ = nullptr;
    }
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
    active_canonical_ = {};
    active_pages_.clear();
    page_refcount_.clear();
    free_pages_.clear();
    full_k_pages_.clear();
    full_v_pages_.clear();
    full_idx_k_caches_.clear();
    max_kv_pages_ = 0;
    recurrent_slab_bytes_ = 0;
    kv_page_bytes_per_layer_ = 0;
    active_has_next_tok_ = false;
    active_next_tok_ = -1;
    active_is_deterministic_ = false;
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
    std::vector<Int4Group32*> full_attn_v_pages,
    std::vector<Int8Vec128*> full_attn_idx_k_caches)
{
    reset();
    cfg_ = cfg;
    max_kv_pages_ = max_kv_pages;
    page_tokens_ = page_tokens;
    recurrent_slab_bytes_ = recurrent_slab_bytes;
    kv_page_bytes_per_layer_ = kv_page_bytes_per_layer;
    full_k_pages_ = std::move(full_attn_k_pages);
    full_v_pages_ = std::move(full_attn_v_pages);
    full_idx_k_caches_ = std::move(full_attn_idx_k_caches);

    if (!full_k_pages_.empty() && full_k_pages_.size() == full_v_pages_.size()) {
        const size_t n_lay = full_k_pages_.size();
        HIP_CHECK(hipMalloc(&d_k_layer_ptrs_, n_lay * sizeof(Int4Group32*)));
        HIP_CHECK(hipMalloc(&d_v_layer_ptrs_, n_lay * sizeof(Int4Group32*)));
        HIP_CHECK(hipMemcpy(d_k_layer_ptrs_, full_k_pages_.data(),
                            n_lay * sizeof(Int4Group32*), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_v_layer_ptrs_, full_v_pages_.data(),
                            n_lay * sizeof(Int4Group32*), hipMemcpyHostToDevice));
        if (full_idx_k_caches_.size() == n_lay) {
            HIP_CHECK(hipMalloc(&d_idx_layer_ptrs_, n_lay * sizeof(Int8Vec128*)));
            HIP_CHECK(hipMemcpy(d_idx_layer_ptrs_, full_idx_k_caches_.data(),
                                n_lay * sizeof(Int8Vec128*), hipMemcpyHostToDevice));
        }
    }
    if (cfg_.enabled && max_kv_pages_ > 0) {
        HIP_CHECK(hipEventCreateWithFlags(&snapshot_ready_ev_, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&snapshot_dma_done_ev_, hipEventDisableTiming));
    }

    page_refcount_.assign(static_cast<size_t>(max_kv_pages_), 0u);
    free_pages_.resize(static_cast<size_t>(max_kv_pages_));
    for (int i = 0; i < max_kv_pages_; ++i) {
        // Stack order so page 0 is allocated first
        free_pages_[static_cast<size_t>(i)] = max_kv_pages_ - 1 - i;
    }
    if (cfg_.enabled && cfg_.max_snapshots > 0 && recurrent_slab_bytes_ > 0) {
        const size_t init_pool = cfg_.preallocate_pinned
            ? cfg_.max_snapshots
            : std::min<size_t>(cfg_.max_snapshots, 32);
        free_pinned_bufs_.reserve(cfg_.max_snapshots);
        for (size_t i = 0; i < init_pool; ++i) {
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

void HybridPrefixCache::append_effort_directive_tokens(int effort_code, std::vector<int32_t>& out) {
    if (effort_code < 0 || effort_code > 3) return;
    out.push_back(kTokImStart);
    out.push_back(kTokSystem);
    out.push_back(kTokNewline);
    for (int32_t t : kEffortPhrase) out.push_back(t);
    if (effort_code == 0) {
        out.push_back(kTokSpaceOff);
    } else if (effort_code == 1) {
        out.push_back(kTokSpaceLow);
    } else if (effort_code == 2) {
        out.push_back(kTokSpaceHigh);
    } else {
        out.push_back(kTokSpaceX);
        out.push_back(kTokHighNoSpace);
    }
    out.push_back(kTokDot);
    out.push_back(kTokImEnd);
    out.push_back(kTokNewline);
}

HybridPrefixCache::CanonicalSeq HybridPrefixCache::build_canonical(const int32_t* tokens, size_t len) {
    CanonicalSeq c;
    c.canon.reserve(len);
    c.canon_to_raw.reserve(len + 1);

    size_t i = 0;
    while (i < len) {
        // 1. Check system block: standalone effort block OR leading effort directive inside system prompt
        if (i + 3 <= len && tokens[i] == kTokImStart &&
            tokens[i + 1] == kTokSystem && tokens[i + 2] == kTokNewline) {
            int eff = -1;
            size_t after_dot = 0;
            if (match_effort_sentence(tokens, i + 3, len, &eff, &after_dot)) {
                if (after_dot < len && tokens[after_dot] == kTokImEnd) {
                    // Standalone "<|im_start|>system\nReasoning effort is set to {E}.<|im_end|>[\n]"
                    if (i == 0) c.root_effort_code = eff;
                    c.last_effort_code = eff;
                    size_t end_blk = after_dot + 1;
                    if (end_blk < len && tokens[end_blk] == kTokNewline) ++end_blk;
                    i = end_blk;
                    continue;
                }
                if (after_dot < len &&
                    (tokens[after_dot] == kTokDoubleNewline || tokens[after_dot] == kTokNewline)) {
                    // Leading effort header inside combined root system message
                    if (i == 0) c.root_effort_code = eff;
                    c.last_effort_code = eff;
                    for (size_t k = 0; k < 3; ++k) {
                        c.canon.push_back(tokens[i + k]);
                        c.canon_to_raw.push_back(i + k);
                    }
                    i = after_dot + 1;
                    continue;
                }
            }
        }

        // 2. Check assistant block: strip completed <think>...</think>[\n|\n\n] inside history turns
        //    while keeping active tail generation prompts (<think> or <think></think> at end) distinct!
        if (i + 3 <= len && tokens[i] == kTokImStart &&
            tokens[i + 1] == kTokAssistant && tokens[i + 2] == kTokNewline) {
            for (size_t k = 0; k < 3; ++k) {
                c.canon.push_back(tokens[i + k]);
                c.canon_to_raw.push_back(i + k);
            }
            i += 3;
            c.ends_with_closed_think = false;

            if (i < len && tokens[i] == kTokThinkStart) {
                // Scan forward within this assistant turn for closing </think>
                size_t close_idx = len;
                for (size_t j = i + 1; j < len; ++j) {
                    if (tokens[j] == kTokThinkEnd) {
                        close_idx = j;
                        break;
                    }
                    if (tokens[j] == kTokImStart || tokens[j] == kTokImEnd) {
                        break;
                    }
                }
                if (close_idx < len) {
                    const bool is_tail_off_gen_prompt = (close_idx == i + 1) && (close_idx + 1 == len);
                    if (is_tail_off_gen_prompt) {
                        // Active tail generation prompt "<|im_start|>assistant\n<think></think>" -> effort = off
                        c.last_effort_code = 0;
                    } else {
                        // Completed assistant turn's <think>...</think> block
                        if (close_idx == i + 1) {
                            // Empty <think></think> in completed turn indicates effort was off on that turn
                            c.last_effort_code = 0;
                        }
                        c.ends_with_closed_think = true;
                        i = close_idx + 1;
                        while (i < len && (tokens[i] == kTokDoubleNewline || tokens[i] == kTokNewline)) {
                            ++i;
                        }
                        continue;
                    }
                } else if (i + 1 < len) {
                    // Generated assistant tokens after <think> without closing </think> yet
                    ++i;
                    while (i < len && (tokens[i] == kTokDoubleNewline || tokens[i] == kTokNewline)) {
                        ++i;
                    }
                    continue;
                }
            } else if (i < len && (tokens[i] == kTokDoubleNewline || tokens[i] == kTokNewline)) {
                // Normalize optional leading newlines after <|im_start|>assistant\n
                while (i < len && (tokens[i] == kTokDoubleNewline || tokens[i] == kTokNewline)) {
                    ++i;
                }
            }
            continue;
        }

        c.canon.push_back(tokens[i]);
        c.canon_to_raw.push_back(i);
        ++i;
    }

    c.canon_to_raw.push_back(len);
    return c;
}

void* HybridPrefixCache::alloc_pinned_recurrent_buf() {
    if (!free_pinned_bufs_.empty()) {
        void* p = free_pinned_bufs_.back();
        free_pinned_bufs_.pop_back();
        return p;
    }
    void* p = nullptr;
    if (recurrent_slab_bytes_ > 0) {
        HIP_CHECK(hipHostMalloc(&p, recurrent_slab_bytes_, hipHostMallocDefault));
    }
    return p;
}

void HybridPrefixCache::retain_pages(const std::vector<int32_t>& pages) {
    for (int32_t p : pages) {
        if (p >= 0 && p < max_kv_pages_) {
            ++page_refcount_[static_cast<size_t>(p)];
        }
    }
}

void HybridPrefixCache::release_page(int32_t p) {
    if (p >= 0 && p < max_kv_pages_) {
        auto& rc = page_refcount_[static_cast<size_t>(p)];
        if (rc > 0 && --rc == 0) {
            free_pages_.push_back(p);
        }
    }
}

void HybridPrefixCache::release_pages(const std::vector<int32_t>& pages) {
    for (int32_t p : pages) release_page(p);
}

bool HybridPrefixCache::evict_one_snapshot() {
    if (snapshots_.empty()) return false;
    wait_pending_snapshot_dma();

    // A fresh turn must survive long enough to be reused, even if earlier
    // turns have many hits. Each save or restore consumes a tick. A window
    // of N-1 ticks therefore leaves at least one candidate outside it.
    const size_t recent_window = snapshots_.size() - 1;
    auto priority = [&](const Snapshot& s) {
        const bool recent = tick_ - s.last_used_tick < recent_window;
        const bool reusable = !s.det_continuation.empty() || s.hit_count > 0;
        const int tier = s.is_priority_boundary ? 2 : (reusable ? 1 : 0);
        return std::tuple{recent, tier, s.hit_count, s.last_used_tick};
    };
    auto victim = std::ranges::min_element(snapshots_, {}, priority);
    release_pages(victim->phys_pages);
    if (victim->pinned_recurrent) {
        free_pinned_bufs_.push_back(victim->pinned_recurrent);
    }
    snapshots_.erase(victim);
    ++stats_.snapshots_evicted;
    return true;
}

int32_t HybridPrefixCache::alloc_phys_page() {
    while (free_pages_.empty()) {
        if (!evict_one_snapshot()) {
            throw std::runtime_error("HybridPrefixCache: out of physical KV cache pages");
        }
    }
    int32_t p = free_pages_.back();
    free_pages_.pop_back();
    page_refcount_[static_cast<size_t>(p)] = 1u;
    return p;
}

bool HybridPrefixCache::unshare_tail(size_t tokens, hipStream_t stream) {
    if (tokens == 0 || active_pages_.empty()) return false;
    // Protect the page containing the final prefix token even when the prefix
    // ends on a page boundary. The MTP layer's K/V and indexer cache lag the
    // main prefix by one token and are written at tokens-1 when the next token
    // arrives; writing into a page shared with a longer snapshot would corrupt
    // that snapshot's MTP state.
    const int32_t tail = active_pages_.back();
    // At the context limit every physical page can belong to the live
    // sequence. Evicting the last reference makes an extra copy unnecessary.
    while (page_refcount_[tail] > 1 && free_pages_.empty()) {
        if (!evict_one_snapshot()) throw std::runtime_error("Unaccounted shared KV page");
    }
    if (page_refcount_[tail] == 1) return false;
    const int32_t copy = alloc_phys_page();
    copy_kv_page_gpu(tail, copy, stream);
    release_page(tail);
    active_pages_.back() = copy;
    return true;
}

void HybridPrefixCache::copy_kv_page_gpu(int32_t src_phys, int32_t dst_phys, hipStream_t stream) {
    if (src_phys == dst_phys || kv_page_bytes_per_layer_ == 0) return;
    if (d_k_layer_ptrs_ != nullptr && d_v_layer_ptrs_ != nullptr && !full_k_pages_.empty()) {
        const int idx_blocks_per_page = (page_tokens_ >= 4) ? (page_tokens_ / 4) : 0;
        kv_copy_page_all_layers_gpu(
            d_k_layer_ptrs_, d_v_layer_ptrs_, d_idx_layer_ptrs_,
            static_cast<int>(full_k_pages_.size()),
            src_phys, dst_phys, kv_page_bytes_per_layer_, idx_blocks_per_page, stream);
        ++stats_.cow_page_copies;
        return;
    }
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

ReconciledPrompt HybridPrefixCache::reconcile_thinking_effort(
    const std::vector<int32_t>& prompt_ids) const
{
    ReconciledPrompt out;
    out.effective_ids = prompt_ids;
    if (!is_enabled() || prompt_ids.size() < cfg_.min_prefix_tokens) {
        return out;
    }

    const size_t P = prompt_ids.size();

    // 1. Measure best literal prefix match length across Tier 0 and Tier 1
    size_t best_literal = 0;
    if (!active_tokens_.empty()) {
        size_t lcp = common_prefix_len(active_tokens_.data(), active_tokens_.size(),
                                       prompt_ids.data(), P);
        if (lcp == active_tokens_.size() || (lcp == P && active_tokens_.size() >= P)) {
            best_literal = std::max(best_literal, std::min(lcp, P));
        }
    }
    for (const auto& s : snapshots_) {
        size_t lcp = common_prefix_len(s.tokens.data(), s.tokens.size(), prompt_ids.data(), P);
        if (lcp == s.tokens.size() || (lcp == P && s.tokens.size() >= P)) {
            best_literal = std::max(best_literal, std::min(lcp, P));
        }
    }

    // If literal match already covers the entire prompt, no reconciliation is needed!
    if (best_literal == P) {
        out.logical_cached_tokens = P;
        return out;
    }

    // 2. Build canonical representation of incoming prompt_ids
    const CanonicalSeq p_canon = build_canonical(prompt_ids.data(), P);
    const size_t Kp = p_canon.canon.size();
    if (Kp == 0) return out;

    const int target_effort = p_canon.last_effort_code;

    // Evaluate a cached candidate (Tier 0 or Tier 1) for whole-candidate canonical prefix match
    const std::vector<int32_t>* best_cand_tokens = nullptr;
    const CanonicalSeq* best_cand_canon = nullptr;
    size_t best_cand_kc = 0;
    bool best_is_exact_canon = false;

    auto try_candidate = [&](const std::vector<int32_t>& c_toks,
                             const CanonicalSeq& c_canon,
                             bool c_has_next,
                             int32_t c_next_tok) {
        if (c_toks.empty()) return;
        const size_t Kc = c_canon.canon.size();
        if (Kc == 0 || Kc > Kp) return;
        if (std::memcmp(c_canon.canon.data(), p_canon.canon.data(), Kc * sizeof(int32_t)) != 0) {
            return;
        }

        // Case A: Exact canonical prompt match with identical active effort
        if (Kc == Kp) {
            if (c_canon.last_effort_code == target_effort && c_has_next) {
                if (!best_is_exact_canon || Kc > best_cand_kc) {
                    best_cand_tokens = &c_toks;
                    best_cand_canon = &c_canon;
                    best_cand_kc = Kc;
                    best_is_exact_canon = true;
                }
            }
            return;
        }
        if (best_is_exact_canon) return;

        // Case B: Splice boundary check — candidate must end at a completed ChatML block boundary
        //         or at the end of an assistant turn right before [<|im_end|>, \n]
        const size_t N = c_toks.size();
        const bool ends_im_end_nl = (N >= 2 && c_toks[N - 2] == kTokImEnd && c_toks[N - 1] == kTokNewline);
        const bool ends_im_end    = (N >= 1 && c_toks[N - 1] == kTokImEnd);
        const bool next_is_im_end = (p_canon.canon[Kc] == kTokImEnd);
        const bool next2_is_im_end = (c_has_next && p_canon.canon[Kc] == c_next_tok &&
                                      Kc + 1 < Kp && p_canon.canon[Kc + 1] == kTokImEnd);

        if (!ends_im_end_nl && !ends_im_end && !next_is_im_end && !next2_is_im_end) {
            return;
        }

        if (Kc > best_cand_kc) {
            best_cand_tokens = &c_toks;
            best_cand_canon = &c_canon;
            best_cand_kc = Kc;
        }
    };

    // Prefer Tier 0 on ties by evaluating Tier 0 first with strict `>` update
    try_candidate(active_tokens_, active_canonical_, active_has_next_tok_, active_next_tok_);
    for (const auto& s : snapshots_) {
        try_candidate(s.tokens, s.canonical, s.has_next_tok, s.next_tok);
    }

    if (!best_cand_tokens || !best_cand_canon) {
        return out;
    }

    if (best_is_exact_canon) {
        out.effective_ids = *best_cand_tokens;
        out.logical_cached_tokens = P;
        out.effort_spliced = (out.effective_ids != prompt_ids);
        out.target_effort_code = target_effort;
        out.root_was_off = (best_cand_canon->root_effort_code == 0);
        return out;
    }

    // Construct spliced effective_ids starting with the exact cached GPU token prefix
    std::vector<int32_t> spliced = *best_cand_tokens;
    spliced.reserve(best_cand_tokens->size() + (P - p_canon.canon_to_raw[best_cand_kc]) + 20);

    size_t pos_in_prompt = p_canon.canon_to_raw[best_cand_kc];

    // Ensure the boundary block at the end of `spliced` is cleanly closed with `<|im_end|>\n`
    const auto ends_with_im_end_nl = [&]() -> bool {
        return spliced.size() >= 2 &&
               spliced[spliced.size() - 2] == kTokImEnd &&
               spliced[spliced.size() - 1] == kTokNewline;
    };

    if (!ends_with_im_end_nl()) {
        if (!spliced.empty() && spliced.back() == kTokImEnd) {
            if (pos_in_prompt < P && prompt_ids[pos_in_prompt] == kTokNewline) {
                spliced.push_back(kTokNewline);
                ++pos_in_prompt;
            } else {
                spliced.push_back(kTokNewline);
            }
        } else {
            // Close completed assistant turn from prompt_ids up through <|im_end|>[\n]
            while (pos_in_prompt < P) {
                int32_t t = prompt_ids[pos_in_prompt++];
                spliced.push_back(t);
                if (t == kTokImEnd) {
                    if (pos_in_prompt < P && prompt_ids[pos_in_prompt] == kTokNewline) {
                        spliced.push_back(kTokNewline);
                        ++pos_in_prompt;
                    }
                    break;
                }
            }
        }
    }

    // Skip any standalone effort block right at pos_in_prompt so we can emit a clean single directive
    {
        int skipped_eff = -1;
        size_t after_eff = 0;
        while (match_standalone_effort_block(prompt_ids.data(), pos_in_prompt, P, &skipped_eff, &after_eff)) {
            pos_in_prompt = after_eff;
        }
    }

    // Check if the remaining tail prompt_ids[pos_in_prompt .. P) already contains a standalone effort block
    bool tail_has_effort_block = false;
    for (size_t j = pos_in_prompt; j < P; ++j) {
        int dummy_eff = -1;
        size_t after_eff = 0;
        if (match_standalone_effort_block(prompt_ids.data(), j, P, &dummy_eff, &after_eff)) {
            tail_has_effort_block = true;
            break;
        }
    }

    const bool need_inject_effort =
        !tail_has_effort_block &&
        (target_effort >= 1 && target_effort <= 3) &&
        (target_effort != best_cand_canon->last_effort_code);

    if (!need_inject_effort) {
        spliced.insert(spliced.end(),
                       prompt_ids.begin() + static_cast<std::ptrdiff_t>(pos_in_prompt),
                       prompt_ids.end());
    } else {
        // Inject "<|im_start|>system\nReasoning effort is set to {target}.<|im_end|>\n"
        // immediately before the final user/tool turn (or before trailing assistant generation prompt)
        size_t inject_at = pos_in_prompt;
        bool found_user = false;
        for (size_t j = pos_in_prompt; j + 2 < P; ++j) {
            if (prompt_ids[j] == kTokImStart && prompt_ids[j + 2] == kTokNewline &&
                prompt_ids[j + 1] != kTokAssistant && prompt_ids[j + 1] != kTokSystem) {
                inject_at = j;
                found_user = true;
            }
        }
        if (!found_user) {
            for (size_t j = pos_in_prompt; j + 2 < P; ++j) {
                if (prompt_ids[j] == kTokImStart && prompt_ids[j + 1] == kTokAssistant &&
                    prompt_ids[j + 2] == kTokNewline) {
                    inject_at = j;
                }
            }
        }
        spliced.insert(spliced.end(),
                       prompt_ids.begin() + static_cast<std::ptrdiff_t>(pos_in_prompt),
                       prompt_ids.begin() + static_cast<std::ptrdiff_t>(inject_at));
        append_effort_directive_tokens(target_effort, spliced);
        spliced.insert(spliced.end(),
                       prompt_ids.begin() + static_cast<std::ptrdiff_t>(inject_at),
                       prompt_ids.end());
    }

    const size_t uncached_gpu_tokens =
        (spliced.size() >= best_cand_tokens->size()) ? (spliced.size() - best_cand_tokens->size()) : P;
    const size_t logical_cached = (P > uncached_gpu_tokens) ? (P - uncached_gpu_tokens) : 0;

    // Only adopt splice if it caches strictly more logical prompt tokens than literal prefix match!
    if (logical_cached <= best_literal) {
        return out;
    }

    out.effective_ids = std::move(spliced);
    out.logical_cached_tokens = logical_cached;
    out.effort_spliced = (out.effective_ids != prompt_ids);
    out.target_effort_code = target_effort;
    out.root_was_off = (best_cand_canon->root_effort_code == 0);
    return out;
}

PrefixMatchResult HybridPrefixCache::lookup(
    const std::vector<int32_t>& prompt_ids,
    bool allow_exact_match,
    bool allow_continuation_replay) const
{
    PrefixMatchResult best;
    if (!is_enabled() || prompt_ids.empty()) return best;

    const size_t P = prompt_ids.size();

    // Only generated tokens are a greedy continuation. A shorter prompt must
    // never replay the previous request's input as if the model wrote it.
    if (allow_exact_match && allow_continuation_replay &&
        active_is_deterministic_ && P >= active_prompt_len_ && active_tokens_.size() >= P &&
        std::memcmp(active_tokens_.data(), prompt_ids.data(), P * sizeof(int32_t)) == 0)
    {
        if (active_tokens_.size() > P && active_has_next_tok_ &&
            (active_next_tok_ == kTokImEnd || active_next_tok_ == 248044)) {
            best.tier = PrefixMatchResult::Tier::Tier0LiveGpu;
            best.matched_tokens = P;
            best.logical_cached_tokens = P;
            best.has_next_tok = true;
            best.next_tok = active_tokens_[P];
            best.replay_tokens.assign(active_tokens_.begin() + static_cast<std::ptrdiff_t>(P),
                                      active_tokens_.end());
            best.replay_complete = true;
            return best;
        }
    }

    auto is_prefix_match = [&](const std::vector<int32_t>& cand, bool cand_has_next) -> bool {
        const size_t L = cand.size();
        if (L == 0 || L > P) return false;
        if (L == P && (!allow_exact_match || !cand_has_next)) return false;
        return std::memcmp(cand.data(), prompt_ids.data(), L * sizeof(int32_t)) == 0;
    };

    // 1. Check Tier 0 (Live GPU state — 0 ms restore!)
    if (!active_tokens_.empty() &&
        is_prefix_match(active_tokens_, active_has_next_tok_ && active_is_deterministic_)) {
        best.tier = PrefixMatchResult::Tier::Tier0LiveGpu;
        best.matched_tokens = active_tokens_.size();
        best.logical_cached_tokens = best.matched_tokens;
        best.snapshot_index = -1;
        best.has_next_tok = active_has_next_tok_;
        best.next_tok = active_next_tok_;
    }

    // 2. Check Tier 1 (Pinned Host RAM snapshots — pick strictly longest match; tie goes to Tier 0,
    //    unless Tier 1 has a stored deterministic continuation replay for an exact match!)
    for (int i = 0; i < static_cast<int>(snapshots_.size()); ++i) {
        const auto& s = snapshots_[static_cast<size_t>(i)];
        const bool can_replay = allow_exact_match && allow_continuation_replay &&
                                s.tokens.size() == P && s.is_deterministic &&
                                !s.det_continuation.empty();
        if (s.tokens.size() < best.matched_tokens) continue;
        if (s.tokens.size() == best.matched_tokens && !(can_replay && best.replay_tokens.empty())) {
            continue;
        }
        if (is_prefix_match(s.tokens, s.has_next_tok && s.is_deterministic)) {
            // If Tier 0 already matched P tokens, keep Tier 0 (0 ms) while borrowing s.det_continuation!
            if (best.tier == PrefixMatchResult::Tier::Tier0LiveGpu && best.matched_tokens == P) {
                if (can_replay) {
                    best.replay_tokens = s.det_continuation;
                    best.replay_complete = s.det_hit_stop;
                }
                continue;
            }
            best.tier = PrefixMatchResult::Tier::Tier1Snapshot;
            best.matched_tokens = s.tokens.size();
            best.logical_cached_tokens = best.matched_tokens;
            best.snapshot_index = i;
            best.has_next_tok = s.has_next_tok;
            best.next_tok = s.next_tok;
            if (can_replay) {
                best.replay_tokens = s.det_continuation;
                best.replay_complete = s.det_hit_stop;
            } else {
                best.replay_tokens.clear();
                best.replay_complete = false;
            }
        }
    }

    return best;
}

void HybridPrefixCache::restore(
    const PrefixMatchResult& match,
    size_t logical_prompt_len,
    void* d_recurrent_slab,
    int32_t* d_page_table,
    hipStream_t stream)
{
    wait_pending_snapshot_dma();
    ++stats_.total_requests;
    stats_.total_prompt_tokens += static_cast<uint64_t>(logical_prompt_len);
    ++tick_;

    const size_t reported_cached =
        std::min(logical_prompt_len,
                 match.logical_cached_tokens > 0 ? match.logical_cached_tokens : match.matched_tokens);

    // Zero-GPU fast path when deterministic continuation replay covers 100% of generation!
    if (match.replay_complete && !match.replay_tokens.empty()) {
        ++stats_.prefix_hits;
        if (match.tier == PrefixMatchResult::Tier::Tier0LiveGpu) {
            ++stats_.tier0_live_hits;
        } else {
            ++stats_.tier1_snapshot_hits;
            if (match.snapshot_index >= 0 &&
                static_cast<size_t>(match.snapshot_index) < snapshots_.size()) {
                auto& snap = snapshots_[static_cast<size_t>(match.snapshot_index)];
                snap.last_used_tick = tick_;
                ++snap.hit_count;
            }
        }
        ++stats_.exact_prompt_hits;
        ++stats_.continuation_replays;
        if (match.effort_spliced) ++stats_.effort_switch_hits;
        stats_.total_cached_tokens += static_cast<uint64_t>(logical_prompt_len);
        return;
    }

    if (match.tier == PrefixMatchResult::Tier::Tier0LiveGpu && match.matched_tokens > 0) {
        ++stats_.prefix_hits;
        ++stats_.tier0_live_hits;
        if (match.effort_spliced) ++stats_.effort_switch_hits;
        stats_.total_cached_tokens += static_cast<uint64_t>(reported_cached);
        if (reported_cached == logical_prompt_len) ++stats_.exact_prompt_hits;

        if (unshare_tail(match.matched_tokens, stream)) {
            upload_active_page_table(d_page_table, stream);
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
        if (match.effort_spliced) ++stats_.effort_switch_hits;
        stats_.total_cached_tokens += static_cast<uint64_t>(reported_cached);
        if (reported_cached == logical_prompt_len) ++stats_.exact_prompt_hits;

        // Retain snapshot's pages BEFORE releasing old active_pages_ (in case they overlap!).
        std::vector<int32_t> new_pages = snap.phys_pages;
        retain_pages(new_pages);
        release_pages(active_pages_);
        active_pages_ = std::move(new_pages);
        active_tokens_ = snap.tokens;
        active_canonical_ = snap.canonical;
        active_has_next_tok_ = snap.has_next_tok;
        active_next_tok_ = snap.next_tok;
        active_is_deterministic_ = snap.is_deterministic;
        active_prompt_len_ = snap.tokens.size();

        // Restore 61.5 MiB contiguous recurrent state slab in ONE PCIe 5.0 H2D burst (~1.2 ms)!
        if (d_recurrent_slab && snap.pinned_recurrent && recurrent_slab_bytes_ > 0) {
            HIP_CHECK(hipMemcpyAsync(d_recurrent_slab, snap.pinned_recurrent,
                                     recurrent_slab_bytes_, hipMemcpyHostToDevice, stream));
        }

        unshare_tail(active_tokens_.size(), stream);
        upload_active_page_table(d_page_table, stream);
        auto t1 = std::chrono::steady_clock::now();
        stats_.total_restore_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return;
    }

    // Cold miss: release previous active pages, zero recurrent state slab cleanly!
    release_pages(active_pages_);
    active_pages_.clear();
    active_tokens_.clear();
    active_canonical_ = {};
    active_has_next_tok_ = false;
    active_next_tok_ = -1;
    active_is_deterministic_ = false;

    if (d_recurrent_slab && recurrent_slab_bytes_ > 0) {
        HIP_CHECK(hipMemsetAsync(d_recurrent_slab, 0, recurrent_slab_bytes_, stream));
    }
}

void HybridPrefixCache::ensure_active_pages(int needed_pages, int32_t* d_page_table, hipStream_t stream) {
    grow_pages(active_pages_, needed_pages, d_page_table, stream);
}

std::vector<int32_t> HybridPrefixCache::detach_active_pages() {
    std::vector<int32_t> pages;
    pages.swap(active_pages_);
    invalidate_live_state();
    return pages;
}

void HybridPrefixCache::grow_pages(std::vector<int32_t>& pages, int needed_pages,
                                   int32_t* d_page_table, hipStream_t stream) {
    if (needed_pages <= static_cast<int>(pages.size())) return;
    if (needed_pages > max_kv_pages_) throw std::runtime_error("KV page table capacity exceeded");
    while (static_cast<int>(pages.size()) < needed_pages) {
        pages.push_back(alloc_phys_page());
    }
    if (d_page_table) {
        HIP_CHECK(hipMemcpyAsync(d_page_table, pages.data(), pages.size() * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream));
    }
}

void HybridPrefixCache::save_snapshot(
    const int32_t* tokens,
    size_t len,
    const void* d_recurrent_slab,
    bool is_priority_boundary,
    bool has_next_tok,
    int32_t next_tok,
    hipStream_t stream,
    bool is_deterministic,
    void* d_recurrent_backup,
    hipStream_t dma_stream)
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
            if (has_next_tok && is_deterministic) {
                s.has_next_tok = true;
                s.next_tok = next_tok;
                s.is_deterministic = true;
            }
            return;
        }
    }

    // Ensure previous async DMA (using free_pinned_bufs_ / d_recurrent_backup) finished before mutating them.
    wait_pending_snapshot_dma();

    // Ensure capacity (evict cold leaf snapshots before hot shared system prompts / conversation turns)
    while (snapshots_.size() >= cfg_.max_snapshots) {
        if (!evict_one_snapshot()) return;
    }

    void* pinned_buf = alloc_pinned_recurrent_buf();

    auto t0 = std::chrono::steady_clock::now();
    if (d_recurrent_slab && pinned_buf && recurrent_slab_bytes_ > 0) {
        if (d_recurrent_backup && dma_stream && snapshot_ready_ev_ && snapshot_dma_done_ev_) {
            HIP_CHECK(hipMemcpyAsync(d_recurrent_backup, d_recurrent_slab,
                                     recurrent_slab_bytes_, hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipEventRecord(snapshot_ready_ev_, stream));
            HIP_CHECK(hipStreamWaitEvent(dma_stream, snapshot_ready_ev_, 0));
            HIP_CHECK(hipMemcpyAsync(pinned_buf, d_recurrent_backup,
                                     recurrent_slab_bytes_, hipMemcpyDeviceToHost, dma_stream));
            HIP_CHECK(hipEventRecord(snapshot_dma_done_ev_, dma_stream));
            snapshot_dma_in_flight_ = true;
        } else {
            HIP_CHECK(hipMemcpyAsync(pinned_buf, d_recurrent_slab,
                                     recurrent_slab_bytes_, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    stats_.total_save_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    const size_t needed_pages =
        (len + static_cast<size_t>(page_tokens_) - 1) / static_cast<size_t>(page_tokens_);
    Snapshot snap;
    snap.tokens.assign(tokens, tokens + len);
    snap.canonical = build_canonical(tokens, len);
    snap.token_hash = h;
    snap.last_used_tick = ++tick_;
    snap.is_priority_boundary = is_priority_boundary;
    snap.has_next_tok = has_next_tok;
    snap.next_tok = next_tok;
    snap.is_deterministic = is_deterministic;
    snap.pinned_recurrent = pinned_buf;

    const size_t copy_pages = std::min(needed_pages, active_pages_.size());
    snap.phys_pages.assign(active_pages_.begin(),
                           active_pages_.begin() + static_cast<std::ptrdiff_t>(copy_pages));
    retain_pages(snap.phys_pages);

    snapshots_.push_back(std::move(snap));
    ++stats_.snapshots_saved;
}

void HybridPrefixCache::record_deterministic_continuation(
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const std::vector<int32_t>& generated_tokens,
    bool hit_stop_token)
{
    if (!is_enabled() || !prompt_tokens || prompt_len == 0 || generated_tokens.empty()) return;
    const uint64_t h = hash_tokens(prompt_tokens, prompt_len);
    for (auto& s : snapshots_) {
        if (s.tokens.size() == prompt_len && s.token_hash == h &&
            std::memcmp(s.tokens.data(), prompt_tokens, prompt_len * sizeof(int32_t)) == 0) {
            if (generated_tokens.size() >= s.det_continuation.size() || hit_stop_token) {
                s.is_deterministic = true;
                s.det_continuation = generated_tokens;
                s.det_hit_stop = hit_stop_token;
            }
            return;
        }
    }
}

void HybridPrefixCache::set_live_state(
    std::vector<int32_t> tokens,
    bool has_next_tok,
    int32_t next_tok,
    bool is_deterministic,
    size_t prompt_len)
{
    // Generation grows pages in small batches. Keep only the actual
    // sequence so CoW on the next turn copies the correct partial tail.
    const size_t used = (tokens.size() + page_tokens_ - 1) / page_tokens_;
    while (active_pages_.size() > used) {
        release_page(active_pages_.back());
        active_pages_.pop_back();
    }
    active_tokens_ = std::move(tokens);
    active_prompt_len_ = prompt_len;
    active_canonical_ = build_canonical(active_tokens_.data(), active_tokens_.size());
    active_has_next_tok_ = has_next_tok;
    active_next_tok_ = next_tok;
    active_is_deterministic_ = is_deterministic;
}

void HybridPrefixCache::invalidate_live_state() {
    release_pages(active_pages_);
    active_pages_.clear();
    active_tokens_.clear();
    active_canonical_ = {};
    active_has_next_tok_ = false;
    active_next_tok_ = -1;
    active_is_deterministic_ = false;
}

void HybridPrefixCache::clear_all() {
    wait_pending_snapshot_dma();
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
