#include "model/qwen4_model.hpp"
#include "kernels/exl3_codebook.cuh"
#include "core/qprof.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <stdexcept>
#include <vector>
#include <thread>

namespace fs = std::filesystem;

namespace qwen4 {

namespace {

constexpr size_t kNgramTableSize = 65536;  // Power of 2 (2 MiB host RAM)

inline uint16_t bf16_to_fp16_u16(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f32_to_fp16_bits(f);
}

inline float bf16_to_f32(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline size_t align_up(size_t n, size_t alignment) {
    return (n + alignment - 1) & ~(alignment - 1);
}

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline size_t trigram_slot(int32_t k2, int32_t k1, int32_t k0) {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k2)) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k1)) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k0)) * 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    return static_cast<size_t>(h & (kNgramTableSize - 1));
}

constexpr int32_t kImagePadTokenId = 248056;

inline uint64_t effective_span_hash(const VisualEmbedSpan& sp) {
    if (sp.content_hash != 0) return sp.content_hash;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint16_t v : sp.embeds_fp16) {
        h ^= static_cast<uint64_t>(v);
        h *= 0x100000001b3ULL;
    }
    h ^= static_cast<uint64_t>(sp.grid_t) << 16;
    h ^= static_cast<uint64_t>(sp.grid_h_merged) << 32;
    h ^= static_cast<uint64_t>(sp.grid_w_merged) << 48;
    return h ? h : 1ULL;
}

inline int32_t make_visual_cache_key_tok(uint64_t eff_hash, const VisualEmbedSpan& sp, size_t k) {
    uint64_t x = eff_hash ^ (static_cast<uint64_t>(k) * 0x9e3779b97f4a7c15ULL);
    x ^= (static_cast<uint64_t>(sp.grid_t) * 0x517cc1b727220a95ULL);
    x ^= (static_cast<uint64_t>(sp.grid_h_merged) << 24) ^ static_cast<uint64_t>(sp.grid_w_merged);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    // Negative sentinel key outside [0, vocab_size) so HybridPrefixCache isolates distinct images
    return static_cast<int32_t>(0x80000000u | (static_cast<uint32_t>(x) & 0x7FFFFFFFu));
}

}  // namespace

Qwen4DecodeEngine::~Qwen4DecodeEngine() {
    free_all();
}

void Qwen4DecodeEngine::free_all() {
    if (compute_stream_) (void)hipStreamSynchronize(compute_stream_);
    if (dma_stream_) (void)hipStreamSynchronize(dma_stream_);

    for (int m = 0; m < 5; ++m) {
        graph_full_nohead_m_[m].reset();
        graph_seg0_m_[m].reset();
        graph_seg1_nohead_m_[m].reset();
        graph_full_sparse_nohead_m_[m].reset();
        graph_seg1_sparse_nohead_m_[m].reset();
        sparse_graphs_captured_[m] = false;
        graph_head_argmax_m_[m].reset();
        graph_head_logits_m_[m].reset();
        graph_independent_[m].reset();
    }
    graph_head_samp_m1_.reset();
    graph_verify_m4_.reset();
    graph_mtp_draft_.reset();
    graph_mtp_draft_devpos_[0].reset();
    graph_mtp_draft_devpos_[1].reset();
    for (int k = 0; k < 4; ++k) graph_mtp_chain_[k].reset();
    for (int k = 0; k < 4; ++k) graph_mtp_chain_greedy_[k].reset();
    for (int m = 0; m < 4; ++m) graph_mtp_kv_sync_m_[m].reset();
    for (int b = 0; b < kNumPrefillBuckets; ++b) {
        graph_prefill_full_[b].reset();
        graph_prefill_seg0_[b].reset();
        graph_prefill_seg1_[b].reset();
        prefill_graph_full_captured_[b] = false;
        prefill_graph_split_captured_[b] = false;
    }
    persistent_graphs_captured_ = false;
    hip_graph_captures_ = 0;

    prefix_cache_.reset();
    page_table_is_identity_ = true;

    mtp_shortlist_ = {};
    has_mtp_layer_ = false;
    has_mtp_hc_mixer_ = false;
    has_mtp_fc_ = false;
    ple_ = PleWeightsGpu{};
    final_hc_mixer_ = FinalHyperConnMixerGpu{};
    mtp_hc_mixer_ = FinalHyperConnMixerGpu{};
    mtp_pre_fc_norm_emb_ = nullptr;
    mtp_pre_fc_norm_hid_ = nullptr;
    mtp_fc_emb_ = nullptr;
    mtp_fc_hid_ = nullptr;
    mtp_fc_emb_exl3_ = Exl3LinearGpu{};
    mtp_fc_hid_exl3_ = Exl3LinearGpu{};
    d_mtp_k_pages_ = nullptr;
    d_mtp_v_pages_ = nullptr;
    d_mtp_idx_k_cache_ = nullptr;
    d_mtp_idx_k_tail_ = nullptr;
    d_last_hidden_streams_ = nullptr;
    d_mtp_chain_hid_ = nullptr;
    d_mtp_tail_after_d0_ = nullptr;
    d_mtp_pos_ids_ = nullptr;
    d_mtp_step_meta_ = nullptr;
    d_mtp_draft_toks_ = nullptr;
    d_hc_normed_ = nullptr;
    d_hc_mid_ = nullptr;
    d_hc_mix_logits_ = nullptr;
    d_hc_inject_w_ = nullptr;
    d_y_rot_ = nullptr;
    d_i8_plane_ = nullptr;
    d_i8_q_ = nullptr;
    d_i8_s_ = nullptr;
    d_qsa_rope_table_ = nullptr;
    d_hc_q_ = nullptr;
    d_hc_sx_ = nullptr;
    d_hc_mid_q_ = nullptr;
    d_hc_mid_sx_ = nullptr;
    i8_plane_bytes_ = 0;
    i8_q_bytes_ = 0;
    d_q_raw_ = nullptr;
    d_attn_gate_ = nullptr;
    d_idx_qk_ = nullptr;
    d_idx_q_scratch_ = nullptr;
    d_idx_scores_ = nullptr;
    d_samp_stage_vals_ = nullptr;
    d_samp_stage_ids_ = nullptr;
    d_seen_mask_ = nullptr;
    d_samp_meta_ = nullptr;
    d_draft_dists_ = nullptr;
    d_verify_res_ = nullptr;
    d_a_ = nullptr;
    d_b_ = nullptr;
    d_ple_key_ = nullptr;
    d_ple_val_ = nullptr;
    d_ple_conv_state_ = nullptr;
    d_step_meta_ = nullptr;
    d_sublayer_arena_ = nullptr;
    d_recurrent_slab_ = nullptr;
    d_lane_states_ = nullptr;
    d_lane_pages_ = nullptr;
    d_lane_seen_ = nullptr;
    d_recurrent_backup_ = nullptr;
    d_verify_layers_ = nullptr;
    recurrent_slab_bytes_ = 0;
    recurrent_main_bytes_ = 0;
    max_kv_pages_ = 0;
    max_compressed_blocks_ = 0;
    kv_page_bytes_per_layer_ = 0;
    d_kv_stage_k_ = nullptr;
    d_kv_stage_v_ = nullptr;
    d_stage_bt_ = nullptr;
    d_stage_list_ = nullptr;
    d_stage_count_ = nullptr;
    kv_stage_cap_blocks_ = 0;
    kv_stage_max_blocks_ = 0;
    qsa_union_ = QsaSparseUnionScratch{};

    if (engram_ready_ev_) { (void)hipEventDestroy(engram_ready_ev_); engram_ready_ev_ = nullptr; }
    if (engram_consumed_ev_) { (void)hipEventDestroy(engram_consumed_ev_); engram_consumed_ev_ = nullptr; }
    if (backup_start_ev_) { (void)hipEventDestroy(backup_start_ev_); backup_start_ev_ = nullptr; }
    if (backup_done_ev_) { (void)hipEventDestroy(backup_done_ev_); backup_done_ev_ = nullptr; }
    engram_consumed_pending_ = false;
    for (int s = 0; s < 2; ++s) {
        embed_copy_pending_[s] = false;
        mtp_copy_pending_[s] = false;
        if (embed_copy_done_ev_[s]) { (void)hipEventDestroy(embed_copy_done_ev_[s]); embed_copy_done_ev_[s] = nullptr; }
        if (mtp_copy_done_ev_[s]) { (void)hipEventDestroy(mtp_copy_done_ev_[s]); mtp_copy_done_ev_[s] = nullptr; }
        if (h_pinned_embed_[s]) { (void)hipHostFree(h_pinned_embed_[s]); h_pinned_embed_[s] = nullptr; }
        if (h_pinned_pos_ids_[s]) { (void)hipHostFree(h_pinned_pos_ids_[s]); h_pinned_pos_ids_[s] = nullptr; }
        if (h_pinned_step_meta_[s]) { (void)hipHostFree(h_pinned_step_meta_[s]); h_pinned_step_meta_[s] = nullptr; }
        if (h_pinned_mtp_pos_ids_[s]) { (void)hipHostFree(h_pinned_mtp_pos_ids_[s]); h_pinned_mtp_pos_ids_[s] = nullptr; }
        if (h_pinned_mtp_step_meta_[s]) { (void)hipHostFree(h_pinned_mtp_step_meta_[s]); h_pinned_mtp_step_meta_[s] = nullptr; }
    }
    if (compute_stream_) { (void)hipStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (dma_stream_) { (void)hipStreamDestroy(dma_stream_); dma_stream_ = nullptr; }
    if (h_pinned_out_tok_) { (void)hipHostFree(h_pinned_out_tok_); h_pinned_out_tok_ = nullptr; }
    if (h_pinned_samp_meta_) { (void)hipHostFree(h_pinned_samp_meta_); h_pinned_samp_meta_ = nullptr; }
    if (h_pinned_draft_dists_) { (void)hipHostFree(h_pinned_draft_dists_); h_pinned_draft_dists_ = nullptr; }
    if (h_pinned_verify_res_) { (void)hipHostFree(h_pinned_verify_res_); h_pinned_verify_res_ = nullptr; }
    for (void* p : owned_gpu_ptrs_) {
        if (p) (void)hipFree(p);
    }
    owned_gpu_ptrs_.clear();
    for (void* p : owned_host_ptrs_) {
        if (p) (void)hipHostFree(p);
    }
    owned_host_ptrs_.clear();
    layers_.clear();
    d_dn_states_.clear();
    d_conv_states_.clear();
    d_k_pages_.clear();
    d_v_pages_.clear();
    d_idx_k_caches_.clear();
    d_idx_k_tails_.clear();
    engram_ = nullptr;
    owned_engram_.reset();
    owned_repo_.reset();
    if (release_shards_.joinable()) release_shards_.join();
    if (h_mapped_embed_bf16_) { (void)hipHostFree(h_mapped_embed_bf16_); h_mapped_embed_bf16_ = nullptr; }
    d_mapped_embed_bf16_ = nullptr;
    host_embed_bf16_ = nullptr;
    active_pos_ids_3d_.clear();
    active_rope_delta_ = 0;
    spec_drafted_total_ = 0;
    spec_accepted_total_ = 0;
    ngram_table_.clear();
    moe_scratch_ = {};
    moe_prefill_scratch_ = {};
}

void Qwen4DecodeEngine::init_ngram_draft_table() {
    ngram_table_.assign(kNgramTableSize, NgramDraftEntry{});
    // Pre-seed universal Qwen4 XML / thinking / markdown continuations
    auto seed = [&](int32_t a, int32_t b, int32_t c, int32_t n0, int32_t n1 = -1, int32_t n2 = -1) {
        auto& e = ngram_table_[trigram_slot(a, b, c)];
        e.k2 = a; e.k1 = b; e.k0 = c;
        e.next[0] = n0; e.next[1] = n1; e.next[2] = n2;
        e.len = static_cast<uint8_t>((n2 >= 0) ? 3 : ((n1 >= 0) ? 2 : 1));
        e.conf = 2;
    };
    // "</think>" (248069) followed by "\n\n" (271)
    seed(13, 248069, 271, 791);  // ".\n</think>\n\nThe" common start (verified losslessly!)
}

void Qwen4DecodeEngine::reset_ngram_draft_cache() {
    init_ngram_draft_table();
    spec_drafted_total_ = 0;
    spec_accepted_total_ = 0;
}

int Qwen4DecodeEngine::draft_tokens_cpu(
    const std::vector<int32_t>& live_seq,
    int32_t cur_tok,
    int max_k,
    int32_t eos_id,
    int32_t im_end_id,
    int min_match,
    int32_t* out_drafts) const
{
    if (max_k <= 0) return 0;
    if (max_k > 3) max_k = 3;

    const size_t L = live_seq.size();
    const int32_t c0 = cur_tok;
    const int32_t c1 = (L >= 1) ? live_seq[L - 1] : -1;
    const int32_t c2 = (L >= 2) ? live_seq[L - 2] : -1;
    const int match_limit = std::max(4, min_match);

    // Prefer the most recent match on ties. cur_tok is the virtual last row at L.
    if (L >= static_cast<size_t>(std::max(3, min_match)) && c1 >= 0) {
        const size_t scan_start = (L > 4096) ? (L - 4096) : 1;
        size_t best_pos = 0;
        int best_len = 0;
        for (size_t idx = L - 1; idx >= scan_start; --idx) {
            if (live_seq[idx] == c0 && live_seq[idx - 1] == c1) {
                int mlen = 2;
                while (mlen < match_limit && idx >= static_cast<size_t>(mlen) &&
                       live_seq[idx - mlen] == live_seq[L - mlen]) {
                    ++mlen;
                }
                if (mlen > best_len) {
                    best_len = mlen;
                    best_pos = idx;
                    if (best_len == match_limit) break;
                }
            }
        }

        if (best_len >= min_match) {
            const int cap_k = (best_len >= 3) ? max_k : std::min(max_k, 2);
            int k = 0;
            for (int step = 1; step <= cap_k; ++step) {
                const size_t src = best_pos + step;
                int32_t cand = -1;
                if (src < L) {
                    cand = live_seq[src];
                } else if (src == L) {
                    cand = cur_tok;
                } else {
                    break;
                }
                if (cand < 0 || cand == eos_id || cand == im_end_id) break;
                out_drafts[k++] = cand;
            }
            if (k > 0) return k;
        }
    }

    // Learned trigrams are only useful when no neural draft is available.
    if (min_match > 3) return 0;
    if (c2 >= 0 && c1 >= 0 && !ngram_table_.empty()) {
        const auto& e = ngram_table_[trigram_slot(c2, c1, c0)];
        if (e.k2 == c2 && e.k1 == c1 && e.k0 == c0 && e.len > 0 &&
            (e.conf >= 2 || min_match == 2)) {
            const int cap_k = std::min(max_k, static_cast<int>(e.len));
            int k = 0;
            for (int i = 0; i < cap_k; ++i) {
                int32_t cand = e.next[i];
                if (cand < 0 || cand == eos_id || cand == im_end_id) break;
                out_drafts[k++] = cand;
            }
            if (k > 0) return k;
        }
    }

    return 0;
}

void Qwen4DecodeEngine::update_ngram_draft_table(
    const std::vector<int32_t>& full_seq,
    size_t gen_start_idx)
{
    if (ngram_table_.empty() || full_seq.size() < 4) return;
    const size_t start = (gen_start_idx >= 2) ? (gen_start_idx - 2) : 0;
    for (size_t i = start; i + 3 < full_seq.size(); ++i) {
        const int32_t k2 = full_seq[i];
        const int32_t k1 = full_seq[i + 1];
        const int32_t k0 = full_seq[i + 2];
        auto& e = ngram_table_[trigram_slot(k2, k1, k0)];
        const int avail = static_cast<int>(std::min<size_t>(3, full_seq.size() - (i + 3)));
        if (e.k2 == k2 && e.k1 == k1 && e.k0 == k0) {
            if (e.next[0] == full_seq[i + 3]) {
                if (e.conf < 15) ++e.conf;
                if (avail >= e.len) {
                    for (int j = 0; j < avail; ++j) e.next[j] = full_seq[i + 3 + static_cast<size_t>(j)];
                    e.len = static_cast<uint8_t>(avail);
                }
                continue;
            }
            if (e.conf > 1) {
                --e.conf;
                continue;
            }
        }
        e.k2 = k2;
        e.k1 = k1;
        e.k0 = k0;
        for (int j = 0; j < avail; ++j) e.next[j] = full_seq[i + 3 + static_cast<size_t>(j)];
        for (int j = avail; j < 3; ++j) e.next[j] = -1;
        e.len = static_cast<uint8_t>(avail);
        e.conf = 1;
    }
}

void Qwen4DecodeEngine::allocate_runtime_buffers() {
    const int width = cfg_.max_decode_batch;
    if (width < 1 || width > kMaxDecodeM) throw std::invalid_argument("Decode batch must be in [1,4]");
    HIP_CHECK(hipStreamCreate(&compute_stream_));
    HIP_CHECK(hipStreamCreate(&dma_stream_));
    HIP_CHECK(hipEventCreateWithFlags(&engram_ready_ev_, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&engram_consumed_ev_, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&backup_start_ev_, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&backup_done_ev_, hipEventDisableTiming));
    engram_consumed_pending_ = false;
    for (int s = 0; s < 2; ++s) {
        HIP_CHECK(hipEventCreateWithFlags(&embed_copy_done_ev_[s], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&mtp_copy_done_ev_[s], hipEventDisableTiming));
        embed_copy_pending_[s] = false;
        mtp_copy_pending_[s] = false;
    }

    mtp_rope_shift_ = 0;
    if (const char* rs = std::getenv("QWEN4_MTP_ROPE_SHIFT")) {
        mtp_rope_shift_ = std::atoi(rs);
    }
    mtp_draft_target_k_ = 2;
    mtp_adaptive_k_ = true;
    if (const char* tk = std::getenv("QWEN4_MTP_TARGET_K")) {
        if (std::string(tk) == "auto" || std::string(tk) == "AUTO") {
            mtp_adaptive_k_ = true;
            mtp_draft_target_k_ = 2;
        } else {
            mtp_adaptive_k_ = false;
            mtp_draft_target_k_ = std::max(1, std::min(3, std::atoi(tk)));
        }
    }
    mtp_case1_recovery_ = true;
    if (const char* cr = std::getenv("QWEN4_MTP_CASE1_RECOVERY")) {
        mtp_case1_recovery_ = (std::atoi(cr) != 0);
    }

    init_ngram_draft_table();

    const int D = cfg_.hidden_size;
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * D;
    constexpr size_t PM = static_cast<size_t>(kMaxPrefillM);
    constexpr size_t DM = static_cast<size_t>(kMaxDecodeM);   // 4

    // Paged INT4 KV Cache + QSA Compressed Indexer Cache bounds (needed for arena sizing)
    max_kv_pages_ = (cfg_.max_seq_len + cfg_.qsa.page_tokens - 1) / cfg_.qsa.page_tokens;
    max_compressed_blocks_ = max_kv_pages_ * (cfg_.qsa.page_tokens / cfg_.qsa.indexer_compress_ratio);

    const size_t qkv_bytes       = PM * 8192 * sizeof(__half);
    const size_t qkv_conv_bytes  = PM * 8192 * sizeof(__half);
    const size_t z_bytes         = PM * 4096 * sizeof(__half);
    const size_t dn_out_bytes    = PM * 4096 * sizeof(__half);
    const size_t hc_mix_bytes    = PM * hc_dim * sizeof(__half);
    const size_t idx_score_bytes = static_cast<size_t>(QsaConfig::kIdxScoreBatch) *
                                   static_cast<size_t>(max_compressed_blocks_) * sizeof(float);

    const size_t s_buf_bytes     = align_up(static_cast<size_t>(MoePrefillScratch::kMaxAssign) * D * sizeof(__half), 256);
    const size_t s_act_bytes     = align_up(static_cast<size_t>(MoePrefillScratch::kMaxAssign) * 512 * sizeof(__half), 256);
    const size_t moe_arena_bytes = s_buf_bytes * 2 + s_act_bytes * 2;
    const size_t sub_off_conv    = align_up(qkv_bytes, 256);
    const size_t sub_off_z       = align_up(sub_off_conv + qkv_conv_bytes, 256);
    const size_t sub_off_dn      = align_up(sub_off_z + z_bytes, 256);
    const size_t sub_off_hcm     = align_up(sub_off_dn + dn_out_bytes, 256);
    // Scoring runs between HC mixing operations. The MoE arena already
    // reserves 64 MiB beyond the attention tensors at a 2048-row prefill.
    const size_t tail_bytes      = std::max(hc_mix_bytes, idx_score_bytes);
    const size_t arena_bytes     = std::max(moe_arena_bytes, sub_off_hcm + tail_bytes);
    d_sublayer_arena_            = gpu_alloc<uint8_t>(arena_bytes);

    d_streams_       = gpu_alloc<__half>(PM * hc_dim);
    d_hc_normed_     = gpu_alloc<__half>(PM * hc_dim);
    d_hc_mid_        = gpu_alloc<__half>(PM * 256);
    d_hc_inject_w_   = gpu_alloc<float>(PM * cfg_.hc_count);
    d_x_             = gpu_alloc<__half>(PM * D);
    d_x_norm_        = gpu_alloc<__half>(PM * D);
    d_x_rot_         = gpu_alloc<__half>(PM * 8192);
    d_y_rot_         = gpu_alloc<__half>(PM * 8192);
    i8_plane_bytes_  = 32ull << 20;
    i8_q_bytes_      = static_cast<size_t>(PM) * 4096;
    d_i8_plane_      = gpu_alloc<int8_t>(i8_plane_bytes_);
    d_i8_q_          = gpu_alloc<int8_t>(i8_q_bytes_);
    d_i8_s_          = gpu_alloc<float>(PM);
    d_qsa_rope_table_ = gpu_alloc<float>(static_cast<size_t>(PM) * 64);
    d_hc_q_          = gpu_alloc<int8_t>(static_cast<size_t>(PM) * 8192);
    d_hc_sx_         = gpu_alloc<float>(static_cast<size_t>(PM) * 4);
    d_hc_mid_q_      = gpu_alloc<int8_t>(static_cast<size_t>(PM) * 256);
    d_hc_mid_sx_     = gpu_alloc<float>(PM);
    d_sub_out_       = gpu_alloc<__half>(PM * D);
    // Mutually exclusive sublayer activations & MoE sorted scratch aliased into d_sublayer_arena_:
    d_qkv_           = reinterpret_cast<__half*>(d_sublayer_arena_ + 0);
    d_qkv_conv_      = reinterpret_cast<__half*>(d_sublayer_arena_ + sub_off_conv);
    d_z_             = reinterpret_cast<__half*>(d_sublayer_arena_ + sub_off_z);
    d_dn_out_        = reinterpret_cast<__half*>(d_sublayer_arena_ + sub_off_dn);
    d_hc_mix_logits_ = reinterpret_cast<__half*>(d_sublayer_arena_ + sub_off_hcm);
    d_a_             = gpu_alloc<__half>(PM * cfg_.deltanet.num_v_heads);
    d_b_             = gpu_alloc<__half>(PM * cfg_.deltanet.num_v_heads);
    // Non-overlapping per-layer buffer aliases (DeltaNet vs Full-Attn vs Layer-1 PLE are mutually exclusive):
    d_q_raw_         = d_qkv_;        // [PM, 8192]
    d_q_             = d_z_;          // [PM, 4096]
    d_attn_gate_     = d_dn_out_;     // [PM, 4096]
    d_attn_out_      = d_qkv_conv_;   // [PM, 4096] inside [PM, 8192]
    d_ple_key_       = d_qkv_;        // [PM, 8192]
    d_k_             = gpu_alloc<__half>(PM * 512);
    d_v_             = gpu_alloc<__half>(PM * 512);
    d_idx_qk_        = gpu_alloc<__half>(PM * 640);
    d_idx_q_scratch_ = gpu_alloc<__half>(PM * 4 * 128);
    d_engram_vec_    = gpu_alloc<__half>(PM * D);
    const size_t ple_dim = hc_dim;
    d_ple_val_       = gpu_alloc<__half>(PM * D);

    // Decode-only scratch (M <= 4)
    d_logits_        = gpu_alloc<__half>(DM * cfg_.vocab_size);
    d_partial_       = gpu_alloc<float>(DM * 16 * 8192);
    d_pos_ids_       = gpu_alloc<int32_t>(PM * 3);
    d_step_meta_     = gpu_alloc<QsaStepMeta>(width);
    d_mtp_pos_ids_   = gpu_alloc<int32_t>(PM * 3);
    d_mtp_step_meta_ = gpu_alloc<QsaStepMeta>(1);
    d_mtp_chain_hid_ = gpu_alloc<__half>(hc_dim);
    d_mtp_tail_after_d0_ = gpu_alloc<QsaIndexerTailState>(1);
    d_mtp_draft_toks_ = gpu_alloc<int32_t>(3);

    d_argmax_vals_ = gpu_alloc<float>(DM * 256);
    d_argmax_ids_  = gpu_alloc<int32_t>(DM * 256);
    d_samp_stage_vals_ = gpu_alloc<float>(DM * kSampleStageBlocks * kSampleStageMaxK);
    d_samp_stage_ids_  = gpu_alloc<int32_t>(DM * kSampleStageBlocks * kSampleStageMaxK);
    d_seen_mask_   = gpu_alloc<uint8_t>(cfg_.vocab_size);
    HIP_CHECK(hipMemset(d_seen_mask_, 0, cfg_.vocab_size));
    d_samp_meta_   = gpu_alloc<SamplingStepMeta>(width);
    d_draft_dists_ = gpu_alloc<SpecDraftDist>(3);
    d_verify_res_  = gpu_alloc<SpecVerifyResult>(1);
    HIP_CHECK(hipHostMalloc(&h_pinned_out_tok_, DM * sizeof(int32_t), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_pinned_samp_meta_, width * sizeof(SamplingStepMeta), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_pinned_draft_dists_, 3 * sizeof(SpecDraftDist), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_pinned_verify_res_, sizeof(SpecVerifyResult), hipHostMallocDefault));
    for (int s = 0; s < 2; ++s) {
        HIP_CHECK(hipHostMalloc(&h_pinned_embed_[s], PM * D * sizeof(__half), hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_pinned_pos_ids_[s], PM * 3 * sizeof(int32_t), hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_pinned_step_meta_[s], width * sizeof(QsaStepMeta), hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_pinned_mtp_pos_ids_[s], PM * 3 * sizeof(int32_t), hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_pinned_mtp_step_meta_[s], sizeof(QsaStepMeta), hipHostMallocDefault));
    }

    HIP_CHECK(hipMemset(d_streams_, 0, PM * hc_dim * sizeof(__half)));
    HIP_CHECK(hipMemset(d_engram_vec_, 0, PM * D * sizeof(__half)));

    // Decode MoE scratch sized for M <= 4 (~320 KiB, stays 100% in L2)
    moe_scratch_.router_logits = gpu_alloc<float>(DM * 256);
    moe_scratch_.topk_ids      = gpu_alloc<int32_t>(DM * 8);
    moe_scratch_.topk_weights  = gpu_alloc<float>(DM * 8);
    moe_scratch_.shared_gate   = gpu_alloc<float>(DM);
    moe_scratch_.inter_rot     = gpu_alloc<__half>(DM * 9 * 512);
    moe_scratch_.down_partials = gpu_alloc<float>(DM * 9 * D);

    // Expert-Grouped WMMA Prefill MoE scratch (M <= 256 -> ~21 MiB, aliases d_x_rot_/d_y_rot_ for shared WHT!)
    moe_prefill_scratch_.router_logits   = gpu_alloc<float>(PM * 256);
    moe_prefill_scratch_.topk_ids        = gpu_alloc<int32_t>(PM * 8);
    moe_prefill_scratch_.topk_weights    = gpu_alloc<float>(PM * 8);
    moe_prefill_scratch_.shared_gate     = gpu_alloc<float>(PM);
    moe_prefill_scratch_.expert_counts   = gpu_alloc<int32_t>(256);
    moe_prefill_scratch_.num_tiles       = gpu_alloc<int32_t>(1);
    moe_prefill_scratch_.tiles           = gpu_alloc<MoeExpertTile>(MoePrefillScratch::kMaxTiles);
    moe_prefill_scratch_.sorted_tok_slot = gpu_alloc<int32_t>(MoePrefillScratch::kMaxAssign);
    moe_prefill_scratch_.inv_pos         = gpu_alloc<int32_t>(MoePrefillScratch::kMaxAssign);
    moe_prefill_scratch_.sorted_buf_a    = reinterpret_cast<__half*>(d_sublayer_arena_ + 0);
    moe_prefill_scratch_.sorted_buf_b    = reinterpret_cast<__half*>(d_sublayer_arena_ + s_buf_bytes);
    moe_prefill_scratch_.sorted_gate_out = reinterpret_cast<__half*>(d_sublayer_arena_ + s_buf_bytes * 2);
    moe_prefill_scratch_.sorted_up_out   = reinterpret_cast<__half*>(d_sublayer_arena_ + s_buf_bytes * 2 + s_act_bytes);
    moe_prefill_scratch_.shared_x_rot    = d_x_rot_;
    moe_prefill_scratch_.shared_y_rot    = d_y_rot_;
    moe_prefill_scratch_.shared_gate_out = gpu_alloc<__half>(PM * 512);
    moe_prefill_scratch_.shared_up_out   = gpu_alloc<__half>(PM * 512);
    moe_prefill_scratch_.shared_down_out = gpu_alloc<__half>(PM * D);
    moe_prefill_scratch_.sorted_q_a      = reinterpret_cast<int8_t*>(moe_prefill_scratch_.sorted_buf_a);
    moe_prefill_scratch_.sorted_q_b      = reinterpret_cast<int8_t*>(moe_prefill_scratch_.sorted_buf_b);
    moe_prefill_scratch_.sorted_q_inter  = reinterpret_cast<int8_t*>(moe_prefill_scratch_.sorted_buf_b);
    moe_prefill_scratch_.sx_a            = gpu_alloc<float>(MoePrefillScratch::kMaxAssign);
    moe_prefill_scratch_.sx_b            = gpu_alloc<float>(MoePrefillScratch::kMaxAssign);
    moe_prefill_scratch_.sx_inter        = gpu_alloc<float>(MoePrefillScratch::kMaxAssign);
    moe_prefill_scratch_.i8_plane        = d_i8_plane_;
    moe_prefill_scratch_.i8_q            = d_i8_q_;
    moe_prefill_scratch_.i8_s            = d_i8_s_;
    moe_prefill_scratch_.i8_plane_bytes  = i8_plane_bytes_;
    moe_prefill_scratch_.i8_q_bytes      = i8_q_bytes_;

    // Paged INT4 KV Cache page table + QSA Compressed Indexer + Split-K scratch
    d_page_table_ = gpu_alloc<int32_t>(max_kv_pages_);
    restore_identity_page_table();

    const int single_sel_cap = std::max(cfg_.qsa.indexer_budget, cfg_.qsa.indexer_block_budget) + 2;
    const size_t batch_sel_cap = std::max<size_t>(
        static_cast<size_t>(single_sel_cap),
        PM * static_cast<size_t>(cfg_.qsa.indexer_block_budget + 1));
    d_selected_blocks_ = gpu_alloc<int32_t>(batch_sel_cap);
    std::vector<int32_t> sel(static_cast<size_t>(single_sel_cap));
    for (int i = 0; i < single_sel_cap; ++i) sel[static_cast<size_t>(i)] = i;
    HIP_CHECK(hipMemcpy(d_selected_blocks_, sel.data(),
                        static_cast<size_t>(single_sel_cap) * sizeof(int32_t), hipMemcpyHostToDevice));
    d_idx_scores_ = reinterpret_cast<float*>(d_sublayer_arena_ + sub_off_hcm);

    d_qsa_split_o_  = gpu_alloc<float>(DM * cfg_.qsa.num_q_heads * 32 * 256);
    d_qsa_split_ml_ = gpu_alloc<float>(DM * cfg_.qsa.num_q_heads * 32 * 2);

    d_dn_states_.resize(cfg_.num_layers, nullptr);
    d_conv_states_.resize(cfg_.num_layers, nullptr);
    d_k_pages_.resize(cfg_.num_layers, nullptr);
    d_v_pages_.resize(cfg_.num_layers, nullptr);
    d_idx_k_caches_.resize(cfg_.num_layers, nullptr);
    d_idx_k_tails_.resize(cfg_.num_layers, nullptr);

    // Contiguous GPU recurrent state slab (~61.5 MiB) + GPU D2D speculative rollback backup (~61.5 MiB)
    const size_t ple_conv_bytes = ple_dim * 9 * sizeof(__half);
    const size_t dn_bytes       = static_cast<size_t>(32) * 128 * 128 * sizeof(float);
    const size_t conv_bytes     = static_cast<size_t>(8192) * 3 * sizeof(__half);
    const size_t idx_tail_bytes = sizeof(QsaIndexerTailState);

    size_t slab_off = 0;
    const size_t ple_conv_off = slab_off;
    slab_off = align_up(slab_off + ple_conv_bytes, 256);

    std::vector<size_t> dn_offs(cfg_.num_layers, 0);
    std::vector<size_t> conv_offs(cfg_.num_layers, 0);
    std::vector<size_t> idx_tail_offs(cfg_.num_layers, 0);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        bool is_full = ((l + 1) % cfg_.full_attention_interval == 0);
        if (!is_full) {
            dn_offs[l] = slab_off;
            slab_off = align_up(slab_off + dn_bytes, 256);
            conv_offs[l] = slab_off;
            slab_off = align_up(slab_off + conv_bytes, 256);
        } else {
            idx_tail_offs[l] = slab_off;
            slab_off = align_up(slab_off + idx_tail_bytes, 256);
        }
    }
    if (mtp_case1_recovery_ && cfg_.deltanet.num_v_heads == 32 && ple_dim == 8192) {
        std::vector<VerifyLayer> log(cfg_.num_layers);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            log[l].state_offset = dn_offs[l];
            log[l].conv_offset = conv_offs[l];
            log[l].index_offset = idx_tail_offs[l];
        }
        d_verify_layers_ = gpu_alloc<VerifyLayer>(log.size());
        HIP_CHECK(hipMemcpy(d_verify_layers_, log.data(), log.size() * sizeof(VerifyLayer), hipMemcpyHostToDevice));
    }
    const size_t mtp_idx_tail_off = slab_off;
    recurrent_main_bytes_ = mtp_idx_tail_off;
    slab_off = align_up(slab_off + idx_tail_bytes, 256);
    const size_t last_hid_off = slab_off;
    slab_off = align_up(slab_off + hc_dim * sizeof(__half), 256);
    recurrent_slab_bytes_ = slab_off;
    d_recurrent_slab_   = gpu_alloc<uint8_t>(recurrent_slab_bytes_);
    d_recurrent_backup_ = gpu_alloc<uint8_t>(recurrent_slab_bytes_);
    if (width > 1) {
        d_lane_states_ = gpu_alloc<uint8_t>(width * recurrent_slab_bytes_);
        d_lane_pages_ = gpu_alloc<int32_t>(width * max_kv_pages_);
        d_lane_seen_ = gpu_alloc<uint8_t>(width * cfg_.vocab_size);
    }
    HIP_CHECK(hipMemset(d_recurrent_slab_, 0, recurrent_slab_bytes_));

    d_ple_conv_state_ = reinterpret_cast<__half*>(d_recurrent_slab_ + ple_conv_off);

    const size_t groups_per_page = static_cast<size_t>(cfg_.qsa.page_tokens) *
                                   cfg_.qsa.num_kv_heads * (cfg_.qsa.head_dim / 32);
    const bool kv_i8 = cfg_.kv_int8;
    const size_t kv_group_bytes = kv_i8 ? sizeof(Int8Group32) : sizeof(Int4Group32);
    kv_page_bytes_per_layer_ = groups_per_page * kv_group_bytes;
    const size_t kv_groups = static_cast<size_t>(max_kv_pages_) * groups_per_page;

    // KVMem-style host tier: optionally back the KV page arrays with pinned host
    // memory (device-accessible zero-copy) instead of VRAM.
    const bool kvmem_host_kv = cfg_.kvmem_host_kv;
    if (kvmem_host_kv) {
        const size_t kv_host_bytes = kv_groups * kv_group_bytes * 2 *
                                     static_cast<size_t>(cfg_.num_layers / cfg_.full_attention_interval + 1);
        std::printf("[KVMEM] host-KV mode: %zu full-attn layers + MTP -> %.1f MiB pinned host KV (VRAM freed)\n",
                    static_cast<size_t>(cfg_.num_layers / cfg_.full_attention_interval),
                    kv_host_bytes / (1024.0 * 1024.0));
    }
    if (kv_i8) {
        std::printf("[KVMEM] KV dtype: INT8 group-32 (36 B/group, %.1f MiB per full-attn layer page pool)\n",
                    static_cast<double>(kv_groups * kv_group_bytes) / (1024.0 * 1024.0));
    }
    auto alloc_kv_groups = [&](size_t groups) -> void* {
        const size_t bytes = groups * kv_group_bytes;
        if (kvmem_host_kv) {
            void* p = nullptr;
            HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
            owned_host_ptrs_.push_back(p);
            std::memset(p, 0x77, bytes);
            return p;
        }
        void* p = nullptr;
        HIP_CHECK(hipMalloc(&p, bytes));
        owned_gpu_ptrs_.push_back(p);
        HIP_CHECK(hipMemset(p, 0x77, bytes));
        return p;
    };

    d_mtp_k_pages_ = alloc_kv_groups(kv_groups);
    d_mtp_v_pages_ = alloc_kv_groups(kv_groups);
    d_mtp_idx_k_cache_ = gpu_alloc<Int8Vec128>(max_compressed_blocks_);
    d_mtp_idx_k_tail_  = reinterpret_cast<QsaIndexerTailState*>(d_recurrent_slab_ + mtp_idx_tail_off);
    d_last_hidden_streams_ = reinterpret_cast<__half*>(d_recurrent_slab_ + last_hid_off);
    HIP_CHECK(hipMemset(d_mtp_idx_k_cache_, 0, static_cast<size_t>(max_compressed_blocks_) * sizeof(Int8Vec128)));

    std::vector<void*> full_k_list;
    std::vector<void*> full_v_list;
    std::vector<Int8Vec128*> full_idx_list;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        bool is_full = ((l + 1) % cfg_.full_attention_interval == 0);
        if (is_full) {
            d_k_pages_[l] = alloc_kv_groups(kv_groups);
            d_v_pages_[l] = alloc_kv_groups(kv_groups);
            d_idx_k_caches_[l] = gpu_alloc<Int8Vec128>(max_compressed_blocks_);
            d_idx_k_tails_[l]  = reinterpret_cast<QsaIndexerTailState*>(d_recurrent_slab_ + idx_tail_offs[l]);
            HIP_CHECK(hipMemset(d_idx_k_caches_[l], 0,
                                static_cast<size_t>(max_compressed_blocks_) * sizeof(Int8Vec128)));
            full_k_list.push_back(d_k_pages_[l]);
            full_v_list.push_back(d_v_pages_[l]);
            full_idx_list.push_back(d_idx_k_caches_[l]);
        } else {
            d_dn_states_[l]   = reinterpret_cast<float*>(d_recurrent_slab_ + dn_offs[l]);
            d_conv_states_[l] = reinterpret_cast<__half*>(d_recurrent_slab_ + conv_offs[l]);
        }
    }
    // Include MTP layer's KV & QSA indexer caches in the unified page allocator / CoW copier
    full_k_list.push_back(d_mtp_k_pages_);
    full_v_list.push_back(d_mtp_v_pages_);
    full_idx_list.push_back(d_mtp_idx_k_cache_);

    prefix_cache_.init(cfg_.prefix_cache, max_kv_pages_, cfg_.qsa.page_tokens,
                       recurrent_slab_bytes_, kv_page_bytes_per_layer_,
                       std::move(full_k_list), std::move(full_v_list), std::move(full_idx_list));

    // Prefill KV staging: a VRAM pool holding the 4-token KV blocks the QSA indexer
    // selects for the current chunk, so the sparse/dense prefill attention kernels read
    // VRAM instead of the pinned host KV mirror over PCIe.
    if (kvmem_host_kv && cfg_.kv_stage_mb > 0) {
        const size_t block_groups = static_cast<size_t>(cfg_.qsa.indexer_compress_ratio) *
                                    static_cast<size_t>(cfg_.qsa.num_kv_heads) *
                                    static_cast<size_t>(cfg_.qsa.head_dim / 32);
        const size_t block_bytes = block_groups * kv_group_bytes;
        const size_t budget = static_cast<size_t>(cfg_.kv_stage_mb) * 1024u * 1024u;
        size_t cap = budget / (2u * block_bytes);
        if (cap > 262144u) cap = 262144u;
        if (cap > static_cast<size_t>(max_compressed_blocks_)) cap = static_cast<size_t>(max_compressed_blocks_);
        if (cap >= 64u) {
            kv_stage_cap_blocks_ = static_cast<int>(cap);
            kv_stage_max_blocks_ = max_compressed_blocks_;
            const size_t stage_bytes = cap * block_bytes;
            d_kv_stage_k_ = gpu_alloc<uint8_t>(stage_bytes);
            d_kv_stage_v_ = gpu_alloc<uint8_t>(stage_bytes);
            d_stage_bt_ = gpu_alloc<int32_t>(static_cast<size_t>(max_compressed_blocks_) + 8u);
            d_stage_list_ = gpu_alloc<int32_t>(cap + 8u);
            d_stage_count_ = gpu_alloc<int32_t>(4u);
            HIP_CHECK(hipMemset(d_stage_bt_, 0xFF, (static_cast<size_t>(max_compressed_blocks_) + 8u) * sizeof(int32_t)));
            HIP_CHECK(hipMemset(d_stage_count_, 0, 4u * sizeof(int32_t)));
            std::printf("[KVSTAGE] prefill KV staging pool: %d blocks (%.1f MiB VRAM), %.0f B/block (K+V)\n",
                        kv_stage_cap_blocks_, 2.0 * stage_bytes / (1024.0 * 1024.0),
                        static_cast<double>(2u * block_bytes));
        }
    }

    // Sparse-union prefill attention scratch: per 16-query tile union bitmap + prefix
    // over complete 4-token blocks, union block list with 16-bit membership masks.
    {
        const int num_tiles = (kMaxPrefillM + 15) / 16;
        const int max_blocks = (cfg_.max_seq_len + 3) / 4 + 2;
        const int bitmap_words = (max_blocks + 31) / 32 + 1;
        const int u_cap = 1536;
        qsa_union_.bitmap_words = bitmap_words;
        qsa_union_.u_cap = u_cap;
        qsa_union_.bitmap = gpu_alloc<int32_t>(static_cast<size_t>(num_tiles) * bitmap_words);
        qsa_union_.prefix = gpu_alloc<int32_t>(static_cast<size_t>(num_tiles) * bitmap_words);
        qsa_union_.blocks = gpu_alloc<int32_t>(static_cast<size_t>(num_tiles) * u_cap);
        qsa_union_.masks = gpu_alloc<uint32_t>(static_cast<size_t>(num_tiles) * u_cap);
        qsa_union_.counts = gpu_alloc<int32_t>(static_cast<size_t>(num_tiles));
        HIP_CHECK(hipMemset(qsa_union_.counts, 0xFF, static_cast<size_t>(num_tiles) * sizeof(int32_t)));
        std::printf("[QSA-UNION] sparse prefill union scratch: %d tiles, %d bitmap words, u_cap=%d (%.1f MiB VRAM)\n",
                    num_tiles, bitmap_words, u_cap,
                    (2.0 * num_tiles * bitmap_words * 4 + (num_tiles * u_cap * 8) + num_tiles * 4) / (1024.0 * 1024.0));
    }
}

void Qwen4DecodeEngine::restore_identity_page_table() {
    if (!d_page_table_ || max_kv_pages_ <= 0) return;
    std::vector<int32_t> pt(static_cast<size_t>(max_kv_pages_));
    for (int i = 0; i < max_kv_pages_; ++i) pt[static_cast<size_t>(i)] = i;
    HIP_CHECK(hipMemcpy(d_page_table_, pt.data(),
                        static_cast<size_t>(max_kv_pages_) * sizeof(int32_t),
                        hipMemcpyHostToDevice));
    page_table_is_identity_ = true;
}

void Qwen4DecodeEngine::init_synthetic_40layer(
    const Qwen4ModelConfig& cfg,
    TieredEngramStore* engram_store)
{
    free_all();
    cfg_ = cfg;
    engram_ = engram_store;
    allocate_runtime_buffers();

    const int D = cfg_.hidden_size;
    const int I = 512;
    const int E = 256;

    auto make_exl3 = [&](int K, int N, int bpw) -> Exl3LinearGpu {
        size_t u16 = static_cast<size_t>(K / 16) * (N / 16) * 16 * bpw;
        uint16_t* t = gpu_alloc<uint16_t>(u16);
        __half* suh = gpu_alloc<__half>(K);
        __half* svh = gpu_alloc<__half>(N);
        HIP_CHECK(hipMemset(t, 0x5A, u16 * 2));
        std::vector<uint16_t> s_k(K, f32_to_fp16_bits(0.05f));
        std::vector<uint16_t> s_n(N, f32_to_fp16_bits(0.05f));
        HIP_CHECK(hipMemcpy(suh, s_k.data(), K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(svh, s_n.data(), N * 2, hipMemcpyHostToDevice));
        return {t, suh, svh, K, N, bpw};
    };

    auto alloc_fp16_const = [&](size_t count, float val) -> __half* {
        __half* p = gpu_alloc<__half>(count);
        std::vector<uint16_t> host(count, f32_to_fp16_bits(val));
        HIP_CHECK(hipMemcpy(p, host.data(), count * 2, hipMemcpyHostToDevice));
        return p;
    };

    auto alloc_f32_const = [&](size_t count, float val) -> float* {
        float* p = gpu_alloc<float>(count);
        std::vector<float> host(count, val);
        HIP_CHECK(hipMemcpy(p, host.data(), count * 4, hipMemcpyHostToDevice));
        return p;
    };

    LinearAttnWeightsGpu proto_lin;
    proto_lin.in_proj_qkv = make_exl3(D, 8192, 6);
    proto_lin.in_proj_z   = make_exl3(D, 4096, 6);
    proto_lin.out_proj    = make_exl3(4096, D, 6);
    proto_lin.conv1d_w    = alloc_fp16_const(8192 * 4, 0.1f);
    proto_lin.norm_w      = alloc_fp16_const(128, 1.0f);
    proto_lin.A_log       = alloc_f32_const(32, -2.0f);
    proto_lin.dt_bias     = alloc_f32_const(32, 0.0f);
    __half* proto_ab_w    = alloc_fp16_const(static_cast<size_t>(cfg_.deltanet.num_v_heads) * D, 0.02f);
    proto_lin.in_proj_a_w = proto_ab_w;
    proto_lin.in_proj_b_w = proto_ab_w;

    FullAttnWeightsGpu proto_full;
    proto_full.q_proj = make_exl3(D, 8192, 6);
    proto_full.k_proj = make_exl3(D, 512, 6);
    proto_full.v_proj = make_exl3(D, 512, 6);
    proto_full.o_proj = make_exl3(4096, D, 6);
    proto_full.q_norm = alloc_fp16_const(256, 0.0f);
    proto_full.k_norm = alloc_fp16_const(256, 0.0f);
    proto_full.has_indexer   = true;
    proto_full.index_qk_proj = make_exl3(D, 640, 6);
    proto_full.idx_q_norm    = alloc_fp16_const(128, 0.0f);
    proto_full.idx_k_norm    = alloc_fp16_const(128, 0.0f);

    MoeLayerExl3Gpu proto_moe;
    proto_moe.K = D; proto_moe.I = I; proto_moe.num_experts = E; proto_moe.top_k = 8; proto_moe.down_bpw = 4;
    {
        __half* rw = gpu_alloc<__half>(E * D);
        std::vector<uint16_t> rhost(static_cast<size_t>(E) * D);
        for (int e = 0; e < E; ++e) {
            for (int d = 0; d < D; ++d) {
                uint32_t h = mix32(static_cast<uint32_t>(e * 4099 + d * 17 + 13));
                float v = (static_cast<float>(h & 0xFFu) / 255.0f - 0.5f) * 0.04f;
                rhost[static_cast<size_t>(e) * D + d] = f32_to_fp16_bits(v);
            }
        }
        HIP_CHECK(hipMemcpy(rw, rhost.data(), rhost.size() * 2, hipMemcpyHostToDevice));
        proto_moe.router_weight = rw;
    }
    proto_moe.shared_gate_weight = alloc_fp16_const(D, 0.02f);
    const size_t gu_u16  = static_cast<size_t>(D / 16) * (I / 16) * 16 * 2;
    const size_t dn_u16  = static_cast<size_t>(I / 16) * (D / 16) * 16 * 4;
    const size_t sgu_u16 = static_cast<size_t>(D / 16) * (I / 16) * 16 * 6;
    const size_t sdn_u16 = static_cast<size_t>(I / 16) * (D / 16) * 16 * 6;
    uint16_t* gt = gpu_alloc<uint16_t>(E * gu_u16);
    uint16_t* ut = gpu_alloc<uint16_t>(E * gu_u16);
    uint16_t* dt = gpu_alloc<uint16_t>(E * dn_u16);
    HIP_CHECK(hipMemset(gt, 0x5A, E * gu_u16 * 2));
    HIP_CHECK(hipMemset(ut, 0x3C, E * gu_u16 * 2));
    HIP_CHECK(hipMemset(dt, 0x69, E * dn_u16 * 2));
    proto_moe.gate_trellis = gt;
    proto_moe.up_trellis   = ut;
    proto_moe.down_trellis = dt;
    proto_moe.gate_suh = alloc_fp16_const(E * D, 0.04f);
    proto_moe.gate_svh = alloc_fp16_const(E * I, 0.04f);
    proto_moe.up_suh   = alloc_fp16_const(E * D, 0.04f);
    proto_moe.up_svh   = alloc_fp16_const(E * I, 0.04f);
    proto_moe.down_suh = alloc_fp16_const(E * I, 0.04f);
    proto_moe.down_svh = alloc_fp16_const(E * D, 0.04f);

    uint16_t* sgt = gpu_alloc<uint16_t>(sgu_u16);
    uint16_t* sut = gpu_alloc<uint16_t>(sgu_u16);
    uint16_t* sdt = gpu_alloc<uint16_t>(sdn_u16);
    HIP_CHECK(hipMemset(sgt, 0x5A, sgu_u16 * 2));
    HIP_CHECK(hipMemset(sut, 0x3C, sgu_u16 * 2));
    HIP_CHECK(hipMemset(sdt, 0x69, sdn_u16 * 2));
    proto_moe.shared_gate_trellis = sgt;
    proto_moe.shared_up_trellis   = sut;
    proto_moe.shared_down_trellis = sdt;
    proto_moe.shared_gate_suh = alloc_fp16_const(D, 0.04f);
    proto_moe.shared_gate_svh = alloc_fp16_const(I, 0.04f);
    proto_moe.shared_up_suh   = alloc_fp16_const(D, 0.04f);
    proto_moe.shared_up_svh   = alloc_fp16_const(I, 0.04f);
    proto_moe.shared_down_suh = alloc_fp16_const(I, 0.04f);
    proto_moe.shared_down_svh = alloc_fp16_const(D, 0.04f);

    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * D;
    HyperConnWeightsGpu proto_hc;
    proto_hc.hc_norm        = alloc_fp16_const(hc_dim, 0.0f);
    proto_hc.input_mix_down = make_exl3(static_cast<int>(hc_dim), 256, 8);
    proto_hc.input_mix_up   = make_exl3(256, static_cast<int>(hc_dim), 8);
    proto_hc.block_inject_w = alloc_fp16_const(static_cast<size_t>(cfg_.hc_count) * hc_dim, 0.01f);

    final_hc_mixer_.hc_norm        = proto_hc.hc_norm;
    final_hc_mixer_.input_mix_down = alloc_fp16_const(256 * hc_dim, 0.01f);
    final_hc_mixer_.input_mix_up   = alloc_fp16_const(hc_dim * 256, 0.01f);

    lm_head_ = make_exl3(D, cfg_.vocab_size, 6);
    {
        __half* svh_mut = const_cast<__half*>(lm_head_.svh);
        std::vector<uint16_t> svh_host(cfg_.vocab_size);
        for (int v = 0; v < cfg_.vocab_size; ++v) {
            uint32_t h = mix32(static_cast<uint32_t>(v * 2654435761u + 7u));
            float s = 0.02f + 0.08f * (static_cast<float>(h & 0xFFFFu) / 65535.0f);
            svh_host[v] = f32_to_fp16_bits((h & 0x10000u) ? s : -s);
        }
        HIP_CHECK(hipMemcpy(svh_mut, svh_host.data(), svh_host.size() * 2, hipMemcpyHostToDevice));
    }

    {
        const size_t ple_dim = static_cast<size_t>(cfg_.hc_count) * D;
        ple_.key_proj   = make_exl3(D, static_cast<int>(ple_dim), 6);
        ple_.value_proj = make_exl3(D, D, 6);
        __half* ple_norm_w = alloc_fp16_const(ple_dim, 1.0f);
        __half* ple_conv_w = alloc_fp16_const(ple_dim * 4, 0.05f);
        ple_.norm_query_w = ple_norm_w;
        ple_.norm_key_w   = ple_norm_w;
        ple_.norm_conv_w  = ple_norm_w;
        ple_.conv1d_w     = ple_conv_w;
        ple_.loaded       = true;
    }

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        layers_[l].is_full_attn = ((l + 1) % cfg_.full_attention_interval == 0);
        layers_[l].attn_hc      = proto_hc;
        layers_[l].mlp_hc       = proto_hc;
        layers_[l].linear_attn  = proto_lin;
        layers_[l].full_attn    = proto_full;
        layers_[l].moe          = proto_moe;
    }

    load_embed_row_to_pinned(0);
}

void Qwen4DecodeEngine::wait_pinned_slot(int slot) {
    if (slot < 0 || slot > 1) return;
    if (embed_copy_pending_[slot]) {
        if (embed_copy_done_ev_[slot] != nullptr) {
            HIP_CHECK(hipEventSynchronize(embed_copy_done_ev_[slot]));
        }
        embed_copy_pending_[slot] = false;
    }
}

void Qwen4DecodeEngine::wait_engram_consumed() {
    if (engram_consumed_pending_) {
        if (engram_consumed_ev_ != nullptr) {
            HIP_CHECK(hipEventSynchronize(engram_consumed_ev_));
        }
        engram_consumed_pending_ = false;
    }
}

void Qwen4DecodeEngine::load_embed_rows_to_pinned(const int32_t* token_ids, int M, int slot) {
    wait_pinned_slot(slot);
    const int D = cfg_.hidden_size;
    uint16_t* dst_base = reinterpret_cast<uint16_t*>(h_pinned_embed_[slot]);

    if (host_embed_bf16_ != nullptr) {
        for (int m = 0; m < M; ++m) {
            int32_t tid = token_ids[m];
            if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
            const uint16_t* src = host_embed_bf16_ + static_cast<size_t>(tid) * D;
            uint16_t* dst = dst_base + static_cast<size_t>(m) * D;
            int i = 0;
#ifdef __F16C__
            for (; i + 8 <= D; i += 8) {
                __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                __m256i i32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
                __m128i fp16 = _mm256_cvtps_ph(_mm256_castsi256_ps(i32), _MM_FROUND_TO_NEAREST_INT);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), fp16);
            }
#endif
            for (; i < D; ++i) {
                dst[i] = bf16_to_fp16_u16(src[i]);
            }
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        const uint32_t seed = mix32(static_cast<uint32_t>(token_ids[m]) + 0x9e3779b9u);
        uint16_t* dst = dst_base + static_cast<size_t>(m) * D;
        const uint16_t pos_val = f32_to_fp16_bits(0.05f + 0.03f * static_cast<float>(seed & 15u) / 15.0f);
        const uint16_t neg_val = pos_val ^ 0x8000u;
        uint32_t s = seed;
        for (int i = 0; i < D; i += 32) {
            s = mix32(s + static_cast<uint32_t>(i));
            uint32_t mask = s;
            for (int b = 0; b < 32 && (i + b) < D; ++b) {
                dst[i + b] = ((mask >> b) & 1u) ? pos_val : neg_val;
            }
        }
    }
}

void Qwen4DecodeEngine::load_embed_row_to_pinned(int32_t token_id, int slot) {
    load_embed_rows_to_pinned(&token_id, 1, slot);
}

void Qwen4DecodeEngine::load_prefill_embed_rows_to_pinned(
    const int32_t* token_ids,
    size_t start_seq_idx,
    int M,
    const std::vector<VisualEmbedSpan>& visual_spans,
    const std::vector<size_t>& exec_span_starts,
    int slot)
{
    load_embed_rows_to_pinned(token_ids, M, slot);
    if (visual_spans.empty()) return;

    const int D = cfg_.hidden_size;
    uint16_t* dst_base = reinterpret_cast<uint16_t*>(h_pinned_embed_[slot]);
    const size_t num_spans = std::min(visual_spans.size(), exec_span_starts.size());

    for (int m = 0; m < M; ++m) {
        const size_t seq_idx = start_seq_idx + static_cast<size_t>(m);
        for (size_t s = 0; s < num_spans; ++s) {
            const auto& sp = visual_spans[s];
            const size_t s_start = exec_span_starts[s];
            const size_t n_toks = sp.num_tokens();
            if (seq_idx >= s_start && seq_idx < s_start + n_toks) {
                const size_t vis_off = seq_idx - s_start;
                if ((vis_off + 1) * static_cast<size_t>(D) <= sp.embeds_fp16.size()) {
                    std::memcpy(dst_base + static_cast<size_t>(m) * D,
                                sp.embeds_fp16.data() + vis_off * D,
                                static_cast<size_t>(D) * sizeof(uint16_t));
                }
                break;
            }
        }
    }
}

void Qwen4DecodeEngine::compute_mrope_positions(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<VisualEmbedSpan>& visual_spans,
    std::vector<int32_t>& out_pos_ids_3d,
    int32_t& out_rope_delta,
    const std::vector<size_t>* span_start_overrides)
{
    const size_t L = prompt_ids.size();
    out_pos_ids_3d.resize(L * 3);
    if (visual_spans.empty()) {
        for (size_t i = 0; i < L; ++i) {
            const int32_t p = static_cast<int32_t>(i);
            out_pos_ids_3d[i * 3 + 0] = p;
            out_pos_ids_3d[i * 3 + 1] = p;
            out_pos_ids_3d[i * 3 + 2] = p;
        }
        out_rope_delta = 0;
        return;
    }

    struct SpanRef {
        size_t start;
        const VisualEmbedSpan* span;
    };
    std::vector<SpanRef> sorted;
    sorted.reserve(visual_spans.size());
    for (size_t s = 0; s < visual_spans.size(); ++s) {
        size_t st = (span_start_overrides && s < span_start_overrides->size())
                        ? (*span_start_overrides)[s]
                        : visual_spans[s].start_pos;
        if (st < L && visual_spans[s].num_tokens() > 0) {
            sorted.push_back({st, &visual_spans[s]});
        }
    }
    std::sort(sorted.begin(), sorted.end(), [](const SpanRef& a, const SpanRef& b) {
        return a.start < b.start;
    });

    size_t i = 0;
    int32_t cur_rope = 0;
    for (const auto& entry : sorted) {
        const size_t s_start = entry.start;
        const VisualEmbedSpan& sp = *entry.span;
        if (s_start < i) continue;  // skip overlapping span if any

        while (i < s_start) {
            out_pos_ids_3d[i * 3 + 0] = cur_rope;
            out_pos_ids_3d[i * 3 + 1] = cur_rope;
            out_pos_ids_3d[i * 3 + 2] = cur_rope;
            ++cur_rope;
            ++i;
        }

        const int32_t base = cur_rope;
        const size_t limit = std::min(L, s_start + sp.num_tokens());
        for (int t = 0; t < sp.grid_t && i < limit; ++t) {
            for (int h = 0; h < sp.grid_h_merged && i < limit; ++h) {
                for (int w = 0; w < sp.grid_w_merged && i < limit; ++w) {
                    out_pos_ids_3d[i * 3 + 0] = base + t;
                    out_pos_ids_3d[i * 3 + 1] = base + h;
                    out_pos_ids_3d[i * 3 + 2] = base + w;
                    ++i;
                }
            }
        }
        const int32_t span_advance = std::max({sp.grid_t, sp.grid_h_merged, sp.grid_w_merged});
        cur_rope = base + span_advance;
    }

    while (i < L) {
        out_pos_ids_3d[i * 3 + 0] = cur_rope;
        out_pos_ids_3d[i * 3 + 1] = cur_rope;
        out_pos_ids_3d[i * 3 + 2] = cur_rope;
        ++cur_rope;
        ++i;
    }
    out_rope_delta = cur_rope - static_cast<int32_t>(L);
}

void Qwen4DecodeEngine::wait_mtp_pinned_slot(int slot) {
    if (slot < 0 || slot > 1) return;
    if (mtp_copy_pending_[slot]) {
        if (mtp_copy_done_ev_[slot] != nullptr) {
            HIP_CHECK(hipEventSynchronize(mtp_copy_done_ev_[slot]));
        }
        mtp_copy_pending_[slot] = false;
    }
}

namespace {
inline void fill_meta_and_pos_3d(
    int32_t* h_pos,
    QsaStepMeta* h_meta,
    int start_pos,
    int M,
    int rope_shift,
    const std::vector<int32_t>& active_pos_ids_3d,
    int32_t active_rope_delta,
    const QsaConfig& qsa)
{
    for (int m = 0; m < M; ++m) {
        const int p = start_pos + m + rope_shift;
        const size_t idx3 = static_cast<size_t>(p) * 3;
        if (p >= 0 && idx3 + 2 < active_pos_ids_3d.size()) {
            h_pos[m * 3 + 0] = active_pos_ids_3d[idx3 + 0];
            h_pos[m * 3 + 1] = active_pos_ids_3d[idx3 + 1];
            h_pos[m * 3 + 2] = active_pos_ids_3d[idx3 + 2];
        } else {
            const int32_t rp = p + active_rope_delta;
            h_pos[m * 3 + 0] = rp;
            h_pos[m * 3 + 1] = rp;
            h_pos[m * 3 + 2] = rp;
        }
    }
    const int seq_len = start_pos + 1;
    const int max_seq = start_pos + M;
    const int complete_groups = max_seq / qsa.indexer_compress_ratio;
    const bool has_tail = ((max_seq % qsa.indexer_compress_ratio) != 0);
    const int num_sel = std::min(complete_groups, qsa.indexer_block_budget) + (has_tail ? 1 : 0);

    h_meta->start_pos       = start_pos;
    h_meta->start_seq_len   = seq_len;
    h_meta->num_selected    = num_sel;
    h_meta->complete_groups = complete_groups;
}
}  // namespace

void Qwen4DecodeEngine::stage_independent_positions(const BatchLane* lanes, int M) {
    auto* positions = h_pinned_pos_ids_[0];
    auto* meta = h_pinned_step_meta_[0];
    for (int i = 0; i < M; ++i) {
        fill_meta_and_pos_3d(positions + 3 * i, meta + i, lanes[i].pos, 1, 0, {}, 0, cfg_.qsa);
    }
    HIP_CHECK(hipMemcpyAsync(d_pos_ids_, positions, M * 3 * sizeof(int32_t),
                             hipMemcpyHostToDevice, compute_stream_));
    HIP_CHECK(hipMemcpyAsync(d_step_meta_, meta, M * sizeof(QsaStepMeta),
                             hipMemcpyHostToDevice, compute_stream_));
}

void Qwen4DecodeEngine::stage_step_meta_and_pos(
    int start_pos, int M, hipStream_t stream, int slot, int rope_shift)
{
    wait_pinned_slot(slot);
    int32_t* h_pos = h_pinned_pos_ids_[slot];
    QsaStepMeta* h_meta = h_pinned_step_meta_[slot];
    fill_meta_and_pos_3d(h_pos, h_meta, start_pos, M, rope_shift,
                         active_pos_ids_3d_, active_rope_delta_, cfg_.qsa);
    HIP_CHECK(hipMemcpyAsync(d_pos_ids_, h_pos,
                             static_cast<size_t>(M) * 3 * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(d_step_meta_, h_meta,
                             sizeof(QsaStepMeta),
                             hipMemcpyHostToDevice, stream));
}

void Qwen4DecodeEngine::stage_mtp_meta_and_pos(
    int mtp_start_pos, int mtp_M, int rope_shift, hipStream_t stream, int slot)
{
    wait_mtp_pinned_slot(slot);
    int32_t* h_pos = h_pinned_mtp_pos_ids_[slot];
    QsaStepMeta* h_meta = h_pinned_mtp_step_meta_[slot];
    fill_meta_and_pos_3d(h_pos, h_meta, mtp_start_pos, mtp_M, rope_shift,
                         active_pos_ids_3d_, active_rope_delta_, cfg_.qsa);
    HIP_CHECK(hipMemcpyAsync(d_mtp_pos_ids_, h_pos,
                             static_cast<size_t>(mtp_M) * 3 * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(d_mtp_step_meta_, h_meta,
                             sizeof(QsaStepMeta),
                             hipMemcpyHostToDevice, stream));
    if (mtp_copy_done_ev_[slot] != nullptr) {
        HIP_CHECK(hipEventRecord(mtp_copy_done_ev_[slot], stream));
        mtp_copy_pending_[slot] = true;
    }
}

void Qwen4DecodeEngine::stage_sampling_meta(
    const SamplingParams* sampling,
    uint64_t rng_salt,
    int32_t suppress_tok,
    int num_cand_tokens,
    const int32_t* cand_tokens,
    hipStream_t stream, int row)
{
    SamplingStepMeta& meta = h_pinned_samp_meta_[row];
    if (sampling != nullptr) {
        meta.temperature        = sampling->temperature;
        meta.top_p              = sampling->top_p;
        meta.top_k              = sampling->top_k;
        meta.min_p              = sampling->min_p;
        meta.presence_penalty   = sampling->presence_penalty;
        meta.repetition_penalty = sampling->repetition_penalty;
        meta.seed               = sampling->seed;
    } else {
        meta.temperature        = 0.0f;
        meta.top_p              = 1.0f;
        meta.top_k              = 0;
        meta.min_p              = 0.0f;
        meta.presence_penalty   = 0.0f;
        meta.repetition_penalty = 1.0f;
        meta.seed               = 42ULL;
    }
    meta.rng_salt = rng_salt;
    meta.suppress_token = suppress_tok;
    const bool has_pen = (meta.presence_penalty != 0.0f || meta.repetition_penalty != 1.0f);
    meta.greedy_only = (meta.temperature <= 0.0f && !has_pen && suppress_tok < 0) ? 1 : 0;
    const int n_cand = std::min(4, std::max(0, num_cand_tokens));
    meta.num_cand_tokens = n_cand;
    for (int i = 0; i < 4; ++i) {
        meta.cand_tokens[i] = (i < n_cand && cand_tokens != nullptr) ? cand_tokens[i] : -1;
    }
    HIP_CHECK(hipMemcpyAsync(d_samp_meta_ + row, &meta,
                             sizeof(SamplingStepMeta), hipMemcpyHostToDevice, stream));
}

void Qwen4DecodeEngine::load_from_checkpoint(
    const std::string& model_dir,
    const Qwen4ModelConfig& cfg,
    std::function<void(const SafetensorsRepo&)> prepare)
{
    free_all();
    cfg_ = cfg;
    owned_repo_ = std::make_unique<SafetensorsRepo>();
    owned_repo_->open(model_dir);
    const SafetensorsRepo& repo = *owned_repo_;
    std::jthread prefetch;
    try {
        prefetch = std::jthread([&repo] {
            try { repo.prefetch_language(); }
            catch (const std::exception&) { /* Demand paging remains available. */ }
        });
    } catch (const std::system_error&) { /* No worker available. */ }

    std::printf("[LOADER] Opened %zu shards (%zu tensors) from %s\n",
                repo.num_shards(), repo.num_tensors(), model_dir.c_str());

    allocate_runtime_buffers();

    // Share the immutable mapping with vision preparation. The future joins
    // even on exceptions, before a subsequent model switch can unmap it.
    std::future<void> prepared;
    if (prepare) {
        prepared = std::async(std::launch::async, [&] { prepare(repo); });
    }

    // All checkpoint constants live until free_all(). Pool small scales and
    // norms so switching checkpoints does not free thousands of HIP buffers.
    uint8_t* cursor = nullptr;
    size_t available = 0;
    auto constant_storage = [&](size_t bytes) {
        constexpr size_t page = 4u << 20;
        if (bytes > 65536) return gpu_alloc<uint8_t>(bytes);
        const size_t aligned = (bytes + 255) & ~size_t(255);
        if (available < aligned) {
            cursor = gpu_alloc<uint8_t>(page);
            available = page;
        }
        auto* address = cursor;
        cursor += aligned;
        available -= aligned;
        return address;
    };

    auto upload_fp16_tensor = [&](const std::string& name, size_t expected_elems) -> const __half* {
        const TensorMeta* m = repo.find(name);
        if (!m) throw std::runtime_error("Missing tensor: " + name);
        __half* dst = reinterpret_cast<__half*>(constant_storage(expected_elems * 2));
        if (m->dtype == DType::F16) {
            HIP_CHECK(hipMemcpy(dst, repo.data_ptr(*m), expected_elems * 2, hipMemcpyHostToDevice));
        } else if (m->dtype == DType::BF16) {
            const uint16_t* src = static_cast<const uint16_t*>(repo.data_ptr(*m));
            std::vector<uint16_t> tmp(expected_elems);
            for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_fp16_u16(src[i]);
            HIP_CHECK(hipMemcpy(dst, tmp.data(), expected_elems * 2, hipMemcpyHostToDevice));
        } else if (m->dtype == DType::F32) {
            const float* src = static_cast<const float*>(repo.data_ptr(*m));
            std::vector<uint16_t> tmp(expected_elems);
            for (size_t i = 0; i < expected_elems; ++i) tmp[i] = f32_to_fp16_bits(src[i]);
            HIP_CHECK(hipMemcpy(dst, tmp.data(), expected_elems * 2, hipMemcpyHostToDevice));
        } else {
            throw std::runtime_error("Unsupported dtype for FP16 upload: " + name);
        }
        return dst;
    };

    auto upload_f32_tensor = [&](const std::string& name, size_t expected_elems) -> const float* {
        const TensorMeta* m = repo.find(name);
        if (!m) throw std::runtime_error("Missing tensor: " + name);
        float* dst = reinterpret_cast<float*>(constant_storage(expected_elems * 4));
        if (m->dtype == DType::F32) {
            HIP_CHECK(hipMemcpy(dst, repo.data_ptr(*m), expected_elems * 4, hipMemcpyHostToDevice));
        } else if (m->dtype == DType::BF16) {
            const uint16_t* src = static_cast<const uint16_t*>(repo.data_ptr(*m));
            std::vector<float> tmp(expected_elems);
            for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_f32(src[i]);
            HIP_CHECK(hipMemcpy(dst, tmp.data(), expected_elems * 4, hipMemcpyHostToDevice));
        } else {
            throw std::runtime_error("Unsupported dtype for F32 upload: " + name);
        }
        return dst;
    };

    auto upload_exl3 = [&](const std::string& prefix) -> Exl3LinearGpu {
        Exl3TensorGroup g;
        if (!repo.get_exl3_group(prefix, g)) {
            throw std::runtime_error("Missing EXL3 group: " + prefix);
        }
        uint16_t* dt = gpu_alloc<uint16_t>(g.trellis->nbytes / 2);
        HIP_CHECK(hipMemcpy(dt, repo.data_ptr(*g.trellis), g.trellis->nbytes, hipMemcpyHostToDevice));
        const __half* dsuh = upload_fp16_tensor(prefix + ".suh", static_cast<size_t>(g.K));
        const __half* dsvh = upload_fp16_tensor(prefix + ".svh", static_cast<size_t>(g.N));
        const Exl3Codebook cb = g.has_mul1 ? Exl3Codebook::Mul1 : Exl3Codebook::Mcg;
        return {dt, dsuh, dsvh, g.K, g.N, g.bpw, cb};
    };

    // 1. Zero-copy mmap embed_tokens + optional GPU-mapped pinned copy for zero-sync chained MTP draft gather
    if (const TensorMeta* emb = repo.find("model.language_model.embed_tokens.weight")) {
        host_embed_bf16_ = static_cast<const uint16_t*>(repo.data_ptr(*emb));
        if (host_embed_bf16_ != nullptr && emb->nbytes > 0) {
            hipError_t he = hipHostMalloc(reinterpret_cast<void**>(&h_mapped_embed_bf16_),
                                          emb->nbytes, hipHostMallocMapped);
            if (he == hipSuccess && h_mapped_embed_bf16_ != nullptr) {
                void* dev_ptr = nullptr;
                if (hipHostGetDevicePointer(&dev_ptr, h_mapped_embed_bf16_, 0) == hipSuccess) {
                    d_mapped_embed_bf16_ = static_cast<uint16_t*>(dev_ptr);
                    std::memcpy(h_mapped_embed_bf16_, host_embed_bf16_, emb->nbytes);
                    host_embed_bf16_ = h_mapped_embed_bf16_;
                } else {
                    (void)hipGetLastError();
                    (void)hipHostFree(h_mapped_embed_bf16_);
                    h_mapped_embed_bf16_ = nullptr;
                    d_mapped_embed_bf16_ = nullptr;
                }
            } else {
                (void)hipGetLastError();
                h_mapped_embed_bf16_ = nullptr;
                d_mapped_embed_bf16_ = nullptr;
            }
        }
    }

    // 2. Capture Engram metadata now (mounted AFTER GPU upload + shard page release so
    //    the 14.6 GiB language shards and 9.84 GiB Engram table never overlap in host RAM!).
    std::string engram_fmt = "auto";
    if (const char* ef = std::getenv("QWEN4_ENGRAM_FORMAT")) {
        engram_fmt = ef;
    }
    const std::string ple_emb = "model.language_model.layers." + std::to_string(cfg_.ple_layer_id) +
                                ".ple.ple_embedding.";
    const std::string ng_pfx = ple_emb + "ngram_embedding.";
    const bool has_trellis_engram = (repo.find(ng_pfx + "shard_0.trellis") != nullptr);
    const bool use_trellis_engram = has_trellis_engram && engram_fmt != "bf16" && engram_fmt != "bin";

    EngramConfig engram_cfg;
    engram_cfg.qwen4_concat_mode = true;
    engram_cfg.head_dim = 128;
    engram_cfg.eos_token_id = cfg_.eos_token_id;
    std::string engram_file_path;
    uint64_t engram_trellis_offset = 0;
    uint64_t engram_total_rows = 0;
    std::vector<uint16_t> engram_head_bias_copy;

    if (use_trellis_engram) {
        engram_cfg.lru_cache_bytes = 8ULL << 30;
        auto load_i64_meta = [&](const char* a, const char* b, void* dst, size_t bytes) {
            if (const TensorMeta* m = repo.find(ple_emb + a)) {
                std::memcpy(dst, repo.data_ptr(*m), bytes);
            } else if (const TensorMeta* m2 = repo.find(ng_pfx + b)) {
                std::memcpy(dst, repo.data_ptr(*m2), bytes);
            }
        };
        load_i64_meta("layer_multipliers", "layer_multipliers", engram_cfg.layer_multipliers, sizeof(engram_cfg.layer_multipliers));
        load_i64_meta("ngram_heads_vocab_sizes", "head_vocab_sizes", engram_cfg.head_vocab_sizes, sizeof(engram_cfg.head_vocab_sizes));
        load_i64_meta("ngram_heads_offsets", "head_offsets", engram_cfg.head_offsets, sizeof(engram_cfg.head_offsets));

        const TensorMeta* sh0 = repo.find(ng_pfx + "shard_0.trellis");
        const uint16_t* base_ptr = static_cast<const uint16_t*>(repo.data_ptr(*sh0));
        for (int s = 0; s < 128; ++s) {
            const TensorMeta* m = repo.find(ng_pfx + "shard_" + std::to_string(s) + ".trellis");
            if (!m) break;
            if (m->shape.size() != 2 || m->shape[1] != 33) {
                throw std::runtime_error("Unsupported ngram trellis shard shape: " + m->name);
            }
            const uint16_t* ptr = static_cast<const uint16_t*>(repo.data_ptr(*m));
            if (m->shard_idx != sh0->shard_idx || ptr != base_ptr + engram_total_rows * 33ULL) {
                throw std::runtime_error("Non-contiguous ngram trellis shard: " + m->name);
            }
            engram_total_rows += static_cast<uint64_t>(m->shape[0]);
        }
        engram_file_path = repo.shard_path(sh0->shard_idx);
        engram_trellis_offset = static_cast<uint64_t>(sh0->data_offset);

        if (const TensorMeta* hb = repo.find(ng_pfx + "head_bias")) {
            if (hb->dtype == DType::F16) {
                engram_head_bias_copy.resize(hb->nbytes / sizeof(uint16_t));
                std::memcpy(engram_head_bias_copy.data(), repo.data_ptr(*hb), hb->nbytes);
            }
        }
    } else {
        engram_cfg.lru_cache_bytes = 8ULL << 30;
        engram_file_path = (fs::path(model_dir) / "engram.bin").string();
        const size_t entry_bytes = 128u * sizeof(uint16_t);
        if (!fs::exists(engram_file_path)) {
            bool has_shards = (repo.find(ng_pfx + "shard_0.weight") != nullptr);
            if (has_shards) {
                std::printf("[LOADER] Packing 128 Engram shards -> %s (4 KiB aligned for io_uring)...\n",
                            engram_file_path.c_str());
                std::ofstream ofs(engram_file_path, std::ios::binary | std::ios::trunc);
                for (int s = 0; s < 128; ++s) {
                    std::string k = ng_pfx + "shard_" + std::to_string(s) + ".weight";
                    if (const TensorMeta* m = repo.find(k)) {
                        ofs.write(static_cast<const char*>(repo.data_ptr(*m)),
                                  static_cast<std::streamsize>(m->nbytes));
                        engram_total_rows += m->nbytes / entry_bytes;
                    }
                }
            }
        } else {
            engram_total_rows = fs::file_size(engram_file_path) / entry_bytes;
        }
        if (const TensorMeta* m = repo.find(ple_emb + "layer_multipliers")) {
            std::memcpy(engram_cfg.layer_multipliers, repo.data_ptr(*m), sizeof(engram_cfg.layer_multipliers));
        }
        if (const TensorMeta* m = repo.find(ple_emb + "ngram_heads_vocab_sizes")) {
            std::memcpy(engram_cfg.head_vocab_sizes, repo.data_ptr(*m), sizeof(engram_cfg.head_vocab_sizes));
        }
        if (const TensorMeta* m = repo.find(ple_emb + "ngram_heads_offsets")) {
            std::memcpy(engram_cfg.head_offsets, repo.data_ptr(*m), sizeof(engram_cfg.head_offsets));
        }
    }

    // 3. Upload all 40 layers into RX 9070 XT VRAM
    const int D = cfg_.hidden_size;
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * D;
    const int I = 512;
    const int E = 256;

    // One device allocation per projection. A reusable pinned buffer coalesces
    // expert fragments in their original order without changing quantization.
    constexpr size_t chunk_words = 8u << 20;
    uint16_t* buffer = nullptr;
    HIP_CHECK(hipHostMalloc(&buffer, chunk_words * sizeof(uint16_t), hipHostMallocDefault));
    auto release_buffer = [](uint16_t* ptr) { (void)hipHostFree(ptr); };
    std::unique_ptr<uint16_t, decltype(release_buffer)> staging(buffer, release_buffer);
    auto upload_experts = [&](const std::string& layer, MoeLayerExl3Gpu& moe) {
        auto projection = [&](const char* suffix, int k, int n, int bits,
                              const uint16_t*& trellis, const __half*& suh, const __half*& svh) {
            const size_t words = static_cast<size_t>(k / 16) * (n / 16) * exl3_tile_u16(bits);
            if (!words || words > chunk_words) throw std::runtime_error("Invalid EXL3 geometry");
            auto* base = gpu_alloc<uint16_t>(E * (words + k + n));
            trellis = base;
            suh = reinterpret_cast<__half*>(base + E * words);
            svh = suh + E * k;
            std::vector<uint16_t> scales(E * (k + n));
            size_t used = 0, sent = 0;
            auto flush = [&] {
                HIP_CHECK(hipMemcpy(base + sent, buffer, used * sizeof(uint16_t), hipMemcpyHostToDevice));
                sent += used;
                used = 0;
            };
            for (int e = 0; e < E; ++e) {
                const auto name = layer + "mlp.experts." + std::to_string(e) + suffix;
                Exl3TensorGroup g;
                if (!repo.get_exl3_group(name, g) || g.K != k || g.N != n ||
                    g.trellis->nbytes != words * 2 || g.suh->nbytes != size_t(k) * 2 ||
                    g.svh->nbytes != size_t(n) * 2)
                    throw std::runtime_error("Invalid expert: " + name);
                if (used + words > chunk_words) flush();
                std::memcpy(buffer + used, repo.data_ptr(*g.trellis), words * 2);
                used += words;
                std::memcpy(scales.data() + e * k, repo.data_ptr(*g.suh), k * 2);
                std::memcpy(scales.data() + E * k + e * n, repo.data_ptr(*g.svh), n * 2);
            }
            flush();
            HIP_CHECK(hipMemcpy(base + sent, scales.data(), scales.size() * 2, hipMemcpyHostToDevice));
        };
        projection(".gate_proj", D, I, moe.gate_bpw, moe.gate_trellis, moe.gate_suh, moe.gate_svh);
        projection(".up_proj", D, I, moe.up_bpw, moe.up_trellis, moe.up_suh, moe.up_svh);
        projection(".down_proj", I, D, moe.down_bpw, moe.down_trellis, moe.down_suh, moe.down_svh);
    };

    bool use_hc_int8 = true;
    if (const char* env_hc = std::getenv("QWEN4_HC_INT8")) {
        use_hc_int8 = (std::atoi(env_hc) != 0);
    }
    int hc_int8_blocks = 0;
    __half* hc_fp16_stage_raw = nullptr;
    auto release_hc_stage = [](__half* ptr) { if (ptr) (void)hipFree(ptr); };
    std::unique_ptr<__half, decltype(release_hc_stage)> hc_fp16_stage(nullptr, release_hc_stage);

    auto upload_fp16_to_dst = [&](const std::string& name, size_t expected_elems, __half* dst) {
        const TensorMeta* m = repo.find(name);
        if (!m) throw std::runtime_error("Missing tensor: " + name);
        if (m->dtype == DType::F16) {
            HIP_CHECK(hipMemcpy(dst, repo.data_ptr(*m), expected_elems * 2, hipMemcpyHostToDevice));
        } else if (m->dtype == DType::BF16) {
            const uint16_t* src = static_cast<const uint16_t*>(repo.data_ptr(*m));
            std::vector<uint16_t> tmp(expected_elems);
            for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_fp16_u16(src[i]);
            HIP_CHECK(hipMemcpy(dst, tmp.data(), expected_elems * 2, hipMemcpyHostToDevice));
        } else if (m->dtype == DType::F32) {
            const float* src = static_cast<const float*>(repo.data_ptr(*m));
            std::vector<uint16_t> tmp(expected_elems);
            for (size_t i = 0; i < expected_elems; ++i) tmp[i] = f32_to_fp16_bits(src[i]);
            HIP_CHECK(hipMemcpy(dst, tmp.data(), expected_elems * 2, hipMemcpyHostToDevice));
        } else {
            throw std::runtime_error("Unsupported dtype for FP16 upload: " + name);
        }
    };

    auto upload_hc_matrix_u8 = [&](const std::string& name, int rows, int cols,
                                   const uint8_t*& out_q, const float*& out_scales) {
        const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        if (!hc_fp16_stage) {
            HIP_CHECK(hipMalloc(&hc_fp16_stage_raw, 256u * hc_dim * sizeof(__half)));
            hc_fp16_stage.reset(hc_fp16_stage_raw);
        }
        upload_fp16_to_dst(name, elems, hc_fp16_stage.get());
        uint8_t* dq = reinterpret_cast<uint8_t*>(constant_storage(elems));
        float* ds = reinterpret_cast<float*>(constant_storage(static_cast<size_t>(rows) * sizeof(float)));
        quantize_fp16_to_u8_per_row(hc_fp16_stage.get(), dq, ds, rows, cols, compute_stream_);
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
        out_q = dq;
        out_scales = ds;
    };

    auto upload_hc = [&](const std::string& hc_pfx) -> HyperConnWeightsGpu {
        HyperConnWeightsGpu hc;
        hc.hc_norm        = upload_fp16_tensor(hc_pfx + "hc_norm.weight", hc_dim);
        if (repo.find(hc_pfx + "input_mix_weight_down.trellis") != nullptr) {
            hc.input_mix_down = upload_exl3(hc_pfx + "input_mix_weight_down");
            hc.input_mix_up   = upload_exl3(hc_pfx + "input_mix_weight_up");
        } else if (use_hc_int8) {
            upload_hc_matrix_u8(hc_pfx + "input_mix_weight_down.weight", 256, static_cast<int>(hc_dim),
                                hc.input_mix_down_u8, hc.input_mix_down_scales);
            upload_hc_matrix_u8(hc_pfx + "input_mix_weight_up.weight", static_cast<int>(hc_dim), 256,
                                hc.input_mix_up_u8, hc.input_mix_up_scales);
            ++hc_int8_blocks;
        } else {
            hc.input_mix_down_fp16 = upload_fp16_tensor(hc_pfx + "input_mix_weight_down.weight", 256 * hc_dim);
            hc.input_mix_up_fp16   = upload_fp16_tensor(hc_pfx + "input_mix_weight_up.weight", hc_dim * 256);
        }
        hc.block_inject_w = upload_fp16_tensor(hc_pfx + "block_inject_weight.weight",
                                               static_cast<size_t>(cfg_.hc_count) * hc_dim);
        return hc;
    };

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.is_full_attn = ((l + 1) % cfg_.full_attention_interval == 0);
        lw.attn_hc      = upload_hc(lp + "attn_hyper_connection.");
        lw.mlp_hc       = upload_hc(lp + "mlp_hyper_connection.");

        if (!lw.is_full_attn) {
            auto& la = lw.linear_attn;
            la.in_proj_qkv = upload_exl3(lp + "linear_attn.in_proj_qkv");
            la.in_proj_z   = upload_exl3(lp + "linear_attn.in_proj_z");
            la.out_proj    = upload_exl3(lp + "linear_attn.out_proj");
            la.conv1d_w    = upload_fp16_tensor(lp + "linear_attn.conv1d.weight", 8192 * 4);
            la.norm_w      = upload_fp16_tensor(lp + "linear_attn.norm.weight", 128);
            la.A_log       = upload_f32_tensor(lp + "linear_attn.A_log", 32);
            la.dt_bias     = upload_f32_tensor(lp + "linear_attn.dt_bias", 32);
            la.in_proj_a_w = upload_fp16_tensor(lp + "linear_attn.in_proj_a.weight",
                                                static_cast<size_t>(cfg_.deltanet.num_v_heads) * D);
            la.in_proj_b_w = upload_fp16_tensor(lp + "linear_attn.in_proj_b.weight",
                                                static_cast<size_t>(cfg_.deltanet.num_v_heads) * D);
        } else {
            auto& fa = lw.full_attn;
            fa.q_proj = upload_exl3(lp + "self_attn.q_proj");
            fa.k_proj = upload_exl3(lp + "self_attn.k_proj");
            fa.v_proj = upload_exl3(lp + "self_attn.v_proj");
            fa.o_proj = upload_exl3(lp + "self_attn.o_proj");
            fa.q_norm = upload_fp16_tensor(lp + "self_attn.q_norm.weight", 256);
            fa.k_norm = upload_fp16_tensor(lp + "self_attn.k_norm.weight", 256);
            if (repo.find(lp + "self_attn.indexer.index_qk_proj.trellis") != nullptr) {
                fa.index_qk_proj = upload_exl3(lp + "self_attn.indexer.index_qk_proj");
                fa.idx_q_norm    = upload_fp16_tensor(lp + "self_attn.indexer.q_layernorm.weight", 128);
                fa.idx_k_norm    = upload_fp16_tensor(lp + "self_attn.indexer.k_layernorm.weight", 128);
                fa.has_indexer   = true;
            }
        }

        auto& moe = lw.moe;
        Exl3TensorGroup g0_gate, g0_up, g0_down;
        if (!repo.get_exl3_group(lp + "mlp.experts.0.gate_proj", g0_gate) ||
            !repo.get_exl3_group(lp + "mlp.experts.0.up_proj",   g0_up) ||
            !repo.get_exl3_group(lp + "mlp.experts.0.down_proj", g0_down)) {
            throw std::runtime_error("Missing expert 0 in layer " + std::to_string(l));
        }
        moe.K = D; moe.I = I; moe.num_experts = E; moe.top_k = 8;
        moe.gate_bpw = g0_gate.bpw;
        moe.up_bpw   = g0_up.bpw;
        moe.down_bpw = g0_down.bpw;
        moe.codebook = g0_gate.has_mul1 ? Exl3Codebook::Mul1 : Exl3Codebook::Mcg;
        moe.router_weight      = upload_fp16_tensor(lp + "mlp.gate.weight", E * D);
        moe.shared_gate_weight = upload_fp16_tensor(lp + "mlp.shared_expert_gate.weight", D);

        upload_experts(lp, moe);

        auto sg = upload_exl3(lp + "mlp.shared_expert.gate_proj");
        auto su = upload_exl3(lp + "mlp.shared_expert.up_proj");
        auto sd = upload_exl3(lp + "mlp.shared_expert.down_proj");
        moe.shared_bpw = sg.bpw;
        moe.shared_gate_trellis = sg.trellis; moe.shared_gate_suh = sg.suh; moe.shared_gate_svh = sg.svh;
        moe.shared_up_trellis   = su.trellis; moe.shared_up_suh   = su.suh; moe.shared_up_svh   = su.svh;
        moe.shared_down_trellis = sd.trellis; moe.shared_down_suh = sd.suh; moe.shared_down_svh = sd.svh;
    }

    final_hc_mixer_.hc_norm        = upload_fp16_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight", hc_dim);
    final_hc_mixer_.input_mix_down = upload_fp16_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 256 * hc_dim);
    final_hc_mixer_.input_mix_up   = upload_fp16_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", hc_dim * 256);
    lm_head_                       = upload_exl3("lm_head");

    // 3b. Load Layer-1 PLE / Engram fusion weights
    {
        const std::string ple_pfx = "model.language_model.layers." + std::to_string(cfg_.ple_layer_id) + ".ple.";
        const bool has_ple_exl3 = (repo.find(ple_pfx + "key_proj.trellis") != nullptr);
        const bool has_ple_fp16 = (repo.find(ple_pfx + "key_proj.weight") != nullptr);
        if (has_ple_exl3 || has_ple_fp16) {
            const size_t ple_dim = static_cast<size_t>(cfg_.hc_count) * D;
            if (has_ple_exl3) {
                ple_.key_proj     = upload_exl3(ple_pfx + "key_proj");
                ple_.value_proj   = upload_exl3(ple_pfx + "value_proj");
            } else {
                ple_.key_proj_fp16   = upload_fp16_tensor(ple_pfx + "key_proj.weight", ple_dim * D);
                ple_.value_proj_fp16 = upload_fp16_tensor(ple_pfx + "value_proj.weight", static_cast<size_t>(D) * D);
            }
            ple_.norm_query_w = upload_fp16_tensor(ple_pfx + "norm_query.weight", ple_dim);
            ple_.norm_key_w   = upload_fp16_tensor(ple_pfx + "norm_key.weight",   ple_dim);
            ple_.norm_conv_w  = upload_fp16_tensor(ple_pfx + "norm_conv.weight",  ple_dim);
            ple_.conv1d_w     = upload_fp16_tensor(ple_pfx + "conv1d.weight",     ple_dim * 4);
            ple_.loaded       = true;
        }
    }

    // 4. Load real mtp.layers.0 + mtp.hyper_connection_mixer
    if (repo.find("mtp.layers.0.self_attn.q_proj.trellis") != nullptr) {
        const std::string mp = "mtp.layers.0.";
        mtp_layer_.is_full_attn = true;
        mtp_layer_.attn_hc      = upload_hc(mp + "attn_hyper_connection.");
        mtp_layer_.mlp_hc       = upload_hc(mp + "mlp_hyper_connection.");

        mtp_layer_.full_attn.q_proj = upload_exl3(mp + "self_attn.q_proj");
        mtp_layer_.full_attn.k_proj = upload_exl3(mp + "self_attn.k_proj");
        mtp_layer_.full_attn.v_proj = upload_exl3(mp + "self_attn.v_proj");
        mtp_layer_.full_attn.o_proj = upload_exl3(mp + "self_attn.o_proj");
        mtp_layer_.full_attn.q_norm = upload_fp16_tensor(mp + "self_attn.q_norm.weight", 256);
        mtp_layer_.full_attn.k_norm = upload_fp16_tensor(mp + "self_attn.k_norm.weight", 256);
        if (repo.find(mp + "self_attn.indexer.index_qk_proj.trellis") != nullptr) {
            mtp_layer_.full_attn.index_qk_proj = upload_exl3(mp + "self_attn.indexer.index_qk_proj");
            mtp_layer_.full_attn.idx_q_norm    = upload_fp16_tensor(mp + "self_attn.indexer.q_layernorm.weight", 128);
            mtp_layer_.full_attn.idx_k_norm    = upload_fp16_tensor(mp + "self_attn.indexer.k_layernorm.weight", 128);
            mtp_layer_.full_attn.has_indexer   = true;
        }

        auto& moe = mtp_layer_.moe;
        Exl3TensorGroup m0_gate, m0_up, m0_down;
        if (!repo.get_exl3_group(mp + "mlp.experts.0.gate_proj", m0_gate) ||
            !repo.get_exl3_group(mp + "mlp.experts.0.up_proj",   m0_up) ||
            !repo.get_exl3_group(mp + "mlp.experts.0.down_proj", m0_down)) {
            throw std::runtime_error("Missing MTP expert 0");
        }
        moe.K = D; moe.I = I; moe.num_experts = E; moe.top_k = 8;
        moe.gate_bpw = m0_gate.bpw;
        moe.up_bpw   = m0_up.bpw;
        moe.down_bpw = m0_down.bpw;
        moe.codebook = m0_gate.has_mul1 ? Exl3Codebook::Mul1 : Exl3Codebook::Mcg;
        moe.router_weight      = upload_fp16_tensor(mp + "mlp.gate.weight", E * D);
        moe.shared_gate_weight = upload_fp16_tensor(mp + "mlp.shared_expert_gate.weight", D);

        upload_experts(mp, moe);

        auto sg = upload_exl3(mp + "mlp.shared_expert.gate_proj");
        auto su = upload_exl3(mp + "mlp.shared_expert.up_proj");
        auto sd = upload_exl3(mp + "mlp.shared_expert.down_proj");
        moe.shared_bpw = sg.bpw;
        moe.shared_gate_trellis = sg.trellis; moe.shared_gate_suh = sg.suh; moe.shared_gate_svh = sg.svh;
        moe.shared_up_trellis   = su.trellis; moe.shared_up_suh   = su.suh; moe.shared_up_svh   = su.svh;
        moe.shared_down_trellis = sd.trellis; moe.shared_down_suh = sd.suh; moe.shared_down_svh = sd.svh;

        if (repo.find("mtp.hyper_connection_mixer.hc_norm.weight") != nullptr) {
            mtp_hc_mixer_.hc_norm = upload_fp16_tensor("mtp.hyper_connection_mixer.hc_norm.weight", hc_dim);
            mtp_hc_mixer_.input_mix_down = upload_fp16_tensor(
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight", 256 * hc_dim);
            mtp_hc_mixer_.input_mix_up = upload_fp16_tensor(
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight", hc_dim * 256);
            has_mtp_hc_mixer_ = true;
        }
        if (repo.find("mtp.pre_fc_norm_embedding.weight") != nullptr &&
            repo.find("mtp.pre_fc_norm_hidden.weight") != nullptr) {
            if (repo.find("mtp.fc_embedding.weight") != nullptr &&
                repo.find("mtp.fc_hidden.weight") != nullptr) {
                mtp_pre_fc_norm_emb_ = upload_fp16_tensor("mtp.pre_fc_norm_embedding.weight", D);
                mtp_pre_fc_norm_hid_ = upload_fp16_tensor("mtp.pre_fc_norm_hidden.weight", hc_dim);
                mtp_fc_emb_          = upload_fp16_tensor("mtp.fc_embedding.weight", static_cast<size_t>(D) * D);
                mtp_fc_hid_          = upload_fp16_tensor("mtp.fc_hidden.weight", static_cast<size_t>(D) * D);
                has_mtp_fc_          = true;
            } else if (repo.find("mtp.fc_embedding.trellis") != nullptr &&
                       repo.find("mtp.fc_hidden.trellis") != nullptr) {
                mtp_pre_fc_norm_emb_ = upload_fp16_tensor("mtp.pre_fc_norm_embedding.weight", D);
                mtp_pre_fc_norm_hid_ = upload_fp16_tensor("mtp.pre_fc_norm_hidden.weight", hc_dim);
                mtp_fc_emb_exl3_     = upload_exl3("mtp.fc_embedding");
                mtp_fc_hid_exl3_     = upload_exl3("mtp.fc_hidden");
                has_mtp_fc_          = true;
            }
        }
        has_mtp_layer_ = true;
    }

    hc_fp16_stage.reset();
    if (prepared.valid()) prepared.get();
    if (prefetch.joinable()) prefetch.join();

    if (cfg_.enable_mtp_shortlist && has_mtp_layer_ && has_mtp_fc_ && MtpShortlist::supports(lm_head_)) {
        const char* env = std::getenv("QWEN4_MTP_SHORTLIST");
        const int blocks = env ? std::atoi(env) : 128;
        size_t avail = 0, total = 0;
        HIP_CHECK(hipMemGetInfo(&avail, &total));
        const size_t words = static_cast<size_t>(MtpShortlist::kWords) * lm_head_.N;
        // Reuse the two idle prefill buffers at load time. Keep headroom for
        // vision streaming, graphs and request-time scratch on small GPUs.
        if (blocks > 0 && blocks < lm_head_.N / 128 &&
            MtpShortlist::kBuildRows * lm_head_.N <= MoePrefillScratch::kMaxAssign * D &&
            avail > words * sizeof(uint32_t) + (512u << 20)) {
            mtp_shortlist_.blocks = blocks;
            mtp_shortlist_.signs = gpu_alloc<uint32_t>(words);
            mtp_shortlist_.scratch = gpu_alloc<MtpShortlist::Scratch>(1);
            mtp_shortlist_.build(lm_head_, moe_prefill_scratch_.sorted_buf_a,
                                 moe_prefill_scratch_.sorted_buf_b, compute_stream_);
            HIP_CHECK(hipStreamSynchronize(compute_stream_));
            std::printf("[MTP] Draft shortlist: %d of %d blocks (%.1f MiB)\n",
                        blocks, lm_head_.N / 128, words * sizeof(uint32_t) / 1048576.0);
        }
    }

    // Unmap all uploaded tensors before mounting the RAM Engram table.
    // The clean file pages are now reclaimable. Evicting them from the OS
    // cache can overlap startup without retaining the 14 GiB mapping.
    if (h_mapped_embed_bf16_ != nullptr) {
        owned_repo_->unmap_shards();
        try {
            release_shards_ = std::jthread([old = std::move(owned_repo_)] {
                old->release_pages();
            });
        } catch (const std::system_error&) {
            // No thread available. The kernel can reclaim the unmapped pages.
        }
    }

    if (engram_total_rows > 0) {
        owned_engram_ = std::make_unique<TieredEngramStore>();
        if (use_trellis_engram) {
            const __half* hb = engram_head_bias_copy.empty()
                ? nullptr
                : reinterpret_cast<const __half*>(engram_head_bias_copy.data());
            owned_engram_->init_trellis(engram_file_path, engram_trellis_offset,
                                        hb, engram_total_rows, engram_cfg);
            engram_ = owned_engram_.get();
            std::printf("[LOADER] Mounted Native GPU-Decoded Trellis Engram (K=4 mul1): %llu rows (%.2f GiB %s)\n",
                        static_cast<unsigned long long>(engram_total_rows),
                        static_cast<double>(engram_total_rows * 33ULL * 2ULL) / 1073741824.0,
                        owned_engram_->is_full_ram_mode() ? "100% RAM-resident O_DIRECT preload" : "NVMe io_uring + 8 GiB S3-FIFO");
        } else {
            owned_engram_->init(engram_file_path, engram_total_rows, engram_cfg);
            engram_ = owned_engram_.get();
            std::printf("[LOADER] Mounted TieredEngramStore (Qwen4 exact 16x128 concat): %llu rows (%.2f GB NVMe + 8 GiB S3-FIFO)\n",
                        static_cast<unsigned long long>(engram_total_rows),
                        static_cast<double>(engram_total_rows * 128ULL * 2ULL) / 1e9);
        }
    }

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("[LOADER] 40 layers + lm_head%s%s%s loaded! VRAM free: %.2f / %.2f GiB\n",
                has_mtp_layer_ ? " + mtp.layers.0" : "",
                has_mtp_fc_ ? " + mtp_fc" : "",
                (hc_int8_blocks > 0) ? " + hc_int8" : "",
                free_b / 1073741824.0, total_b / 1073741824.0);
}

void Qwen4DecodeEngine::run_hc_mix_in(const HyperConnWeightsGpu& hc, int M, hipStream_t stream, bool fuse_prev_inject) {
    const int D = cfg_.hidden_size;
    const int hc_dim = cfg_.hc_count * D;
    static const bool hc_i8_env = (std::getenv("QWEN4_HC_I8") == nullptr) ||
                                  (std::atoi(std::getenv("QWEN4_HC_I8")) != 0);
    const bool hc_i8 = hc_i8_env && hc.input_mix_down_u8 != nullptr && D == 2048 && cfg_.hc_count == 4 &&
                       M > kMaxDecodeM && d_hc_q_ != nullptr && d_hc_sx_ != nullptr &&
                       d_hc_mid_q_ != nullptr && d_hc_mid_sx_ != nullptr;
    if (fuse_prev_inject) {
        hc_inject_add_norm_proj_fp16(d_streams_, d_sub_out_, hc.hc_norm, hc.block_inject_w,
                                     d_hc_normed_, d_hc_inject_w_, M, D, cfg_.rms_eps, stream,
                                     hc_i8 ? d_hc_q_ : nullptr, hc_i8 ? d_hc_sx_ : nullptr);
    } else {
        hc_norm_and_inject_proj_fp16(d_streams_, hc.hc_norm, hc.block_inject_w,
                                     d_hc_normed_, d_hc_inject_w_, M, D, cfg_.rms_eps, stream,
                                     hc_i8 ? d_hc_q_ : nullptr, hc_i8 ? d_hc_sx_ : nullptr);
    }
    if (hc_i8) {
        hc_i8_down_up_mix_fp16(hc.input_mix_down_u8, hc.input_mix_down_scales,
                               hc.input_mix_up_u8, hc.input_mix_up_scales,
                               d_hc_q_, d_hc_sx_, d_hc_normed_, d_hc_mid_,
                               d_hc_mid_q_, d_hc_mid_sx_, d_x_norm_, M, stream);
        return;
    }
    if (hc.input_mix_down_u8 != nullptr) {
        dense_gemv_u8(d_hc_normed_, hc.input_mix_down_u8, hc.input_mix_down_scales,
                      d_hc_mid_, M, hc_dim, 256, stream);
        if (M <= kMaxDecodeM && D == 2048 && cfg_.hc_count == 4) {
            dense_hc_up_u8_silu_gated_mix_fp16(hc.input_mix_up_u8, hc.input_mix_up_scales,
                                               d_hc_mid_, d_hc_normed_, d_x_norm_,
                                               0.25f, M, stream);
        } else {
            silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
            dense_gemv_u8(d_hc_mid_, hc.input_mix_up_u8, hc.input_mix_up_scales,
                          d_hc_mix_logits_, M, 256, hc_dim, stream);
            hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
        }
        return;
    }
    if (hc.input_mix_down_fp16 != nullptr) {
        dense_gemv_fp16(d_hc_normed_, hc.input_mix_down_fp16, d_hc_mid_, M, hc_dim, 256, stream);
        if (M <= kMaxDecodeM && D == 2048 && cfg_.hc_count == 4) {
            dense_hc_up_silu_gated_mix_fp16(hc.input_mix_up_fp16, d_hc_mid_, d_hc_normed_, d_x_norm_,
                                            0.25f, M, stream);
        } else {
            silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
            dense_gemv_fp16(d_hc_mid_, hc.input_mix_up_fp16, d_hc_mix_logits_, M, 256, hc_dim, stream);
            hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
        }
        return;
    }
    if (M <= kMaxDecodeM) {
        exl3_gemv_forward(hc.input_mix_down, d_hc_normed_, d_hc_mid_, d_x_rot_, d_partial_, M, stream);
        if (D == 2048 && cfg_.hc_count == 4) {
            exl3_hc_up_silu_gated_mix_fp16(hc.input_mix_up, d_hc_mid_, d_hc_normed_, d_x_norm_,
                                           0.25f, M, stream);
        } else {
            silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
            exl3_gemv_forward(hc.input_mix_up, d_hc_mid_, d_hc_mix_logits_, d_x_rot_, d_partial_, M, stream);
            hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
        }
    } else {
        exl3_wmma_forward(hc.input_mix_down, d_hc_normed_, d_hc_mid_, d_x_rot_, d_y_rot_, M, stream);
        silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
        exl3_wmma_forward(hc.input_mix_up, d_hc_mid_, d_hc_mix_logits_, d_x_rot_, d_y_rot_, M, stream);
        hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
    }
}

void Qwen4DecodeEngine::run_final_hc_mixer(const FinalHyperConnMixerGpu& mixer, int M, hipStream_t stream) {
    const int D = cfg_.hidden_size;
    const int hc_dim = cfg_.hc_count * D;
    rmsnorm_centered_grouped_fp16(d_streams_, mixer.hc_norm, d_hc_normed_,
                                  M, cfg_.hc_count, D, cfg_.rms_eps, stream);
    dense_gemv_fp16(d_hc_normed_, mixer.input_mix_down, d_hc_mid_, M, hc_dim, 256, stream);
    silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
    dense_gemv_fp16(d_hc_mid_, mixer.input_mix_up, d_hc_mix_logits_, M, 256, hc_dim, stream);
    hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
}

void Qwen4DecodeEngine::run_layer_devpos(int l, hipStream_t stream) {
    const auto& lw = layers_[l];
    const int D = cfg_.hidden_size;

    if (l == cfg_.ple_layer_id && engram_ != nullptr && ple_.loaded) {
        if (ple_.key_proj_fp16 != nullptr) {
            dense_gemv_fp16(d_engram_vec_, ple_.key_proj_fp16,   d_ple_key_, 1, D, cfg_.hc_count * D, stream);
            dense_gemv_fp16(d_engram_vec_, ple_.value_proj_fp16, d_ple_val_, 1, D, D, stream);
        } else {
            exl3_gemv_forward(ple_.key_proj,   d_engram_vec_, d_ple_key_, d_x_rot_, d_partial_, 1, stream);
            exl3_gemv_forward(ple_.value_proj, d_engram_vec_, d_ple_val_, d_x_rot_, d_partial_, 1, stream);
        }
        ple_qwen4_fuse_fp16(
            d_streams_, d_ple_key_, d_ple_val_,
            ple_.norm_query_w, ple_.norm_key_w, ple_.norm_conv_w,
            ple_.conv1d_w, d_ple_conv_state_,
            1, cfg_.hc_count, D, cfg_.rms_eps, stream);
    }

    const bool fuse_entry_inject = (l > 0) && (l != cfg_.ple_layer_id);
    const bool emit_exit_inject  = (l == cfg_.ple_layer_id - 1) || (l == cfg_.num_layers - 1);
    run_hc_mix_in(lw.attn_hc, 1, stream, fuse_entry_inject);

    if (!lw.is_full_attn) {
        const auto& la = lw.linear_attn;
        if ((la.in_proj_qkv.bpw == 6 || la.in_proj_qkv.bpw == 5) &&
            la.in_proj_z.bpw == la.in_proj_qkv.bpw &&
            la.in_proj_z.codebook == la.in_proj_qkv.codebook &&
            la.in_proj_qkv.K == 2048 && la.in_proj_qkv.N == 8192 &&
            la.in_proj_z.K == 2048 && la.in_proj_z.N == 4096 &&
            cfg_.deltanet.num_v_heads == 32) {
            exl3_deltanet_in_proj_fused_fp16(
                la.in_proj_qkv, la.in_proj_z, la.in_proj_a_w, la.in_proj_b_w,
                la.conv1d_w, d_conv_states_[l], d_x_norm_,
                d_qkv_conv_, d_z_, d_a_, d_b_, 1, stream);
        } else {
            exl3_gemv_forward(la.in_proj_qkv, d_x_norm_, d_qkv_, d_x_rot_, d_partial_, 1, stream);
            exl3_gemv_forward(la.in_proj_z,   d_x_norm_, d_z_,   d_x_rot_, d_partial_, 1, stream);
            deltanet_conv1d_silu_step(d_qkv_, la.conv1d_w, d_conv_states_[l], d_qkv_conv_, 8192, stream);
            deltanet_proj_ab_fp16(d_x_norm_, la.in_proj_a_w, la.in_proj_b_w,
                                  d_a_, d_b_, 1, D, cfg_.deltanet.num_v_heads, stream);
        }
        deltanet_recurrent_decode_step(
            d_qkv_conv_,
            d_qkv_conv_ + 2048,
            d_qkv_conv_ + 4096,
            d_z_, d_a_, d_b_, la.A_log, la.dt_bias, la.norm_w,
            d_dn_states_[l], d_dn_out_, cfg_.deltanet, stream);
        exl3_gemv_forward(la.out_proj, d_dn_out_, d_sub_out_, d_x_rot_, d_partial_, 1, stream);
    } else {
        const auto& fa = lw.full_attn;
        const bool has_idx = (fa.has_indexer && d_idx_k_caches_[l] != nullptr && d_idx_k_tails_[l] != nullptr);
        const bool qsa_fused_ok =
            (fa.q_proj.bpw == 6 || fa.q_proj.bpw == 5) &&
            fa.k_proj.bpw == fa.q_proj.bpw && fa.v_proj.bpw == fa.q_proj.bpw &&
            fa.k_proj.codebook == fa.q_proj.codebook && fa.v_proj.codebook == fa.q_proj.codebook &&
            (!has_idx || ((fa.index_qk_proj.bpw == 6 || fa.index_qk_proj.bpw == fa.q_proj.bpw) &&
                          fa.index_qk_proj.codebook == fa.q_proj.codebook));
        if (qsa_fused_ok) {
            exl3_qsa_qkv_idx_proj_fused_fp16(
                fa.q_proj, fa.k_proj, fa.v_proj, has_idx ? &fa.index_qk_proj : nullptr,
                d_x_norm_, d_q_raw_, d_k_, d_v_, d_idx_qk_, 1, stream);
        } else {
            exl3_gemv_forward(fa.q_proj, d_x_norm_, d_q_raw_, d_x_rot_, d_partial_, 1, stream);
            exl3_gemv_forward(fa.k_proj, d_x_norm_, d_k_, d_x_rot_, d_partial_, 1, stream);
            exl3_gemv_forward(fa.v_proj, d_x_norm_, d_v_, d_x_rot_, d_partial_, 1, stream);
            if (has_idx) {
                exl3_gemv_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_partial_, 1, stream);
            }
        }
        qsa_prep_qkv_append_fused_fp16(
            d_q_raw_, d_k_, d_v_, fa.q_norm, fa.k_norm, d_pos_ids_, d_page_table_,
            d_step_meta_, 0, 1, d_q_, d_attn_gate_, d_k_pages_[l], d_v_pages_[l],
            cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream, cfg_.kv_int8);
        if (has_idx) {
            qsa_indexer_step_devpos(
                d_idx_qk_, fa.idx_q_norm, fa.idx_k_norm, d_pos_ids_, d_page_table_,
                d_step_meta_, 0, 1,
                d_idx_k_tails_[l], d_idx_k_caches_[l], d_idx_q_scratch_,
                d_idx_scores_, d_selected_blocks_, cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream);
        }
        qsa_sparse_flash_decode_int4_batch_devpos(
            d_q_, d_page_table_, d_k_pages_[l], d_v_pages_[l],
            d_selected_blocks_, d_step_meta_, 1,
            d_qsa_split_o_, d_qsa_split_ml_, d_attn_out_,
            cfg_.qsa, 32, stream, d_attn_gate_, 0, cfg_.kv_int8);
        exl3_gemv_forward(fa.o_proj, d_attn_out_, d_sub_out_, d_x_rot_, d_partial_, 1, stream);
    }

    run_hc_mix_in(lw.mlp_hc, 1, stream, /*fuse_prev_inject=*/true);
    moe_decode_exl3_forward(lw.moe, d_x_norm_, d_sub_out_, moe_scratch_, stream);
    if (emit_exit_inject) {
        hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, 1, D, stream);
    }
}

void Qwen4DecodeEngine::run_layer_batch(
    const LayerWeightsGpu& lw, int l, int pos, int M,
    float* dn_state, __half* conv_state,
    void* k_pages, void* v_pages,
    Int8Vec128* idx_k_cache, QsaIndexerTailState* idx_k_tail,
    hipStream_t stream, bool use_devpos, bool per_tok_qsa, bool independent)
{
    const int D = cfg_.hidden_size;
    // Projections and experts can always share weights. Recurrent kernels must
    // distinguish M consecutive tokens from M single-token requests.
    const size_t stride = independent ? recurrent_slab_bytes_ : 0;
    const int sequences = independent ? M : 1;
    const int rows = independent ? 1 : M;
    auto state = [&]<typename T>(T* ptr, int i = 0) -> T* {
        if (!independent || !ptr) return ptr;
        const size_t offset = reinterpret_cast<uint8_t*>(ptr) - d_recurrent_slab_;
        return reinterpret_cast<T*>(d_lane_states_ + stride * i + offset);
    };

    if (l == cfg_.ple_layer_id && engram_ != nullptr && ple_.loaded) {
        if (ple_.key_proj_fp16 != nullptr) {
            dense_gemv_fp16(d_engram_vec_, ple_.key_proj_fp16,   d_ple_key_, M, D, cfg_.hc_count * D, stream);
            dense_gemv_fp16(d_engram_vec_, ple_.value_proj_fp16, d_ple_val_, M, D, D, stream);
        } else {
            exl3_gemv_forward(ple_.key_proj,   d_engram_vec_, d_ple_key_, d_x_rot_, d_partial_, M, stream);
            exl3_gemv_forward(ple_.value_proj, d_engram_vec_, d_ple_val_, d_x_rot_, d_partial_, M, stream);
        }
        for (int i = 0; i < sequences; ++i) {
            const int offset = i * cfg_.hc_count * D;
            ple_qwen4_fuse_fp16(
                d_streams_ + offset, d_ple_key_ + offset, d_ple_val_ + i * D,
                ple_.norm_query_w, ple_.norm_key_w, ple_.norm_conv_w,
                ple_.conv1d_w, state(d_ple_conv_state_, i),
                rows, cfg_.hc_count, D, cfg_.rms_eps, stream);
        }
    }

    const bool fuse_entry_inject = (l > 0) && (l != cfg_.ple_layer_id);
    const bool emit_exit_inject  = (l < 0) || (l == cfg_.ple_layer_id - 1) || (l == cfg_.num_layers - 1);
    run_hc_mix_in(lw.attn_hc, M, stream, fuse_entry_inject);

    if (!lw.is_full_attn) {
        const auto& la = lw.linear_attn;
        VerifyLayer* log = (!independent && d_verify_layers_ && use_devpos && l >= 0 && M > 1 && M <= kMaxDecodeM)
            ? d_verify_layers_ + l : nullptr;
        if (M <= kMaxDecodeM && (la.in_proj_qkv.bpw == 6 || la.in_proj_qkv.bpw == 5) &&
            la.in_proj_z.bpw == la.in_proj_qkv.bpw &&
            la.in_proj_z.codebook == la.in_proj_qkv.codebook &&
            la.in_proj_qkv.K == 2048 && la.in_proj_qkv.N == 8192 &&
            la.in_proj_z.K == 2048 && la.in_proj_z.N == 4096 &&
            cfg_.deltanet.num_v_heads == 32) {
            exl3_deltanet_in_proj_fused_fp16(
                la.in_proj_qkv, la.in_proj_z, la.in_proj_a_w, la.in_proj_b_w,
                la.conv1d_w, state(conv_state), d_x_norm_,
                d_qkv_conv_, d_z_, d_a_, d_b_, M, stream, log ? log->first_qkv : nullptr, stride);
        } else {
            exl3_gemv_forward(la.in_proj_qkv, d_x_norm_, d_qkv_, d_x_rot_, d_partial_, M, stream);
            exl3_gemv_forward(la.in_proj_z,   d_x_norm_, d_z_,   d_x_rot_, d_partial_, M, stream);
            if (log && M == 4) {
                HIP_CHECK(hipMemcpyAsync(log->first_qkv, d_qkv_, 8192 * sizeof(__half), hipMemcpyDeviceToDevice, stream));
            }
            for (int i = 0; i < sequences; ++i) {
                deltanet_conv1d_silu_batch(d_qkv_ + i * 8192, la.conv1d_w, state(conv_state, i),
                                           d_qkv_conv_ + i * 8192, rows, 8192, stream);
            }
            deltanet_proj_ab_fp16(d_x_norm_, la.in_proj_a_w, la.in_proj_b_w,
                                  d_a_, d_b_, M, D, cfg_.deltanet.num_v_heads, stream);
        }
        deltanet_recurrent_decode_batch(
            d_qkv_conv_, d_z_, d_a_, d_b_, la.A_log, la.dt_bias, la.norm_w,
            state(dn_state), d_dn_out_, M, cfg_.deltanet, stream,
            nullptr, nullptr, nullptr, log ? log->updates : nullptr, stride);
        exl3_gemv_forward(la.out_proj, d_dn_out_, d_sub_out_, d_x_rot_, d_partial_, M, stream);
    } else {
        const auto& fa = lw.full_attn;
        const bool has_idx = (fa.has_indexer && idx_k_cache != nullptr && idx_k_tail != nullptr);
        const bool per_tok_sel = (rows > 1) && has_idx &&
                                 (use_devpos ? per_tok_qsa : (((pos + M) >> 2) > cfg_.qsa.indexer_block_budget));
        const int idx_score_stride = per_tok_sel ? max_compressed_blocks_ : 0;
        const int attn_sel_stride  = per_tok_sel ? (cfg_.qsa.indexer_block_budget + 1) : 0;

        const bool qsa_fused_ok =
            M <= kMaxDecodeM &&
            (fa.q_proj.bpw == 6 || fa.q_proj.bpw == 5 ||
             (fa.q_proj.bpw == 4 && fa.q_proj.codebook == Exl3Codebook::Mul1)) &&
            fa.k_proj.bpw == fa.q_proj.bpw && fa.v_proj.bpw == fa.q_proj.bpw &&
            fa.k_proj.codebook == fa.q_proj.codebook && fa.v_proj.codebook == fa.q_proj.codebook &&
            (!has_idx || ((fa.index_qk_proj.bpw == fa.q_proj.bpw ||
                           (fa.q_proj.bpw == 5 && fa.index_qk_proj.bpw == 6)) &&
                          fa.index_qk_proj.codebook == fa.q_proj.codebook));
        if (qsa_fused_ok) {
            exl3_qsa_qkv_idx_proj_fused_fp16(
                fa.q_proj, fa.k_proj, fa.v_proj, has_idx ? &fa.index_qk_proj : nullptr,
                d_x_norm_, d_q_raw_, d_k_, d_v_, d_idx_qk_, M, stream);
        } else {
            exl3_gemv_forward(fa.q_proj, d_x_norm_, d_q_raw_, d_x_rot_, d_partial_, M, stream);
            exl3_gemv_forward(fa.k_proj, d_x_norm_, d_k_, d_x_rot_, d_partial_, M, stream);
            exl3_gemv_forward(fa.v_proj, d_x_norm_, d_v_, d_x_rot_, d_partial_, M, stream);
            if (has_idx) {
                exl3_gemv_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_partial_, M, stream);
            }
        }
        // Each request uses its own paged KV table, positions and indexer
        // tail. Reuse attention scratch in stream order within the graph.
        for (int i = 0; i < sequences; ++i) {
            const auto* pages = independent ? d_lane_pages_ + i * max_kv_pages_ : d_page_table_;
            const auto* meta = use_devpos ? d_step_meta_ + i : nullptr;
            auto* q = d_q_ + i * 4096;
            auto* gate = d_attn_gate_ + i * 4096;
            qsa_prep_qkv_append_fused_fp16(
                d_q_raw_ + i * 8192, d_k_ + i * 512, d_v_ + i * 512, fa.q_norm, fa.k_norm,
                d_pos_ids_ + i * 3, pages, meta, pos, rows, q, gate, k_pages, v_pages,
                cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream, cfg_.kv_int8);
            if (has_idx) {
                qsa_indexer_step_devpos(
                    d_idx_qk_ + i * 640, fa.idx_q_norm, fa.idx_k_norm, d_pos_ids_ + i * 3, pages,
                    meta, use_devpos ? 0 : pos, rows,
                    state(idx_k_tail, i), idx_k_cache, d_idx_q_scratch_,
                    d_idx_scores_, d_selected_blocks_, cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream,
                    idx_score_stride);
            }
            if (use_devpos) {
                qsa_sparse_flash_decode_int4_batch_devpos(
                    q, pages, k_pages, v_pages, d_selected_blocks_, meta, rows,
                    d_qsa_split_o_, d_qsa_split_ml_, d_attn_out_ + i * 4096,
                    cfg_.qsa, 32, stream, gate, attn_sel_stride, cfg_.kv_int8);
            } else {
                int seq_len = pos + 1;
                int max_seq = pos + M;
                int complete_groups = max_seq / cfg_.qsa.indexer_compress_ratio;
                bool has_tail = ((max_seq % cfg_.qsa.indexer_compress_ratio) != 0);
                int num_sel = std::min(complete_groups, cfg_.qsa.indexer_block_budget) + (has_tail ? 1 : 0);
                qsa_sparse_flash_decode_int4_batch(
                    d_q_, d_page_table_, k_pages, v_pages,
                    d_selected_blocks_, num_sel, seq_len, M,
                    d_qsa_split_o_, d_qsa_split_ml_, d_attn_out_,
                    cfg_.qsa, 32, stream, d_attn_gate_, attn_sel_stride, cfg_.kv_int8);
            }
        }
        exl3_gemv_forward(fa.o_proj, d_attn_out_, d_sub_out_, d_x_rot_, d_partial_, M, stream);
    }

    run_hc_mix_in(lw.mlp_hc, M, stream, /*fuse_prev_inject=*/true);
    moe_decode_exl3_batch(lw.moe, d_x_norm_, d_sub_out_, moe_scratch_, M, stream);
    if (emit_exit_inject) {
        hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, M, D, stream);
    }
}

void Qwen4DecodeEngine::linear_prefill(const Exl3LinearGpu& w, const __half* x, __half* y, int M, hipStream_t stream) {
    static const bool i8_enabled = (std::getenv("QWEN4_I8_GEMM") == nullptr) ||
                                   (std::atoi(std::getenv("QWEN4_I8_GEMM")) != 0);
    if (i8_enabled && d_i8_plane_ != nullptr && exl3_i8_supported(w, M) &&
        exl3_i8_plane_bytes(w) <= i8_plane_bytes_ &&
        static_cast<size_t>(M) * static_cast<size_t>(w.K) <= i8_q_bytes_) {
        exl3_i8_forward(w, x, y, d_x_rot_, d_y_rot_, M, d_i8_plane_, d_i8_q_, d_i8_s_, stream);
    } else {
        exl3_wmma_forward(w, x, y, d_x_rot_, d_y_rot_, M, stream);
    }
}

void Qwen4DecodeEngine::run_layer_prefill_wmma(int l, int start_pos, int M, hipStream_t stream, bool use_devpos) {
    const auto& lw = layers_[l];
    const int D = cfg_.hidden_size;
    const QsaStepMeta* meta_ptr = use_devpos ? d_step_meta_ : nullptr;

    if (l == cfg_.ple_layer_id && engram_ != nullptr && ple_.loaded) {
        if (ple_.key_proj_fp16 != nullptr) {
            dense_gemv_fp16(d_engram_vec_, ple_.key_proj_fp16,   d_ple_key_, M, D, cfg_.hc_count * D, stream);
            dense_gemv_fp16(d_engram_vec_, ple_.value_proj_fp16, d_ple_val_, M, D, D, stream);
        } else {
            linear_prefill(ple_.key_proj,   d_engram_vec_, d_ple_key_, M, stream);
            linear_prefill(ple_.value_proj, d_engram_vec_, d_ple_val_, M, stream);
        }
        ple_qwen4_fuse_fp16(
            d_streams_, d_ple_key_, d_ple_val_,
            ple_.norm_query_w, ple_.norm_key_w, ple_.norm_conv_w,
            ple_.conv1d_w, d_ple_conv_state_,
            M, cfg_.hc_count, D, cfg_.rms_eps, stream);
    }

    const bool fuse_entry_inject = (l > 0) && (l != cfg_.ple_layer_id);
    const bool emit_exit_inject  = (l == cfg_.ple_layer_id - 1) || (l == cfg_.num_layers - 1);
    {
        QProfScope p_hc("hc_attn", stream);
        run_hc_mix_in(lw.attn_hc, M, stream, fuse_entry_inject);
    }

    if (!lw.is_full_attn) {
        const auto& la = lw.linear_attn;
        {
            QProfScope p("gdn_in_proj", stream);
            linear_prefill(la.in_proj_qkv, d_x_norm_, d_qkv_, M, stream);
            linear_prefill(la.in_proj_z,   d_x_norm_, d_z_, M, stream);
        }
        {
            QProfScope p("gdn_conv_ab", stream);
            deltanet_conv1d_silu_batch(d_qkv_, la.conv1d_w, d_conv_states_[l], d_qkv_conv_, M, 8192, stream);
            deltanet_proj_ab_fp16(d_x_norm_, la.in_proj_a_w, la.in_proj_b_w,
                                  d_a_, d_b_, M, D, cfg_.deltanet.num_v_heads, stream);
        }
        {
            QProfScope p("gdn_scan", stream);
            deltanet_recurrent_decode_batch(
                d_qkv_conv_, d_z_, d_a_, d_b_, la.A_log, la.dt_bias, la.norm_w,
                d_dn_states_[l], d_dn_out_, M, cfg_.deltanet, stream,
                reinterpret_cast<float*>(d_y_rot_),
                reinterpret_cast<float*>(d_x_rot_),
                d_partial_);
        }
        {
            QProfScope p("gdn_out_proj", stream);
            linear_prefill(la.out_proj, d_dn_out_, d_sub_out_, M, stream);
        }
    } else {
        const auto& fa = lw.full_attn;
        {
            QProfScope p("attn_qkv_proj", stream);
            linear_prefill(fa.q_proj, d_x_norm_, d_q_raw_, M, stream);
            linear_prefill(fa.k_proj, d_x_norm_, d_k_, M, stream);
            linear_prefill(fa.v_proj, d_x_norm_, d_v_, M, stream);
        }
        {
            QProfScope p("attn_prep_append", stream);
            qsa_prep_qkv_append_fused_fp16(
                d_q_raw_, d_k_, d_v_, fa.q_norm, fa.k_norm, d_pos_ids_, d_page_table_,
                meta_ptr, start_pos, M, d_q_, d_attn_gate_, d_k_pages_[l], d_v_pages_[l],
                cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream, cfg_.kv_int8, d_qsa_rope_table_);
        }
        if (fa.has_indexer && d_idx_k_caches_[l] != nullptr && d_idx_k_tails_[l] != nullptr) {
            QProfScope p("attn_idx_proj", stream);
            linear_prefill(fa.index_qk_proj, d_x_norm_, d_idx_qk_, M, stream);
        }
        {
            QProfScope p("attn_core", stream);
            qsa_prefill_causal_int4_batch(
                d_q_, d_attn_gate_, d_page_table_, d_k_pages_[l], d_v_pages_[l],
                (fa.has_indexer && d_idx_k_caches_[l] != nullptr && d_idx_k_tails_[l] != nullptr),
                d_idx_qk_, fa.idx_q_norm, fa.idx_k_norm, d_pos_ids_,
                d_idx_k_tails_[l], d_idx_k_caches_[l], d_idx_q_scratch_,
                d_idx_scores_, d_selected_blocks_, start_pos, M, d_attn_out_,
                cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream, meta_ptr,
                max_compressed_blocks_, cfg_.kv_int8,
                d_kv_stage_k_, d_kv_stage_v_, d_stage_bt_, d_stage_list_, d_stage_count_,
                kv_stage_cap_blocks_, kv_stage_max_blocks_, &qsa_union_);
        }
        {
            QProfScope p("attn_o_proj", stream);
            linear_prefill(fa.o_proj, d_attn_out_, d_sub_out_, M, stream);
        }
    }
    {
        QProfScope p("hc_mlp", stream);
        run_hc_mix_in(lw.mlp_hc, M, stream, /*fuse_prev_inject=*/true);
    }
    {
        QProfScope p("moe", stream);
        moe_prefill_wmma_exl3(lw.moe, d_x_norm_, d_sub_out_, moe_prefill_scratch_, M, stream);
    }
    if (emit_exit_inject) {
        hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, M, D, stream);
    }
}

void Qwen4DecodeEngine::run_segment_0_1(int M, hipStream_t stream) {
    broadcast_streams_fp16(d_x_, d_streams_, M, cfg_.hc_count, cfg_.hidden_size, stream);
    for (int l = 0; l < cfg_.ple_layer_id; ++l) {
        if (M == 1) {
            run_layer_devpos(l, stream);
        } else {
            run_layer_batch(layers_[l], l, 0, M,
                            d_dn_states_[l], d_conv_states_[l],
                            d_k_pages_[l], d_v_pages_[l],
                            d_idx_k_caches_[l], d_idx_k_tails_[l], stream, /*use_devpos=*/true);
        }
    }
}

void Qwen4DecodeEngine::run_output_head(int M, OutputHeadMode head_mode, hipStream_t stream) {
    if (head_mode == OutputHeadMode::kNone) return;
    run_final_hc_mixer(final_hc_mixer_, M, stream);
    if (head_mode == OutputHeadMode::kArgmax) {
        exl3_gemv_argmax_forward(lm_head_, d_x_norm_, nullptr, d_x_rot_,
                                 d_argmax_vals_, d_argmax_ids_, h_pinned_out_tok_, M, stream);
        return;
    }
    exl3_gemv_forward(lm_head_, d_x_norm_, d_logits_, d_x_rot_, nullptr, M, stream);
    if (head_mode == OutputHeadMode::kSampleDev && M == 1) {
        sample_logits_devmeta_fp16(d_logits_, d_seen_mask_, cfg_.vocab_size,
                                   d_samp_meta_, h_pinned_out_tok_, stream,
                                   d_samp_stage_vals_, d_samp_stage_ids_);
    }
}

void Qwen4DecodeEngine::run_segment_2_39(int M, OutputHeadMode head_mode, hipStream_t stream, bool per_tok_qsa) {
    for (int l = cfg_.ple_layer_id; l < cfg_.num_layers; ++l) {
        if (M == 1) {
            run_layer_devpos(l, stream);
        } else {
            run_layer_batch(layers_[l], l, 0, M,
                            d_dn_states_[l], d_conv_states_[l],
                            d_k_pages_[l], d_v_pages_[l],
                            d_idx_k_caches_[l], d_idx_k_tails_[l], stream,
                            /*use_devpos=*/true, per_tok_qsa);
        }
    }
    run_output_head(M, head_mode, stream);
}

void Qwen4DecodeEngine::run_full_40_devpos(int M, OutputHeadMode head_mode, hipStream_t stream, bool per_tok_qsa) {
    broadcast_streams_fp16(d_x_, d_streams_, M, cfg_.hc_count, cfg_.hidden_size, stream);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (M == 1) {
            run_layer_devpos(l, stream);
        } else {
            run_layer_batch(layers_[l], l, 0, M,
                            d_dn_states_[l], d_conv_states_[l],
                            d_k_pages_[l], d_v_pages_[l],
                            d_idx_k_caches_[l], d_idx_k_tails_[l], stream,
                            /*use_devpos=*/true, per_tok_qsa);
        }
    }
    run_output_head(M, head_mode, stream);
}

void Qwen4DecodeEngine::mtp_combine_streams_fp16(
    const __half* d_hid_streams,
    const __half* d_embeds,
    __half* d_out_streams,
    int M,
    hipStream_t stream)
{
    const int D = cfg_.hidden_size;
    rmsnorm_centered_fp16(d_embeds, mtp_pre_fc_norm_emb_, d_x_norm_, M, D, cfg_.rms_eps, stream);
    if (mtp_fc_emb_exl3_.trellis != nullptr) {
        if (M <= kMaxDecodeM) {
            exl3_gemv_forward(mtp_fc_emb_exl3_, d_x_norm_, d_sub_out_, d_x_rot_, d_partial_, M, stream);
        } else {
            exl3_wmma_forward(mtp_fc_emb_exl3_, d_x_norm_, d_sub_out_, d_x_rot_, d_y_rot_, M, stream);
        }
    } else {
        dense_gemv_fp16(d_x_norm_, mtp_fc_emb_, d_sub_out_, M, D, D, stream);
    }
    rmsnorm_centered_grouped_fp16(d_hid_streams, mtp_pre_fc_norm_hid_, d_hc_normed_,
                                  M, cfg_.hc_count, D, cfg_.rms_eps, stream);
    if (mtp_fc_hid_exl3_.trellis != nullptr) {
        const int hid_M = M * cfg_.hc_count;
        if (hid_M <= kMaxDecodeM) {
            exl3_gemv_forward(mtp_fc_hid_exl3_, d_hc_normed_, d_out_streams, d_x_rot_, d_partial_, hid_M, stream);
        } else {
            exl3_wmma_forward(mtp_fc_hid_exl3_, d_hc_normed_, d_out_streams, d_x_rot_, d_y_rot_, hid_M, stream);
        }
    } else {
        dense_gemv_fp16(d_hc_normed_, mtp_fc_hid_, d_out_streams, M * cfg_.hc_count, D, D, stream);
    }
    mtp_add_broadcast_streams_fp16(d_out_streams, d_sub_out_, M, cfg_.hc_count, D, stream);
}

void Qwen4DecodeEngine::mtp_kv_only_kernels(
    const __half* d_hid_src,
    const __half* d_emb_src,
    int mtp_M,
    hipStream_t stream)
{
    const auto& fa = mtp_layer_.full_attn;
    mtp_combine_streams_fp16(d_hid_src, d_emb_src, d_streams_, mtp_M, stream);
    run_hc_mix_in(mtp_layer_.attn_hc, mtp_M, stream);
    if (mtp_M <= kMaxDecodeM) {
        exl3_gemv_forward(fa.k_proj, d_x_norm_, d_k_, d_x_rot_, d_partial_, mtp_M, stream);
        exl3_gemv_forward(fa.v_proj, d_x_norm_, d_v_, d_x_rot_, d_partial_, mtp_M, stream);
        if (fa.has_indexer && d_mtp_idx_k_cache_ && d_mtp_idx_k_tail_) {
            exl3_gemv_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_partial_, mtp_M, stream);
        }
    } else {
        exl3_wmma_forward(fa.k_proj, d_x_norm_, d_k_, d_x_rot_, d_y_rot_, mtp_M, stream);
        exl3_wmma_forward(fa.v_proj, d_x_norm_, d_v_, d_x_rot_, d_y_rot_, mtp_M, stream);
        if (fa.has_indexer && d_mtp_idx_k_cache_ && d_mtp_idx_k_tail_) {
            exl3_wmma_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_y_rot_, mtp_M, stream);
        }
    }
    qsa_prep_qkv_append_fused_fp16(
        d_q_raw_, d_k_, d_v_, fa.q_norm, fa.k_norm, d_mtp_pos_ids_, d_page_table_,
        d_mtp_step_meta_, 0, mtp_M, d_q_, d_attn_gate_, d_mtp_k_pages_, d_mtp_v_pages_,
        cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream, cfg_.kv_int8);
    if (fa.has_indexer && d_mtp_idx_k_cache_ && d_mtp_idx_k_tail_) {
        qsa_indexer_update_k_only(
            d_idx_qk_, fa.idx_k_norm, d_mtp_pos_ids_, d_page_table_,
            d_mtp_step_meta_, 0, mtp_M, d_mtp_idx_k_tail_, d_mtp_idx_k_cache_,
            cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream);
    }
}

void Qwen4DecodeEngine::mtp_kv_only_forward(
    const __half* d_hid_src,
    const __half* d_emb_src,
    int mtp_start_pos,
    int mtp_M,
    int slot,
    hipStream_t stream)
{
    if (mtp_M <= 0 || !has_mtp_layer_ || !has_mtp_fc_) return;
    stage_mtp_meta_and_pos(mtp_start_pos, mtp_M, mtp_rope_shift_, stream, slot);
    if (mtp_M >= 1 && mtp_M <= 3 && d_hid_src == d_streams_ &&
        d_emb_src == (d_x_ + cfg_.hidden_size) && persistent_graphs_captured_) {
        graph_mtp_kv_sync_m_[mtp_M].launch(stream);
    } else {
        mtp_kv_only_kernels(d_hid_src, d_emb_src, mtp_M, stream);
    }
}

void Qwen4DecodeEngine::mtp_sync_after_main(
    int main_start_pos, int M, hipStream_t stream, int slot)
{
    if (!has_mtp_layer_ || !has_mtp_fc_ || M <= 0) return;
    const size_t row_bytes = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size * sizeof(__half);
    if (main_start_pos == 0) {
        HIP_CHECK(hipMemcpyAsync(
            d_last_hidden_streams_,
            reinterpret_cast<const uint8_t*>(d_streams_) + static_cast<size_t>(M - 1) * row_bytes,
            row_bytes, hipMemcpyDeviceToDevice, stream));
        if (M > 1) {
            mtp_kv_only_forward(d_streams_, d_x_ + cfg_.hidden_size, 0, M - 1, slot, stream);
        }
    } else {
        HIP_CHECK(hipMemcpyAsync(
            d_hc_mix_logits_, d_last_hidden_streams_,
            row_bytes, hipMemcpyDeviceToDevice, stream));
        if (M > 1) {
            HIP_CHECK(hipMemcpyAsync(
                reinterpret_cast<uint8_t*>(d_hc_mix_logits_) + row_bytes,
                d_streams_,
                static_cast<size_t>(M - 1) * row_bytes,
                hipMemcpyDeviceToDevice, stream));
        }
        HIP_CHECK(hipMemcpyAsync(
            d_last_hidden_streams_,
            reinterpret_cast<const uint8_t*>(d_streams_) + static_cast<size_t>(M - 1) * row_bytes,
            row_bytes, hipMemcpyDeviceToDevice, stream));
        mtp_kv_only_forward(d_hc_mix_logits_, d_x_, main_start_pos - 1, M, slot, stream);
    }
}

void Qwen4DecodeEngine::project_mtp_head(int32_t* greedy_token, hipStream_t stream) {
    if (mtp_shortlist_.signs) {
        mtp_shortlist_.project(lm_head_, d_x_norm_, d_logits_, stream);
        if (greedy_token) {
            argmax_fp16(d_logits_, cfg_.vocab_size, greedy_token, d_argmax_vals_, d_argmax_ids_, stream);
        }
    } else if (greedy_token) {
        exl3_gemv_argmax_forward(lm_head_, d_x_norm_, nullptr, d_x_rot_,
                                 d_argmax_vals_, d_argmax_ids_, greedy_token, 1, stream);
    } else {
        exl3_gemv_forward(lm_head_, d_x_norm_, d_logits_, d_x_rot_, nullptr, 1, stream);
    }
}

void Qwen4DecodeEngine::run_mtp_draft_devpos(
    const __half* d_hid_src, int cand_offset,
    SpecDraftDist* d_out_draft, int32_t* d_out_tok, hipStream_t stream,
    bool greedy_only)
{
    const FinalHyperConnMixerGpu& mixer = has_mtp_hc_mixer_ ? mtp_hc_mixer_ : final_hc_mixer_;
    mtp_combine_streams_fp16(d_hid_src, d_x_, d_streams_, 1, stream);
    run_layer_batch(mtp_layer_, -1, 0, 1, nullptr, nullptr,
                    d_mtp_k_pages_, d_mtp_v_pages_,
                    d_mtp_idx_k_cache_, d_mtp_idx_k_tail_, stream, /*use_devpos=*/true);
    run_final_hc_mixer(mixer, 1, stream);
    project_mtp_head(greedy_only ? d_out_tok : nullptr, stream);
    if (!greedy_only) {
        sample_and_export_draft_dist_fp16(
            d_logits_, d_seen_mask_, cfg_.vocab_size,
            d_samp_meta_, cand_offset, d_out_draft, d_out_tok, stream,
            d_samp_stage_vals_, d_samp_stage_ids_,
            mtp_shortlist_.scratch ? mtp_shortlist_.scratch->selected : nullptr,
            mtp_shortlist_.blocks);
    }
}

void Qwen4DecodeEngine::ensure_persistent_graphs_captured() {
    if (persistent_graphs_captured_) return;
    // Decoupled body & head HIP Graphs:
    //   - 40-layer body graphs (kNone) captured once per M=1..4 without duplicating across 4 head modes
    //   - Tiny 6-node output head graphs captured per M=1..4 (argmax / logits) and M=1 (devmeta sample)
    for (int m = 1; m <= kMaxDecodeM; ++m) {
        graph_full_nohead_m_[m].capture(compute_stream_, [&](hipStream_t s) {
            run_full_40_devpos(m, OutputHeadMode::kNone, s);
        });
        ++hip_graph_captures_;
        if (engram_ != nullptr) {
            graph_seg0_m_[m].capture(compute_stream_, [&](hipStream_t s) {
                run_segment_0_1(m, s);
            });
            graph_seg1_nohead_m_[m].capture(compute_stream_, [&](hipStream_t s) {
                run_segment_2_39(m, OutputHeadMode::kNone, s);
            });
            hip_graph_captures_ += 2;
        }
        graph_head_argmax_m_[m].capture(compute_stream_, [&](hipStream_t s) {
            run_output_head(m, OutputHeadMode::kArgmax, s);
        });
        graph_head_logits_m_[m].capture(compute_stream_, [&](hipStream_t s) {
            run_output_head(m, OutputHeadMode::kLogitsOnly, s);
        });
        hip_graph_captures_ += 2;
    }
    graph_head_samp_m1_.capture(compute_stream_, [&](hipStream_t s) {
        run_output_head(1, OutputHeadMode::kSampleDev, s);
    });
    ++hip_graph_captures_;
    if (has_mtp_layer_ && has_mtp_fc_) {
        graph_mtp_draft_devpos_[0].capture(compute_stream_, [&](hipStream_t s) {
            run_mtp_draft_devpos(d_last_hidden_streams_, 1, d_draft_dists_ + 0, h_pinned_out_tok_, s);
        });
        graph_mtp_draft_devpos_[1].capture(compute_stream_, [&](hipStream_t s) {
            run_mtp_draft_devpos(d_mtp_chain_hid_, 2, d_draft_dists_ + 1, h_pinned_out_tok_, s);
        });
        for (int km = 1; km <= 3; ++km) {
            graph_mtp_kv_sync_m_[km].capture(compute_stream_, [&](hipStream_t s) {
                mtp_kv_only_kernels(d_streams_, d_x_ + cfg_.hidden_size, km, s);
            });
        }
        hip_graph_captures_ += 5;
        if (d_mapped_embed_bf16_ != nullptr && d_mtp_draft_toks_ != nullptr) {
            const size_t hid_bytes = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size * sizeof(__half);
            for (int K_cap = 1; K_cap <= 3; ++K_cap) {
                auto capture_mtp_chain = [&](HipGraphRunner& runner, bool greedy_only) {
                    runner.capture(compute_stream_, [&](hipStream_t s) {
                        run_mtp_draft_devpos(d_last_hidden_streams_, 1, d_draft_dists_ + 0, d_mtp_draft_toks_ + 0, s, greedy_only);
                        if (K_cap >= 2) {
                            HIP_CHECK(hipMemcpyAsync(d_mtp_tail_after_d0_, d_mtp_idx_k_tail_,
                                                     sizeof(QsaIndexerTailState), hipMemcpyDeviceToDevice, s));
                            HIP_CHECK(hipMemcpyAsync(d_mtp_chain_hid_, d_streams_, hid_bytes, hipMemcpyDeviceToDevice, s));
                            mtp_chain_prep_next_step_gpu(
                                d_step_meta_, d_pos_ids_, d_samp_meta_, d_mtp_draft_toks_ + 0,
                                1, cfg_.qsa.indexer_block_budget, s);
                            embed_gather_bf16_to_fp16_gpu(
                                d_mapped_embed_bf16_, d_mtp_draft_toks_ + 0, cfg_.vocab_size, cfg_.hidden_size, d_x_, s);
                            run_mtp_draft_devpos(d_mtp_chain_hid_, 2, d_draft_dists_ + 1, d_mtp_draft_toks_ + 1, s, greedy_only);
                        }
                        if (K_cap >= 3) {
                            HIP_CHECK(hipMemcpyAsync(d_mtp_chain_hid_, d_streams_, hid_bytes, hipMemcpyDeviceToDevice, s));
                            mtp_chain_prep_next_step_gpu(
                                d_step_meta_, d_pos_ids_, d_samp_meta_, d_mtp_draft_toks_ + 1,
                                2, cfg_.qsa.indexer_block_budget, s);
                            embed_gather_bf16_to_fp16_gpu(
                                d_mapped_embed_bf16_, d_mtp_draft_toks_ + 1, cfg_.vocab_size, cfg_.hidden_size, d_x_, s);
                            run_mtp_draft_devpos(d_mtp_chain_hid_, 3, d_draft_dists_ + 2, d_mtp_draft_toks_ + 2, s, greedy_only);
                        }
                        HIP_CHECK(hipMemcpyAsync(h_pinned_out_tok_, d_mtp_draft_toks_,
                                                 static_cast<size_t>(K_cap) * sizeof(int32_t),
                                                 hipMemcpyDeviceToHost, s));
                    });
                    ++hip_graph_captures_;
                };
                capture_mtp_chain(graph_mtp_chain_[K_cap], false);
                capture_mtp_chain(graph_mtp_chain_greedy_[K_cap], true);
            }
        }
    }
    persistent_graphs_captured_ = true;
}

void Qwen4DecodeEngine::exec_decode_batch_devpos(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int start_pos, int M, OutputHeadMode head_mode, bool use_hip_graph)
{
    if (engram_ != nullptr) {
        wait_engram_consumed();
    }
    const bool need_sparse_qsa = (M > 1) && (((start_pos + M) >> 2) > cfg_.qsa.indexer_block_budget);
    if (use_hip_graph) {
        ensure_persistent_graphs_captured();
        if (need_sparse_qsa && !sparse_graphs_captured_[M]) {
            HIP_CHECK(hipStreamSynchronize(compute_stream_));
            graph_full_sparse_nohead_m_[M].capture(compute_stream_, [&](hipStream_t s) {
                run_full_40_devpos(M, OutputHeadMode::kNone, s, /*per_tok_qsa=*/true);
            });
            ++hip_graph_captures_;
            if (engram_ != nullptr) {
                graph_seg1_sparse_nohead_m_[M].capture(compute_stream_, [&](hipStream_t s) {
                    run_segment_2_39(M, OutputHeadMode::kNone, s, /*per_tok_qsa=*/true);
                });
                ++hip_graph_captures_;
            }
            sparse_graphs_captured_[M] = true;
        }
    }

    const bool inline_engram = (engram_ == nullptr) ||
        engram_->try_stage_cached_batch(tok_m2, tok_m1, tok_cur, M, d_engram_vec_, compute_stream_);

    if (!inline_engram) {
        engram_->prefetch_batch_async(tok_m2, tok_m1, tok_cur, M,
                                      d_engram_vec_, dma_stream_, engram_ready_ev_);
    }

    stage_step_meta_and_pos(start_pos, M, compute_stream_, 0);
    HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_[0],
                             static_cast<size_t>(M) * cfg_.hidden_size * sizeof(__half),
                             hipMemcpyHostToDevice, compute_stream_));
    if (embed_copy_done_ev_[0]) {
        HIP_CHECK(hipEventRecord(embed_copy_done_ev_[0], compute_stream_));
        embed_copy_pending_[0] = true;
    }

    if (use_hip_graph) {
        if (inline_engram) {
            (need_sparse_qsa ? graph_full_sparse_nohead_m_[M] : graph_full_nohead_m_[M]).launch(compute_stream_);
        } else {
            graph_seg0_m_[M].launch(compute_stream_);
            engram_->wait_prefetch_submitted();
            HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
            (need_sparse_qsa ? graph_seg1_sparse_nohead_m_[M] : graph_seg1_nohead_m_[M]).launch(compute_stream_);
        }
        if (head_mode == OutputHeadMode::kSampleDev && M == 1) {
            graph_head_samp_m1_.launch(compute_stream_);
        } else if (head_mode == OutputHeadMode::kLogitsOnly) {
            graph_head_logits_m_[M].launch(compute_stream_);
        } else if (head_mode == OutputHeadMode::kArgmax) {
            graph_head_argmax_m_[M].launch(compute_stream_);
        }
    } else {
        if (inline_engram) {
            run_full_40_devpos(M, head_mode, compute_stream_, need_sparse_qsa);
        } else {
            run_segment_0_1(M, compute_stream_);
            engram_->wait_prefetch_submitted();
            HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
            run_segment_2_39(M, head_mode, compute_stream_, need_sparse_qsa);
        }
    }
}

int32_t Qwen4DecodeEngine::decode_step(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur, int pos,
    bool use_hip_graph, const SamplingParams* sampling, uint64_t step_rng_salt,
    int32_t suppress_tok_id)
{
    const bool need_sampler = (sampling != nullptr) &&
                              ((sampling->temperature > 0.0f) ||
                               (sampling->presence_penalty != 0.0f) ||
                               (sampling->repetition_penalty != 1.0f));
    if (need_sampler || suppress_tok_id >= 0) {
        stage_sampling_meta(sampling, step_rng_salt, suppress_tok_id, 0, nullptr, compute_stream_);
        exec_decode_batch_devpos(&tok_m2, &tok_m1, &tok_cur, pos, 1,
                                 OutputHeadMode::kSampleDev, use_hip_graph);
    } else {
        exec_decode_batch_devpos(&tok_m2, &tok_m1, &tok_cur, pos, 1,
                                 OutputHeadMode::kArgmax, use_hip_graph);
    }

    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    return *h_pinned_out_tok_;
}

void Qwen4DecodeEngine::prefill_token_nohead(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur, int pos, bool use_hip_graph)
{
    exec_decode_batch_devpos(&tok_m2, &tok_m1, &tok_cur, pos, 1, OutputHeadMode::kNone, use_hip_graph);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
}

void Qwen4DecodeEngine::prefill_chunk_m4(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int start_pos, bool use_hip_graph)
{
    exec_decode_batch_devpos(tok_m2, tok_m1, tok_cur, start_pos, 4, OutputHeadMode::kNone, use_hip_graph);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
}

int32_t Qwen4DecodeEngine::sample_from_stream_row(
    int row_idx,
    const SamplingParams* sampling,
    uint64_t step_rng_salt,
    int32_t suppress_tok_id,
    bool use_last_hidden)
{
    const int D = cfg_.hidden_size;
    const int hc_dim = cfg_.hc_count * D;
    const __half* row_streams = use_last_hidden
        ? d_last_hidden_streams_
        : (d_streams_ + static_cast<size_t>(row_idx) * hc_dim);

    rmsnorm_centered_grouped_fp16(row_streams, final_hc_mixer_.hc_norm, d_hc_normed_,
                                  1, cfg_.hc_count, D, cfg_.rms_eps, compute_stream_);
    dense_gemv_fp16(d_hc_normed_, final_hc_mixer_.input_mix_down, d_hc_mid_, 1, hc_dim, 256, compute_stream_);
    silu_scale_inplace_fp16(d_hc_mid_, 256, 1.0f / static_cast<float>(cfg_.hc_count), compute_stream_);
    dense_gemv_fp16(d_hc_mid_, final_hc_mixer_.input_mix_up, d_hc_mix_logits_, 1, 256, hc_dim, compute_stream_);
    hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, 1, D, compute_stream_);
    const bool need_sampler = (sampling != nullptr) &&
                              ((sampling->temperature > 0.0f) ||
                               (sampling->presence_penalty != 0.0f) ||
                               (sampling->repetition_penalty != 1.0f));
    if (!need_sampler && suppress_tok_id < 0) {
        exl3_gemv_argmax_forward(lm_head_, d_x_norm_, nullptr, d_x_rot_,
                                 d_argmax_vals_, d_argmax_ids_, h_pinned_out_tok_, 1, compute_stream_);
    } else {
        stage_sampling_meta(sampling, step_rng_salt, suppress_tok_id, 0, nullptr, compute_stream_);
        exl3_gemv_forward(lm_head_, d_x_norm_, d_logits_, d_x_rot_, nullptr, 1, compute_stream_);
        sample_logits_devmeta_fp16(d_logits_, d_seen_mask_, cfg_.vocab_size,
                                   d_samp_meta_, h_pinned_out_tok_, compute_stream_,
                                   d_samp_stage_vals_, d_samp_stage_ids_);
    }

    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    return *h_pinned_out_tok_;
}

void Qwen4DecodeEngine::prefill_chunk_wmma(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int start_pos, int M, bool use_hip_graph, int slot)
{
    if (M <= 0) return;
    const auto chunk_t0 = std::chrono::steady_clock::now();
    static const bool chunk_time = std::getenv("QWEN4_CHUNK_TIME") != nullptr;

    int bucket = -1;
    if (use_hip_graph) {
        for (int b = 0; b < kNumPrefillBuckets; ++b) {
            if (M == kPrefillBuckets[b]) bucket = b;
        }
    }

    if (engram_ != nullptr) {
        wait_engram_consumed();
    }
    const bool can_inline_check = (engram_ == nullptr);
    const bool inline_engram = can_inline_check ||
        engram_->try_stage_cached_batch(tok_m2, tok_m1, tok_cur, M, d_engram_vec_, compute_stream_);

    // Lazily capture ONLY the needed branch's 40-layer WMMA prefill graph BEFORE queueing async stream work
    if (inline_engram && bucket >= 0 && !prefill_graph_full_captured_[bucket]) {
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
        graph_prefill_full_[bucket].capture(compute_stream_, [&](hipStream_t s) {
            broadcast_streams_fp16(d_x_, d_streams_, M, cfg_.hc_count, cfg_.hidden_size, s);
            for (int l = 0; l < cfg_.num_layers; ++l) {
                run_layer_prefill_wmma(l, 0, M, s, /*use_devpos=*/true);
            }
        });
        prefill_graph_full_captured_[bucket] = true;
        ++hip_graph_captures_;
    }

    if (!inline_engram && bucket >= 0 && !prefill_graph_split_captured_[bucket]) {
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
        graph_prefill_seg0_[bucket].capture(compute_stream_, [&](hipStream_t s) {
            broadcast_streams_fp16(d_x_, d_streams_, M, cfg_.hc_count, cfg_.hidden_size, s);
            for (int l = 0; l < cfg_.ple_layer_id; ++l) {
                run_layer_prefill_wmma(l, 0, M, s, /*use_devpos=*/true);
            }
        });
        graph_prefill_seg1_[bucket].capture(compute_stream_, [&](hipStream_t s) {
            for (int l = cfg_.ple_layer_id; l < cfg_.num_layers; ++l) {
                run_layer_prefill_wmma(l, 0, M, s, /*use_devpos=*/true);
            }
        });
        prefill_graph_split_captured_[bucket] = true;
        hip_graph_captures_ += 2;
    }

    if (!inline_engram) {
        engram_->prefetch_batch_async(tok_m2, tok_m1, tok_cur, M,
                                      d_engram_vec_, dma_stream_, engram_ready_ev_);
    }

    stage_step_meta_and_pos(start_pos, M, compute_stream_, slot);
    HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_[slot],
                             static_cast<size_t>(M) * cfg_.hidden_size * sizeof(__half),
                             hipMemcpyHostToDevice, compute_stream_));
    if (embed_copy_done_ev_[slot]) {
        HIP_CHECK(hipEventRecord(embed_copy_done_ev_[slot], compute_stream_));
        embed_copy_pending_[slot] = true;
    }

    if (bucket >= 0) {
        if (inline_engram) {
            graph_prefill_full_[bucket].launch(compute_stream_);
        } else {
            graph_prefill_seg0_[bucket].launch(compute_stream_);
            engram_->wait_prefetch_submitted();
            HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
            graph_prefill_seg1_[bucket].launch(compute_stream_);
        }
    } else {
        broadcast_streams_fp16(d_x_, d_streams_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
        for (int l = 0; l < cfg_.ple_layer_id; ++l) {
            run_layer_prefill_wmma(l, start_pos, M, compute_stream_, /*use_devpos=*/false);
        }
        if (!inline_engram) {
            engram_->wait_prefetch_submitted();
            HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
        }
        for (int l = cfg_.ple_layer_id; l < cfg_.num_layers; ++l) {
            run_layer_prefill_wmma(l, start_pos, M, compute_stream_, /*use_devpos=*/false);
        }
    }
    if (engram_ != nullptr && engram_consumed_ev_ != nullptr) {
        HIP_CHECK(hipEventRecord(engram_consumed_ev_, compute_stream_));
        engram_consumed_pending_ = true;
    }
    if (chunk_time) {
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - chunk_t0).count();
        std::printf("[CHUNK] M=%d start=%d graph=%d: %.1f ms\n", M, start_pos, (int)(bucket >= 0), ms);
        std::fflush(stdout);
    }
    if (std::getenv("QWEN4_UNION_STATS") != nullptr && qsa_union_.counts != nullptr) {
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
        const int nt = (M + 15) / 16;
        std::vector<int32_t> hc(nt);
        HIP_CHECK(hipMemcpy(hc.data(), qsa_union_.counts, nt * sizeof(int32_t), hipMemcpyDeviceToHost));
        int u_min = 1 << 30, u_max = 0, u_sum = 0, n_union = 0, n_fallback = 0;
        for (int i = 0; i < nt; ++i) {
            if (hc[i] > 0) { u_min = std::min(u_min, hc[i]); u_max = std::max(u_max, hc[i]); u_sum += hc[i]; ++n_union; }
            else if (hc[i] == -1) ++n_fallback;
        }
        std::printf("[QSA-UNION] M=%d start=%d tiles=%d union=%d fallback=%d U avg=%.0f min=%d max=%d\n",
                    M, start_pos, nt, n_union, n_fallback,
                    n_union ? (double)u_sum / n_union : 0.0, n_union ? u_min : 0, u_max);
        std::fflush(stdout);
    }
    qprof_dump_and_clear("prefill_chunk");
}

namespace {
inline uint64_t prefill_now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
// Clears the engine-wide "prefill in progress" flag on every exit path.
struct PrefillLiveGuard {
    std::atomic<int>& flag;
    explicit PrefillLiveGuard(std::atomic<int>& f) : flag(f) {
        flag.store(1, std::memory_order_release);
    }
    ~PrefillLiveGuard() { flag.store(0, std::memory_order_release); }
};
}  // namespace

Qwen4DecodeEngine::PrefillLiveInfo Qwen4DecodeEngine::prefill_live_info() const {
    PrefillLiveInfo info;
    info.active = prefill_live_active_.load(std::memory_order_acquire) != 0;
    info.total_tokens = prefill_live_total_.load(std::memory_order_relaxed);
    info.done_tokens = prefill_live_done_.load(std::memory_order_relaxed);
    const uint64_t start_ns = prefill_live_start_ns_.load(std::memory_order_relaxed);
    if (info.active && start_ns != 0) {
        const uint64_t now_ns = prefill_now_ns();
        if (now_ns > start_ns) info.elapsed_ms = static_cast<double>(now_ns - start_ns) / 1e6;
    }
    return info;
}

GenerateResult Qwen4DecodeEngine::generate_with_stats(
    const std::vector<int32_t>& prompt_ids,
    const GenerateOptions& opts,
    const std::function<void(int32_t)>& on_token)
{
    return generate_impl(prompt_ids, opts, on_token, nullptr);
}

GenerateResult Qwen4DecodeEngine::generate_impl(
    const std::vector<int32_t>& prompt_ids,
    const GenerateOptions& opts,
    const std::function<void(int32_t)>& on_token,
    BatchLane* lane)
{
    GenerateResult res;
    if (prompt_ids.empty()) return res;
    res.prompt_tokens = prompt_ids.size();
    if (opts.should_abort && opts.should_abort()) return res;
    qprof_set_enabled(std::getenv("QWEN4_QPROF") != nullptr);
    // New request: clear the previous prefill result until this one finishes.
    last_prefill_tokens_.store(0, std::memory_order_relaxed);
    last_prefill_ms_.store(0.0, std::memory_order_relaxed);

    auto t_start = std::chrono::steady_clock::now();

    const bool use_pen = (opts.sampling.presence_penalty != 0.0f) ||
                         (opts.sampling.repetition_penalty != 1.0f);
    const bool is_deterministic = (opts.sampling.temperature <= 0.0f) && !use_pen;
    const SamplingParams* samp_ptr = (!is_deterministic) ? &opts.sampling : nullptr;
    uint64_t rng_step = 0;

    if (opts.use_hip_graph) {
        ensure_persistent_graphs_captured();
    }

    // Build prefix-cache key sequence: replace visual token positions with unique negative sentinel keys
    // derived from each VisualEmbedSpan's content_hash so different images never falsely share KV/DeltaNet
    // prefix cache entries, while keeping real prompt_ids (248056) for PLE/Engram and embeddings!
    std::vector<int32_t> cache_prompt_buf;
    std::vector<uint64_t> span_eff_hashes;
    const std::vector<int32_t>* cache_prompt_ptr = &prompt_ids;
    if (!opts.visual_spans.empty()) {
        cache_prompt_buf = prompt_ids;
        span_eff_hashes.resize(opts.visual_spans.size());
        for (size_t s = 0; s < opts.visual_spans.size(); ++s) {
            const auto& sp = opts.visual_spans[s];
            const uint64_t eh = effective_span_hash(sp);
            span_eff_hashes[s] = eh;
            const size_t n_toks = sp.num_tokens();
            const size_t end_pos = std::min(prompt_ids.size(), sp.start_pos + n_toks);
            for (size_t k = sp.start_pos; k < end_pos; ++k) {
                cache_prompt_buf[k] = make_visual_cache_key_tok(eh, sp, k - sp.start_pos);
            }
        }
        cache_prompt_ptr = &cache_prompt_buf;
    }

    const bool use_pc = opts.use_prefix_cache && prefix_cache_.is_enabled();
    const size_t reserved = static_cast<size_t>(std::max(0, opts.max_new_tokens)) + kMaxDecodeM;
    const size_t context = lane ? lane->context_limit : static_cast<size_t>(cfg_.max_seq_len);
    if (reserved > context || prompt_ids.size() > context - reserved) {
        throw std::runtime_error("generate_with_stats: sequence length exceeds max_seq_len");
    }
    ReconciledPrompt reconciled;
    if (use_pc) {
        reconciled = prefix_cache_.reconcile_thinking_effort(*cache_prompt_ptr);
        // Replaying a prior turn's hidden effort directive can increase the
        // physical prefix. A valid client request takes precedence over reuse.
        if (reconciled.effective_ids.size() > context - reserved) {
            reconciled = {};
            reconciled.effective_ids = *cache_prompt_ptr;
        }
    } else {
        reconciled.effective_ids = *cache_prompt_ptr;
    }

    const std::vector<int32_t>& cache_exec_ids = reconciled.effective_ids;
    res.effort_spliced = reconciled.effort_spliced;

    // Reconstruct real token sequence exec_ids (with 248056 at visual positions) and locate spans
    std::vector<int32_t> real_exec_buf;
    const std::vector<int32_t>* exec_ptr = nullptr;
    if (!reconciled.effort_spliced) {
        exec_ptr = &prompt_ids;
    } else {
        real_exec_buf = cache_exec_ids;
        for (int32_t& tid : real_exec_buf) {
            if (tid < 0) tid = kImagePadTokenId;
        }
        exec_ptr = &real_exec_buf;
    }
    const std::vector<int32_t>& exec_ids = *exec_ptr;

    std::vector<size_t> exec_span_starts(opts.visual_spans.size(), 0);
    if (!opts.visual_spans.empty()) {
        if (!reconciled.effort_spliced) {
            for (size_t s = 0; s < opts.visual_spans.size(); ++s) {
                exec_span_starts[s] = opts.visual_spans[s].start_pos;
            }
        } else {
            size_t search_from = 0;
            for (size_t s = 0; s < opts.visual_spans.size(); ++s) {
                const auto& sp = opts.visual_spans[s];
                const size_t n_toks = sp.num_tokens();
                exec_span_starts[s] = sp.start_pos;
                if (n_toks > 0) {
                    const int32_t first_key = make_visual_cache_key_tok(span_eff_hashes[s], sp, 0);
                    for (size_t p = search_from; p < cache_exec_ids.size(); ++p) {
                        if (cache_exec_ids[p] == first_key) {
                            exec_span_starts[s] = p;
                            search_from = p + n_toks;
                            break;
                        }
                    }
                }
            }
        }
        compute_mrope_positions(exec_ids, opts.visual_spans,
                                active_pos_ids_3d_, active_rope_delta_, &exec_span_starts);
    } else {
        active_pos_ids_3d_.clear();
        active_rope_delta_ = 0;
    }

    const int max_total_tokens = static_cast<int>(exec_ids.size() + reserved);
    if (lane) page_table_is_identity_ = false;

    // Step-0 </think> suppression guard ONLY when splicing onto a raw "off"-rooted cache entry
    const int32_t step0_suppress_tok =
        (reconciled.effort_spliced && reconciled.root_was_off && reconciled.target_effort_code > 0)
            ? 248069  // </think>
            : -1;

    PrefixMatchResult match;
    size_t start_pos = 0;

    if (use_pc) {
        page_table_is_identity_ = false;
        match = prefix_cache_.lookup(cache_exec_ids,
                                     /*allow_exact_match=*/(is_deterministic && step0_suppress_tok < 0),
                                     /*allow_continuation_replay=*/(is_deterministic && step0_suppress_tok < 0));
        if (reconciled.effort_spliced) {
            match.effort_spliced = true;
            match.logical_cached_tokens = reconciled.logical_cached_tokens;
        }
        // Check if deterministic continuation replay covers 100% of requested generation!
        if (is_deterministic && step0_suppress_tok < 0 && !match.replay_tokens.empty() &&
            (match.replay_complete ||
             static_cast<int>(match.replay_tokens.size()) >= opts.max_new_tokens))
        {
            match.replay_complete = true;
            prefix_cache_.restore(match, prompt_ids.size(), d_recurrent_slab_, d_page_table_, compute_stream_);
            res.cached_tokens = prompt_ids.size();
            res.prefilled_tokens = 0;
            res.cache_tier = match.tier;
            res.continuation_replayed = true;

            auto t_first = std::chrono::steady_clock::now();
            res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();

            const size_t emit_n = std::min(match.replay_tokens.size(),
                                           static_cast<size_t>(std::max(0, opts.max_new_tokens)));
            res.tokens.reserve(emit_n);
            for (size_t k = 0; k < emit_n; ++k) {
                if (opts.should_abort && opts.should_abort()) break;
                int32_t tok = match.replay_tokens[k];
                if (tok == opts.eos_id || tok == opts.im_end_id) break;
                res.tokens.push_back(tok);
                if (on_token) on_token(tok);
            }
            auto t_done = std::chrono::steady_clock::now();
            res.decode_ms = std::chrono::duration<double, std::milli>(t_done - t_first).count();
            res.total_ms  = std::chrono::duration<double, std::milli>(t_done - t_start).count();
            return res;
        }

        match.replay_complete = false;
        prefix_cache_.restore(match, prompt_ids.size(), d_recurrent_slab_, d_page_table_, compute_stream_);
        start_pos = match.matched_tokens;
        res.cached_tokens = reconciled.effort_spliced
            ? std::min(prompt_ids.size(), reconciled.logical_cached_tokens)
            : std::min(prompt_ids.size(), start_pos);
        res.cache_tier = match.tier;
    } else {
        // Bypass lookup and saves, but keep using the allocator while saved
        // pages exist. Identity-mapped writes would silently corrupt them.
        prefix_cache_.wait_pending_snapshot_dma();
        prefix_cache_.invalidate_live_state();
        HIP_CHECK(hipMemsetAsync(d_recurrent_slab_, 0, recurrent_slab_bytes_, compute_stream_));
    }

    // Tool calls often set a large output cap but stop after a few tokens.
    // Allocate the prompt first, then grow by four pages at a time instead
    // of evicting unrelated snapshots for the entire unused output budget.
    const int page_size = cfg_.qsa.page_tokens;
    int covered = max_total_tokens;
    if (!page_table_is_identity_) {
        const int pages = (static_cast<int>(exec_ids.size()) + page_size - 1) / page_size;
        prefix_cache_.ensure_active_pages(pages, d_page_table_, compute_stream_);
        covered = pages * page_size;
    }
    auto ensure_decode_room = [&](int next_pos) {
        if (next_pos + kMaxDecodeM <= covered) return;
        const int end = std::min(max_total_tokens, next_pos + 4 * page_size);
        const int pages = (end + page_size - 1) / page_size;
        prefix_cache_.ensure_active_pages(pages, d_page_table_, compute_stream_);
        covered = pages * page_size;
    };

    if (use_pen && d_seen_mask_ != nullptr) {
        HIP_CHECK(hipMemsetAsync(d_seen_mask_, 0, cfg_.vocab_size, compute_stream_));
    }

    int pos = static_cast<int>(start_pos);
    int32_t next_tok = 0;
    std::chrono::steady_clock::time_point t_prefill_start{};
    bool did_prefill = false;

    if (start_pos == exec_ids.size() && match.has_next_tok && is_deterministic && step0_suppress_tok < 0) {
        // 100% exact prompt cache hit — ZERO prefill tokens needed!
        next_tok = match.next_tok;
        res.prefilled_tokens = 0;
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
    } else {
        t_prefill_start = std::chrono::steady_clock::now();
        did_prefill = true;
        prefill_live_total_.store(
            exec_ids.size() > start_pos ? static_cast<uint64_t>(exec_ids.size() - start_pos) : 0,
            std::memory_order_relaxed);
        prefill_live_done_.store(0, std::memory_order_relaxed);
        prefill_live_start_ns_.store(prefill_now_ns(), std::memory_order_release);
        PrefillLiveGuard prefill_live_guard(prefill_live_active_);
        auto publish_prefill_done = [&](size_t done_pos) {
            prefill_live_done_.store(
                done_pos > start_pos ? static_cast<uint64_t>(done_pos - start_pos) : 0,
                std::memory_order_relaxed);
        };
        // Build sorted checkpoint schedule strictly in (start_pos, exec_ids.size())
        struct CpItem {
            size_t pos;
            bool is_priority;
        };
        std::vector<CpItem> cps;
        const bool prompt_has_think_tail =
            !exec_ids.empty() && (exec_ids.back() == 248068 || exec_ids.back() == 248069);
        if (use_pc && prefix_cache_.config().max_snapshots > 0) {
            auto is_standalone_effort_boundary = [&](size_t cp) -> bool {
                // Standalone "<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>[\n]" is 13..15 tokens
                const size_t scan_lo = (cp > 16) ? (cp - 16) : 0;
                for (size_t s = scan_lo; s + 6 < cp; ++s) {
                    if (exec_ids[s] == 248045 && exec_ids[s + 1] == 8678 && exec_ids[s + 2] == 198 &&
                        exec_ids[s + 3] == 24342 && exec_ids[s + 4] == 286 && exec_ids[s + 5] == 4879) {
                        return true;
                    }
                }
                return false;
            };

            auto add_filtered_boundaries = [&](const std::vector<size_t>& raw_b) {
                size_t prev_kept = start_pos;
                for (size_t idx_b = 0; idx_b < raw_b.size(); ++idx_b) {
                    const size_t cp = raw_b[idx_b];
                    if (cp <= start_pos || cp >= exec_ids.size() ||
                        cp < prefix_cache_.config().min_prefix_tokens) {
                        continue;
                    }
                    if (is_standalone_effort_boundary(cp)) {
                        continue;
                    }
                    const bool near_prompt_tail = (cp + 8 >= exec_ids.size());
                    if (near_prompt_tail) {
                        if (!prompt_has_think_tail && cp < prev_kept + 48) continue;
                        cps.push_back({cp, prompt_has_think_tail});
                        prev_kept = cp;
                    } else {
                        cps.push_back({cp, true});
                        prev_kept = cp;
                    }
                }
            };

            if (!reconciled.effort_spliced && !opts.checkpoint_positions.empty()) {
                add_filtered_boundaries(opts.checkpoint_positions);
            } else {
                std::vector<size_t> auto_b;
                for (size_t k = 0; k < exec_ids.size(); ++k) {
                    if (exec_ids[k] == opts.im_end_id) {
                        size_t bpos = k + 1;
                        if (bpos < exec_ids.size() && exec_ids[bpos] == 198) ++bpos;
                        if (bpos >= prefix_cache_.config().min_prefix_tokens && bpos < exec_ids.size()) {
                            auto_b.push_back(bpos);
                        }
                    }
                }
                add_filtered_boundaries(auto_b);
            }

            const bool chat_boundaries = prompt_has_think_tail && !cps.empty();
            const size_t interval = prefix_cache_.config().checkpoint_interval;
            // Only emit periodic interval checkpoints when no semantic ChatML boundaries exist
            // (unstructured raw completions), preventing mid-system-prompt snapshots from evicting turns!
            if (interval > 0 && cps.empty()) {
                const size_t remaining = (exec_ids.size() > start_pos) ? (exec_ids.size() - start_pos) : 0;
                size_t eff_interval = interval;
                if (remaining > interval * 8) {
                    eff_interval = ((remaining / 8) + 255) & ~size_t(255);
                }
                size_t next_p = ((start_pos / eff_interval) + 1) * eff_interval;
                while (next_p < exec_ids.size()) {
                    if (next_p >= prefix_cache_.config().min_prefix_tokens) {
                        cps.push_back({next_p, false});
                    }
                    next_p += eff_interval;
                }
            }
            std::sort(cps.begin(), cps.end(), [](const CpItem& a, const CpItem& b) {
                return a.pos < b.pos;
            });
            std::vector<CpItem> dedup;
            for (const auto& c : cps) {
                if (!dedup.empty() && dedup.back().pos == c.pos) {
                    dedup.back().is_priority |= c.is_priority;
                } else {
                    dedup.push_back(c);
                }
            }
            cps.swap(dedup);

            // Each intermediate snapshot splits a WMMA prefill and transfers
            // a full recurrent slab. A long replay used to save every message
            // only to evict nearly all of them during the very same request.
            if (chat_boundaries) {
                const size_t slots = prefix_cache_.config().max_snapshots;
                std::vector<CpItem> keep;
                auto select = [&](size_t idx) {
                    if (keep.size() + 1 >= slots) return;
                    const auto cp = cps[idx];
                    for (const auto& other : keep) {
                        if (cp.pos == other.pos) return;
                    }
                    keep.push_back(cp);
                };

                // Qwen4 ChatML boundary token IDs used to identify stable
                // system/tool prefixes, tool-call ends, and thinking blocks.
                constexpr int32_t kImStart      = 248045;  // <|im_start|>
                constexpr int32_t kSystemRole   = 8678;    // "system"
                constexpr int32_t kReasonPrefix = 24342;   // "Reason"
                constexpr int32_t kToolCallEnd  = 248059;  // </tool_call>
                constexpr int32_t kNewline      = 198;     // "\n"
                constexpr int32_t kThinkStart   = 248068;  // <think>
                constexpr int32_t kThinkEnd     = 248069;  // </think>

                // Consecutive system/tool declarations form the stable root.
                // Stop before the turn-specific reasoning directive.
                if (start_pos == 0 && exec_ids.size() >= 3 &&
                    exec_ids[0] == kImStart && exec_ids[1] == kSystemRole) {
                    size_t root = 0;
                    while (root + 1 < cps.size()) {
                        const auto next = cps[root].pos;
                        if (next + 3 >= exec_ids.size() || exec_ids[next] != kImStart ||
                            exec_ids[next + 1] != kSystemRole || exec_ids[next + 3] == kReasonPrefix) break;
                        ++root;
                    }
                    select(root);
                    if (root && cps[0].pos >= 512) select(0);
                }
                // Tool results can change on retry. Even short calls need a
                // checkpoint after </tool_call><|im_end|>\n so the call stays
                // reusable and its prefill is independent of the result.
                if (cps.size() > 1) {
                    const size_t before_turn = cps.size() - 2;
                    const size_t end = cps[before_turn].pos;
                    const bool tool_call = end >= 3 && exec_ids[end - 3] == kToolCallEnd &&
                                           exec_ids[end - 2] == opts.im_end_id && exec_ids[end - 1] == kNewline;
                    if (tool_call || end >= start_pos + 64) select(before_turn);
                }
                // A client can strip reasoning from history, including on
                // the turn after switching thinking off. A snapshot ending
                // in <think></think> cannot match that normalized history.
                // Scan only the short suffix that would otherwise skip the
                // last message boundary to save a five-token prefill pass.
                const size_t last = cps.back().pos;
                bool keep_turn = exec_ids.back() == kThinkStart || last >= start_pos + 64;
                // The cache hit can already include the opening <think>.
                for (size_t j = std::max<size_t>(1, start_pos); !keep_turn && j < last; ++j) {
                    keep_turn = exec_ids[j] == kThinkEnd && exec_ids[j - 1] != kThinkStart;
                }
                if (keep_turn) select(cps.size() - 1);

                // A new question can follow a large unchanged document inside
                // the same message. Keep one interior state, also covering a
                // document followed by a short client reminder. Use an existing
                // full WMMA chunk boundary so cold prefill keeps its tile shapes.
                if (interval && opts.visual_spans.empty() && keep.size() + 1 < slots) {
                    for (size_t i = 0; i < std::min<size_t>(cps.size(), 2); ++i) {
                        const size_t n = cps.size() - i;
                        const size_t end = cps[n - 1].pos;
                        const size_t begin = n > 1 ? cps[n - 2].pos : start_pos;
                        if (end - begin < 3072) continue;
                        size_t base = start_pos;
                        for (const auto& cp : keep) {
                            if (cp.pos < end) base = std::max(base, cp.pos);
                        }
                        const size_t tail = std::max<size_t>(interval, 512);
                        if (tail >= end - begin) continue;
                        const size_t pos = base + (end - base - tail) / kMaxPrefillM * kMaxPrefillM;
                        if (pos >= begin + kMaxPrefillM) {
                            keep.push_back({pos, false});
                            break;
                        }
                    }
                }
                std::sort(keep.begin(), keep.end(), [](const auto& a, const auto& b) {
                    return a.pos < b.pos;
                });
                cps.swap(keep);
            }
        }

        const size_t full_len = exec_ids.size();
        const size_t last_idx = full_len - 1;
        size_t i = start_pos;
        size_t cp_idx = 0;

        int32_t chunk_t2[kMaxPrefillM];
        int32_t chunk_t1[kMaxPrefillM];
        int32_t chunk_t0[kMaxPrefillM];

        if (!opts.use_batched_prefill) {
            // Classic unbatched reference prefill
            while (i < last_idx) {
                size_t seg_end = last_idx;
                bool hit_cp = false;
                bool cp_priority = false;
                if (cp_idx < cps.size() && cps[cp_idx].pos <= last_idx) {
                    seg_end = cps[cp_idx].pos;
                    hit_cp = true;
                    cp_priority = cps[cp_idx].is_priority;
                }
                while (i < seg_end) {
                    if (opts.should_abort && opts.should_abort()) {
                        prefix_cache_.invalidate_live_state();
                        return res;
                    }
                    int32_t t2 = (i >= 2) ? exec_ids[i - 2] : cfg_.eos_token_id;
                    int32_t t1 = (i >= 1) ? exec_ids[i - 1] : cfg_.eos_token_id;
                    int32_t t0 = exec_ids[i];
                    load_prefill_embed_rows_to_pinned(&t0, i, 1, opts.visual_spans, exec_span_starts);
                    prefill_token_nohead(t2, t1, t0, pos++, opts.use_hip_graph);
                    mtp_sync_after_main(pos - 1, 1, compute_stream_, 0);
                    ++i;
                    publish_prefill_done(i);
                }
                if (hit_cp && i == cps[cp_idx].pos) {
                    prefix_cache_.save_snapshot(cache_exec_ids.data(), i, d_recurrent_slab_,
                                                cp_priority, /*has_next_tok=*/false, -1,
                                                compute_stream_, is_deterministic,
                                                d_recurrent_backup_, dma_stream_);
                    ++cp_idx;
                }
            }
            if (opts.should_abort && opts.should_abort()) {
                prefix_cache_.invalidate_live_state();
                return res;
            }
            int32_t t2 = (last_idx >= 2) ? exec_ids[last_idx - 2] : cfg_.eos_token_id;
            int32_t t1 = (last_idx >= 1) ? exec_ids[last_idx - 1] : cfg_.eos_token_id;
            int32_t t0 = exec_ids[last_idx];
            load_prefill_embed_rows_to_pinned(&t0, last_idx, 1, opts.visual_spans, exec_span_starts);
            next_tok = decode_step(t2, t1, t0, pos++, opts.use_hip_graph,
                                   samp_ptr, rng_step++, step0_suppress_tok);
            mtp_sync_after_main(pos - 1, 1, compute_stream_, 0);
        } else {
            // Batched WMMA + Persistent HIP-Graph Prefill across ALL prompt tokens [start_pos .. full_len - 1]
            // (Eliminates the redundant 7.1 ms final-token decode_step by sampling directly from row last_batch_m-1!)
            int last_batch_m = 0;
            bool sampled_final_tok = false;

            while (i < full_len) {
                size_t seg_end = full_len;
                bool hit_cp = false;
                bool cp_priority = false;
                if (cp_idx < cps.size() && cps[cp_idx].pos < full_len) {
                    seg_end = cps[cp_idx].pos;
                    hit_cp = true;
                    cp_priority = cps[cp_idx].is_priority;
                }

                int prefill_slot = 0;
                // On gfx1201 a fourth M=4 decode costs more than one WMMA pass,
                // especially for short follow-ups beyond the dense attention window.
                // Take the entire remainder when it fits to avoid a slow decode tail.
                while (seg_end - i >= 13) {
                    if (opts.should_abort && opts.should_abort()) {
                        HIP_CHECK(hipStreamSynchronize(compute_stream_));
                        prefix_cache_.invalidate_live_state();
                        return res;
                    }
                    const size_t rem = seg_end - i;
                    const int chunk_m = static_cast<int>(std::min<size_t>(kMaxPrefillM, rem));

                    for (int m = 0; m < chunk_m; ++m) {
                        const size_t idx = i + static_cast<size_t>(m);
                        chunk_t2[m] = (idx >= 2) ? exec_ids[idx - 2] : cfg_.eos_token_id;
                        chunk_t1[m] = (idx >= 1) ? exec_ids[idx - 1] : cfg_.eos_token_id;
                        chunk_t0[m] = exec_ids[idx];
                    }
                    load_prefill_embed_rows_to_pinned(chunk_t0, i, chunk_m, opts.visual_spans, exec_span_starts, prefill_slot);
                    prefill_chunk_wmma(chunk_t2, chunk_t1, chunk_t0, pos, chunk_m, opts.use_hip_graph, prefill_slot);
                    mtp_sync_after_main(pos, chunk_m, compute_stream_, prefill_slot);
                    prefill_slot ^= 1;
                    pos += chunk_m;
                    i += static_cast<size_t>(chunk_m);
                    last_batch_m = chunk_m;
                    publish_prefill_done(i);
                }

                while (seg_end - i >= 2) {
                    if (opts.should_abort && opts.should_abort()) {
                        prefix_cache_.invalidate_live_state();
                        return res;
                    }
                    const int step_m = static_cast<int>(std::min<size_t>(4, seg_end - i));
                    for (int m = 0; m < step_m; ++m) {
                        const size_t idx = i + static_cast<size_t>(m);
                        chunk_t2[m] = (idx >= 2) ? exec_ids[idx - 2] : cfg_.eos_token_id;
                        chunk_t1[m] = (idx >= 1) ? exec_ids[idx - 1] : cfg_.eos_token_id;
                        chunk_t0[m] = exec_ids[idx];
                    }
                    load_prefill_embed_rows_to_pinned(chunk_t0, i, step_m, opts.visual_spans, exec_span_starts);
                    const bool fuse_final_head =
                        !hit_cp && (i + static_cast<size_t>(step_m) == full_len) &&
                        (samp_ptr == nullptr) && (step0_suppress_tok < 0);
                    exec_decode_batch_devpos(chunk_t2, chunk_t1, chunk_t0, pos, step_m,
                                             fuse_final_head ? OutputHeadMode::kArgmax : OutputHeadMode::kNone,
                                             opts.use_hip_graph);
                    mtp_sync_after_main(pos, step_m, compute_stream_, 0);
                    HIP_CHECK(hipStreamSynchronize(compute_stream_));
                    if (fuse_final_head) {
                        next_tok = h_pinned_out_tok_[step_m - 1];
                        sampled_final_tok = true;
                    }
                    pos += step_m;
                    i += static_cast<size_t>(step_m);
                    last_batch_m = step_m;
                    publish_prefill_done(i);
                }

                while (i < seg_end) {
                    if (opts.should_abort && opts.should_abort()) {
                        prefix_cache_.invalidate_live_state();
                        return res;
                    }
                    int32_t t2 = (i >= 2) ? exec_ids[i - 2] : cfg_.eos_token_id;
                    int32_t t1 = (i >= 1) ? exec_ids[i - 1] : cfg_.eos_token_id;
                    int32_t t0 = exec_ids[i];
                    load_prefill_embed_rows_to_pinned(&t0, i, 1, opts.visual_spans, exec_span_starts);
                    if (!hit_cp && (i + 1 == full_len)) {
                        next_tok = decode_step(t2, t1, t0, pos++, opts.use_hip_graph,
                                               samp_ptr, rng_step++, step0_suppress_tok);
                        mtp_sync_after_main(pos - 1, 1, compute_stream_, 0);
                        sampled_final_tok = true;
                    } else {
                        prefill_token_nohead(t2, t1, t0, pos++, opts.use_hip_graph);
                        mtp_sync_after_main(pos - 1, 1, compute_stream_, 0);
                        last_batch_m = 1;
                    }
                    ++i;
                    publish_prefill_done(i);
                }

                if (hit_cp && i == cps[cp_idx].pos) {
                    prefix_cache_.save_snapshot(cache_exec_ids.data(), i, d_recurrent_slab_,
                                                cp_priority, /*has_next_tok=*/false, -1,
                                                compute_stream_, is_deterministic,
                                                d_recurrent_backup_, dma_stream_);
                    ++cp_idx;
                }
            }

            if (opts.should_abort && opts.should_abort()) {
                prefix_cache_.invalidate_live_state();
                return res;
            }
            if (!sampled_final_tok) {
                next_tok = sample_from_stream_row(std::max(0, last_batch_m - 1),
                                                  samp_ptr, rng_step++, step0_suppress_tok,
                                                  /*use_last_hidden=*/(has_mtp_layer_ && has_mtp_fc_));
            }
        }
        res.prefilled_tokens = exec_ids.size() - start_pos;

        // A sampled prompt cannot replay its first token. If we already
        // saved the last turn, another snapshot for the 4–5 token assistant
        // header wastes a slot and can evict the shared tools and system text.
        const bool sampled_header = !is_deterministic && prompt_has_think_tail &&
                                    !cps.empty() && full_len - cps.back().pos <= 5;
        if (use_pc && !sampled_header) {
            prefix_cache_.save_snapshot(cache_exec_ids.data(), cache_exec_ids.size(), d_recurrent_slab_,
                                        /*is_priority_boundary=*/false,
                                        /*has_next_tok=*/is_deterministic, next_tok,
                                        compute_stream_, is_deterministic,
                                        d_recurrent_backup_, dma_stream_);
        }
    }

    auto t_first_tok = std::chrono::steady_clock::now();
    if (did_prefill) {
        res.prefill_ms = std::chrono::duration<double, std::milli>(t_first_tok - t_prefill_start).count();
        prefill_live_active_.store(0, std::memory_order_release);
        last_prefill_tokens_.store(res.prefilled_tokens, std::memory_order_relaxed);
        last_prefill_ms_.store(res.prefill_ms, std::memory_order_relaxed);
    }
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first_tok - t_start).count();

    res.tokens.reserve(static_cast<size_t>(std::max(0, opts.max_new_tokens)));
    std::vector<int32_t> live_seq = exec_ids;
    live_seq.reserve(exec_ids.size() + static_cast<size_t>(std::max(0, opts.max_new_tokens)) + 4);

    bool hit_stop_token = false;
    bool live_has_next = true;
    int32_t live_next = next_tok;
    bool aborted = false;

    const bool use_spec = opts.use_speculative_decode && opts.use_hip_graph;

    // Yield only at a committed boundary with one emitted token pending.
    // Keep the normal speculative loop and live cache until another job fits.
    auto suspend = [&] {
        const int pages = (max_total_tokens + page_size - 1) / page_size;
        if (!lane->join_batch(pages)) return false;
        lane->reserved_pages = pages;
        lane->prev2 = live_seq.size() >= 2 ? live_seq[live_seq.size() - 2] : cfg_.eos_token_id;
        lane->prev1 = live_seq.back();
        lane->pos = pos;
        lane->rng_step = rng_step;
        return true;
    };

    if (!use_spec) {
        // Classic M=1 autoregressive decode (stochastic sampling or non-graph mode)
        int32_t t2 = (exec_ids.size() >= 2) ? exec_ids[exec_ids.size() - 2] : cfg_.eos_token_id;
        int32_t t1 = exec_ids.back();
        int32_t t0 = next_tok;

        for (int step = 0; step < opts.max_new_tokens; ++step) {
            if (opts.should_abort && opts.should_abort()) {
                aborted = true;
                break;
            }
            if (t0 == opts.eos_id || t0 == opts.im_end_id) {
                hit_stop_token = true;
                live_has_next = true;
                live_next = t0;
                break;
            }
            res.tokens.push_back(t0);
            if (on_token) on_token(t0);

            if (step + 1 >= opts.max_new_tokens) {
                live_has_next = true;
                live_next = t0;
                break;
            }

            if (lane && suspend()) return res;
            ensure_decode_room(pos);
            if (use_pen && d_seen_mask_ != nullptr) {
                sampling_mark_seen_token(d_seen_mask_, t0, cfg_.vocab_size, compute_stream_);
            }
            load_embed_row_to_pinned(t0);
            int32_t predicted = decode_step(t2, t1, t0, pos++, opts.use_hip_graph, samp_ptr, rng_step++);
            mtp_sync_after_main(pos - 1, 1, compute_stream_, 0);
            live_seq.push_back(t0);
            t2 = t1;
            t1 = t0;
            t0 = predicted;
            live_has_next = true;
            live_next = predicted;
        }
    } else if (opts.max_new_tokens > 0) {
        // pending_valid holds emitted tokens that the main model has yet to
        // consume. After a partial commit only the correction is pending.
        std::vector<int32_t> pending_valid;
        pending_valid.reserve(8);

        if (next_tok == opts.eos_id || next_tok == opts.im_end_id) {
            hit_stop_token = true;
            live_has_next = true;
            live_next = next_tok;
        } else if (opts.should_abort && opts.should_abort()) {
            aborted = true;
            live_has_next = true;
            live_next = next_tok;
        } else {
            res.tokens.push_back(next_tok);
            if (on_token) on_token(next_tok);
            pending_valid.push_back(next_tok);
        }

        int spec_cooldown = 0;
        float mtp_accept_ema = 0.72f;
        int mtp_zero_streak = 0;

        auto build_window = [&](const int32_t* batch_toks, int M,
                                int32_t* w2, int32_t* w1, int32_t* w0) {
            for (int m = 0; m < M; ++m) {
                w0[m] = batch_toks[m];
                if (m >= 1) {
                    w1[m] = batch_toks[m - 1];
                } else {
                    w1[m] = !live_seq.empty() ? live_seq.back() : cfg_.eos_token_id;
                }
                if (m >= 2) {
                    w2[m] = batch_toks[m - 2];
                } else if (m == 1) {
                    w2[m] = !live_seq.empty() ? live_seq.back() : cfg_.eos_token_id;
                } else {
                    w2[m] = (live_seq.size() >= 2) ? live_seq[live_seq.size() - 2] : cfg_.eos_token_id;
                }
            }
        };

        while (!pending_valid.empty() &&
               static_cast<int>(res.tokens.size()) < opts.max_new_tokens)
        {
            if (opts.should_abort && opts.should_abort()) {
                aborted = true;
                break;
            }
            const int rem = opts.max_new_tokens - static_cast<int>(res.tokens.size());
            const int V = static_cast<int>(pending_valid.size());
            if (lane && V == 1 && suspend()) return res;
            ensure_decode_room(pos);

            // Replay verified rows only when partial commits are unavailable.
            if (V >= 2) {
                const int M = std::min(V, kMaxDecodeM);
                int32_t w2[4], w1[4], w0[4];
                build_window(pending_valid.data(), M, w2, w1, w0);
                load_embed_rows_to_pinned(w0, M);
                if (use_pen && d_seen_mask_ != nullptr) {
                    sampling_mark_seen_batch(
                        d_seen_mask_,
                        w0[0], (M > 1) ? w0[1] : -1, (M > 2) ? w0[2] : -1, (M > 3) ? w0[3] : -1,
                        M, cfg_.vocab_size, compute_stream_);
                }
                const bool need_next = (V == M);
                int32_t v_new = 0;
                if (!need_next) {
                    exec_decode_batch_devpos(w2, w1, w0, pos, M, OutputHeadMode::kNone, /*use_hip_graph=*/true);
                    mtp_sync_after_main(pos, M, compute_stream_, 0);
                } else if (is_deterministic) {
                    exec_decode_batch_devpos(w2, w1, w0, pos, M, OutputHeadMode::kArgmax, /*use_hip_graph=*/true);
                    mtp_sync_after_main(pos, M, compute_stream_, 0);
                    HIP_CHECK(hipStreamSynchronize(compute_stream_));
                    v_new = h_pinned_out_tok_[M - 1];
                } else {
                    stage_sampling_meta(samp_ptr, rng_step++, -1, 0, nullptr, compute_stream_);
                    exec_decode_batch_devpos(w2, w1, w0, pos, M, OutputHeadMode::kLogitsOnly, /*use_hip_graph=*/true);
                    sample_logits_devmeta_fp16(
                        d_logits_ + static_cast<size_t>(M - 1) * cfg_.vocab_size,
                        d_seen_mask_, cfg_.vocab_size, d_samp_meta_, h_pinned_out_tok_, compute_stream_,
                        d_samp_stage_vals_, d_samp_stage_ids_);
                    mtp_sync_after_main(pos, M, compute_stream_, 0);
                    HIP_CHECK(hipStreamSynchronize(compute_stream_));
                    v_new = h_pinned_out_tok_[0];
                }

                pos += M;
                live_seq.insert(live_seq.end(), pending_valid.begin(), pending_valid.begin() + M);
                pending_valid.erase(pending_valid.begin(), pending_valid.begin() + M);

                if (pending_valid.empty()) {
                    if (v_new == opts.eos_id || v_new == opts.im_end_id) {
                        hit_stop_token = true;
                        live_has_next = true;
                        live_next = v_new;
                        break;
                    }
                    if (opts.should_abort && opts.should_abort()) {
                        aborted = true;
                        live_has_next = true;
                        live_next = v_new;
                        break;
                    }
                    res.tokens.push_back(v_new);
                    if (on_token) on_token(v_new);
                    pending_valid.push_back(v_new);
                }
                continue;
            }

            // Verify the pending token and up to three draft tokens together.
            const int32_t t0 = pending_valid[0];
            int32_t drafts[3];
            const int max_k = std::min(3, rem - 1);
            const bool can_mtp = has_mtp_layer_ && has_mtp_fc_ && pos >= 1 && max_k >= 1;
            // Short suffixes often displace better MTP guesses. Only skip the
            // neural draft for a full three-token continuation of a long match.
            int K = 0;
            if (!can_mtp || (max_k == 3 && spec_cooldown == 0)) {
                const int min_match = can_mtp ? 8 : (spec_cooldown ? 3 : 2);
                K = draft_tokens_cpu(live_seq, t0, max_k, opts.eos_id, opts.im_end_id, min_match, drafts);
            }
            if (spec_cooldown > 0) --spec_cooldown;

            bool used_mtp = false;
            bool mtp_already_synced_t0 = false;
            bool backup_done = false;
            bool backup_dma_pending = false;
            int mtp_d1_ran = 0;

            if (K < 3 && can_mtp) {
                used_mtp = true;
                K = 0;
                prefix_cache_.wait_pending_snapshot_dma();
                // Copy the tiny (~17 KiB) MTP tail + hidden suffix synchronously before graph_mtp_chain_
                // modifies d_mtp_idx_k_tail_, and overlap the ~61.5 MiB main recurrent slab D2D backup
                // on dma_stream_ concurrently with graph_mtp_chain_!
                const size_t tail_bytes = recurrent_slab_bytes_ - recurrent_main_bytes_;
                if (tail_bytes > 0) {
                    HIP_CHECK(hipMemcpyAsync(d_recurrent_backup_ + recurrent_main_bytes_,
                                             d_recurrent_slab_ + recurrent_main_bytes_,
                                             tail_bytes, hipMemcpyDeviceToDevice, compute_stream_));
                }
                HIP_CHECK(hipEventRecord(backup_start_ev_, compute_stream_));
                HIP_CHECK(hipStreamWaitEvent(dma_stream_, backup_start_ev_, 0));
                HIP_CHECK(hipMemcpyAsync(d_recurrent_backup_, d_recurrent_slab_,
                                         recurrent_main_bytes_, hipMemcpyDeviceToDevice, dma_stream_));
                HIP_CHECK(hipEventRecord(backup_done_ev_, dma_stream_));
                backup_dma_pending = true;
                backup_done = true;

                int target_k = mtp_adaptive_k_
                    ? ((mtp_zero_streak >= 2 || mtp_accept_ema < 0.42f) ? 1 : (mtp_accept_ema >= 0.62f ? 3 : 2))
                    : mtp_draft_target_k_;
                target_k = std::max(1, std::min(target_k, max_k));

                if (engram_ != nullptr) {
                    int32_t t2 = (live_seq.size() >= 2) ? live_seq[live_seq.size() - 2] : cfg_.eos_token_id;
                    int32_t t1 = !live_seq.empty() ? live_seq.back() : cfg_.eos_token_id;
                    engram_->prewarm_window_async(&t2, &t1, &t0, 1);
                }

                // Draft j = 0 at MTP KV slot (pos - 1): input (d_last_hidden_streams_, embed(t0)) -> d0..d_{K-1}
                const int32_t cands0[1] = {t0};
                load_embed_row_to_pinned(t0);
                wait_pinned_slot(0);
                HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_[0],
                                         static_cast<size_t>(cfg_.hidden_size) * sizeof(__half),
                                         hipMemcpyHostToDevice, compute_stream_));
                stage_step_meta_and_pos(pos - 1, 1, compute_stream_, 0, mtp_rope_shift_);
                stage_sampling_meta(samp_ptr, rng_step, -1, 1, cands0, compute_stream_);
                if (embed_copy_done_ev_[0]) {
                    HIP_CHECK(hipEventRecord(embed_copy_done_ev_[0], compute_stream_));
                    embed_copy_pending_[0] = true;
                }
                ensure_persistent_graphs_captured();

                if (d_mapped_embed_bf16_ != nullptr && d_mtp_draft_toks_ != nullptr) {
                    (is_deterministic ? graph_mtp_chain_greedy_[target_k] : graph_mtp_chain_[target_k]).launch(compute_stream_);
                    HIP_CHECK(hipStreamSynchronize(compute_stream_));
                    if (target_k >= 2) mtp_d1_ran = 1;

                    const int32_t d0 = h_pinned_out_tok_[0];
                    if (d0 == opts.eos_id || d0 == opts.im_end_id) {
                        if (mtp_d1_ran) {
                            HIP_CHECK(hipMemcpyAsync(d_mtp_idx_k_tail_, d_mtp_tail_after_d0_,
                                                     sizeof(QsaIndexerTailState),
                                                     hipMemcpyDeviceToDevice, compute_stream_));
                            mtp_d1_ran = 0;
                        }
                        mtp_already_synced_t0 = true;
                        used_mtp = false;
                    } else {
                        drafts[0] = d0;
                        K = 1;
                        for (int j = 1; j < target_k; ++j) {
                            const int32_t dj = h_pinned_out_tok_[j];
                            if (dj == opts.eos_id || dj == opts.im_end_id) break;
                            drafts[j] = dj;
                            K = j + 1;
                        }
                    }
                } else {
                    graph_mtp_draft_devpos_[0].launch(compute_stream_);
                    HIP_CHECK(hipStreamSynchronize(compute_stream_));

                    const int32_t d0 = h_pinned_out_tok_[0];
                    if (d0 == opts.eos_id || d0 == opts.im_end_id) {
                        mtp_already_synced_t0 = true;
                        used_mtp = false;
                    } else {
                        drafts[0] = d0;
                        K = 1;
                        if (target_k >= 2) {
                            const size_t hid_bytes = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size * sizeof(__half);
                            HIP_CHECK(hipMemcpyAsync(d_mtp_chain_hid_, d_streams_,
                                                     hid_bytes, hipMemcpyDeviceToDevice, compute_stream_));
                            HIP_CHECK(hipMemcpyAsync(d_mtp_tail_after_d0_, d_mtp_idx_k_tail_,
                                                     sizeof(QsaIndexerTailState),
                                                     hipMemcpyDeviceToDevice, compute_stream_));

                            const int32_t cands1[2] = {t0, d0};
                            load_embed_row_to_pinned(d0);
                            wait_pinned_slot(0);
                            HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_[0],
                                                     static_cast<size_t>(cfg_.hidden_size) * sizeof(__half),
                                                     hipMemcpyHostToDevice, compute_stream_));
                            stage_step_meta_and_pos(pos, 1, compute_stream_, 0, mtp_rope_shift_);
                            stage_sampling_meta(samp_ptr, rng_step, -1, 2, cands1, compute_stream_);
                            if (embed_copy_done_ev_[0]) {
                                HIP_CHECK(hipEventRecord(embed_copy_done_ev_[0], compute_stream_));
                                embed_copy_pending_[0] = true;
                            }
                            graph_mtp_draft_devpos_[1].launch(compute_stream_);
                            HIP_CHECK(hipStreamSynchronize(compute_stream_));

                            const int32_t d1 = h_pinned_out_tok_[0];
                            if (d1 == opts.eos_id || d1 == opts.im_end_id) {
                                HIP_CHECK(hipMemcpyAsync(d_mtp_idx_k_tail_, d_mtp_tail_after_d0_,
                                                         sizeof(QsaIndexerTailState),
                                                         hipMemcpyDeviceToDevice, compute_stream_));
                            } else {
                                drafts[1] = d1;
                                K = 2;
                                mtp_d1_ran = 1;
                            }
                        }
                    }
                }
            }

            if (backup_dma_pending) {
                HIP_CHECK(hipStreamWaitEvent(compute_stream_, backup_done_ev_, 0));
                backup_dma_pending = false;
            }

            if (K <= 0) {
                // Fast Unified 40-Layer M=1 HIP Graph step
                int32_t t2 = (live_seq.size() >= 2) ? live_seq[live_seq.size() - 2] : cfg_.eos_token_id;
                int32_t t1 = !live_seq.empty() ? live_seq.back() : cfg_.eos_token_id;
                if (use_pen && d_seen_mask_ != nullptr) {
                    sampling_mark_seen_token(d_seen_mask_, t0, cfg_.vocab_size, compute_stream_);
                }
                load_embed_row_to_pinned(t0);
                int32_t v_new = decode_step(t2, t1, t0, pos++, /*use_hip_graph=*/true, samp_ptr, rng_step++);
                if (mtp_already_synced_t0 && has_mtp_layer_ && has_mtp_fc_) {
                    const size_t hid_bytes = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size * sizeof(__half);
                    HIP_CHECK(hipMemcpyAsync(d_last_hidden_streams_, d_streams_,
                                             hid_bytes, hipMemcpyDeviceToDevice, compute_stream_));
                } else {
                    mtp_sync_after_main(pos - 1, 1, compute_stream_, 0);
                }
                live_seq.push_back(t0);
                pending_valid.clear();

                if (v_new == opts.eos_id || v_new == opts.im_end_id) {
                    hit_stop_token = true;
                    live_has_next = true;
                    live_next = v_new;
                    break;
                }
                if (opts.should_abort && opts.should_abort()) {
                    aborted = true;
                    live_has_next = true;
                    live_next = v_new;
                    break;
                }
                res.tokens.push_back(v_new);
                if (on_token) on_token(v_new);
                pending_valid.push_back(v_new);
                continue;
            }

            // Parallel M = K + 1 (2..4) Verification with D2D Recurrent State Backup!
            const int M = K + 1;
            res.speculative_drafted += static_cast<size_t>(K);
            spec_drafted_total_ += static_cast<uint64_t>(K);

            if (!backup_done) {
                prefix_cache_.wait_pending_snapshot_dma();
                HIP_CHECK(hipMemcpyAsync(d_recurrent_backup_, d_recurrent_slab_,
                                         recurrent_slab_bytes_, hipMemcpyDeviceToDevice, compute_stream_));
            }

            int32_t cand_batch[4] = {t0, 0, 0, 0};
            for (int j = 0; j < K; ++j) cand_batch[j + 1] = drafts[j];
            int32_t w2[4], w1[4], w0[4];
            build_window(cand_batch, M, w2, w1, w0);
            load_embed_rows_to_pinned(w0, M);

            int accepted = 0;
            int32_t next_verified = 0;
            const auto verify_start = std::chrono::steady_clock::now();
            if (is_deterministic) {
                exec_decode_batch_devpos(w2, w1, w0, pos, M, OutputHeadMode::kArgmax, /*use_hip_graph=*/true);
                HIP_CHECK(hipStreamSynchronize(compute_stream_));
                for (int j = 0; j < K; ++j) {
                    if (h_pinned_out_tok_[j] == drafts[j]) ++accepted;
                    else break;
                }
                next_verified = h_pinned_out_tok_[accepted];
            } else {
                if (!used_mtp) {
                    for (int j = 0; j < K; ++j) {
                        h_pinned_draft_dists_[j].draft_token = drafts[j];
                        h_pinned_draft_dists_[j].count       = 1;
                        h_pinned_draft_dists_[j].p_draft     = 1.0f;
                        h_pinned_draft_dists_[j].pad0        = 0;
                        h_pinned_draft_dists_[j].ids[0]      = drafts[j];
                        h_pinned_draft_dists_[j].probs[0]    = 1.0f;
                    }
                    HIP_CHECK(hipMemcpyAsync(d_draft_dists_, h_pinned_draft_dists_,
                                             static_cast<size_t>(K) * sizeof(SpecDraftDist),
                                             hipMemcpyHostToDevice, compute_stream_));
                }
                stage_sampling_meta(samp_ptr, rng_step, -1, M, cand_batch, compute_stream_);
                exec_decode_batch_devpos(w2, w1, w0, pos, M, OutputHeadMode::kLogitsOnly, /*use_hip_graph=*/true);
                spec_verify_batch_fp16(d_logits_, K, d_seen_mask_, cfg_.vocab_size,
                                       d_samp_meta_, d_draft_dists_, d_verify_res_, compute_stream_,
                                       d_samp_stage_vals_, d_samp_stage_ids_);
                HIP_CHECK(hipMemcpyAsync(h_pinned_verify_res_, d_verify_res_,
                                         sizeof(SpecVerifyResult), hipMemcpyDeviceToHost, compute_stream_));
                HIP_CHECK(hipStreamSynchronize(compute_stream_));
                accepted = h_pinned_verify_res_->accepted;
                next_verified = h_pinned_verify_res_->next_token;
                rng_step += static_cast<uint64_t>(accepted + 1);
            }

            // Both verification paths already synchronize to read the decision.
            res.verification_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - verify_start).count();
            ++res.verification_steps;
            if (used_mtp) {
                for (int j = 0; j < K; ++j) {
                    auto& counts = res.mtp_positions[j];
                    ++counts.proposed;
                    counts.reached += accepted >= j;
                    counts.accepted += accepted > j;
                }
            }
            res.speculative_accepted += static_cast<size_t>(accepted);
            spec_accepted_total_ += static_cast<uint64_t>(accepted);
            spec_cooldown = (accepted == 0) ? 3 : 0;
            if (used_mtp && K > 0) {
                const float inst_rate = static_cast<float>(accepted) / static_cast<float>(K);
                mtp_accept_ema = 0.82f * mtp_accept_ema + 0.18f * inst_rate;
                mtp_zero_streak = (accepted == 0) ? (mtp_zero_streak + 1) : 0;
            } else if (accepted > 0) {
                mtp_zero_streak = 0;
            }

            if (accepted == K || d_verify_layers_) {
                // The first row (t0) was already verified in the previous iteration.
                // Rejected KV entries lie beyond pos and are overwritten before use.
                const int committed = accepted + 1;
                if (committed < M) {
                    commit_verified_prefix(d_recurrent_slab_, d_recurrent_backup_, d_verify_layers_,
                                           cfg_.num_layers, ple_.loaded ? cfg_.hc_count * cfg_.hidden_size : 0,
                                           pos, M, committed, compute_stream_);
                }
                if (use_pen && d_seen_mask_ != nullptr) {
                    sampling_mark_seen_batch(
                        d_seen_mask_,
                        cand_batch[0], (committed > 1) ? cand_batch[1] : -1,
                        (committed > 2) ? cand_batch[2] : -1, (committed > 3) ? cand_batch[3] : -1,
                        committed, cfg_.vocab_size, compute_stream_);
                }
                const int pos_before = pos;
                pos += committed;
                if (used_mtp) {
                    if (mtp_d1_ran) {
                        HIP_CHECK(hipMemcpyAsync(d_mtp_idx_k_tail_, d_mtp_tail_after_d0_,
                                                 sizeof(QsaIndexerTailState),
                                                 hipMemcpyDeviceToDevice, compute_stream_));
                    }
                    const size_t hid_bytes = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size * sizeof(__half);
                    HIP_CHECK(hipMemcpyAsync(
                        d_last_hidden_streams_,
                        reinterpret_cast<const uint8_t*>(d_streams_) + static_cast<size_t>(accepted) * hid_bytes,
                        hid_bytes, hipMemcpyDeviceToDevice, compute_stream_));
                    mtp_kv_only_forward(d_streams_, d_x_ + cfg_.hidden_size,
                                        pos_before, accepted, 0, compute_stream_);
                } else {
                    mtp_sync_after_main(pos_before, committed, compute_stream_, 0);
                }
                for (int m = 0; m < committed; ++m) live_seq.push_back(cand_batch[m]);
                pending_valid.clear();

                for (int j = 0; j < accepted; ++j) {
                    if (opts.should_abort && opts.should_abort()) {
                        aborted = true;
                        break;
                    }
                    res.tokens.push_back(drafts[j]);
                    if (on_token) on_token(drafts[j]);
                }
                if (aborted) {
                    live_has_next = false;
                    live_next = -1;
                    break;
                }

                const int32_t bonus = next_verified;
                if (bonus == opts.eos_id || bonus == opts.im_end_id) {
                    hit_stop_token = true;
                    live_has_next = true;
                    live_next = bonus;
                    break;
                }
                if (opts.should_abort && opts.should_abort()) {
                    aborted = true;
                    live_has_next = true;
                    live_next = bonus;
                    break;
                }
                if (static_cast<int>(res.tokens.size()) < opts.max_new_tokens) {
                    res.tokens.push_back(bonus);
                    if (on_token) on_token(bonus);
                    pending_valid.push_back(bonus);
                } else {
                    live_has_next = true;
                    live_next = bonus;
                    break;
                }
            } else {
                // Fall back to a full rollback and replay of the accepted prefix.
                for (int j = 0; j < accepted; ++j) {
                    if (opts.should_abort && opts.should_abort()) {
                        aborted = true;
                        break;
                    }
                    res.tokens.push_back(drafts[j]);
                    if (on_token) on_token(drafts[j]);
                    pending_valid.push_back(drafts[j]);
                }
                if (aborted) {
                    HIP_CHECK(hipMemcpyAsync(d_recurrent_slab_, d_recurrent_backup_,
                                             recurrent_slab_bytes_, hipMemcpyDeviceToDevice, compute_stream_));
                    break;
                }

                const int32_t corr = next_verified;
                if (corr == opts.eos_id || corr == opts.im_end_id) {
                    HIP_CHECK(hipMemcpyAsync(d_recurrent_slab_, d_recurrent_backup_,
                                             recurrent_slab_bytes_, hipMemcpyDeviceToDevice, compute_stream_));
                    // Flush pending_valid (1..3 tokens, no head needed) so Tier 0 GPU state is 100% up-to-date!
                    const int M_flush = static_cast<int>(pending_valid.size());
                    int32_t fw2[4], fw1[4], fw0[4];
                    build_window(pending_valid.data(), M_flush, fw2, fw1, fw0);
                    load_embed_rows_to_pinned(fw0, M_flush);
                    exec_decode_batch_devpos(fw2, fw1, fw0, pos, M_flush, OutputHeadMode::kNone, /*use_hip_graph=*/true);
                    mtp_sync_after_main(pos, M_flush, compute_stream_, 0);
                    HIP_CHECK(hipStreamSynchronize(compute_stream_));
                    pos += M_flush;
                    live_seq.insert(live_seq.end(), pending_valid.begin(), pending_valid.end());
                    pending_valid.clear();

                    hit_stop_token = true;
                    live_has_next = true;
                    live_next = corr;
                    break;
                }
                if (opts.should_abort && opts.should_abort()) {
                    HIP_CHECK(hipMemcpyAsync(d_recurrent_slab_, d_recurrent_backup_,
                                             recurrent_slab_bytes_, hipMemcpyDeviceToDevice, compute_stream_));
                    aborted = true;
                    break;
                }

                if (static_cast<int>(res.tokens.size()) < opts.max_new_tokens) {
                    res.tokens.push_back(corr);
                    if (on_token) on_token(corr);
                    pending_valid.push_back(corr);
                } else {
                    HIP_CHECK(hipMemcpyAsync(d_recurrent_slab_, d_recurrent_backup_,
                                             recurrent_slab_bytes_, hipMemcpyDeviceToDevice, compute_stream_));
                    break;
                }

                // Restore clean pre-pos recurrent state (~105 us D2D)
                HIP_CHECK(hipMemcpyAsync(d_recurrent_slab_, d_recurrent_backup_,
                                         recurrent_slab_bytes_, hipMemcpyDeviceToDevice, compute_stream_));
            }
        }

        // If generation ended at max_new_tokens with >= 1 verified tokens in pending_valid,
        // flush all except the final 1 token into GPU state so live_seq + live_next is 100% consistent!
        if (!pending_valid.empty()) {
            if (pending_valid.size() > 1) {
                const int M_flush = static_cast<int>(pending_valid.size()) - 1;
                int32_t fw2[4], fw1[4], fw0[4];
                build_window(pending_valid.data(), M_flush, fw2, fw1, fw0);
                load_embed_rows_to_pinned(fw0, M_flush);
                exec_decode_batch_devpos(fw2, fw1, fw0, pos, M_flush, OutputHeadMode::kNone, /*use_hip_graph=*/true);
                mtp_sync_after_main(pos, M_flush, compute_stream_, 0);
                HIP_CHECK(hipStreamSynchronize(compute_stream_));
                pos += M_flush;
                live_seq.insert(live_seq.end(), pending_valid.begin(), pending_valid.begin() + M_flush);
            }
            live_has_next = true;
            live_next = pending_valid.back();
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first_tok).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (!res.tokens.empty() && !(has_mtp_layer_ && has_mtp_fc_)) {
        std::vector<int32_t> full_for_ngram = exec_ids;
        full_for_ngram.insert(full_for_ngram.end(), res.tokens.begin(), res.tokens.end());
        update_ngram_draft_table(full_for_ngram, exec_ids.size());
    }

    if (use_pc) {
        if (aborted) {
            prefix_cache_.invalidate_live_state();
        } else {
            std::vector<int32_t> cache_live_seq = cache_exec_ids;
            if (live_seq.size() > exec_ids.size()) {
                cache_live_seq.insert(cache_live_seq.end(),
                                      live_seq.begin() + static_cast<std::ptrdiff_t>(exec_ids.size()),
                                      live_seq.end());
            }
            if (is_deterministic && !res.tokens.empty()) {
                prefix_cache_.record_deterministic_continuation(
                    cache_exec_ids.data(), cache_exec_ids.size(), res.tokens, hit_stop_token);
            }
            if (cache_live_seq.size() > cache_exec_ids.size() + 2) {
                prefix_cache_.save_snapshot(cache_live_seq.data(), cache_live_seq.size(), d_recurrent_slab_,
                                            /*is_priority_boundary=*/hit_stop_token,
                                            live_has_next, live_next, compute_stream_, is_deterministic,
                                            d_recurrent_backup_, dma_stream_);
            }
            prefix_cache_.set_live_state(std::move(cache_live_seq), live_has_next, live_next,
                                         is_deterministic, cache_exec_ids.size());
        }
    }

    return res;
}

std::vector<int32_t> Qwen4DecodeEngine::generate(
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    int32_t eos_id,
    int32_t im_end_id,
    bool use_hip_graph,
    const std::function<void(int32_t)>& on_token)
{
    GenerateOptions opts;
    opts.max_new_tokens = max_new_tokens;
    opts.eos_id = eos_id;
    opts.im_end_id = im_end_id;
    opts.use_hip_graph = use_hip_graph;
    opts.use_prefix_cache = true;
    opts.use_batched_prefill = true;
    opts.use_speculative_decode = true;
    return generate_with_stats(prompt_ids, opts, on_token).tokens;
}

DecodeTimings Qwen4DecodeEngine::benchmark_decode(
    int warmup_steps, int bench_steps, bool use_hip_graph, int bench_pos)
{
    active_pos_ids_3d_.clear();
    active_rope_delta_ = 0;
    prefix_cache_.clear_all();
    if (!page_table_is_identity_) {
        restore_identity_page_table();
    }
    const int fixed_pos = std::min(bench_pos, cfg_.max_seq_len - 5);
    for (int i = 0; i < warmup_steps; ++i) {
        (void)decode_step(10 + i, 20 + i, 30 + i, fixed_pos, use_hip_graph);
    }

    GpuTimer timer;
    timer.start(compute_stream_);
    for (int i = 0; i < bench_steps; ++i) {
        (void)decode_step(100 + (i % 64), 200 + (i % 64), 300 + (i % 64), fixed_pos, use_hip_graph);
    }
    float total_ms = timer.stop_ms(compute_stream_);

    DecodeTimings res;
    res.total_ms = static_cast<double>(total_ms) / bench_steps;
    res.tok_per_sec = 1000.0 / res.total_ms;
    res.used_hip_graph = use_hip_graph;
    return res;
}

void Qwen4DecodeEngine::run_verify_m4(int pos, hipStream_t stream) {
    for (int l = 0; l < cfg_.num_layers; ++l) {
        run_layer_batch(layers_[l], l, pos, 4,
                        d_dn_states_[l], d_conv_states_[l],
                        d_k_pages_[l], d_v_pages_[l],
                        d_idx_k_caches_[l], d_idx_k_tails_[l], stream, /*use_devpos=*/false);
    }
    run_final_hc_mixer(final_hc_mixer_, 4, stream);
    exl3_gemv_argmax_forward(lm_head_, d_x_norm_, nullptr, d_x_rot_,
                             d_argmax_vals_, d_argmax_ids_, h_pinned_out_tok_, 4, stream);
}

void Qwen4DecodeEngine::run_mtp_draft_1(int pos, hipStream_t stream) {
    const LayerWeightsGpu& mtp = has_mtp_layer_ ? mtp_layer_ : layers_[3];
    const FinalHyperConnMixerGpu& mixer = has_mtp_hc_mixer_ ? mtp_hc_mixer_ : final_hc_mixer_;
    run_layer_batch(mtp, -1, pos, 1, nullptr, nullptr, d_mtp_k_pages_, d_mtp_v_pages_,
                    d_mtp_idx_k_cache_, d_mtp_idx_k_tail_, stream, /*use_devpos=*/false);
    run_final_hc_mixer(mixer, 1, stream);
    project_mtp_head(h_pinned_out_tok_, stream);
}

MtpBenchmarkResult Qwen4DecodeEngine::benchmark_mtp_decode(
    int warmup_steps, int bench_steps, int bench_pos)
{
    MtpBenchmarkResult r;

    const int pos = std::min(bench_pos, cfg_.max_seq_len - 5);

    const int num_comp = (pos + 1) / cfg_.qsa.indexer_compress_ratio;
    const int budget = cfg_.qsa.indexer_budget;
    if (num_comp > budget) {
        std::vector<int32_t> sel(budget);
        for (int i = 0; i < budget; ++i) {
            sel[i] = static_cast<int32_t>((static_cast<int64_t>(i) * num_comp) / budget);
        }
        HIP_CHECK(hipMemcpy(d_selected_blocks_, sel.data(),
                            budget * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    // 1. Measure M=1 baseline
    auto t1 = benchmark_decode(warmup_steps, bench_steps, true, pos);
    r.m1_ms = t1.total_ms;
    r.m1_tok_s = t1.tok_per_sec;

    int32_t pos_m4[12] = {pos, pos, pos, pos + 1, pos + 1, pos + 1,
                          pos + 2, pos + 2, pos + 2, pos + 3, pos + 3, pos + 3};
    HIP_CHECK(hipMemcpyAsync(d_pos_ids_, pos_m4, sizeof(pos_m4), hipMemcpyHostToDevice, compute_stream_));

    // 2. Capture & benchmark 1 x mtp.layers.0 + lm_head draft step
    graph_mtp_draft_.capture(compute_stream_, [&](hipStream_t s) { run_mtp_draft_1(pos, s); });
    for (int i = 0; i < warmup_steps; ++i) graph_mtp_draft_.launch(compute_stream_);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    {
        GpuTimer t;
        t.start(compute_stream_);
        for (int i = 0; i < bench_steps; ++i) graph_mtp_draft_.launch(compute_stream_);
        r.mtp_draft_ms = t.stop_ms(compute_stream_) / bench_steps;
    }

    // 3. Capture & benchmark full 40-layer M=4 verify + lm_head(M=4) HIP Graph
    graph_verify_m4_.capture(compute_stream_, [&](hipStream_t s) { run_verify_m4(pos, s); });
    for (int i = 0; i < warmup_steps; ++i) graph_verify_m4_.launch(compute_stream_);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    {
        GpuTimer t;
        t.start(compute_stream_);
        for (int i = 0; i < bench_steps; ++i) graph_verify_m4_.launch(compute_stream_);
        r.verify_m4_ms = t.stop_ms(compute_stream_) / bench_steps;
    }

    r.step_k3_ms    = 3.0 * r.mtp_draft_ms + r.verify_m4_ms;
    r.eff_tok_s_70  = 1000.0 * 2.533 / r.step_k3_ms;
    r.eff_tok_s_80  = 1000.0 * 2.952 / r.step_k3_ms;
    r.eff_tok_s_max = 1000.0 * 4.000 / r.step_k3_ms;
    return r;
}

}  // namespace qwen4
