#include "model/qwen4_model.hpp"
#include "kernels/exl3_codebook.cuh"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace qwen4 {

namespace {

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

}  // namespace

Qwen4DecodeEngine::~Qwen4DecodeEngine() {
    free_all();
}

void Qwen4DecodeEngine::free_all() {
    graph_seg0_.reset();
    graph_seg1_.reset();
    graph_prefill_m1_seg1_.reset();
    graph_prefill_m4_seg0_.reset();
    graph_prefill_m4_seg1_.reset();
    graph_verify_m4_.reset();
    graph_mtp_draft_.reset();
    hip_graph_captures_ = 0;

    prefix_cache_.reset();
    page_table_is_identity_ = true;

    has_mtp_layer_ = false;
    ple_ = PleWeightsGpu{};
    final_hc_mixer_ = FinalHyperConnMixerGpu{};
    d_mtp_k_pages_ = nullptr;
    d_mtp_v_pages_ = nullptr;
    d_mtp_idx_k_cache_ = nullptr;
    d_mtp_idx_k_tail_ = nullptr;
    d_hc_normed_ = nullptr;
    d_hc_mid_ = nullptr;
    d_hc_mix_logits_ = nullptr;
    d_hc_inject_w_ = nullptr;
    d_q_raw_ = nullptr;
    d_attn_gate_ = nullptr;
    d_idx_qk_ = nullptr;
    d_idx_q_scratch_ = nullptr;
    d_idx_scores_ = nullptr;
    d_seen_mask_ = nullptr;
    d_a_ = nullptr;
    d_b_ = nullptr;
    d_ple_key_ = nullptr;
    d_ple_val_ = nullptr;
    d_ple_conv_state_ = nullptr;
    d_step_meta_ = nullptr;
    d_recurrent_slab_ = nullptr;
    recurrent_slab_bytes_ = 0;
    max_kv_pages_ = 0;
    max_compressed_blocks_ = 0;
    kv_page_bytes_per_layer_ = 0;

    if (engram_ready_ev_) { (void)hipEventDestroy(engram_ready_ev_); engram_ready_ev_ = nullptr; }
    if (compute_stream_) { (void)hipStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (dma_stream_) { (void)hipStreamDestroy(dma_stream_); dma_stream_ = nullptr; }
    if (h_pinned_out_tok_) { (void)hipHostFree(h_pinned_out_tok_); h_pinned_out_tok_ = nullptr; }
    if (h_pinned_embed_) { (void)hipHostFree(h_pinned_embed_); h_pinned_embed_ = nullptr; }
    if (h_pinned_pos_ids_) { (void)hipHostFree(h_pinned_pos_ids_); h_pinned_pos_ids_ = nullptr; }
    if (h_pinned_step_meta_) { (void)hipHostFree(h_pinned_step_meta_); h_pinned_step_meta_ = nullptr; }
    for (void* p : owned_gpu_ptrs_) {
        if (p) (void)hipFree(p);
    }
    owned_gpu_ptrs_.clear();
    layers_.clear();
    d_dn_states_.clear();
    d_conv_states_.clear();
    d_k_pages_.clear();
    d_v_pages_.clear();
    d_idx_k_caches_.clear();
    d_idx_k_tails_.clear();
    owned_engram_.reset();
    owned_repo_.reset();
    host_embed_bf16_ = nullptr;
}

void Qwen4DecodeEngine::allocate_runtime_buffers() {
    HIP_CHECK(hipStreamCreate(&compute_stream_));
    HIP_CHECK(hipStreamCreate(&dma_stream_));
    HIP_CHECK(hipEventCreateWithFlags(&engram_ready_ev_, hipEventDisableTiming));

    const int D = cfg_.hidden_size;
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * D;
    constexpr int MAX_M = 4;
    d_streams_       = gpu_alloc<__half>(MAX_M * hc_dim);
    d_hc_normed_     = gpu_alloc<__half>(MAX_M * hc_dim);
    d_hc_mid_        = gpu_alloc<__half>(MAX_M * 256);
    d_hc_mix_logits_ = gpu_alloc<__half>(MAX_M * hc_dim);
    d_hc_inject_w_   = gpu_alloc<float>(MAX_M * cfg_.hc_count);
    d_x_             = gpu_alloc<__half>(MAX_M * D);
    d_x_norm_        = gpu_alloc<__half>(MAX_M * D);
    d_x_rot_         = gpu_alloc<__half>(MAX_M * 8192);
    d_sub_out_       = gpu_alloc<__half>(MAX_M * D);
    d_qkv_           = gpu_alloc<__half>(MAX_M * 8192);
    d_qkv_conv_      = gpu_alloc<__half>(MAX_M * 8192);
    d_z_             = gpu_alloc<__half>(MAX_M * 4096);
    d_a_             = gpu_alloc<__half>(MAX_M * cfg_.deltanet.num_v_heads);
    d_b_             = gpu_alloc<__half>(MAX_M * cfg_.deltanet.num_v_heads);
    d_dn_out_        = gpu_alloc<__half>(MAX_M * 4096);
    d_q_raw_         = gpu_alloc<__half>(MAX_M * 8192);
    d_q_             = gpu_alloc<__half>(MAX_M * 4096);
    d_attn_gate_     = gpu_alloc<__half>(MAX_M * 4096);
    d_k_             = gpu_alloc<__half>(MAX_M * 512);
    d_v_             = gpu_alloc<__half>(MAX_M * 512);
    d_idx_qk_        = gpu_alloc<__half>(MAX_M * 640);
    d_idx_q_scratch_ = gpu_alloc<__half>(4 * 128);
    d_attn_out_      = gpu_alloc<__half>(MAX_M * 4096);
    d_engram_vec_    = gpu_alloc<__half>(MAX_M * D);
    const size_t ple_dim = hc_dim;
    d_ple_key_       = gpu_alloc<__half>(MAX_M * ple_dim);
    d_ple_val_       = gpu_alloc<__half>(MAX_M * D);
    d_logits_        = gpu_alloc<__half>(MAX_M * cfg_.vocab_size);
    d_partial_       = gpu_alloc<float>(MAX_M * 16 * 8192);
    d_pos_ids_       = gpu_alloc<int32_t>(MAX_M * 3);
    d_step_meta_     = gpu_alloc<QsaStepMeta>(1);

    d_argmax_vals_ = gpu_alloc<float>(MAX_M * 256);
    d_argmax_ids_  = gpu_alloc<int32_t>(MAX_M * 256);
    d_seen_mask_   = gpu_alloc<uint8_t>(cfg_.vocab_size);
    HIP_CHECK(hipMemset(d_seen_mask_, 0, cfg_.vocab_size));
    HIP_CHECK(hipHostMalloc(&h_pinned_out_tok_, MAX_M * sizeof(int32_t), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_pinned_embed_, MAX_M * D * sizeof(__half), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_pinned_pos_ids_, MAX_M * 3 * sizeof(int32_t), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_pinned_step_meta_, sizeof(QsaStepMeta), hipHostMallocDefault));

    HIP_CHECK(hipMemset(d_streams_, 0, MAX_M * hc_dim * sizeof(__half)));
    HIP_CHECK(hipMemset(d_engram_vec_, 0, MAX_M * D * sizeof(__half)));

    // MoE scratch sized for MAX_M=4 (~320 KiB, stays in L2)
    moe_scratch_.router_logits = gpu_alloc<float>(MAX_M * 256);
    moe_scratch_.topk_ids      = gpu_alloc<int32_t>(MAX_M * 8);
    moe_scratch_.topk_weights  = gpu_alloc<float>(MAX_M * 8);
    moe_scratch_.shared_gate   = gpu_alloc<float>(MAX_M);
    moe_scratch_.inter_rot     = gpu_alloc<__half>(MAX_M * 9 * 512);
    moe_scratch_.down_partials = gpu_alloc<float>(MAX_M * 9 * D);

    // Paged INT4 KV Cache + QSA Compressed Indexer Cache + QSA Split-K scratch
    max_kv_pages_ = (cfg_.max_seq_len + cfg_.qsa.page_tokens - 1) / cfg_.qsa.page_tokens;
    max_compressed_blocks_ = max_kv_pages_ * (cfg_.qsa.page_tokens / cfg_.qsa.indexer_compress_ratio);
    d_page_table_ = gpu_alloc<int32_t>(max_kv_pages_);
    restore_identity_page_table();

    const int sel_cap = std::max(cfg_.qsa.indexer_budget, cfg_.qsa.indexer_block_budget) + 2;
    d_selected_blocks_ = gpu_alloc<int32_t>(sel_cap);
    std::vector<int32_t> sel(static_cast<size_t>(sel_cap));
    for (int i = 0; i < sel_cap; ++i) sel[static_cast<size_t>(i)] = i;
    HIP_CHECK(hipMemcpy(d_selected_blocks_, sel.data(),
                        static_cast<size_t>(sel_cap) * sizeof(int32_t), hipMemcpyHostToDevice));
    d_idx_scores_ = gpu_alloc<float>(max_compressed_blocks_);

    d_qsa_split_o_  = gpu_alloc<float>(MAX_M * cfg_.qsa.num_q_heads * 32 * 256);
    d_qsa_split_ml_ = gpu_alloc<float>(MAX_M * cfg_.qsa.num_q_heads * 32 * 2);

    d_dn_states_.resize(cfg_.num_layers, nullptr);
    d_conv_states_.resize(cfg_.num_layers, nullptr);
    d_k_pages_.resize(cfg_.num_layers, nullptr);
    d_v_pages_.resize(cfg_.num_layers, nullptr);
    d_idx_k_caches_.resize(cfg_.num_layers, nullptr);
    d_idx_k_tails_.resize(cfg_.num_layers, nullptr);

    // Compute single contiguous GPU recurrent state slab (PLE dilated-3 conv + 30x DeltaNet + 30x conv + 10x QSA tails)
    // Aligned to 256 B cachelines for gfx1201, enabling 1-call reset and 1-burst ~1.5 ms PCIe 5.0 DMA!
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
    recurrent_slab_bytes_ = slab_off;
    d_recurrent_slab_ = gpu_alloc<uint8_t>(recurrent_slab_bytes_);
    HIP_CHECK(hipMemset(d_recurrent_slab_, 0, recurrent_slab_bytes_));

    d_ple_conv_state_ = reinterpret_cast<__half*>(d_recurrent_slab_ + ple_conv_off);

    const size_t groups_per_page = static_cast<size_t>(cfg_.qsa.page_tokens) *
                                   cfg_.qsa.num_kv_heads * (cfg_.qsa.head_dim / 32);
    kv_page_bytes_per_layer_ = groups_per_page * sizeof(Int4Group32);
    const size_t kv_groups = static_cast<size_t>(max_kv_pages_) * groups_per_page;

    d_mtp_k_pages_ = gpu_alloc<Int4Group32>(kv_groups);
    d_mtp_v_pages_ = gpu_alloc<Int4Group32>(kv_groups);
    d_mtp_idx_k_cache_ = gpu_alloc<Int8Vec128>(max_compressed_blocks_);
    d_mtp_idx_k_tail_  = gpu_alloc<QsaIndexerTailState>(1);
    HIP_CHECK(hipMemset(d_mtp_k_pages_, 0x77, kv_groups * sizeof(Int4Group32)));
    HIP_CHECK(hipMemset(d_mtp_v_pages_, 0x77, kv_groups * sizeof(Int4Group32)));
    HIP_CHECK(hipMemset(d_mtp_idx_k_cache_, 0, static_cast<size_t>(max_compressed_blocks_) * sizeof(Int8Vec128)));
    HIP_CHECK(hipMemset(d_mtp_idx_k_tail_, 0, sizeof(QsaIndexerTailState)));

    std::vector<Int4Group32*> full_k_list;
    std::vector<Int4Group32*> full_v_list;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        bool is_full = ((l + 1) % cfg_.full_attention_interval == 0);
        if (is_full) {
            d_k_pages_[l] = gpu_alloc<Int4Group32>(kv_groups);
            d_v_pages_[l] = gpu_alloc<Int4Group32>(kv_groups);
            d_idx_k_caches_[l] = gpu_alloc<Int8Vec128>(max_compressed_blocks_);
            d_idx_k_tails_[l]  = reinterpret_cast<QsaIndexerTailState*>(d_recurrent_slab_ + idx_tail_offs[l]);
            HIP_CHECK(hipMemset(d_k_pages_[l], 0x77, kv_groups * sizeof(Int4Group32)));
            HIP_CHECK(hipMemset(d_v_pages_[l], 0x77, kv_groups * sizeof(Int4Group32)));
            HIP_CHECK(hipMemset(d_idx_k_caches_[l], 0,
                                static_cast<size_t>(max_compressed_blocks_) * sizeof(Int8Vec128)));
            full_k_list.push_back(d_k_pages_[l]);
            full_v_list.push_back(d_v_pages_[l]);
        } else {
            d_dn_states_[l]   = reinterpret_cast<float*>(d_recurrent_slab_ + dn_offs[l]);
            d_conv_states_[l] = reinterpret_cast<__half*>(d_recurrent_slab_ + conv_offs[l]);
        }
    }

    prefix_cache_.init(cfg_.prefix_cache, max_kv_pages_, cfg_.qsa.page_tokens,
                       recurrent_slab_bytes_, kv_page_bytes_per_layer_,
                       std::move(full_k_list), std::move(full_v_list));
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

    // Allocate shared prototype weight slabs (~700 MB total) with deterministic non-zero values
    // so all 40 layers exercise exact Qwen4-35B-A3B shapes, GDDR6 traffic, and token-sensitive outputs.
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
    // Give lm_head.svh distinct per-token scales in synthetic mode so argmax varies smoothly with hidden state!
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

    // Layer-1 PLE / Engram fusion weights (exact Qwen4 layers.1.ple.* dimensions: 4 HC branches x 2048 = 8192)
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

    // Initialize pinned embed vector
    load_embed_row_to_pinned(0);
}

void Qwen4DecodeEngine::load_embed_rows_to_pinned(const int32_t* token_ids, int M) {
    const int D = cfg_.hidden_size;
    uint16_t* dst_base = reinterpret_cast<uint16_t*>(h_pinned_embed_);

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

    // Synthetic mode: fast deterministic token-dependent FP16 embeddings so different prompts
    // exercise genuinely distinct KV / DeltaNet states and logits (critical for parity tests!).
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

void Qwen4DecodeEngine::load_embed_row_to_pinned(int32_t token_id) {
    load_embed_rows_to_pinned(&token_id, 1);
}

void Qwen4DecodeEngine::stage_step_meta_and_pos(int start_pos, int M, hipStream_t stream) {
    for (int m = 0; m < M; ++m) {
        const int p = start_pos + m;
        h_pinned_pos_ids_[m * 3 + 0] = p;
        h_pinned_pos_ids_[m * 3 + 1] = p;
        h_pinned_pos_ids_[m * 3 + 2] = p;
    }
    const int seq_len = start_pos + 1;
    const int max_seq = start_pos + M;
    const int complete_groups = max_seq / cfg_.qsa.indexer_compress_ratio;
    const bool has_tail = ((max_seq % cfg_.qsa.indexer_compress_ratio) != 0);
    const int num_sel = std::min(complete_groups, cfg_.qsa.indexer_block_budget) + (has_tail ? 1 : 0);

    h_pinned_step_meta_->start_pos       = start_pos;
    h_pinned_step_meta_->start_seq_len   = seq_len;
    h_pinned_step_meta_->num_selected    = num_sel;
    h_pinned_step_meta_->complete_groups = complete_groups;

    HIP_CHECK(hipMemcpyAsync(d_pos_ids_, h_pinned_pos_ids_,
                             static_cast<size_t>(M) * 3 * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(d_step_meta_, h_pinned_step_meta_,
                             sizeof(QsaStepMeta),
                             hipMemcpyHostToDevice, stream));
}

void Qwen4DecodeEngine::load_from_checkpoint(
    const std::string& model_dir,
    const Qwen4ModelConfig& cfg)
{
    free_all();
    cfg_ = cfg;
    owned_repo_ = std::make_unique<SafetensorsRepo>();
    owned_repo_->open(model_dir);
    const SafetensorsRepo& repo = *owned_repo_;

    std::printf("[LOADER] Opened %zu shards (%zu tensors) from %s\n",
                repo.num_shards(), repo.num_tensors(), model_dir.c_str());

    allocate_runtime_buffers();

    auto upload_fp16_tensor = [&](const std::string& name, size_t expected_elems) -> const __half* {
        const TensorMeta* m = repo.find(name);
        if (!m) throw std::runtime_error("Missing tensor: " + name);
        __half* dst = gpu_alloc<__half>(expected_elems);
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
        float* dst = gpu_alloc<float>(expected_elems);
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
        return {dt, dsuh, dsvh, g.K, g.N, g.bpw};
    };

    // 1. Zero-copy mmap embed_tokens (1.02 GiB stays on host, 4 KiB DMA/token)
    if (const TensorMeta* emb = repo.find("model.language_model.embed_tokens.weight")) {
        host_embed_bf16_ = static_cast<const uint16_t*>(repo.data_ptr(*emb));
    }

    // 2. Mount Layer-1 Engram 40.96 GB table (read-only O_DIRECT 4 KiB pages — ZERO SSD writes if engram.bin exists!)
    const std::string engram_path = (fs::path(model_dir) / "engram.bin").string();
    uint64_t total_engram_rows = 0;
    const size_t entry_bytes = 128u * sizeof(uint16_t);  // 128 BF16 per head = 256 B (16 rows per 4 KiB page)
    if (!fs::exists(engram_path)) {
        bool has_shards = (repo.find("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") != nullptr);
        if (has_shards) {
            std::printf("[LOADER] Packing 128 Engram shards -> %s (4 KiB aligned for io_uring)...\n",
                        engram_path.c_str());
            std::ofstream ofs(engram_path, std::ios::binary | std::ios::trunc);
            for (int s = 0; s < 128; ++s) {
                std::string k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                                std::to_string(s) + ".weight";
                if (const TensorMeta* m = repo.find(k)) {
                    ofs.write(static_cast<const char*>(repo.data_ptr(*m)),
                              static_cast<std::streamsize>(m->nbytes));
                    total_engram_rows += m->nbytes / entry_bytes;
                }
            }
        }
    } else {
        total_engram_rows = fs::file_size(engram_path) / entry_bytes;
    }

    if (total_engram_rows > 0) {
        EngramConfig ecfg;
        ecfg.lru_cache_bytes = 8ULL << 30;  // 8 GiB S3-FIFO 4 KiB-page cache on 22 GiB RAM host
        ecfg.qwen4_concat_mode = true;
        ecfg.head_dim = 128;
        ecfg.eos_token_id = cfg_.eos_token_id;
        const std::string ple_emb = "model.language_model.layers." + std::to_string(cfg_.ple_layer_id) +
                                    ".ple.ple_embedding.";
        if (const TensorMeta* m = repo.find(ple_emb + "layer_multipliers")) {
            std::memcpy(ecfg.layer_multipliers, repo.data_ptr(*m), sizeof(ecfg.layer_multipliers));
        }
        if (const TensorMeta* m = repo.find(ple_emb + "ngram_heads_vocab_sizes")) {
            std::memcpy(ecfg.head_vocab_sizes, repo.data_ptr(*m), sizeof(ecfg.head_vocab_sizes));
        }
        if (const TensorMeta* m = repo.find(ple_emb + "ngram_heads_offsets")) {
            std::memcpy(ecfg.head_offsets, repo.data_ptr(*m), sizeof(ecfg.head_offsets));
        }
        owned_engram_ = std::make_unique<TieredEngramStore>();
        owned_engram_->init(engram_path, total_engram_rows, ecfg);
        engram_ = owned_engram_.get();
        std::printf("[LOADER] Mounted TieredEngramStore (Qwen4 exact 16x128 concat): %llu rows (%.2f GB NVMe + 8 GiB S3-FIFO)\n",
                    static_cast<unsigned long long>(total_engram_rows),
                    static_cast<double>(total_engram_rows * entry_bytes) / 1e9);
    }

    // 3. Upload all 40 layers into RX 9070 XT VRAM
    const int D = cfg_.hidden_size;
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * D;
    const int I = 512;
    const int E = 256;

    auto upload_hc = [&](const std::string& hc_pfx) -> HyperConnWeightsGpu {
        HyperConnWeightsGpu hc;
        hc.hc_norm        = upload_fp16_tensor(hc_pfx + "hc_norm.weight", hc_dim);
        hc.input_mix_down = upload_exl3(hc_pfx + "input_mix_weight_down");
        hc.input_mix_up   = upload_exl3(hc_pfx + "input_mix_weight_up");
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
        // Dynamically inspect per-layer routed expert BPW (supports mixed 2,2,3 / 3,3,3 / 2,2,4 / etc.)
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
        moe.router_weight      = upload_fp16_tensor(lp + "mlp.gate.weight", E * D);
        moe.shared_gate_weight = upload_fp16_tensor(lp + "mlp.shared_expert_gate.weight", D);

        const size_t layer_gate_u16 = static_cast<size_t>(D / 16) * (I / 16) * 16 * moe.gate_bpw;
        const size_t layer_up_u16   = static_cast<size_t>(D / 16) * (I / 16) * 16 * moe.up_bpw;
        const size_t layer_dn_u16   = static_cast<size_t>(I / 16) * (D / 16) * 16 * moe.down_bpw;

        uint16_t* gt = gpu_alloc<uint16_t>(E * layer_gate_u16);
        uint16_t* ut = gpu_alloc<uint16_t>(E * layer_up_u16);
        uint16_t* dt = gpu_alloc<uint16_t>(E * layer_dn_u16);
        __half* gsuh = gpu_alloc<__half>(E * D); __half* gsvh = gpu_alloc<__half>(E * I);
        __half* usuh = gpu_alloc<__half>(E * D); __half* usvh = gpu_alloc<__half>(E * I);
        __half* dsuh = gpu_alloc<__half>(E * I); __half* dsvh = gpu_alloc<__half>(E * D);

        auto copy_exl3_into_slab = [&](const std::string& pfx, uint16_t* t_dst, size_t max_u16,
                                       __half* suh_dst, __half* svh_dst) {
            Exl3TensorGroup g;
            if (!repo.get_exl3_group(pfx, g)) throw std::runtime_error("Missing expert: " + pfx);
            if (g.trellis->nbytes != max_u16 * 2) {
                throw std::runtime_error("Unexpected trellis size for " + pfx);
            }
            HIP_CHECK(hipMemcpy(t_dst, repo.data_ptr(*g.trellis), g.trellis->nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(suh_dst, repo.data_ptr(*g.suh), g.suh->nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(svh_dst, repo.data_ptr(*g.svh), g.svh->nbytes, hipMemcpyHostToDevice));
        };

        for (int e = 0; e < E; ++e) {
            std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            copy_exl3_into_slab(ep + "gate_proj", gt + e * layer_gate_u16, layer_gate_u16, gsuh + e * D, gsvh + e * I);
            copy_exl3_into_slab(ep + "up_proj",   ut + e * layer_up_u16,   layer_up_u16,   usuh + e * D, usvh + e * I);
            copy_exl3_into_slab(ep + "down_proj", dt + e * layer_dn_u16,   layer_dn_u16,   dsuh + e * I, dsvh + e * D);
        }

        moe.gate_trellis = gt; moe.gate_suh = gsuh; moe.gate_svh = gsvh;
        moe.up_trellis   = ut; moe.up_suh   = usuh; moe.up_svh   = usvh;
        moe.down_trellis = dt; moe.down_suh = dsuh; moe.down_svh = dsvh;

        auto sg = upload_exl3(lp + "mlp.shared_expert.gate_proj");
        auto su = upload_exl3(lp + "mlp.shared_expert.up_proj");
        auto sd = upload_exl3(lp + "mlp.shared_expert.down_proj");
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
        if (repo.find(ple_pfx + "key_proj.trellis") != nullptr) {
            const size_t ple_dim = static_cast<size_t>(cfg_.hc_count) * D;
            ple_.key_proj     = upload_exl3(ple_pfx + "key_proj");
            ple_.value_proj   = upload_exl3(ple_pfx + "value_proj");
            ple_.norm_query_w = upload_fp16_tensor(ple_pfx + "norm_query.weight", ple_dim);
            ple_.norm_key_w   = upload_fp16_tensor(ple_pfx + "norm_key.weight",   ple_dim);
            ple_.norm_conv_w  = upload_fp16_tensor(ple_pfx + "norm_conv.weight",  ple_dim);
            ple_.conv1d_w     = upload_fp16_tensor(ple_pfx + "conv1d.weight",     ple_dim * 4);
            ple_.loaded       = true;
        }
    }

    // 4. Load real mtp.layers.0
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
        moe.router_weight      = upload_fp16_tensor(mp + "mlp.gate.weight", E * D);
        moe.shared_gate_weight = upload_fp16_tensor(mp + "mlp.shared_expert_gate.weight", D);

        const size_t mtp_g_u16  = static_cast<size_t>(D / 16) * (I / 16) * 16 * moe.gate_bpw;
        const size_t mtp_u_u16  = static_cast<size_t>(D / 16) * (I / 16) * 16 * moe.up_bpw;
        const size_t mtp_dn_u16 = static_cast<size_t>(I / 16) * (D / 16) * 16 * moe.down_bpw;
        uint16_t* gt = gpu_alloc<uint16_t>(E * mtp_g_u16);
        uint16_t* ut = gpu_alloc<uint16_t>(E * mtp_u_u16);
        uint16_t* dt = gpu_alloc<uint16_t>(E * mtp_dn_u16);
        __half* gsuh = gpu_alloc<__half>(E * D); __half* gsvh = gpu_alloc<__half>(E * I);
        __half* usuh = gpu_alloc<__half>(E * D); __half* usvh = gpu_alloc<__half>(E * I);
        __half* dsuh = gpu_alloc<__half>(E * I); __half* dsvh = gpu_alloc<__half>(E * D);

        auto copy_mtp_ex = [&](const std::string& pfx, uint16_t* t_dst, __half* suh_dst, __half* svh_dst) {
            Exl3TensorGroup g;
            if (!repo.get_exl3_group(pfx, g)) throw std::runtime_error("Missing MTP expert: " + pfx);
            HIP_CHECK(hipMemcpy(t_dst, repo.data_ptr(*g.trellis), g.trellis->nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(suh_dst, repo.data_ptr(*g.suh), g.suh->nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(svh_dst, repo.data_ptr(*g.svh), g.svh->nbytes, hipMemcpyHostToDevice));
        };
        for (int e = 0; e < E; ++e) {
            std::string ep = mp + "mlp.experts." + std::to_string(e) + ".";
            copy_mtp_ex(ep + "gate_proj", gt + e * mtp_g_u16,  gsuh + e * D, gsvh + e * I);
            copy_mtp_ex(ep + "up_proj",   ut + e * mtp_u_u16,  usuh + e * D, usvh + e * I);
            copy_mtp_ex(ep + "down_proj", dt + e * mtp_dn_u16, dsuh + e * I, dsvh + e * D);
        }
        moe.gate_trellis = gt; moe.gate_suh = gsuh; moe.gate_svh = gsvh;
        moe.up_trellis   = ut; moe.up_suh   = usuh; moe.up_svh   = usvh;
        moe.down_trellis = dt; moe.down_suh = dsuh; moe.down_svh = dsvh;

        auto sg = upload_exl3(mp + "mlp.shared_expert.gate_proj");
        auto su = upload_exl3(mp + "mlp.shared_expert.up_proj");
        auto sd = upload_exl3(mp + "mlp.shared_expert.down_proj");
        moe.shared_gate_trellis = sg.trellis; moe.shared_gate_suh = sg.suh; moe.shared_gate_svh = sg.svh;
        moe.shared_up_trellis   = su.trellis; moe.shared_up_suh   = su.suh; moe.shared_up_svh   = su.svh;
        moe.shared_down_trellis = sd.trellis; moe.shared_down_suh = sd.suh; moe.shared_down_svh = sd.svh;
        has_mtp_layer_ = true;
    }

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("[LOADER] 40 layers + lm_head%s loaded! VRAM free: %.2f / %.2f GiB\n",
                has_mtp_layer_ ? " + mtp.layers.0" : "",
                free_b / 1073741824.0, total_b / 1073741824.0);
}

void Qwen4DecodeEngine::run_hc_mix_in(const HyperConnWeightsGpu& hc, int M, hipStream_t stream) {
    const int D = cfg_.hidden_size;
    const int hc_dim = cfg_.hc_count * D;
    rmsnorm_centered_grouped_fp16(d_streams_, hc.hc_norm, d_hc_normed_, M, cfg_.hc_count, D, cfg_.rms_eps, stream);
    exl3_gemv_forward(hc.input_mix_down, d_hc_normed_, d_hc_mid_, d_x_rot_, d_partial_, M, stream);
    silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
    exl3_gemv_forward(hc.input_mix_up, d_hc_mid_, d_hc_mix_logits_, d_x_rot_, d_partial_, M, stream);
    hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
    hc_block_inject_proj_fp16(d_hc_normed_, hc.block_inject_w, d_hc_inject_w_, M, hc_dim, stream);
}

void Qwen4DecodeEngine::run_final_hc_mixer(int M, hipStream_t stream) {
    const int D = cfg_.hidden_size;
    const int hc_dim = cfg_.hc_count * D;
    rmsnorm_centered_grouped_fp16(d_streams_, final_hc_mixer_.hc_norm, d_hc_normed_,
                                  M, cfg_.hc_count, D, cfg_.rms_eps, stream);
    dense_gemv_fp16(d_hc_normed_, final_hc_mixer_.input_mix_down, d_hc_mid_, M, hc_dim, 256, stream);
    silu_scale_inplace_fp16(d_hc_mid_, M * 256, 1.0f / static_cast<float>(cfg_.hc_count), stream);
    dense_gemv_fp16(d_hc_mid_, final_hc_mixer_.input_mix_up, d_hc_mix_logits_, M, 256, hc_dim, stream);
    hc_gated_mix_mean_fp16(d_hc_normed_, d_hc_mix_logits_, d_x_norm_, M, D, stream);
}

void Qwen4DecodeEngine::run_layer_devpos(int l, hipStream_t stream) {
    const auto& lw = layers_[l];
    const int D = cfg_.hidden_size;

    // 0. Layer-1 PLE / Engram gated dilated-3 conv1d fusion (runs BEFORE attn_hyper_connection!)
    if (l == cfg_.ple_layer_id && engram_ != nullptr && ple_.loaded) {
        exl3_gemv_forward(ple_.key_proj,   d_engram_vec_, d_ple_key_, d_x_rot_, d_partial_, 1, stream);
        exl3_gemv_forward(ple_.value_proj, d_engram_vec_, d_ple_val_, d_x_rot_, d_partial_, 1, stream);
        ple_qwen4_fuse_fp16(
            d_streams_, d_ple_key_, d_ple_val_,
            ple_.norm_query_w, ple_.norm_key_w, ple_.norm_conv_w,
            ple_.conv1d_w, d_ple_conv_state_,
            1, cfg_.hc_count, D, cfg_.rms_eps, stream);
    }

    // 1. Attention / Linear-Attention Block (exact Qwen4MoeTextGatedResidual)
    run_hc_mix_in(lw.attn_hc, 1, stream);

    if (!lw.is_full_attn) {
        const auto& la = lw.linear_attn;
        exl3_gemv_forward(la.in_proj_qkv, d_x_norm_, d_qkv_, d_x_rot_, d_partial_, 1, stream);
        exl3_gemv_forward(la.in_proj_z,   d_x_norm_, d_z_,   d_x_rot_, d_partial_, 1, stream);
        deltanet_conv1d_silu_step(d_qkv_, la.conv1d_w, d_conv_states_[l], d_qkv_conv_, 8192, stream);
        deltanet_proj_ab_fp16(d_x_norm_, la.in_proj_a_w, la.in_proj_b_w,
                              d_a_, d_b_, 1, D, cfg_.deltanet.num_v_heads, stream);
        deltanet_recurrent_decode_step(
            d_qkv_conv_,          // q: [16, 128]
            d_qkv_conv_ + 2048,   // k: [16, 128]
            d_qkv_conv_ + 4096,   // v: [32, 128]
            d_z_, d_a_, d_b_, la.A_log, la.dt_bias, la.norm_w,
            d_dn_states_[l], d_dn_out_, cfg_.deltanet, stream);
        exl3_gemv_forward(la.out_proj, d_dn_out_, d_sub_out_, d_x_rot_, d_partial_, 1, stream);
    } else {
        const auto& fa = lw.full_attn;
        exl3_gemv_forward(fa.q_proj, d_x_norm_, d_q_raw_, d_x_rot_, d_partial_, 1, stream);
        qsa_split_q_gate_fp16(d_q_raw_, d_q_, d_attn_gate_, 1, cfg_.qsa.num_q_heads, 256, stream);
        exl3_gemv_forward(fa.k_proj, d_x_norm_, d_k_, d_x_rot_, d_partial_, 1, stream);
        exl3_gemv_forward(fa.v_proj, d_x_norm_, d_v_, d_x_rot_, d_partial_, 1, stream);
        rmsnorm_centered_fp16(d_q_, fa.q_norm, d_q_, cfg_.qsa.num_q_heads, 256, cfg_.rms_eps, stream);
        rmsnorm_centered_fp16(d_k_, fa.k_norm, d_k_, cfg_.qsa.num_kv_heads, 256, cfg_.rms_eps, stream);
        mrope_interleaved_partial_fp16(d_q_, d_k_, d_pos_ids_, 1,
                                       cfg_.qsa.num_q_heads, cfg_.qsa.num_kv_heads,
                                       256, 64, cfg_.rope_theta, stream);
        kv_cache_append_int4_batch_devpos(d_k_, d_v_, d_page_table_, d_k_pages_[l], d_v_pages_[l],
                                          d_step_meta_, 1, cfg_.qsa, stream);
        if (fa.has_indexer && d_idx_k_caches_[l] != nullptr && d_idx_k_tails_[l] != nullptr) {
            exl3_gemv_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_partial_, 1, stream);
            qsa_indexer_step_devpos(
                d_idx_qk_, fa.idx_q_norm, fa.idx_k_norm, d_pos_ids_, d_page_table_,
                d_step_meta_, 0, 1,
                d_idx_k_tails_[l], d_idx_k_caches_[l], d_idx_q_scratch_,
                d_idx_scores_, d_selected_blocks_, cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream);
        }
        qsa_sparse_flash_decode_int4_batch_devpos(d_q_, d_page_table_, d_k_pages_[l], d_v_pages_[l],
                                                  d_selected_blocks_, d_step_meta_, 1,
                                                  d_qsa_split_o_, d_qsa_split_ml_, d_attn_out_,
                                                  cfg_.qsa, 32, stream);
        qsa_apply_sigmoid_gate_fp16(d_attn_out_, d_attn_gate_, cfg_.qsa.num_q_heads * 256, stream);
        exl3_gemv_forward(fa.o_proj, d_attn_out_, d_sub_out_, d_x_rot_, d_partial_, 1, stream);
    }
    hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, 1, D, stream);

    // 2. Fused 256-Expert MoE Block (exact Qwen4MoeTextGatedResidual)
    run_hc_mix_in(lw.mlp_hc, 1, stream);
    moe_decode_exl3_forward(lw.moe, d_x_norm_, d_sub_out_, moe_scratch_, stream);
    hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, 1, D, stream);
}

void Qwen4DecodeEngine::run_layer_batch(
    const LayerWeightsGpu& lw, int l, int pos, int M,
    float* dn_state, __half* conv_state,
    Int4Group32* k_pages, Int4Group32* v_pages,
    Int8Vec128* idx_k_cache, QsaIndexerTailState* idx_k_tail,
    hipStream_t stream, bool use_devpos)
{
    const int D = cfg_.hidden_size;

    // 0. Layer-1 PLE / Engram gated dilated-3 conv1d fusion (runs BEFORE attn_hyper_connection!)
    if (l == cfg_.ple_layer_id && engram_ != nullptr && ple_.loaded) {
        exl3_gemv_forward(ple_.key_proj,   d_engram_vec_, d_ple_key_, d_x_rot_, d_partial_, M, stream);
        exl3_gemv_forward(ple_.value_proj, d_engram_vec_, d_ple_val_, d_x_rot_, d_partial_, M, stream);
        ple_qwen4_fuse_fp16(
            d_streams_, d_ple_key_, d_ple_val_,
            ple_.norm_query_w, ple_.norm_key_w, ple_.norm_conv_w,
            ple_.conv1d_w, d_ple_conv_state_,
            M, cfg_.hc_count, D, cfg_.rms_eps, stream);
    }

    run_hc_mix_in(lw.attn_hc, M, stream);

    if (!lw.is_full_attn) {
        const auto& la = lw.linear_attn;
        exl3_gemv_forward(la.in_proj_qkv, d_x_norm_, d_qkv_, d_x_rot_, d_partial_, M, stream);
        exl3_gemv_forward(la.in_proj_z,   d_x_norm_, d_z_,   d_x_rot_, d_partial_, M, stream);
        deltanet_conv1d_silu_batch(d_qkv_, la.conv1d_w, conv_state, d_qkv_conv_, M, 8192, stream);
        deltanet_proj_ab_fp16(d_x_norm_, la.in_proj_a_w, la.in_proj_b_w,
                              d_a_, d_b_, M, D, cfg_.deltanet.num_v_heads, stream);
        deltanet_recurrent_decode_batch(
            d_qkv_conv_, d_z_, d_a_, d_b_, la.A_log, la.dt_bias, la.norm_w,
            dn_state, d_dn_out_, M, cfg_.deltanet, stream);
        exl3_gemv_forward(la.out_proj, d_dn_out_, d_sub_out_, d_x_rot_, d_partial_, M, stream);
    } else {
        const auto& fa = lw.full_attn;
        exl3_gemv_forward(fa.q_proj, d_x_norm_, d_q_raw_, d_x_rot_, d_partial_, M, stream);
        qsa_split_q_gate_fp16(d_q_raw_, d_q_, d_attn_gate_, M, cfg_.qsa.num_q_heads, 256, stream);
        exl3_gemv_forward(fa.k_proj, d_x_norm_, d_k_, d_x_rot_, d_partial_, M, stream);
        exl3_gemv_forward(fa.v_proj, d_x_norm_, d_v_, d_x_rot_, d_partial_, M, stream);
        rmsnorm_centered_fp16(d_q_, fa.q_norm, d_q_, M * cfg_.qsa.num_q_heads, 256, cfg_.rms_eps, stream);
        rmsnorm_centered_fp16(d_k_, fa.k_norm, d_k_, M * cfg_.qsa.num_kv_heads, 256, cfg_.rms_eps, stream);
        mrope_interleaved_partial_fp16(d_q_, d_k_, d_pos_ids_, M,
                                       cfg_.qsa.num_q_heads, cfg_.qsa.num_kv_heads,
                                       256, 64, cfg_.rope_theta, stream);
        if (use_devpos) {
            kv_cache_append_int4_batch_devpos(d_k_, d_v_, d_page_table_, k_pages, v_pages,
                                              d_step_meta_, M, cfg_.qsa, stream);
            if (fa.has_indexer && idx_k_cache != nullptr && idx_k_tail != nullptr) {
                exl3_gemv_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_partial_, M, stream);
                qsa_indexer_step_devpos(
                    d_idx_qk_, fa.idx_q_norm, fa.idx_k_norm, d_pos_ids_, d_page_table_,
                    d_step_meta_, 0, M,
                    idx_k_tail, idx_k_cache, d_idx_q_scratch_,
                    d_idx_scores_, d_selected_blocks_, cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream);
            }
            qsa_sparse_flash_decode_int4_batch_devpos(d_q_, d_page_table_, k_pages, v_pages,
                                                      d_selected_blocks_, d_step_meta_, M,
                                                      d_qsa_split_o_, d_qsa_split_ml_, d_attn_out_,
                                                      cfg_.qsa, 32, stream);
        } else {
            kv_cache_append_int4_batch(d_k_, d_v_, d_page_table_, k_pages, v_pages, pos, M, cfg_.qsa, stream);
            if (fa.has_indexer && idx_k_cache != nullptr && idx_k_tail != nullptr) {
                exl3_gemv_forward(fa.index_qk_proj, d_x_norm_, d_idx_qk_, d_x_rot_, d_partial_, M, stream);
                qsa_indexer_step_devpos(
                    d_idx_qk_, fa.idx_q_norm, fa.idx_k_norm, d_pos_ids_, d_page_table_,
                    nullptr, pos, M,
                    idx_k_tail, idx_k_cache, d_idx_q_scratch_,
                    d_idx_scores_, d_selected_blocks_, cfg_.qsa, cfg_.rms_eps, cfg_.rope_theta, stream);
            }
            int seq_len = pos + 1;
            int max_seq = pos + M;
            int complete_groups = max_seq / cfg_.qsa.indexer_compress_ratio;
            bool has_tail = ((max_seq % cfg_.qsa.indexer_compress_ratio) != 0);
            int num_sel = std::min(complete_groups, cfg_.qsa.indexer_block_budget) + (has_tail ? 1 : 0);
            qsa_sparse_flash_decode_int4_batch(d_q_, d_page_table_, k_pages, v_pages,
                                               d_selected_blocks_, num_sel, seq_len, M,
                                               d_qsa_split_o_, d_qsa_split_ml_, d_attn_out_,
                                               cfg_.qsa, 32, stream);
        }
        qsa_apply_sigmoid_gate_fp16(d_attn_out_, d_attn_gate_, M * cfg_.qsa.num_q_heads * 256, stream);
        exl3_gemv_forward(fa.o_proj, d_attn_out_, d_sub_out_, d_x_rot_, d_partial_, M, stream);
    }
    hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, M, D, stream);

    run_hc_mix_in(lw.mlp_hc, M, stream);
    moe_decode_exl3_batch(lw.moe, d_x_norm_, d_sub_out_, moe_scratch_, M, stream);
    hc_inject_add_dynamic_fp16(d_streams_, d_sub_out_, d_hc_inject_w_, M, D, stream);
}

void Qwen4DecodeEngine::run_segment_0_1(int M, hipStream_t stream) {
    // Cleanly broadcast the incoming token embedding(s) across all 4 Hyper-Connection streams!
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

void Qwen4DecodeEngine::run_segment_2_39(int M, bool run_head, hipStream_t stream) {
    for (int l = cfg_.ple_layer_id; l < cfg_.num_layers; ++l) {
        if (M == 1) {
            run_layer_devpos(l, stream);
        } else {
            run_layer_batch(layers_[l], l, 0, M,
                            d_dn_states_[l], d_conv_states_[l],
                            d_k_pages_[l], d_v_pages_[l],
                            d_idx_k_caches_[l], d_idx_k_tails_[l], stream, /*use_devpos=*/true);
        }
    }
    if (run_head) {
        run_final_hc_mixer(M, stream);
        exl3_gemv_forward(lm_head_, d_x_norm_, d_logits_, d_x_rot_, nullptr, M, stream);
        if (M == 1) {
            argmax_fp16(d_logits_, cfg_.vocab_size, h_pinned_out_tok_, d_argmax_vals_, d_argmax_ids_, stream);
        } else {
            argmax_fp16_batch(d_logits_, M, cfg_.vocab_size, h_pinned_out_tok_,
                              d_argmax_vals_, d_argmax_ids_, stream);
        }
    }
}

int32_t Qwen4DecodeEngine::decode_step(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur, int pos,
    bool use_hip_graph, const SamplingParams* sampling, uint64_t step_rng_salt)
{
    // 1. Kick off async CPU Engram prefetch + io_uring + PCIe 5.0 DMA at t=0
    if (engram_ != nullptr) {
        engram_->prefetch_async(tok_m2, tok_m1, tok_cur, d_engram_vec_, dma_stream_, engram_ready_ev_);
    }

    // 2. Stage device-side position metadata + 4 KiB token embedding
    stage_step_meta_and_pos(pos, 1, compute_stream_);
    HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_, cfg_.hidden_size * sizeof(__half),
                             hipMemcpyHostToDevice, compute_stream_));

    // 3. Execute Layer 0 (overlapping with CPU Engram lookup + NVMe io_uring!)
    //    HIP Graphs are 100% position-independent: captured ONCE and reused across all positions!
    if (use_hip_graph) {
        if (!graph_seg0_.is_captured()) {
            graph_seg0_.capture(compute_stream_, [&](hipStream_t s) { run_segment_0_1(1, s); });
            graph_seg1_.capture(compute_stream_, [&](hipStream_t s) { run_segment_2_39(1, true, s); });
            hip_graph_captures_ += 2;
        }
        graph_seg0_.launch(compute_stream_);
    } else {
        run_segment_0_1(1, compute_stream_);
    }

    // 4. Sync Layer 1 compute_stream on Engram DMA ready event
    if (engram_ != nullptr) {
        engram_->wait_prefetch_submitted();
        HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
    }

    // 5. Execute Layers 1..39 + lm_head + argmax
    if (use_hip_graph) {
        graph_seg1_.launch(compute_stream_);
    } else {
        run_segment_2_39(1, true, compute_stream_);
    }

    // 6. Optional stochastic / penalized sampling on d_logits_ (runs in ~25 us without recapturing HIP Graph!)
    if (sampling != nullptr) {
        const bool need_sampler = (sampling->temperature > 0.0f) ||
                                  (sampling->presence_penalty != 0.0f) ||
                                  (sampling->repetition_penalty != 1.0f);
        if (need_sampler) {
            sample_logits_fp16(d_logits_, d_seen_mask_, cfg_.vocab_size,
                               *sampling, step_rng_salt, h_pinned_out_tok_,
                               d_argmax_vals_, d_argmax_ids_, compute_stream_);
        }
    }

    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    return *h_pinned_out_tok_;
}

void Qwen4DecodeEngine::prefill_token_nohead(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur, int pos, bool use_hip_graph)
{
    if (engram_ != nullptr) {
        engram_->prefetch_async(tok_m2, tok_m1, tok_cur, d_engram_vec_, dma_stream_, engram_ready_ev_);
    }

    stage_step_meta_and_pos(pos, 1, compute_stream_);
    HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_, cfg_.hidden_size * sizeof(__half),
                             hipMemcpyHostToDevice, compute_stream_));

    if (use_hip_graph) {
        if (!graph_seg0_.is_captured()) {
            graph_seg0_.capture(compute_stream_, [&](hipStream_t s) { run_segment_0_1(1, s); });
            graph_seg1_.capture(compute_stream_, [&](hipStream_t s) { run_segment_2_39(1, true, s); });
            hip_graph_captures_ += 2;
        }
        if (!graph_prefill_m1_seg1_.is_captured()) {
            graph_prefill_m1_seg1_.capture(compute_stream_, [&](hipStream_t s) {
                run_segment_2_39(1, /*run_head=*/false, s);
            });
            ++hip_graph_captures_;
        }
        graph_seg0_.launch(compute_stream_);
    } else {
        run_segment_0_1(1, compute_stream_);
    }

    if (engram_ != nullptr) {
        engram_->wait_prefetch_submitted();
        HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
    }

    if (use_hip_graph) {
        graph_prefill_m1_seg1_.launch(compute_stream_);
    } else {
        run_segment_2_39(1, /*run_head=*/false, compute_stream_);
    }
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
}

void Qwen4DecodeEngine::prefill_chunk_m4(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int start_pos, bool use_hip_graph)
{
    if (engram_ != nullptr) {
        engram_->prefetch_batch_async(tok_m2, tok_m1, tok_cur, 4,
                                      d_engram_vec_, dma_stream_, engram_ready_ev_);
    }

    stage_step_meta_and_pos(start_pos, 4, compute_stream_);
    HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_, 4 * cfg_.hidden_size * sizeof(__half),
                             hipMemcpyHostToDevice, compute_stream_));

    if (use_hip_graph) {
        if (!graph_prefill_m4_seg0_.is_captured()) {
            graph_prefill_m4_seg0_.capture(compute_stream_, [&](hipStream_t s) { run_segment_0_1(4, s); });
            graph_prefill_m4_seg1_.capture(compute_stream_, [&](hipStream_t s) {
                run_segment_2_39(4, /*run_head=*/false, s);
            });
            hip_graph_captures_ += 2;
        }
        graph_prefill_m4_seg0_.launch(compute_stream_);
    } else {
        run_segment_0_1(4, compute_stream_);
    }

    if (engram_ != nullptr) {
        engram_->wait_prefetch_submitted();
        HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
    }

    if (use_hip_graph) {
        graph_prefill_m4_seg1_.launch(compute_stream_);
    } else {
        run_segment_2_39(4, /*run_head=*/false, compute_stream_);
    }
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
}

GenerateResult Qwen4DecodeEngine::generate_with_stats(
    const std::vector<int32_t>& prompt_ids,
    const GenerateOptions& opts,
    const std::function<void(int32_t)>& on_token)
{
    GenerateResult res;
    if (prompt_ids.empty()) return res;
    res.prompt_tokens = prompt_ids.size();

    const int max_total_tokens = static_cast<int>(prompt_ids.size()) + std::max(0, opts.max_new_tokens);
    if (max_total_tokens > cfg_.max_seq_len) {
        throw std::runtime_error("generate_with_stats: sequence length exceeds max_seq_len");
    }

    auto t_start = std::chrono::steady_clock::now();

    const bool use_pen = (opts.sampling.presence_penalty != 0.0f) ||
                         (opts.sampling.repetition_penalty != 1.0f);
    if (use_pen && d_seen_mask_ != nullptr) {
        HIP_CHECK(hipMemsetAsync(d_seen_mask_, 0, cfg_.vocab_size, compute_stream_));
    }
    const SamplingParams* samp_ptr =
        (opts.sampling.temperature > 0.0f || use_pen) ? &opts.sampling : nullptr;
    uint64_t rng_step = 0;

    const bool use_pc = opts.use_prefix_cache && prefix_cache_.is_enabled();
    PrefixMatchResult match;
    size_t start_pos = 0;

    if (use_pc) {
        page_table_is_identity_ = false;
        match = prefix_cache_.lookup(prompt_ids, /*allow_exact_match=*/true);
        prefix_cache_.restore(match, prompt_ids.size(), d_recurrent_slab_, d_page_table_, compute_stream_);
        const int needed_pages = (max_total_tokens + cfg_.qsa.page_tokens - 1) / cfg_.qsa.page_tokens;
        prefix_cache_.ensure_active_pages(needed_pages, d_page_table_, compute_stream_);
        start_pos = match.matched_tokens;
        res.cached_tokens = start_pos;
        res.cache_tier = match.tier;
    } else {
        // Clean cold start without prefix cache: zero recurrent slab and ensure identity page table
        prefix_cache_.invalidate_live_state();
        if (!page_table_is_identity_) {
            restore_identity_page_table();
        }
        HIP_CHECK(hipMemsetAsync(d_recurrent_slab_, 0, recurrent_slab_bytes_, compute_stream_));
    }

    int pos = static_cast<int>(start_pos);
    int32_t next_tok = 0;

    if (start_pos == prompt_ids.size() && match.has_next_tok) {
        // 100% exact prompt cache hit — ZERO prefill tokens needed!
        next_tok = match.next_tok;
        res.prefilled_tokens = 0;
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
    } else {
        // Build sorted checkpoint schedule strictly in (start_pos, prompt_ids.size())
        struct CpItem {
            size_t pos;
            bool is_priority;
        };
        std::vector<CpItem> cps;
        if (use_pc) {
            for (size_t cp : opts.checkpoint_positions) {
                if (cp > start_pos && cp < prompt_ids.size() &&
                    cp >= prefix_cache_.config().min_prefix_tokens) {
                    cps.push_back({cp, true});
                }
            }
            const size_t interval = prefix_cache_.config().checkpoint_interval;
            if (interval > 0) {
                size_t next_p = ((start_pos / interval) + 1) * interval;
                while (next_p < prompt_ids.size()) {
                    bool near_priority = false;
                    for (const auto& c : cps) {
                        if (c.pos + 32 >= next_p && next_p + 32 >= c.pos) {
                            near_priority = true;
                            break;
                        }
                    }
                    if (!near_priority && next_p >= prefix_cache_.config().min_prefix_tokens) {
                        cps.push_back({next_p, false});
                    }
                    next_p += interval;
                }
            }
            std::sort(cps.begin(), cps.end(), [](const CpItem& a, const CpItem& b) {
                return a.pos < b.pos;
            });
            // Deduplicate positions (keeping is_priority=true if any duplicate is priority)
            std::vector<CpItem> dedup;
            for (const auto& c : cps) {
                if (!dedup.empty() && dedup.back().pos == c.pos) {
                    dedup.back().is_priority |= c.is_priority;
                } else {
                    dedup.push_back(c);
                }
            }
            cps.swap(dedup);
        }

        // 1. Prompt suffix ingestion (all tokens before the final prompt token skip lm_head!)
        const size_t last_idx = prompt_ids.size() - 1;
        size_t i = start_pos;
        size_t cp_idx = 0;

        while (i < last_idx) {
            size_t seg_end = last_idx;
            bool hit_cp = false;
            bool cp_priority = false;
            if (cp_idx < cps.size() && cps[cp_idx].pos <= last_idx) {
                seg_end = cps[cp_idx].pos;
                hit_cp = true;
                cp_priority = cps[cp_idx].is_priority;
            }

            // Batched M=4 prefill across [i .. seg_end) — skips lm_head + shares weights 4x!
            while (opts.use_batched_prefill && (i + 4 <= seg_end)) {
                int32_t t2[4], t1[4], t0[4];
                for (int m = 0; m < 4; ++m) {
                    size_t idx = i + static_cast<size_t>(m);
                    t2[m] = (idx >= 2) ? prompt_ids[idx - 2] : cfg_.eos_token_id;
                    t1[m] = (idx >= 1) ? prompt_ids[idx - 1] : cfg_.eos_token_id;
                    t0[m] = prompt_ids[idx];
                }
                load_embed_rows_to_pinned(t0, 4);
                prefill_chunk_m4(t2, t1, t0, pos, opts.use_hip_graph);
                pos += 4;
                i += 4;
            }

            // Remaining 1..3 tokens before checkpoint or final prompt token (M=1, no lm_head)
            while (i < seg_end) {
                int32_t t2 = (i >= 2) ? prompt_ids[i - 2] : cfg_.eos_token_id;
                int32_t t1 = (i >= 1) ? prompt_ids[i - 1] : cfg_.eos_token_id;
                int32_t t0 = prompt_ids[i];
                load_embed_row_to_pinned(t0);
                prefill_token_nohead(t2, t1, t0, pos++, opts.use_hip_graph);
                ++i;
            }

            if (hit_cp && i == cps[cp_idx].pos) {
                prefix_cache_.save_snapshot(prompt_ids.data(), i, d_recurrent_slab_,
                                            cp_priority, /*has_next_tok=*/false, -1, compute_stream_);
                ++cp_idx;
            }
        }

        // Final prompt token: run full decode_step (including lm_head + argmax/sampling) -> predicts token 0!
        {
            int32_t t2 = (last_idx >= 2) ? prompt_ids[last_idx - 2] : cfg_.eos_token_id;
            int32_t t1 = (last_idx >= 1) ? prompt_ids[last_idx - 1] : cfg_.eos_token_id;
            int32_t t0 = prompt_ids[last_idx];
            load_embed_row_to_pinned(t0);
            next_tok = decode_step(t2, t1, t0, pos++, opts.use_hip_graph, samp_ptr, rng_step++);
        }
        res.prefilled_tokens = prompt_ids.size() - start_pos;

        // Snapshot end-of-prompt state (with cached greedy next_tok for exact prompt retries!)
        if (use_pc) {
            prefix_cache_.save_snapshot(prompt_ids.data(), prompt_ids.size(), d_recurrent_slab_,
                                        /*is_priority_boundary=*/false,
                                        /*has_next_tok=*/true, next_tok, compute_stream_);
        }
    }

    auto t_first_tok = std::chrono::steady_clock::now();
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first_tok - t_start).count();

    // 2. Autoregressive decode (persistent position-independent HIP Graphs!)
    res.tokens.reserve(static_cast<size_t>(std::max(0, opts.max_new_tokens)));
    std::vector<int32_t> live_seq = prompt_ids;
    live_seq.reserve(prompt_ids.size() + static_cast<size_t>(std::max(0, opts.max_new_tokens)));

    int32_t t2 = (prompt_ids.size() >= 2) ? prompt_ids[prompt_ids.size() - 2] : cfg_.eos_token_id;
    int32_t t1 = prompt_ids.back();
    int32_t t0 = next_tok;
    bool live_has_next = true;
    int32_t live_next = next_tok;

    for (int step = 0; step < opts.max_new_tokens; ++step) {
        if (t0 == opts.eos_id || t0 == opts.im_end_id) break;
        res.tokens.push_back(t0);
        if (on_token) on_token(t0);

        if (step + 1 >= opts.max_new_tokens) {
            // Avoid an extra wasted decode_step past max_new_tokens!
            live_has_next = true;
            live_next = t0;
            break;
        }

        if (use_pen && d_seen_mask_ != nullptr) {
            sampling_mark_seen_token(d_seen_mask_, t0, cfg_.vocab_size, compute_stream_);
        }
        load_embed_row_to_pinned(t0);
        int32_t predicted = decode_step(t2, t1, t0, pos++, opts.use_hip_graph, samp_ptr, rng_step++);
        live_seq.push_back(t0);
        t2 = t1;
        t1 = t0;
        t0 = predicted;
        live_has_next = true;
        live_next = predicted;
    }

    auto t_end = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first_tok).count();
    res.total_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Update Tier 0 live GPU state + save end-of-turn snapshot for multi-turn external API calls!
    if (use_pc) {
        if (live_seq.size() > prompt_ids.size() + 4) {
            prefix_cache_.save_snapshot(live_seq.data(), live_seq.size(), d_recurrent_slab_,
                                        /*is_priority_boundary=*/false,
                                        live_has_next, live_next, compute_stream_);
        }
        prefix_cache_.set_live_state(std::move(live_seq), live_has_next, live_next);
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
    return generate_with_stats(prompt_ids, opts, on_token).tokens;
}

DecodeTimings Qwen4DecodeEngine::benchmark_decode(
    int warmup_steps, int bench_steps, bool use_hip_graph, int bench_pos)
{
    prefix_cache_.invalidate_live_state();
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
    run_final_hc_mixer(4, stream);
    exl3_gemv_forward(lm_head_, d_x_norm_, d_logits_, d_x_rot_, nullptr, 4, stream);
    argmax_fp16_batch(d_logits_, 4, cfg_.vocab_size, h_pinned_out_tok_,
                      d_argmax_vals_, d_argmax_ids_, stream);
}

void Qwen4DecodeEngine::run_mtp_draft_1(int pos, hipStream_t stream) {
    const LayerWeightsGpu& mtp = has_mtp_layer_ ? mtp_layer_ : layers_[3];
    run_layer_batch(mtp, -1, pos, 1, nullptr, nullptr, d_mtp_k_pages_, d_mtp_v_pages_,
                    d_mtp_idx_k_cache_, d_mtp_idx_k_tail_, stream, /*use_devpos=*/false);
    run_final_hc_mixer(1, stream);
    exl3_gemv_forward(lm_head_, d_x_norm_, d_logits_, d_x_rot_, nullptr, 1, stream);
    argmax_fp16(d_logits_, cfg_.vocab_size, h_pinned_out_tok_,
                d_argmax_vals_, d_argmax_ids_, stream);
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
