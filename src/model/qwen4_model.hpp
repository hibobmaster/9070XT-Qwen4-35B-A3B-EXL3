#pragma once

#include "cache/prefix_cache.hpp"
#include "core/hip_graph.hpp"
#include "core/hip_utils.hpp"
#include "engram/engram_store.hpp"
#include "kernels/deltanet.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/hyper_conn.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/qsa_attention.hpp"
#include "kernels/sampling.hpp"
#include "loader/safetensors.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

struct Qwen4ModelConfig {
    int num_layers = 40;
    int full_attention_interval = 4;  // layers 3, 7, 11, ..., 39 are full_attention
    int hidden_size = 2048;
    int hc_count = 4;
    int vocab_size = 248320;
    int ple_layer_id = 1;             // 0-indexed Layer 1 (ple_layer_ids=[2] in 1-indexed config)
    int max_seq_len = 8192;           // configurable up to 393216 in INT4 KV cache
    int32_t eos_token_id = 248044;    // <|endoftext|> (used for PLE n-gram boundary padding)
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;

    DeltaNetConfig deltanet;
    QsaConfig qsa;
    PrefixCacheConfig prefix_cache;
};

struct LinearAttnWeightsGpu {
    Exl3LinearGpu in_proj_qkv;   // 2048 -> 8192 @ 6 bpw
    Exl3LinearGpu in_proj_z;     // 2048 -> 4096 @ 6 bpw
    Exl3LinearGpu out_proj;      // 4096 -> 2048 @ 6 bpw
    const __half* conv1d_w = nullptr;     // [8192, 4]
    const __half* norm_w = nullptr;       // [128]
    const float* A_log = nullptr;         // [32]
    const float* dt_bias = nullptr;       // [32]
    const __half* in_proj_a_w = nullptr;  // [32, 2048]
    const __half* in_proj_b_w = nullptr;  // [32, 2048]
};

struct PleWeightsGpu {
    bool loaded = false;
    Exl3LinearGpu key_proj;               // 2048 -> 8192 @ 6 bpw (4 HC branches x 2048)
    Exl3LinearGpu value_proj;             // 2048 -> 2048 @ 6 bpw (shared across 4 HC branches)
    const __half* norm_query_w = nullptr; // [8192]
    const __half* norm_key_w = nullptr;   // [8192]
    const __half* norm_conv_w = nullptr;  // [8192]
    const __half* conv1d_w = nullptr;     // [8192, 4]
};

struct FullAttnWeightsGpu {
    Exl3LinearGpu q_proj;        // 2048 -> 8192 @ 6 bpw (16 heads x [Q:256, Gate:256])
    Exl3LinearGpu k_proj;        // 2048 -> 512  @ 6 bpw
    Exl3LinearGpu v_proj;        // 2048 -> 512  @ 6 bpw
    Exl3LinearGpu o_proj;        // 4096 -> 2048 @ 6 bpw
    const __half* q_norm = nullptr;     // [256] (centered 1+w)
    const __half* k_norm = nullptr;     // [256] (centered 1+w)
    bool has_indexer = false;
    Exl3LinearGpu index_qk_proj;        // 2048 -> 640  @ 6 bpw (4*128 Q + 1*128 K)
    const __half* idx_q_norm = nullptr; // [128] (centered 1+w)
    const __half* idx_k_norm = nullptr; // [128] (centered 1+w)
};

struct HyperConnWeightsGpu {
    const __half* hc_norm = nullptr;        // [8192] (centered 1+w, grouped 4x2048)
    Exl3LinearGpu input_mix_down;           // 8192 -> 256 @ 8 bpw
    Exl3LinearGpu input_mix_up;             // 256 -> 8192 @ 8 bpw
    const __half* block_inject_w = nullptr; // [4, 8192] FP16
};

struct FinalHyperConnMixerGpu {
    const __half* hc_norm = nullptr;        // [8192] (centered 1+w, grouped 4x2048)
    const __half* input_mix_down = nullptr; // [256, 8192] FP16
    const __half* input_mix_up = nullptr;   // [8192, 256] FP16
};

struct LayerWeightsGpu {
    bool is_full_attn = false;
    HyperConnWeightsGpu attn_hc;
    HyperConnWeightsGpu mlp_hc;
    LinearAttnWeightsGpu linear_attn;
    FullAttnWeightsGpu full_attn;
    MoeLayerExl3Gpu moe;
};

struct DecodeTimings {
    double total_ms = 0.0;
    double tok_per_sec = 0.0;
    bool used_hip_graph = false;
};

struct MtpBenchmarkResult {
    double m1_ms = 0.0;            // M=1 single-token decode (ms)
    double m1_tok_s = 0.0;
    double mtp_draft_ms = 0.0;     // 1 x mtp.layers.0 + lm_head draft step (ms)
    double verify_m4_ms = 0.0;     // 40-layer M=4 parallel verify + lm_head(M=4) (ms)
    double step_k3_ms = 0.0;       // 3 drafts + 1 M=4 verify (ms)
    double eff_tok_s_70 = 0.0;     // Effective tok/s @ 70% draft accept (~2.53 tok/step)
    double eff_tok_s_80 = 0.0;     // Effective tok/s @ 80% draft accept (~2.95 tok/step)
    double eff_tok_s_max = 0.0;    // Ceiling @ 100% accept (4.00 tok/step)
};

struct GenerateOptions {
    int max_new_tokens = 128;
    int32_t eos_id = 248044;
    int32_t im_end_id = 248046;
    bool use_hip_graph = true;
    bool use_prefix_cache = true;
    bool use_batched_prefill = true;
    SamplingParams sampling{};
    std::vector<size_t> checkpoint_positions;  // Semantic boundaries (system prompt / turns)
};

struct GenerateResult {
    std::vector<int32_t> tokens;
    size_t prompt_tokens = 0;
    size_t cached_tokens = 0;
    size_t prefilled_tokens = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    PrefixMatchResult::Tier cache_tier = PrefixMatchResult::Tier::None;
};

// Full 40-layer Qwen4-35B-A3B-EXL3-16GB Decode Engine with:
//   - 30 Gated DeltaNet layers + 10 QSA INT4 Paged Attention layers
//   - 40 Fused 256-expert MoE layers (top-8 2/2/4 bpw + shared 6 bpw)
//   - Layer-1 Async Tiered Engram (8 GiB S3-FIFO + io_uring NVMe overlapped with Layer 0)
//   - Hybrid Prefix Cache (Tier 0 Live GPU + Tier 1 Pinned-Host Recurrent Snapshots + Paged CoW KV)
//   - Position-independent persistent HIP Graphs (captured ONCE, zero re-capture per token!)
//   - Batched M=4 Prefill skipping intermediate lm_head/argmax (~4.5x faster uncached prefill)
class Qwen4DecodeEngine {
public:
    Qwen4DecodeEngine() = default;
    ~Qwen4DecodeEngine();

    Qwen4DecodeEngine(const Qwen4DecodeEngine&) = delete;
    Qwen4DecodeEngine& operator=(const Qwen4DecodeEngine&) = delete;

    // Initialize a synthetic 40-layer model with exact Qwen4-35B-A3B dimensions
    // (for end-to-end RX 9070 XT architecture & HIP Graph benchmarking).
    void init_synthetic_40layer(const Qwen4ModelConfig& cfg,
                                TieredEngramStore* engram_store = nullptr);

    // Load real Qwen4-35B-A3B-EXL3-16GB weights from safetensors directory into RX 9070 XT VRAM,
    // pinning embed_tokens in host RAM and packing Layer-1 Engram 128 shards into a 4 KiB-aligned
    // engram.bin file for io_uring O_DIRECT + 8 GiB S3-FIFO streaming.
    void load_from_checkpoint(const std::string& model_dir,
                              const Qwen4ModelConfig& cfg = {});

    // Execute one decode step (token_id -> next_token_id) at `pos`, using position-independent HIP Graphs.
    int32_t decode_step(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur, int pos,
                        bool use_hip_graph = true,
                        const SamplingParams* sampling = nullptr,
                        uint64_t step_rng_salt = 0);

    // Autoregressive generation with hybrid prefix caching, batched M=4 prefill, and persistent HIP graphs.
    GenerateResult generate_with_stats(
        const std::vector<int32_t>& prompt_ids,
        const GenerateOptions& opts,
        const std::function<void(int32_t)>& on_token = nullptr);

    // Backward-compatible generation overload.
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        int32_t eos_id = 248044,
        int32_t im_end_id = 248046,
        bool use_hip_graph = true,
        const std::function<void(int32_t)>& on_token = nullptr);

    // Benchmark N decode steps at context position `bench_pos` and return average latency & tok/s.
    DecodeTimings benchmark_decode(int warmup_steps, int bench_steps, bool use_hip_graph = true,
                                   int bench_pos = 1023);

    // Benchmark full MTP speculative pipeline (real mtp.layers.0 + M=4 40-layer HIP Graph verify).
    MtpBenchmarkResult benchmark_mtp_decode(int warmup_steps = 3, int bench_steps = 20,
                                            int bench_pos = 1023);

    // Telemetry & cache controls
    PrefixCacheStats prefix_cache_stats() const { return prefix_cache_.stats(); }
    void reset_prefix_cache_stats() { prefix_cache_.reset_stats(); }
    void clear_prefix_cache() { prefix_cache_.clear_all(); }
    EngramStats engram_stats() const { return engram_ ? engram_->stats() : EngramStats{}; }
    bool has_engram() const { return engram_ != nullptr; }
    uint64_t hip_graph_captures() const { return hip_graph_captures_; }
    const Qwen4ModelConfig& config() const { return cfg_; }

private:
    void load_embed_row_to_pinned(int32_t token_id);
    void load_embed_rows_to_pinned(const int32_t* token_ids, int M);
    void stage_step_meta_and_pos(int start_pos, int M, hipStream_t stream);
    void restore_identity_page_table();

    void prefill_chunk_m4(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                          int start_pos, bool use_hip_graph);
    void prefill_token_nohead(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
                              int pos, bool use_hip_graph);

    void run_hc_mix_in(const HyperConnWeightsGpu& hc, int M, hipStream_t stream);
    void run_final_hc_mixer(int M, hipStream_t stream);
    void run_layer_devpos(int l, hipStream_t stream);
    void run_layer_batch(const LayerWeightsGpu& lw, int l, int pos, int M,
                         float* dn_state, __half* conv_state,
                         Int4Group32* k_pages, Int4Group32* v_pages,
                         Int8Vec128* idx_k_cache, QsaIndexerTailState* idx_k_tail,
                         hipStream_t stream, bool use_devpos = false);
    void run_segment_0_1(int M, hipStream_t stream);
    void run_segment_2_39(int M, bool run_head, hipStream_t stream);
    void run_verify_m4(int pos, hipStream_t stream);
    void run_mtp_draft_1(int pos, hipStream_t stream);
    void allocate_runtime_buffers();
    void free_all();

    Qwen4ModelConfig cfg_{};
    TieredEngramStore* engram_ = nullptr;
    std::unique_ptr<TieredEngramStore> owned_engram_;
    std::unique_ptr<SafetensorsRepo> owned_repo_;
    const uint16_t* host_embed_bf16_ = nullptr;  // zero-copy mmap [vocab_size, 2048] BF16

    HybridPrefixCache prefix_cache_;
    bool page_table_is_identity_ = true;

    hipStream_t compute_stream_ = nullptr;
    hipStream_t dma_stream_ = nullptr;
    hipEvent_t engram_ready_ev_ = nullptr;

    // Position-independent persistent HIP Graphs (captured ONCE per engine lifetime!)
    HipGraphRunner graph_seg0_;              // M=1: broadcast_streams + Layers 0..ple_layer_id-1
    HipGraphRunner graph_seg1_;              // M=1: Layers ple_layer_id..39 + lm_head + argmax
    HipGraphRunner graph_prefill_m1_seg1_;   // M=1: Layers ple_layer_id..39 (NO lm_head)
    HipGraphRunner graph_prefill_m4_seg0_;   // M=4: broadcast_streams + Layers 0..ple_layer_id-1
    HipGraphRunner graph_prefill_m4_seg1_;   // M=4: Layers ple_layer_id..39 (NO lm_head)
    HipGraphRunner graph_verify_m4_;         // 40-layer M=4 batched verify + lm_head(M=4)
    HipGraphRunner graph_mtp_draft_;         // 1 x mtp.layers.0 + lm_head(M=1)
    uint64_t hip_graph_captures_ = 0;

    std::vector<LayerWeightsGpu> layers_;
    PleWeightsGpu ple_{};
    LayerWeightsGpu mtp_layer_{};
    bool has_mtp_layer_ = false;
    Int4Group32* d_mtp_k_pages_ = nullptr;
    Int4Group32* d_mtp_v_pages_ = nullptr;
    Int8Vec128* d_mtp_idx_k_cache_ = nullptr;
    QsaIndexerTailState* d_mtp_idx_k_tail_ = nullptr;
    Exl3LinearGpu lm_head_{};
    FinalHyperConnMixerGpu final_hc_mixer_{};

    // Runtime state & activations (static arena, zero malloc per token)
    __half* d_streams_ = nullptr;       // [MAX_M, 4, 2048]
    __half* d_hc_normed_ = nullptr;     // [MAX_M, 8192]
    __half* d_hc_mid_ = nullptr;        // [MAX_M, 256]
    __half* d_hc_mix_logits_ = nullptr; // [MAX_M, 8192]
    float*  d_hc_inject_w_ = nullptr;   // [MAX_M, 4] FP32
    __half* d_x_ = nullptr;             // [MAX_M, 2048]
    __half* d_x_norm_ = nullptr;        // [MAX_M, 2048]
    __half* d_x_rot_ = nullptr;         // [MAX_M, 8192]
    __half* d_sub_out_ = nullptr;       // [MAX_M, 2048]
    __half* d_qkv_ = nullptr;           // [MAX_M, 8192]
    __half* d_qkv_conv_ = nullptr;      // [MAX_M, 8192]
    __half* d_z_ = nullptr;             // [MAX_M, 4096]
    __half* d_a_ = nullptr;             // [MAX_M, 32]
    __half* d_b_ = nullptr;             // [MAX_M, 32]
    __half* d_dn_out_ = nullptr;        // [MAX_M, 4096]
    __half* d_q_raw_ = nullptr;         // [MAX_M, 8192] (16 heads x [Q:256, Gate:256])
    __half* d_q_ = nullptr;             // [MAX_M, 4096]
    __half* d_attn_gate_ = nullptr;     // [MAX_M, 4096]
    __half* d_k_ = nullptr;             // [MAX_M, 512]
    __half* d_v_ = nullptr;             // [MAX_M, 512]
    __half* d_idx_qk_ = nullptr;        // [MAX_M, 640] (4*128 Q + 1*128 K)
    __half* d_idx_q_scratch_ = nullptr; // [4, 128]
    __half* d_attn_out_ = nullptr;      // [MAX_M, 4096]
    __half* d_engram_vec_ = nullptr;    // [MAX_M, 2048]
    __half* d_ple_key_ = nullptr;       // [MAX_M, 8192]
    __half* d_ple_val_ = nullptr;       // [MAX_M, 2048]
    __half* d_ple_conv_state_ = nullptr;// sub-pointer inside d_recurrent_slab_ ([8192, 9])
    __half* d_logits_ = nullptr;        // [MAX_M, 248320]
    float* d_partial_ = nullptr;        // [MAX_M, 16 * 8192]
    int32_t* d_pos_ids_ = nullptr;      // [MAX_M, 3]
    QsaStepMeta* d_step_meta_ = nullptr;// [1] device-side position metadata

    // Single contiguous GPU slab for all recurrent states (30 DeltaNet + 30 conv + 1 PLE conv = ~61.5 MiB)
    // Enables 1-call hipMemsetAsync reset and 1-burst ~1.5 ms PCIe 5.0 x16 snapshot save/restore!
    uint8_t* d_recurrent_slab_ = nullptr;
    size_t recurrent_slab_bytes_ = 0;

    // Sampling scratch + pinned host staging buffers
    float* d_argmax_vals_ = nullptr;
    int32_t* d_argmax_ids_ = nullptr;
    uint8_t* d_seen_mask_ = nullptr;        // [vocab_size] generated token mask for presence/rep penalty
    int32_t* h_pinned_out_tok_ = nullptr;
    __half* h_pinned_embed_ = nullptr;      // [MAX_M, 2048]
    int32_t* h_pinned_pos_ids_ = nullptr;   // [MAX_M, 3]
    QsaStepMeta* h_pinned_step_meta_ = nullptr;

    // Per-layer recurrent states (sub-pointers inside d_recurrent_slab_)
    std::vector<float*> d_dn_states_;      // 30 x [32, 128, 128] FP32 = 60 MiB
    std::vector<__half*> d_conv_states_;   // 30 x [8192, 3] FP16

    // Per-layer INT4 Paged KV caches + QSA compressed indexer caches (10 full-attention layers)
    std::vector<Int4Group32*> d_k_pages_;
    std::vector<Int4Group32*> d_v_pages_;
    std::vector<Int8Vec128*> d_idx_k_caches_;
    std::vector<QsaIndexerTailState*> d_idx_k_tails_;  // sub-pointers inside d_recurrent_slab_
    int max_kv_pages_ = 0;
    int max_compressed_blocks_ = 0;
    size_t kv_page_bytes_per_layer_ = 0;
    int32_t* d_page_table_ = nullptr;
    int32_t* d_selected_blocks_ = nullptr;
    float* d_idx_scores_ = nullptr;
    float* d_qsa_split_o_ = nullptr;
    float* d_qsa_split_ml_ = nullptr;

    MoeDecodeScratch moe_scratch_{};

    // Ownership list for all hipMalloc pointers
    std::vector<void*> owned_gpu_ptrs_;
    template <typename T>
    T* gpu_alloc(size_t count) {
        T* p = nullptr;
        HIP_CHECK(hipMalloc(&p, count * sizeof(T)));
        owned_gpu_ptrs_.push_back(p);
        return p;
    }
};

}  // namespace qwen4
