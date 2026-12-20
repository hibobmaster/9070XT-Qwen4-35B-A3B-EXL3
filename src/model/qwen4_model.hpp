#pragma once

#include "core/prefill.hpp"

#include "cache/prefix_cache.hpp"
#include "core/hip_graph.hpp"
#include "core/hip_utils.hpp"
#include "engram/engram_store.hpp"
#include "kernels/deltanet.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_wmma.hpp"
#include "kernels/exl3_wmma_i8.hpp"
#include "kernels/hyper_conn.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/mtp_shortlist.hpp"
#include "kernels/qsa_attention.hpp"
#include "kernels/sampling.hpp"
#include "kernels/speculative_state.hpp"
#include "loader/safetensors.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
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
    bool enable_mtp_shortlist = true;
    int max_decode_batch = 1;         // 1 keeps the single-request memory footprint
    // KVMem-style host tier: place the full-attention INT4 KV page arrays (K/V for
    // every full-attention layer + MTP layer) in pinned host RAM (hipHostMalloc,
    // device-accessible zero-copy) instead of VRAM. The QSA sparse attention only
    // reads the top-512 selected compressed blocks per token (~128 of 16-token
    // pages), so the PCIe read volume is small while ~1.9 GiB of VRAM is freed at
    // 320K context. QSA indexer caches / recurrent states stay in VRAM.
    bool kvmem_host_kv = false;
    // INT8 KV mode: group-32 symmetric INT8 (Int8Group32, 36 B / 32 elems) for
    // every full-attention layer + MTP instead of INT4 (Int4Group32, 18 B).
    // 2x KV bytes (host pinned with --kvmem), removes the 4-bit KV quant error.
    bool kv_int8 = false;
    // Prefill KV staging (kvmem_host_kv mode): gather the KV blocks selected by the
    // QSA indexer into a VRAM staging buffer once per layer/chunk so attention reads
    // VRAM instead of PCIe host memory. Capacity in MiB (0 = disabled).
    int kv_stage_mb = 0;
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
    Exl3LinearGpu key_proj;               // 2048 -> 8192 @ 6 bpw (v1 EXL3)
    Exl3LinearGpu value_proj;             // 2048 -> 2048 @ 6 bpw (v1 EXL3)
    const __half* key_proj_fp16 = nullptr;   // [8192, 2048] FP16 (v3)
    const __half* value_proj_fp16 = nullptr; // [2048, 2048] FP16 (v3)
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
    const __half* hc_norm = nullptr;             // [8192] (centered 1+w, grouped 4x2048)
    Exl3LinearGpu input_mix_down;                // 8192 -> 256 @ 8 bpw (v1 EXL3)
    Exl3LinearGpu input_mix_up;                  // 256 -> 8192 @ 8 bpw (v1 EXL3)
    const __half* input_mix_down_fp16 = nullptr; // [256, 8192] FP16 (v3 fallback)
    const __half* input_mix_up_fp16 = nullptr;   // [8192, 256] FP16 (v3 fallback)
    const uint8_t* input_mix_down_u8 = nullptr;  // [256, 8192] offset-128 INT8 (v3 opt)
    const float* input_mix_down_scales = nullptr;// [256] FP32 per-row scales
    const uint8_t* input_mix_up_u8 = nullptr;    // [8192, 256] offset-128 INT8 (v3 opt)
    const float* input_mix_up_scales = nullptr;  // [8192] FP32 per-row scales
    const __half* block_inject_w = nullptr;      // [4, 8192] FP16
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

struct VisualEmbedSpan {
    size_t start_pos = 0;
    int grid_t = 1;
    int grid_h_merged = 0;
    int grid_w_merged = 0;
    uint64_t content_hash = 0;
    std::vector<uint16_t> embeds_fp16;

    size_t num_tokens() const {
        if (grid_t <= 0 || grid_h_merged <= 0 || grid_w_merged <= 0) return 0;
        return static_cast<size_t>(grid_t) *
               static_cast<size_t>(grid_h_merged) *
               static_cast<size_t>(grid_w_merged);
    }
};

struct GenerateOptions {
    int max_new_tokens = 128;
    int32_t eos_id = 248044;
    int32_t im_end_id = 248046;
    bool use_hip_graph = true;
    bool use_prefix_cache = true;
    bool use_batched_prefill = true;
    bool use_speculative_decode = true;
    SamplingParams sampling{};
    std::vector<size_t> checkpoint_positions;  // Semantic boundaries (system prompt / turns)
    std::vector<VisualEmbedSpan> visual_spans; // Pre-encoded ViT embedding spans for visual tokens
    std::function<bool()> should_abort;        // Optional cooperative abort predicate
};

struct GenerateResult {
    std::vector<int32_t> tokens;
    size_t prompt_tokens = 0;
    size_t cached_tokens = 0;
    size_t prefilled_tokens = 0;
    size_t speculative_drafted = 0;
    size_t speculative_accepted = 0;
    // Neural proposals only. An earlier rejection can make the rest of a
    // chain unreachable, even though those rows were drafted and verified.
    struct DraftPosition {
        size_t proposed = 0;
        size_t reached = 0;
        size_t accepted = 0;
    } mtp_positions[3];
    size_t verification_steps = 0;
    double verification_ms = 0.0;
    size_t batched_decode_tokens = 0;
    bool effort_spliced = false;
    bool continuation_replayed = false;
    double prefill_ms = 0.0;   // prefill-only wall time (0 when nothing was prefilled)
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    PrefixMatchResult::Tier cache_tier = PrefixMatchResult::Tier::None;
};

// The submitter keeps prompt, options, and callback targets alive until the
// future becomes ready. Only the engine thread invokes generation callbacks.
struct GenerationJob {
    const std::vector<int32_t>& prompt;
    const GenerateOptions& options;
    std::function<void(int32_t)> on_token;
    std::promise<GenerateResult> result;
};

// Full 40-layer Qwen4-35B-A3B-EXL3-16GB Inference Engine on AMD Radeon RX 9070 XT (gfx1201):
//   - 30 Gated DeltaNet layers + 10 QSA INT4 Paged Attention layers + 40 256-expert MoE layers
//   - Native RDNA 4 (gfx1201) WMMA M=256 Chunked Prefill (dense + expert-grouped MoE + causal QSA)
//   - Layer-1 Inline RAM-Cached Engram (~1.2 us) + Async io_uring NVMe fallback
//   - Effort-Invariant Hybrid Prefix Cache (changing thinking level mid-conversation never breaks cache!)
//   - Lossless Deterministic Continuation Replay + Zero-Cost Suffix/N-gram Speculative M=4 Verification
//   - Unified 40-Layer Position-Independent Persistent HIP Graphs
class Qwen4DecodeEngine {
public:
    static constexpr int kMaxDecodeM  = 4;
    static constexpr int kMaxPrefillM = kPrefillRows;

    Qwen4DecodeEngine() = default;
    ~Qwen4DecodeEngine();

    Qwen4DecodeEngine(const Qwen4DecodeEngine&) = delete;
    Qwen4DecodeEngine& operator=(const Qwen4DecodeEngine&) = delete;

    void init_synthetic_40layer(const Qwen4ModelConfig& cfg,
                                TieredEngramStore* engram_store = nullptr);

    void load_from_checkpoint(const std::string& model_dir,
                              const Qwen4ModelConfig& cfg = {},
                              std::function<void(const SafetensorsRepo&)> prepare = {});

    int32_t decode_step(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur, int pos,
                        bool use_hip_graph = true,
                        const SamplingParams* sampling = nullptr,
                        uint64_t step_rng_salt = 0,
                        int32_t suppress_tok_id = -1);

    GenerateResult generate_with_stats(
        const std::vector<int32_t>& prompt_ids,
        const GenerateOptions& opts,
        const std::function<void(int32_t)>& on_token = nullptr);

    // Nonblocking FIFO admission. A job must fit its input, output limit and
    // kMaxDecodeM verification rows in the supplied number of available tokens.
    using TakeGeneration = std::function<std::shared_ptr<GenerationJob>(size_t)>;
    void generate_continuous(const TakeGeneration& take);

    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        int32_t eos_id = 248044,
        int32_t im_end_id = 248046,
        bool use_hip_graph = true,
        const std::function<void(int32_t)>& on_token = nullptr);

    DecodeTimings benchmark_decode(int warmup_steps, int bench_steps, bool use_hip_graph = true,
                                   int bench_pos = 1023);

    MtpBenchmarkResult benchmark_mtp_decode(int warmup_steps = 3, int bench_steps = 20,
                                            int bench_pos = 1023);

    // Telemetry & cache controls
    PrefixCacheStats prefix_cache_stats() const { return prefix_cache_.stats(); }
    void reset_prefix_cache_stats() { prefix_cache_.reset_stats(); }
    void clear_prefix_cache() { prefix_cache_.clear_all(); }
    EngramStats engram_stats() const { return engram_ ? engram_->stats() : EngramStats{}; }
    bool has_engram() const { return engram_ != nullptr; }
    uint64_t hip_graph_captures() const { return hip_graph_captures_; }
    uint64_t speculative_drafted_total() const { return spec_drafted_total_; }
    uint64_t speculative_accepted_total() const { return spec_accepted_total_; }
    // Lock-free prefill progress for external dashboards (/stats, /v1/metrics).
    struct PrefillLiveInfo {
        bool active = false;
        uint64_t done_tokens = 0;
        uint64_t total_tokens = 0;
        double elapsed_ms = 0.0;
    };
    PrefillLiveInfo prefill_live_info() const;
    uint64_t last_prefill_tokens() const { return last_prefill_tokens_.load(std::memory_order_relaxed); }
    double last_prefill_ms() const { return last_prefill_ms_.load(std::memory_order_relaxed); }
    void reset_ngram_draft_cache();
    const Qwen4ModelConfig& config() const { return cfg_; }

    // Compute exact Qwen4 3D mRoPE (T, H, W) positions [prompt_ids.size(), 3] and trailing rope_delta.
    static void compute_mrope_positions(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<VisualEmbedSpan>& visual_spans,
        std::vector<int32_t>& out_pos_ids_3d,
        int32_t& out_rope_delta,
        const std::vector<size_t>* span_start_overrides = nullptr);

    const std::vector<int32_t>& last_pos_ids_3d() const { return active_pos_ids_3d_; }
    int32_t last_rope_delta() const { return active_rope_delta_; }

private:
    struct BatchLane {
        std::shared_ptr<GenerationJob> job;
        std::chrono::steady_clock::time_point started;
        size_t context_limit = 0;
        std::function<bool(int)> join_batch;
        GenerateResult generated;
        std::vector<int32_t> pages;
        int reserved_pages = 0;
        int pos = 0;
        int32_t prev2 = 0, prev1 = 0;
        uint64_t rng_step = 0;
    };
    GenerateResult generate_impl(const std::vector<int32_t>& prompt_ids,
                                 const GenerateOptions& opts,
                                 const std::function<void(int32_t)>& on_token,
                                 BatchLane* lane);
    void decode_independent(BatchLane* lanes, int M);
    void stage_independent_positions(const BatchLane* lanes, int M);
    struct NgramDraftEntry {
        int32_t k2 = -1;
        int32_t k1 = -1;
        int32_t k0 = -1;
        int32_t next[3] = {-1, -1, -1};
        uint8_t len = 0;
        uint8_t conf = 0;
    };

    void init_ngram_draft_table();
    int draft_tokens_cpu(const std::vector<int32_t>& live_seq,
                         int32_t cur_tok,
                         int max_k,
                         int32_t eos_id,
                         int32_t im_end_id,
                         int min_match,
                         int32_t* out_drafts) const;
    void update_ngram_draft_table(const std::vector<int32_t>& full_seq, size_t gen_start_idx);

    void load_embed_row_to_pinned(int32_t token_id, int slot = 0);
    void load_embed_rows_to_pinned(const int32_t* token_ids, int M, int slot = 0);
    void load_prefill_embed_rows_to_pinned(
        const int32_t* token_ids,
        size_t start_seq_idx,
        int M,
        const std::vector<VisualEmbedSpan>& visual_spans,
        const std::vector<size_t>& exec_span_starts,
        int slot = 0);
    void wait_pinned_slot(int slot);
    void wait_engram_consumed();
    enum class OutputHeadMode {
        kNone = 0,
        kArgmax = 1,
        kLogitsOnly = 2,
        kSampleDev = 3
    };

    void stage_step_meta_and_pos(int start_pos, int M, hipStream_t stream, int slot = 0, int rope_shift = 0);
    void stage_mtp_meta_and_pos(int mtp_start_pos, int mtp_M, int rope_shift, hipStream_t stream, int slot = 0);
    void wait_mtp_pinned_slot(int slot);
    void stage_sampling_meta(const SamplingParams* sampling, uint64_t rng_salt,
                             int32_t suppress_tok, int num_cand_tokens,
                             const int32_t* cand_tokens, hipStream_t stream, int row = 0);
    void restore_identity_page_table();
    void ensure_persistent_graphs_captured();

    void prefill_chunk_wmma(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                            int start_pos, int M, bool use_hip_graph = true, int slot = 0);
    void prefill_chunk_m4(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                          int start_pos, bool use_hip_graph);
    void prefill_token_nohead(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
                              int pos, bool use_hip_graph);
    void exec_decode_batch_devpos(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                                  int start_pos, int M, OutputHeadMode head_mode, bool use_hip_graph);
    int32_t sample_from_stream_row(int row_idx,
                                   const SamplingParams* sampling,
                                   uint64_t step_rng_salt,
                                   int32_t suppress_tok_id = -1,
                                   bool use_last_hidden = false);

    void run_hc_mix_in(const HyperConnWeightsGpu& hc, int M, hipStream_t stream, bool fuse_prev_inject = false);
    void run_final_hc_mixer(const FinalHyperConnMixerGpu& mixer, int M, hipStream_t stream);
    void run_output_head(int M, OutputHeadMode head_mode, hipStream_t stream);
    void run_layer_devpos(int l, hipStream_t stream);
    void run_layer_batch(const LayerWeightsGpu& lw, int l, int pos, int M,
                         float* dn_state, __half* conv_state,
                         void* k_pages, void* v_pages,
                         Int8Vec128* idx_k_cache, QsaIndexerTailState* idx_k_tail,
                         hipStream_t stream, bool use_devpos = false,
                         bool per_tok_qsa = false, bool independent = false);
    void run_layer_prefill_wmma(int l, int start_pos, int M, hipStream_t stream, bool use_devpos = false);
    void linear_prefill(const Exl3LinearGpu& w, const __half* x, __half* y, int M, hipStream_t stream);
    void run_segment_0_1(int M, hipStream_t stream);
    void run_segment_2_39(int M, OutputHeadMode head_mode, hipStream_t stream, bool per_tok_qsa = false);
    void run_full_40_devpos(int M, OutputHeadMode head_mode, hipStream_t stream, bool per_tok_qsa = false);
    void run_verify_m4(int pos, hipStream_t stream);
    void project_mtp_head(int32_t* greedy_token, hipStream_t stream);
    void run_mtp_draft_1(int pos, hipStream_t stream);
    void mtp_combine_streams_fp16(const __half* d_hid_streams, const __half* d_embeds,
                                  __half* d_out_streams, int M, hipStream_t stream);
    void mtp_kv_only_kernels(const __half* d_hid_src, const __half* d_emb_src,
                             int mtp_M, hipStream_t stream);
    void mtp_kv_only_forward(const __half* d_hid_src, const __half* d_emb_src,
                             int mtp_start_pos, int mtp_M, int slot, hipStream_t stream);
    void mtp_sync_after_main(int main_start_pos, int M, hipStream_t stream, int slot = 0);
    void run_mtp_draft_devpos(const __half* d_hid_src, int cand_offset,
                              SpecDraftDist* d_out_draft, int32_t* d_out_tok, hipStream_t stream,
                              bool greedy_only = false);
    void allocate_runtime_buffers();
    void free_all();

    Qwen4ModelConfig cfg_{};
    TieredEngramStore* engram_ = nullptr;
    std::unique_ptr<TieredEngramStore> owned_engram_;
    std::unique_ptr<SafetensorsRepo> owned_repo_;
    std::jthread release_shards_;
    const uint16_t* host_embed_bf16_ = nullptr;  // zero-copy mmap [vocab_size, 2048] BF16
    uint16_t* h_mapped_embed_bf16_ = nullptr;    // hipHostMallocMapped [vocab_size, 2048] BF16
    uint16_t* d_mapped_embed_bf16_ = nullptr;    // GPU-accessible device pointer to mapped embed

    HybridPrefixCache prefix_cache_;
    bool page_table_is_identity_ = true;

    hipStream_t compute_stream_ = nullptr;
    hipStream_t dma_stream_ = nullptr;
    hipEvent_t engram_ready_ev_ = nullptr;
    hipEvent_t engram_consumed_ev_ = nullptr;
    hipEvent_t backup_start_ev_ = nullptr;
    hipEvent_t backup_done_ev_ = nullptr;
    bool engram_consumed_pending_ = false;

    // Unified 40-layer + split fallback persistent HIP Graphs for M in 1..4 (captured ONCE!)
    bool persistent_graphs_captured_ = false;
    HipGraphRunner graph_full_nohead_m_[5];  // M=1..4: full 40 layers (no lm_head)
    HipGraphRunner graph_seg0_m_[5];         // M=1..4: broadcast_streams + Layer 0
    HipGraphRunner graph_seg1_nohead_m_[5];  // M=1..4: Layers 1..39 (no lm_head)
    bool sparse_graphs_captured_[5] = {false, false, false, false, false};
    HipGraphRunner graph_full_sparse_nohead_m_[5];  // M=2..4 (>2048): exact per-token QSA sparse blocks
    HipGraphRunner graph_seg1_sparse_nohead_m_[5];  // M=2..4 (>2048): Layers 1..39 per-token QSA
    HipGraphRunner graph_head_argmax_m_[5];  // M=1..4: final_hc_mixer + lm_head + argmax
    HipGraphRunner graph_head_logits_m_[5];  // M=1..4: final_hc_mixer + lm_head (logits only)
    HipGraphRunner graph_independent_[5];    // M independent requests, one token each
    HipGraphRunner graph_head_samp_m1_;      // M=1:    final_hc_mixer + lm_head + devmeta sampler
    HipGraphRunner graph_verify_m4_;         // benchmark_mtp_decode fixed-pos graph
    HipGraphRunner graph_mtp_draft_;         // benchmark_mtp_decode 1 x mtp.layers.0 + lm_head
    HipGraphRunner graph_mtp_draft_devpos_[2];  // devpos MTP draft graphs (j=0: d_last_hidden_streams_, j=1: d_mtp_chain_hid_)
    HipGraphRunner graph_mtp_chain_[4];         // fused K=1..3 chained MTP draft graphs (indices 1..3)
    HipGraphRunner graph_mtp_chain_greedy_[4];  // fused K=1..3 greedy MTP draft graphs (fused argmax, zero logits write!)
    HipGraphRunner graph_mtp_kv_sync_m_[4];     // M=1..3 devpos MTP KV-only sync graphs (12 kernels -> 1 launch!)
    static constexpr int kPrefillBuckets[] = {32, 64, 128, 256, 512, 1024, kMaxPrefillM};
    static constexpr int kNumPrefillBuckets = std::size(kPrefillBuckets);
    bool prefill_graph_full_captured_[kNumPrefillBuckets] = {};
    bool prefill_graph_split_captured_[kNumPrefillBuckets] = {};
    HipGraphRunner graph_prefill_full_[kNumPrefillBuckets];
    HipGraphRunner graph_prefill_seg0_[kNumPrefillBuckets];
    HipGraphRunner graph_prefill_seg1_[kNumPrefillBuckets];
    uint64_t hip_graph_captures_ = 0;

    // Live prefill progress / last-prefill timing (read lock-free by the HTTP server).
    std::atomic<uint64_t> prefill_live_done_{0};
    std::atomic<uint64_t> prefill_live_total_{0};
    std::atomic<uint64_t> prefill_live_start_ns_{0};
    std::atomic<int> prefill_live_active_{0};
    std::atomic<uint64_t> last_prefill_tokens_{0};
    std::atomic<double> last_prefill_ms_{0.0};

    // Speculative decoding telemetry + learned cross-turn trigram table (64K entries = 2 MiB host RAM)
    uint64_t spec_drafted_total_ = 0;
    uint64_t spec_accepted_total_ = 0;
    std::vector<NgramDraftEntry> ngram_table_;

    std::vector<LayerWeightsGpu> layers_;
    PleWeightsGpu ple_{};
    LayerWeightsGpu mtp_layer_{};
    FinalHyperConnMixerGpu mtp_hc_mixer_{};
    bool has_mtp_layer_ = false;
    bool has_mtp_hc_mixer_ = false;
    bool has_mtp_fc_ = false;
    int mtp_rope_shift_ = 0;                 // 0 or 1: RoPE pos offset for mtp.layers.0
    int mtp_draft_target_k_ = 2;             // tuned 1..3 neural draft steps when adaptive is off
    bool mtp_adaptive_k_ = true;             // confidence-gated adaptive K (1..3)
    bool mtp_case1_recovery_ = true;         // commit accepted rows without replay after rejection
    int32_t* d_mtp_draft_toks_ = nullptr;    // [3] device buffer for fused chained draft tokens
    const __half* mtp_pre_fc_norm_emb_ = nullptr;
    const __half* mtp_pre_fc_norm_hid_ = nullptr;
    const __half* mtp_fc_emb_ = nullptr;
    const __half* mtp_fc_hid_ = nullptr;
    Exl3LinearGpu mtp_fc_emb_exl3_{};
    Exl3LinearGpu mtp_fc_hid_exl3_{};
    void* d_mtp_k_pages_ = nullptr;
    void* d_mtp_v_pages_ = nullptr;
    Int8Vec128* d_mtp_idx_k_cache_ = nullptr;
    QsaIndexerTailState* d_mtp_idx_k_tail_ = nullptr;
    __half* d_last_hidden_streams_ = nullptr;          // [4 * D] packed inside d_recurrent_slab_
    __half* d_mtp_chain_hid_ = nullptr;                // [4 * D] scratch for j=1 chained draft
    QsaIndexerTailState* d_mtp_tail_after_d0_ = nullptr; // [1] tail backup after j=0 draft
    int32_t* d_mtp_pos_ids_ = nullptr;                 // [kMaxPrefillM, 3]
    QsaStepMeta* d_mtp_step_meta_ = nullptr;           // [1]
    int32_t* h_pinned_mtp_pos_ids_[2] = {nullptr, nullptr};
    QsaStepMeta* h_pinned_mtp_step_meta_[2] = {nullptr, nullptr};
    hipEvent_t mtp_copy_done_ev_[2] = {nullptr, nullptr};
    bool mtp_copy_pending_[2] = {false, false};
    Exl3LinearGpu lm_head_{};
    MtpShortlist mtp_shortlist_{};
    FinalHyperConnMixerGpu final_hc_mixer_{};

    // Runtime state & activations (sized for kMaxPrefillM, zero malloc per token)
    __half* d_streams_ = nullptr;       // [kMaxPrefillM, 4, 2048]
    __half* d_hc_normed_ = nullptr;     // [kMaxPrefillM, 8192]
    __half* d_hc_mid_ = nullptr;        // [kMaxPrefillM, 256]
    __half* d_hc_mix_logits_ = nullptr; // [kMaxPrefillM, 8192]
    float*  d_hc_inject_w_ = nullptr;   // [kMaxPrefillM, 4] FP32
    __half* d_x_ = nullptr;             // [kMaxPrefillM, 2048]
    __half* d_x_norm_ = nullptr;        // [kMaxPrefillM, 2048]
    __half* d_x_rot_ = nullptr;         // [kMaxPrefillM, 8192]
    __half* d_y_rot_ = nullptr;         // [kMaxPrefillM, 8192] (WMMA output scratch)
    int8_t* d_i8_plane_ = nullptr;      // int8 EXL3 weight fragment plane scratch (32 MiB)
    int8_t* d_i8_q_ = nullptr;          // [kMaxPrefillM, 4096] int8 activations
    float*  d_i8_s_ = nullptr;          // [kMaxPrefillM] activation scales
    float*  d_qsa_rope_table_ = nullptr; // [kMaxPrefillM, 64] precomputed indexer mRoPE cos/sin
    int8_t* d_hc_q_ = nullptr;           // [kMaxPrefillM, 8192] int8 quantized hc_normed (per 2048 group)
    float*  d_hc_sx_ = nullptr;          // [kMaxPrefillM, 4] group scales
    int8_t* d_hc_mid_q_ = nullptr;       // [kMaxPrefillM, 256] int8 SiLU(mid*0.25)
    float*  d_hc_mid_sx_ = nullptr;      // [kMaxPrefillM] mid row scales
    size_t  i8_plane_bytes_ = 0;
    size_t  i8_q_bytes_ = 0;
    __half* d_sub_out_ = nullptr;       // [kMaxPrefillM, 2048]
    __half* d_qkv_ = nullptr;           // [kMaxPrefillM, 8192]
    __half* d_qkv_conv_ = nullptr;      // [kMaxPrefillM, 8192]
    __half* d_z_ = nullptr;             // [kMaxPrefillM, 4096]
    __half* d_a_ = nullptr;             // [kMaxPrefillM, 32]
    __half* d_b_ = nullptr;             // [kMaxPrefillM, 32]
    __half* d_dn_out_ = nullptr;        // [kMaxPrefillM, 4096]
    __half* d_q_raw_ = nullptr;         // [kMaxPrefillM, 8192] (16 heads x [Q:256, Gate:256])
    __half* d_q_ = nullptr;             // [kMaxPrefillM, 4096]
    __half* d_attn_gate_ = nullptr;     // [kMaxPrefillM, 4096]
    __half* d_k_ = nullptr;             // [kMaxPrefillM, 512]
    __half* d_v_ = nullptr;             // [kMaxPrefillM, 512]
    __half* d_idx_qk_ = nullptr;        // [kMaxPrefillM, 640] (4*128 Q + 1*128 K)
    __half* d_idx_q_scratch_ = nullptr; // [kMaxPrefillM, 4 * 128]
    __half* d_attn_out_ = nullptr;      // [kMaxPrefillM, 4096]
    __half* d_engram_vec_ = nullptr;    // [kMaxPrefillM, 2048]
    __half* d_ple_key_ = nullptr;       // [kMaxPrefillM, 8192]
    __half* d_ple_val_ = nullptr;       // [kMaxPrefillM, 2048]
    __half* d_ple_conv_state_ = nullptr;// sub-pointer inside d_recurrent_slab_ ([8192, 9])
    __half* d_logits_ = nullptr;        // [kMaxDecodeM, 248320]
    float* d_partial_ = nullptr;        // [kMaxDecodeM, 16 * 8192]
    int32_t* d_pos_ids_ = nullptr;      // [kMaxPrefillM, 3]
    QsaStepMeta* d_step_meta_ = nullptr;// One position descriptor per independent sequence

    // Contiguous GPU recurrent state slab (~61.5 MiB) + GPU D2D speculative rollback slab (~61.5 MiB)
    uint8_t* d_sublayer_arena_ = nullptr;
    uint8_t* d_recurrent_slab_ = nullptr;
    VerifyLayer* d_verify_layers_ = nullptr;
    uint8_t* d_recurrent_backup_ = nullptr;
    uint8_t* d_lane_states_ = nullptr;
    int32_t* d_lane_pages_ = nullptr;
    uint8_t* d_lane_seen_ = nullptr;
    size_t recurrent_slab_bytes_ = 0;
    size_t recurrent_main_bytes_ = 0;  // bytes before d_mtp_idx_k_tail_ (untouched by MTP draft!)

    // Sampling scratch + pinned host staging buffers
    float* d_argmax_vals_ = nullptr;
    int32_t* d_argmax_ids_ = nullptr;
    float* d_samp_stage_vals_ = nullptr;
    int32_t* d_samp_stage_ids_ = nullptr;
    uint8_t* d_seen_mask_ = nullptr;
    SamplingStepMeta* d_samp_meta_ = nullptr;
    SamplingStepMeta* h_pinned_samp_meta_ = nullptr;
    SpecDraftDist* d_draft_dists_ = nullptr;          // [3]
    SpecDraftDist* h_pinned_draft_dists_ = nullptr;   // [3]
    SpecVerifyResult* d_verify_res_ = nullptr;        // [1]
    SpecVerifyResult* h_pinned_verify_res_ = nullptr; // [1]
    int32_t* h_pinned_out_tok_ = nullptr;
    __half* h_pinned_embed_[2] = {nullptr, nullptr};     // ping-pong [kMaxPrefillM, 2048]
    int32_t* h_pinned_pos_ids_[2] = {nullptr, nullptr};  // ping-pong [kMaxPrefillM, 3]
    QsaStepMeta* h_pinned_step_meta_[2] = {nullptr, nullptr};
    hipEvent_t embed_copy_done_ev_[2] = {nullptr, nullptr};
    bool embed_copy_pending_[2] = {false, false};
    std::vector<int32_t> active_pos_ids_3d_;  // [prompt_len * 3] mRoPE (T, H, W)
    int32_t active_rope_delta_ = 0;

    // Per-layer recurrent states (sub-pointers inside d_recurrent_slab_)
    std::vector<float*> d_dn_states_;
    std::vector<__half*> d_conv_states_;

    // Per-layer INT4 Paged KV caches + QSA compressed indexer caches (10 full-attention layers)
    std::vector<void*> d_k_pages_;
    std::vector<void*> d_v_pages_;
    std::vector<Int8Vec128*> d_idx_k_caches_;
    std::vector<QsaIndexerTailState*> d_idx_k_tails_;
    int max_kv_pages_ = 0;
    int max_compressed_blocks_ = 0;
    size_t kv_page_bytes_per_layer_ = 0;
    int32_t* d_page_table_ = nullptr;
    int32_t* d_selected_blocks_ = nullptr;  // [kMaxPrefillM * (indexer_block_budget + 1)]
    // Prefill KV staging buffers (VRAM): resolved 4-token blocks + per-layer staging map.
    void* d_kv_stage_k_ = nullptr;
    void* d_kv_stage_v_ = nullptr;
    int32_t* d_stage_bt_ = nullptr;      // [max_compressed_blocks_ + 8] block -> staging slot (or -1)
    int32_t* d_stage_list_ = nullptr;    // [kv_stage_cap_blocks_] slot -> block id
    int32_t* d_stage_count_ = nullptr;   // [4] claimed slot counter
    int kv_stage_cap_blocks_ = 0;
    int kv_stage_max_blocks_ = 0;
    // Sparse-union prefill attention scratch (per 16-query tile union of selected KV blocks).
    QsaSparseUnionScratch qsa_union_{};
    float* d_idx_scores_ = nullptr;
    float* d_qsa_split_o_ = nullptr;
    float* d_qsa_split_ml_ = nullptr;

    MoeDecodeScratch moe_scratch_{};
    MoePrefillScratch moe_prefill_scratch_{};

    std::vector<void*> owned_gpu_ptrs_;
    std::vector<void*> owned_host_ptrs_;   // pinned host KV pages (kvmem_host_kv mode)
    template <typename T>
    T* gpu_alloc(size_t count) {
        T* p = nullptr;
        HIP_CHECK(hipMalloc(&p, count * sizeof(T)));
        owned_gpu_ptrs_.push_back(p);
        return p;
    }
};

}  // namespace qwen4
