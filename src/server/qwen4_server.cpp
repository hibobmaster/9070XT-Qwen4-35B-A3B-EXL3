#include "core/hip_utils.hpp"
#include "loader/checkpoint_loader.hpp"
#include "loader/safetensors.hpp"
#include "model/mtp_speculative.hpp"
#include "model/qwen4_model.hpp"
#include "server/http_api.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;
using namespace qwen4;

int main(int argc, char** argv) {
    HttpServerConfig srv_cfg;
    int ctx_len = 393216;  // 384K default: leaves 0.83 GiB VRAM free for on-demand 0.77 GiB Vision tower!
    bool benchmark_only = false;
    bool multimodal_bench = false;
    bool load_weights = false;
    size_t prefix_cache_slots = 8;
    std::string model_dir;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--host" && i + 1 < argc) srv_cfg.host = argv[++i];
        else if (arg == "--port" && i + 1 < argc) srv_cfg.port = std::atoi(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
        else if (arg == "--prefix-cache-slots" && i + 1 < argc) {
            prefix_cache_slots = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-prefix-cache") srv_cfg.use_prefix_cache = false;
        else if (arg == "--no-hip-graph") srv_cfg.use_hip_graph = false;
        else if (arg == "--no-batched-prefill") srv_cfg.use_batched_prefill = false;
        else if (arg == "--benchmark") benchmark_only = true;
        else if (arg == "--multimodal-benchmark") multimodal_bench = true;
        else if (arg == "--load-weights") load_weights = true;
        else if (arg == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    }

    print_device_summary(0);

    BpeTokenizer tokenizer;
    Qwen4ModelConfig cfg;
    cfg.max_seq_len = ctx_len;
    cfg.prefix_cache.enabled = srv_cfg.use_prefix_cache;
    cfg.prefix_cache.max_snapshots = prefix_cache_slots;

    Qwen4DecodeEngine engine;
    OnDemandVisionStreamer vision_streamer;

    if (!model_dir.empty()) {
        std::string tok_path = (fs::path(model_dir) / "tokenizer.json").string();
        if (fs::exists(tok_path)) {
            tokenizer.load(tok_path);
            std::printf("[TOKENIZER] Loaded %zu tokens from %s\n",
                        tokenizer.vocab_size(), tok_path.c_str());
        }
        if (load_weights) {
            if (multimodal_bench) {
                SafetensorsRepo vis_repo;
                vis_repo.open(model_dir);
                vision_streamer.load_from_repo(vis_repo);
                std::printf("[VISION] Loaded %.2f GiB BF16 Vision tower into pinned host RAM\n",
                            vision_streamer.bytes() / 1073741824.0);
            }
            engine.load_from_checkpoint(model_dir, cfg);
        } else {
            SafetensorsRepo repo;
            repo.open(model_dir);
            auto inv = inspect_qwen4_checkpoint(repo);
            std::printf("Checkpoint: %zu shards | %zu tensors | %zu EXL3 linears\n"
                        "  GPU Language: %.2f GiB | Vision (Pinned Host): %.2f GiB\n"
                        "  Host Embeds:  %.2f GiB | Tiered Engram NVMe:   %.2f GiB\n",
                        inv.num_shards, inv.num_tensors, inv.exl3_linear_count,
                        inv.gpu_language_bytes / 1073741824.0,
                        inv.vision_bf16_bytes / 1073741824.0,
                        inv.host_embed_bytes / 1073741824.0,
                        inv.host_engram_bytes / 1073741824.0);
            engine.init_synthetic_40layer(cfg, nullptr);
        }
    } else {
        if (fs::exists("build/tokenizer.json")) {
            tokenizer.load("build/tokenizer.json");
            std::printf("[TOKENIZER] Loaded %zu tokens from build/tokenizer.json\n",
                        tokenizer.vocab_size());
        }
        engine.init_synthetic_40layer(cfg, nullptr);
    }

    if (multimodal_bench) {
        float stage_ms = vision_streamer.stage_to_gpu();
        size_t free_peak = 0, total_v = 0;
        HIP_CHECK(hipMemGetInfo(&free_peak, &total_v));
        double stage_gbps = (static_cast<double>(vision_streamer.bytes()) / 1e9) / (stage_ms / 1e3);
        std::printf("\n=== ON-DEMAND VISION TOWER STAGE (PCIe 5.0 x16 @ %dK KV ALLOCATED) ===\n",
                    ctx_len / 1024);
        std::printf("  Vision DMA (%.2f GiB Pinned -> VRAM): %.2f ms (%.1f GB/s)\n",
                    vision_streamer.bytes() / 1073741824.0, stage_ms, stage_gbps);
        std::printf("  Peak VRAM Free WITH Vision Resident:  %.2f / %.2f GiB\n",
                    free_peak / 1073741824.0, total_v / 1073741824.0);
        vision_streamer.release_gpu();
        size_t free_after = 0;
        HIP_CHECK(hipMemGetInfo(&free_after, &total_v));
        std::printf("  VRAM Free After Vision Release:       %.2f / %.2f GiB\n\n",
                    free_after / 1073741824.0, total_v / 1073741824.0);

        const int test_ctxs[] = {1024, 131072, 262144, 393216};
        std::printf("========================================================================================\n");
        std::printf("%-10s | %-11s | %-11s | %-11s | %-12s | %-12s\n",
                    "Context", "Vision DMA", "M=1 Decode", "M=4 Verify", "MTP @ 80%", "MTP Ceiling");
        std::printf("----------------------------------------------------------------------------------------\n");
        for (int c : test_ctxs) {
            if (c > ctx_len) continue;
            float dma_ms = vision_streamer.stage_to_gpu();
            vision_streamer.release_gpu();
            auto m = engine.benchmark_mtp_decode(2, 15, c - 5);
            std::printf("%-4dK      | %6.2f ms   | %6.1f t/s  | %6.2f ms   | %6.1f t/s   | %6.1f t/s\n",
                        c / 1024, dma_ms, m.m1_tok_s, m.verify_m4_ms, m.eff_tok_s_80, m.eff_tok_s_max);
        }
        std::printf("========================================================================================\n");
        return 0;
    }

    if (benchmark_only) {
        const int bench_pos = std::max(1023, ctx_len - 5);
        std::printf("Context Length: %d tokens (INT4 Paged KV Cache allocated, pos=%d)\n",
                    ctx_len, bench_pos);
        auto m = engine.benchmark_mtp_decode(3, 20, bench_pos);
        std::printf("--------------------------------------------------------------------------------\n");
        std::printf("M=1  Decode (40L HIP Graph + fdot2):  %6.2f ms/tok  (%6.1f tok/s)\n",
                    m.m1_ms, m.m1_tok_s);
        std::printf("MTP  Draft  (1x mtp.layers.0 + head): %6.2f ms/draft\n", m.mtp_draft_ms);
        std::printf("M=4  Verify (40L HIP Graph + head):   %6.2f ms/4tok (%.2fx of M=1)\n",
                    m.verify_m4_ms, m.verify_m4_ms / m.m1_ms);
        std::printf("MTP  K=3 Speculative Step Total:      %6.2f ms/step\n", m.step_k3_ms);
        std::printf("  -> Effective @ 70%% accept (2.53 tok/step): %6.1f tok/s\n", m.eff_tok_s_70);
        std::printf("  -> Effective @ 80%% accept (2.95 tok/step): %6.1f tok/s\n", m.eff_tok_s_80);
        std::printf("  -> Ceiling   @100%% accept (4.00 tok/step): %6.1f tok/s\n", m.eff_tok_s_max);
        std::printf("--------------------------------------------------------------------------------\n");
        return 0;
    }

    HttpApiServer server(engine, tokenizer, srv_cfg);
    int bound = server.start_listening();
    if (bound < 0) return 1;

    std::printf("Qwen4-HIP OpenAI-compatible server listening on http://%s:%d\n",
                srv_cfg.host.c_str(), bound);
    std::printf("Features: PrefixCache=%s (%zu slots) | HIPGraph=%s | BatchedM4Prefill=%s | KeepAlive+SSE\n",
                srv_cfg.use_prefix_cache ? "ON" : "OFF", prefix_cache_slots,
                srv_cfg.use_hip_graph ? "ON" : "OFF",
                srv_cfg.use_batched_prefill ? "ON" : "OFF");
    std::printf("Endpoints: GET /health | GET /v1/models | GET /v1/metrics | "
                "POST /v1/chat/completions | POST /v1/completions\n");
    std::fflush(stdout);

    server.serve_forever();
    return 0;
}
