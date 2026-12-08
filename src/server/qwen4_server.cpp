#include "core/hip_utils.hpp"
#include "loader/checkpoint_loader.hpp"
#include "loader/safetensors.hpp"
#include "model/mtp_speculative.hpp"
#include "model/qwen4_model.hpp"
#include "server/http_api.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "vision/qwen4_vision.hpp"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace qwen4;

namespace {

std::atomic<HttpApiServer*> g_active_server{nullptr};

void handle_shutdown_signal(int /*sig*/) {
    HttpApiServer* srv = g_active_server.load(std::memory_order_acquire);
    if (srv) {
        srv->stop();
    }
}

struct SignalServerGuard {
    explicit SignalServerGuard(HttpApiServer* srv) {
        g_active_server.store(srv, std::memory_order_release);
        struct sigaction sa{};
        sa.sa_handler = handle_shutdown_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;  // Do not set SA_RESTART so accept() wakes immediately
        (void)sigaction(SIGINT, &sa, nullptr);
        (void)sigaction(SIGTERM, &sa, nullptr);
    }
    ~SignalServerGuard() {
        g_active_server.store(nullptr, std::memory_order_release);
    }
};

std::string format_qwen4_chat(const std::string& user_prompt,
                              const std::string& effort = "off",
                              const std::string& extra_system = "") {
    std::string s = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (!extra_system.empty()) {
        s += "\n\n" + extra_system;
    }
    s += "<|im_end|>\n<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n<think>";
    if (effort == "off") {
        s += "</think>";
    }
    return s;
}

bool is_checkpoint_dir(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    if (fs::is_regular_file(dir / "model.safetensors.index.json", ec)) return true;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
            return true;
        }
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    (void)std::signal(SIGPIPE, SIG_IGN);

    HttpServerConfig srv_cfg;
    int ctx_len = 327680;  // 320K default (safest max context with layer-streamed Vision on 16 GiB VRAM)
    int max_output_tokens = 65536;
    bool no_vision = false;
    bool benchmark_only = false;
    bool multimodal_bench = false;
    bool run_eval = false;
    bool greedy = false;
    bool load_weights = false;
    int max_tokens = 256;
    std::string prompt_text;
    std::string effort = "high";
    size_t prefix_cache_slots = 32;
    std::string model_dir;
    bool explicit_model_name = false;
    std::vector<ModelSpec> extra_models;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--host" && i + 1 < argc) srv_cfg.host = argv[++i];
        else if (arg == "--port" && i + 1 < argc) srv_cfg.port = std::atoi(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) ctx_len = std::max(64, std::atoi(argv[++i]));
        else if (arg == "--max-output-tokens" && i + 1 < argc) {
            max_output_tokens = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--no-vision") no_vision = true;
        else if (arg == "--model-name" && i + 1 < argc) {
            srv_cfg.model_name = argv[++i];
            explicit_model_name = true;
        }
        else if (arg == "--extra-model" && i + 1 < argc) {
            std::string spec_arg = argv[++i];
            size_t eq = spec_arg.find('=');
            ModelSpec ms;
            if (eq != std::string::npos) {
                ms.id = spec_arg.substr(0, eq);
                ms.model_dir = spec_arg.substr(eq + 1);
            } else {
                ms.id = spec_arg;
            }
            if (ms.id.empty()) {
                std::fprintf(stderr, "Error: --extra-model requires a non-empty model id\n");
                return 1;
            }
            extra_models.push_back(std::move(ms));
        }
        else if (arg == "--prefix-cache-slots" && i + 1 < argc) {
            prefix_cache_slots = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-prefix-cache") srv_cfg.use_prefix_cache = false;
        else if (arg == "--no-hip-graph") srv_cfg.use_hip_graph = false;
        else if (arg == "--no-batched-prefill") srv_cfg.use_batched_prefill = false;
        else if (arg == "--no-speculative") srv_cfg.use_speculative_decode = false;
        else if (arg == "--benchmark") benchmark_only = true;
        else if (arg == "--multimodal-benchmark") multimodal_bench = true;
        else if (arg == "--eval") run_eval = true;
        else if (arg == "--greedy") greedy = true;
        else if (arg == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (arg == "--effort" && i + 1 < argc) effort = argv[++i];
        else if (arg == "--load-weights") load_weights = true;
        else if (arg == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    }

    print_device_summary(0);

    BpeTokenizer tokenizer;
    Qwen4ModelConfig cfg;
    cfg.max_seq_len = ctx_len;
    cfg.prefix_cache.enabled = srv_cfg.use_prefix_cache;
    cfg.prefix_cache.max_snapshots = prefix_cache_slots;

    srv_cfg.max_context_tokens = ctx_len;
    srv_cfg.max_output_tokens = std::min(max_output_tokens, ctx_len);
    {
        std::string norm_def = normalize_thinking_effort(effort);
        srv_cfg.default_thinking_effort = norm_def.empty() ? "high" : norm_def;
    }
    srv_cfg.vision_enabled = !no_vision;
    srv_cfg.synthetic_mode = !load_weights;

    Qwen4DecodeEngine engine;
    OnDemandVisionStreamer vision_streamer;
    Qwen4VisionEncoder vision_encoder;

    // Build deduplicated model catalog (auto-discovering subdirectories if --model-dir is a root folder)
    srv_cfg.models.clear();
    if (!model_dir.empty() && !is_checkpoint_dir(model_dir)) {
        std::vector<ModelSpec> discovered;
        std::error_code ec;
        if (fs::is_directory(model_dir, ec)) {
            for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
                if (ec) break;
                const std::string name = entry.path().filename().string();
                if (name.empty() || name[0] == '.') continue;
                if (is_checkpoint_dir(entry.path())) {
                    discovered.push_back(ModelSpec{name, entry.path().string(), !no_vision});
                }
            }
        }
        std::sort(discovered.begin(), discovered.end(),
                  [](const ModelSpec& a, const ModelSpec& b) { return a.id < b.id; });
        if (discovered.empty()) {
            if (load_weights) {
                std::fprintf(stderr, "Error: no checkpoints found in --model-dir '%s'\n",
                             model_dir.c_str());
                return 1;
            }
            srv_cfg.models.push_back(ModelSpec{srv_cfg.model_name, "", !no_vision});
        } else {
            auto it = std::find_if(discovered.begin(), discovered.end(),
                                   [&](const ModelSpec& m) { return m.id == srv_cfg.model_name; });
            if (it != discovered.end()) {
                std::rotate(discovered.begin(), it, it + 1);
            } else if (explicit_model_name) {
                std::fprintf(stderr, "Error: --model-name '%s' not found in '%s'. Available:",
                             srv_cfg.model_name.c_str(), model_dir.c_str());
                for (const auto& d : discovered) std::fprintf(stderr, " %s", d.id.c_str());
                std::fprintf(stderr, "\n");
                return 1;
            } else {
                srv_cfg.model_name = discovered.front().id;
            }
            srv_cfg.models = std::move(discovered);
            std::printf("[DISCOVERY] Found %zu models in %s (default=%s)\n",
                        srv_cfg.models.size(), model_dir.c_str(), srv_cfg.model_name.c_str());
        }
    } else {
        ModelSpec primary;
        primary.id = srv_cfg.model_name;
        primary.model_dir = model_dir;
        primary.vision_enabled = !no_vision;
        srv_cfg.models.push_back(std::move(primary));
    }
    for (auto& em : extra_models) {
        if (load_weights && (em.model_dir.empty() || !fs::exists(em.model_dir))) {
            std::fprintf(stderr, "Error: --extra-model '%s' directory missing or not found: %s\n",
                         em.id.c_str(), em.model_dir.c_str());
            return 1;
        }
        em.vision_enabled = !no_vision;
        auto it = std::find_if(srv_cfg.models.begin(), srv_cfg.models.end(),
                               [&](const ModelSpec& m) { return m.id == em.id; });
        if (it != srv_cfg.models.end()) {
            std::fprintf(stderr, "[WARN] Duplicate model id '%s'; updating directory\n", em.id.c_str());
            *it = em;
        } else {
            srv_cfg.models.push_back(em);
        }
    }

    auto try_load_tokenizer_from = [&](const std::string& dir) {
        if (tokenizer.is_loaded() || dir.empty()) return;
        std::string tok_path = (fs::path(dir) / "tokenizer.json").string();
        if (fs::exists(tok_path)) {
            tokenizer.load(tok_path);
            std::printf("[TOKENIZER] Loaded %zu tokens from %s\n",
                        tokenizer.vocab_size(), tok_path.c_str());
        }
    };
    try_load_tokenizer_from(model_dir);
    for (const auto& m : srv_cfg.models) {
        try_load_tokenizer_from(m.model_dir);
    }
    if (!tokenizer.is_loaded() && fs::exists("build/tokenizer.json")) {
        tokenizer.load("build/tokenizer.json");
        std::printf("[TOKENIZER] Loaded %zu tokens from build/tokenizer.json\n",
                    tokenizer.vocab_size());
    }

    auto load_model_runtime = [&](const ModelSpec& spec, bool force_vision_for_bench) {
        if (load_weights) {
            if (spec.model_dir.empty()) {
                throw std::runtime_error("Model '" + spec.id + "' has no --model-dir configured");
            }
            // Free previous Vision pinned host slab before loading new model to keep RAM bounded
            vision_encoder.init_synthetic();
            vision_streamer.reset();

            engine.load_from_checkpoint(spec.model_dir, cfg);

            const bool want_vision = (!no_vision && spec.vision_enabled) || force_vision_for_bench;
            if (want_vision) {
                SafetensorsRepo vis_repo;
                vis_repo.open(spec.model_dir);
                auto vis_inv = inspect_qwen4_checkpoint(vis_repo);
                if (vis_inv.vision_tensor_count > 0) {
                    vision_streamer.load_from_repo(vis_repo);
                    vision_encoder.init_from_streamer(&vision_streamer);
                    std::printf("[VISION] Loaded %.2f GiB BF16 Vision tower (%zu tensors) into pinned host RAM\n",
                                vision_streamer.bytes() / 1073741824.0,
                                vision_streamer.num_tensors());
                } else {
                    std::printf("[VISION] No model.visual.* tensors found in %s; disabling vision for %s\n",
                                spec.model_dir.c_str(), spec.id.c_str());
                }
            }
        } else {
            engine.clear_prefix_cache();
            engine.reset_ngram_draft_cache();
        }
    };

    if (load_weights) {
        if (model_dir.empty()) {
            std::fprintf(stderr, "Error: --load-weights requires --model-dir <dir>\n");
            return 1;
        }
        for (auto& m : srv_cfg.models) {
            if (!no_vision) {
                SafetensorsRepo r;
                r.open(m.model_dir);
                auto inv = inspect_qwen4_checkpoint(r);
                m.vision_enabled = (inv.vision_tensor_count > 0);
            } else {
                m.vision_enabled = false;
            }
        }
        srv_cfg.vision_enabled = std::any_of(
            srv_cfg.models.begin(), srv_cfg.models.end(),
            [](const ModelSpec& m) { return m.vision_enabled; });
        load_model_runtime(srv_cfg.models.front(), multimodal_bench);
    } else {
        const std::string& inspect_dir = srv_cfg.models.empty()
            ? model_dir
            : srv_cfg.models.front().model_dir;
        if (!inspect_dir.empty()) {
            SafetensorsRepo repo;
            repo.open(inspect_dir);
            auto inv = inspect_qwen4_checkpoint(repo);
            std::printf("Checkpoint: %zu shards | %zu tensors | %zu EXL3 linears\n"
                        "  GPU Language: %.2f GiB | Vision (Pinned Host): %.2f GiB\n"
                        "  Host Embeds:  %.2f GiB | Tiered Engram NVMe:   %.2f GiB\n",
                        inv.num_shards, inv.num_tensors, inv.exl3_linear_count,
                        inv.gpu_language_bytes / 1073741824.0,
                        inv.vision_bf16_bytes / 1073741824.0,
                        inv.host_embed_bytes / 1073741824.0,
                        inv.host_engram_bytes / 1073741824.0);
        }
        engine.init_synthetic_40layer(cfg, nullptr);
        if (!no_vision) {
            vision_encoder.init_synthetic();
        }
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

    if (!prompt_text.empty() || run_eval) {
        if (tokenizer.vocab_size() == 0) {
            std::fprintf(stderr, "Error: tokenizer.json not loaded; pass --model-dir <dir>\n");
            return 1;
        }
        struct EvalCase {
            const char* name;
            std::string user_prompt;
            std::string extra_system;
            std::string case_effort;
            int case_max_tokens;
        };
        std::vector<EvalCase> cases;
        if (!prompt_text.empty()) {
            cases.push_back({"Prompt", prompt_text, "", effort, max_tokens});
        } else {
            cases.push_back({
                "1. Factual QA (Engram / General Knowledge)",
                "What is the capital of France, and what river flows through it? Answer in two concise sentences.",
                "", "off", 128
            });
            cases.push_back({
                "2. Multi-Step Math Reasoning",
                "A train travels 180 km in 2 hours, then slows down and travels 150 km in 3 hours. What is its average speed for the entire trip? Show your calculation briefly.",
                "", "off", 192
            });
            cases.push_back({
                "3. Code Generation (Python)",
                "Write a clean Python function `is_balanced(s: str) -> bool` that checks whether parentheses (), brackets [], and braces {} are balanced, plus 2 assert tests.",
                "", "off", 256
            });
            cases.push_back({
                "4. Tool Calling (Qwen4 XML Format)",
                "What is the current weather in Tokyo in celsius?",
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
                "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]}},\"required\":[\"city\"]}}}\n"
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
                "off", 128
            });
            cases.push_back({
                "5. Thinking Mode Reasoning (effort=low)",
                "Solve for x: 3(x - 4) + 2x = 23.",
                "", "low", 256
            });
        }

        std::printf("\n================================================================================\n");
        std::printf("QWEN4-35B-A3B-EXL3-16GB LIVE ANSWER-QUALITY EVALUATION\n");
        std::printf("================================================================================\n");
        size_t total_gen = 0;
        size_t total_decode_tok = 0;
        double total_decode_ms = 0.0;
        size_t total_spec_acc = 0;
        size_t total_spec_draft = 0;
        for (const auto& tc : cases) {
            std::string formatted = format_qwen4_chat(tc.user_prompt, tc.case_effort, tc.extra_system);
            std::vector<int32_t> ids = tokenizer.encode(formatted);
            GenerateOptions gopts;
            gopts.max_new_tokens = tc.case_max_tokens;
            gopts.use_hip_graph = srv_cfg.use_hip_graph;
            gopts.use_prefix_cache = false;  // fresh exact state per eval case
            gopts.use_batched_prefill = srv_cfg.use_batched_prefill;
            gopts.use_speculative_decode = srv_cfg.use_speculative_decode;
            if (tc.case_effort == "off" || tc.case_effort == "none") {
                gopts.sampling.temperature = 0.7f;
                gopts.sampling.top_p = 0.80f;
                gopts.sampling.top_k = 20;
                gopts.sampling.min_p = 0.0f;
                gopts.sampling.presence_penalty = 1.5f;
                gopts.sampling.repetition_penalty = 1.0f;
            } else {
                gopts.sampling.temperature = 1.0f;
                gopts.sampling.top_p = 0.95f;
                gopts.sampling.top_k = 20;
                gopts.sampling.min_p = 0.0f;
                gopts.sampling.presence_penalty = 0.0f;
                gopts.sampling.repetition_penalty = 1.0f;
            }
            if (greedy) {
                gopts.sampling.temperature = 0.0f;
                gopts.sampling.presence_penalty = 0.0f;
                gopts.sampling.repetition_penalty = 1.0f;
            }

            std::printf("\n--- [%s] (prompt=%zu tok, effort=%s) ---\n",
                        tc.name, ids.size(), tc.case_effort.c_str());
            std::fflush(stdout);

            auto res = engine.generate_with_stats(ids, gopts, [&](int32_t tok) {
                std::string piece = tokenizer.decode_token(tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            });
            double decode_tps = (res.tokens.size() > 1 && res.decode_ms > 0.0)
                ? (1000.0 * static_cast<double>(res.tokens.size() - 1) / res.decode_ms)
                : 0.0;
            double spec_pct = res.speculative_drafted
                ? (100.0 * static_cast<double>(res.speculative_accepted) / static_cast<double>(res.speculative_drafted))
                : 0.0;
            std::printf("\n[STATS] generated=%zu tok | TTFT=%.1f ms | decode=%.1f ms (%.1f tok/s) | total=%.1f ms | spec=%zu/%zu (%.1f%%)\n",
                        res.tokens.size(), res.ttft_ms, res.decode_ms, decode_tps, res.total_ms,
                        res.speculative_accepted, res.speculative_drafted, spec_pct);
            total_gen += res.tokens.size();
            if (res.tokens.size() > 1) total_decode_tok += (res.tokens.size() - 1);
            total_decode_ms += res.decode_ms;
            total_spec_acc += res.speculative_accepted;
            total_spec_draft += res.speculative_drafted;
        }
        double sum_tps = (total_decode_tok > 0 && total_decode_ms > 0.0)
            ? (1000.0 * static_cast<double>(total_decode_tok) / total_decode_ms)
            : 0.0;
        double sum_spec_pct = total_spec_draft
            ? (100.0 * static_cast<double>(total_spec_acc) / static_cast<double>(total_spec_draft))
            : 0.0;
        std::printf("\n[EVAL SUMMARY] total_gen=%zu tok | decode=%.1f ms (%.1f tok/s) | spec=%zu/%zu (%.1f%%)\n",
                    total_gen, total_decode_ms, sum_tps, total_spec_acc, total_spec_draft, sum_spec_pct);
        auto es = engine.engram_stats();
        if (es.lookups > 0) {
            std::printf("\n[ENGRAM] lookups=%llu | cache_hit=%.1f%% | nvme_reads=%llu (avg %.1f us/batch)\n",
                        static_cast<unsigned long long>(es.lookups), es.hit_rate(),
                        static_cast<unsigned long long>(es.nvme_reads),
                        es.nvme_reads ? (es.total_nvme_us / static_cast<double>(es.nvme_reads)) : 0.0);
        }
        std::printf("================================================================================\n");
        return 0;
    }

    if (benchmark_only) {
        const int bench_pos = std::max(1023, ctx_len - 5);
        std::printf("Context Length: %d tokens (INT4 Paged KV Cache allocated, pos=%d)\n",
                    ctx_len, bench_pos);
        auto m = engine.benchmark_mtp_decode(15, 20, bench_pos);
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

    HttpApiServer server(engine, tokenizer, srv_cfg,
                         srv_cfg.vision_enabled ? &vision_encoder : nullptr);
    server.set_model_switch_callback([&](const ModelSpec& target, std::string& err_out) -> bool {
        try {
            std::printf("[SERVER] Hot-swapping model -> %s (%s)...\n",
                        target.id.c_str(),
                        target.model_dir.empty() ? "synthetic" : target.model_dir.c_str());
            std::fflush(stdout);
            load_model_runtime(target, false);
            return true;
        } catch (const std::exception& ex) {
            err_out = ex.what();
            std::fprintf(stderr, "[SERVER] Model swap to '%s' failed: %s\n",
                         target.id.c_str(), err_out.c_str());
            return false;
        }
    });
    SignalServerGuard sig_guard(&server);
    int bound = server.start_listening();
    if (bound < 0) return 1;

    std::printf("Qwen4-HIP multi-protocol server listening on http://%s:%d (active=%s, models=%zu)\n",
                srv_cfg.host.c_str(), bound, srv_cfg.model_name.c_str(), srv_cfg.models.size());
    for (size_t i = 0; i < srv_cfg.models.size(); ++i) {
        const auto& m = srv_cfg.models[i];
        std::printf("  Model[%zu]: id=%s | vision=%s | dir=%s\n",
                    i, m.id.c_str(),
                    m.vision_enabled ? "ON" : "OFF",
                    m.model_dir.empty() ? "<synthetic>" : m.model_dir.c_str());
    }
    std::printf("Config: Context=%d | MaxOutput=%d | DefaultEffort=%s | Vision=%s (%s) | Mode=%s\n",
                srv_cfg.max_context_tokens, srv_cfg.max_output_tokens,
                srv_cfg.default_thinking_effort.c_str(),
                srv_cfg.vision_enabled ? "ON" : "OFF",
                vision_encoder.has_real_weights() ? "RealViT-LayerStream" : "Synthetic",
                load_weights ? "RealWeights" : "Synthetic");
    std::printf("Features: PrefixCache=%s (%zu slots, EffortInvariant) | HIPGraph=%s | WMMA+SpecDecode=%s/%s | KeepAlive+Chunked+SSE\n",
                srv_cfg.use_prefix_cache ? "ON" : "OFF", prefix_cache_slots,
                srv_cfg.use_hip_graph ? "ON" : "OFF",
                srv_cfg.use_batched_prefill ? "ON" : "OFF",
                srv_cfg.use_speculative_decode ? "ON" : "OFF");
    std::printf("Endpoints:\n"
                "  System:        GET /health | GET /v1/metrics | GET /v1/models | GET /models | GET /v1/models/{id}\n"
                "  OpenAI Chat:   POST /v1/chat/completions | POST /v1/completions\n"
                "  Responses:     POST /v1/responses | GET/DELETE /v1/responses/{id} | GET /v1/responses/{id}/input_items\n"
                "                 POST /v1/responses/input_tokens | POST /v1/responses/compact\n"
                "  Conversations: POST/GET /v1/conversations | GET/POST/DELETE /v1/conversations/{id}\n"
                "                 GET/POST /v1/conversations/{id}/items | GET/PATCH/DELETE /v1/conversations/{id}/items/{item_id}\n"
                "                 POST /v1/conversations/{id}/compact\n"
                "  Anthropic:     POST /v1/messages | POST /v1/messages/count_tokens\n");
    std::fflush(stdout);

    server.serve_forever();
    std::printf("Qwen4-HIP server shut down cleanly.\n");
    return 0;
}
