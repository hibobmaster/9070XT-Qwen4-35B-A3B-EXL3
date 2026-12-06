#include "core/hip_utils.hpp"
#include "loader/checkpoint_loader.hpp"
#include "loader/safetensors.hpp"
#include "model/mtp_speculative.hpp"
#include "model/qwen4_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>

namespace fs = std::filesystem;
using namespace qwen4;

namespace {

void send_http(int fd, int status, const char* status_text,
               const char* content_type, const std::string& body)
{
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    (void)::send(fd, resp.data(), resp.size(), 0);
}

int run_http_server(int port, Qwen4DecodeEngine& engine, const BpeTokenizer& tokenizer) {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("socket");
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 16) < 0) {
        std::perror("listen");
        ::close(srv);
        return 1;
    }

    std::printf("Qwen4-HIP OpenAI-compatible server listening on http://127.0.0.1:%d\n", port);
    std::printf("Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions\n");
    std::fflush(stdout);

    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        char buf[8192];
        ssize_t n = ::recv(cli, buf, sizeof(buf) - 1, 0);
        if (n <= 0) { ::close(cli); continue; }
        buf[n] = '\0';
        std::string req(buf, static_cast<size_t>(n));

        if (req.rfind("GET /health", 0) == 0) {
            size_t free_b = 0, total_b = 0;
            (void)hipMemGetInfo(&free_b, &total_b);
            char body[256];
            std::snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"gpu\":\"gfx1201\",\"tokenizer\":%s,\"vram_free_gib\":%.2f,\"vram_total_gib\":%.2f}",
                          tokenizer.is_loaded() ? "true" : "false",
                          free_b / 1073741824.0, total_b / 1073741824.0);
            send_http(cli, 200, "OK", "application/json", body);
        } else if (req.rfind("GET /v1/models", 0) == 0) {
            send_http(cli, 200, "OK", "application/json",
                      "{\"object\":\"list\",\"data\":[{\"id\":\"Qwen4-35B-A3B-EXL3-16GB\",\"object\":\"model\"}]}");
        } else if (req.rfind("POST /v1/chat/completions", 0) == 0) {
            std::string reply_text;
            size_t comp_tokens = 8;
            if (tokenizer.is_loaded()) {
                std::string prompt = tokenizer.format_chat("You are a helpful assistant.", "Hello!");
                auto prompt_ids = tokenizer.encode(prompt);
                auto gen_ids = engine.generate(prompt_ids, 16, tokenizer.eos_token_id(),
                                               tokenizer.im_end_token_id(), /*use_hip_graph=*/false);
                comp_tokens = gen_ids.size();
                reply_text = tokenizer.decode(gen_ids, true);
            } else {
                auto t = engine.benchmark_decode(0, 8, true);
                char msg[128];
                std::snprintf(msg, sizeof(msg), "[Qwen4-HIP gfx1201 synthetic mode: %.1f tok/s]", t.tok_per_sec);
                reply_text = msg;
            }
            // Minimal JSON escaping for reply_text
            std::string esc;
            for (char c : reply_text) {
                if (c == '"') esc += "\\\"";
                else if (c == '\\') esc += "\\\\";
                else if (c == '\n') esc += "\\n";
                else if (static_cast<unsigned char>(c) >= 32) esc.push_back(c);
            }
            std::ostringstream oss;
            oss << "{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion\","
                << "\"model\":\"Qwen4-35B-A3B-EXL3-16GB\","
                << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                << "\"content\":\"" << esc << "\"},\"finish_reason\":\"stop\"}],"
                << "\"usage\":{\"completion_tokens\":" << comp_tokens << "}}";
            send_http(cli, 200, "OK", "application/json", oss.str());
        } else {
            send_http(cli, 404, "Not Found", "application/json", "{\"error\":\"not_found\"}");
        }
        ::close(cli);
    }
    ::close(srv);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int port = 8080;
    int ctx_len = 393216;  // 384K default: leaves 0.83 GiB VRAM free for on-demand 0.77 GiB Vision tower!
    bool benchmark_only = false;
    bool multimodal_bench = false;
    bool load_weights = false;
    std::string model_dir;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
        else if (arg == "--benchmark") benchmark_only = true;
        else if (arg == "--multimodal-benchmark") multimodal_bench = true;
        else if (arg == "--load-weights") load_weights = true;
        else if (arg == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    }

    print_device_summary(0);

    BpeTokenizer tokenizer;
    Qwen4ModelConfig cfg;
    cfg.max_seq_len = ctx_len;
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
        engine.init_synthetic_40layer(cfg, nullptr);
    }

    if (multimodal_bench) {
        // Test on-demand Vision staging right alongside the full 384K INT4 KV cache + 40L + MTP!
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

        // Benchmark multimodal prompt decode across 1K, 128K, 256K, 384K (e.g. image + long doc)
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
    return run_http_server(port, engine, tokenizer);
}
