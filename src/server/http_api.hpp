#pragma once

#include "model/qwen4_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace qwen4 {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;                     // 0 = bind ephemeral OS port (for tests)
    std::string model_name = "Qwen4-35B-A3B-EXL3-16GB";
    bool use_hip_graph = true;
    bool use_prefix_cache = true;
    bool use_batched_prefill = true;
    bool use_speculative_decode = true;
    int max_concurrent_conns = 32;
    int socket_timeout_sec = 30;
    size_t max_body_bytes = 16ULL << 20; // 16 MiB max external API request body
};

struct ApiTelemetry {
    uint64_t requests_total = 0;
    uint64_t requests_streaming = 0;
    uint64_t completion_tokens_total = 0;
    double total_ttft_ms = 0.0;
    double total_decode_ms = 0.0;
};

// High-performance OpenAI-compatible HTTP/1.1 server for external API calls:
//   - Persistent Connection: keep-alive + TCP_NODELAY + full Content-Length framing (up to 16 MiB)
//   - Concurrent HTTP/JSON/BPE parsing offloaded across CPU threads; GPU engine serialized cleanly
//   - Automatic multi-turn ChatML semantic boundary checkpointing -> Hybrid Prefix Cache
//   - Native SSE streaming (stream: true) with low TTFT + standard OpenAI usage.prompt_tokens_details.cached_tokens
//   - Live telemetry on GET /health and GET /v1/metrics
class HttpApiServer {
public:
    HttpApiServer(Qwen4DecodeEngine& engine,
                  const BpeTokenizer& tokenizer,
                  const HttpServerConfig& cfg = {});
    ~HttpApiServer();

    HttpApiServer(const HttpApiServer&) = delete;
    HttpApiServer& operator=(const HttpApiServer&) = delete;

    // Bind & listen on cfg.host:cfg.port. Returns actual bound port (useful when cfg.port == 0).
    int start_listening();

    // Blocking accept loop (call stop() from another thread or signal handler to exit cleanly).
    void serve_forever();

    // Stop accept loop and close listen socket.
    void stop();

    int bound_port() const { return bound_port_; }
    ApiTelemetry telemetry() const;

private:
    void handle_connection(int client_fd);

    Qwen4DecodeEngine& engine_;
    const BpeTokenizer& tokenizer_;
    HttpServerConfig cfg_;

    int listen_fd_ = -1;
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<int> active_conns_{0};
    std::atomic<uint64_t> req_seq_{0};

    std::mutex engine_mu_;
    mutable std::mutex stats_mu_;
    ApiTelemetry telemetry_{};
};

}  // namespace qwen4
