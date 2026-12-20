#pragma once

#include "model/qwen4_model.hpp"
#include "server/conversation_store.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "vision/qwen4_vision.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace qwen4 {

struct ModelSpec {
    std::string id;
    std::string model_dir;
    bool vision_enabled = true;
};

struct HttpServerConfig {
    std::string lease_key;
    std::string host = "127.0.0.1";
    int port = 8080;                     // 0 = bind ephemeral OS port (for tests)
    std::string model_name = "Qwen4-35B-A3B-EXL3-16GB";
    std::vector<ModelSpec> models;       // Optional multi-model catalog (empty => single model_name)
    bool use_hip_graph = true;
    bool use_prefix_cache = true;
    bool use_batched_prefill = true;
    bool use_speculative_decode = true;
    int max_concurrent_conns = 32;
    int socket_timeout_sec = 300;
    size_t max_body_bytes = 64ULL << 20; // 64 MiB max external API request body
    int max_context_tokens = 0;          // 0 = fall back to engine_.config().max_seq_len
    int max_output_tokens = 65536;
    std::string default_thinking_effort = "high";
    bool vision_enabled = true;
    bool synthetic_mode = false;
    size_t max_conversations = 1024;
    size_t max_responses = 4096;
};

struct ApiTelemetry {
    uint64_t requests_total = 0;
    uint64_t requests_streaming = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t batched_decode_tokens = 0;
    double total_ttft_ms = 0.0;
    double total_decode_ms = 0.0;
    uint64_t model_switches = 0;
    double last_model_switch_ms = 0.0;

    // Live/last request snapshot, updated from generate_request() and streamed
    // through /v1/metrics ("live") for external dashboards. While a request is
    // in flight these fields track it; once idle they keep the last result.
    uint64_t active_requests = 0;        // in-flight (queued or generating)
    uint64_t live_request_id = 0;        // sequence id of the request owning live_*
    int live_phase = 2;                  // 0 = prefill, 1 = decode, 2 = idle
    uint64_t live_prompt_tokens = 0;
    uint64_t live_prefilled_tokens = 0;  // uncached tokens actually prefilled
    uint64_t live_generated_tokens = 0;
    double live_ttft_ms = 0.0;
    double live_decode_ms = 0.0;
    double live_total_ms = 0.0;
    double live_prefill_ms = 0.0;
    double live_prefill_tok_s = 0.0;
    double live_decode_tok_s = 0.0;
    uint64_t last_finished_unix_ms = 0;
};

// High-performance multi-protocol HTTP/1.1 server:
//   - OpenAI Chat Completions (/v1/chat/completions, /v1/completions)
//   - OpenAI Responses API (/v1/responses, /input_tokens, /compact, /{id}, /{id}/input_items)
//   - OpenAI Conversations API (/v1/conversations, /{id}, /{id}/items, /{id}/compact)
//   - Anthropic Messages API (/v1/messages, /v1/messages/count_tokens)
//   - Model Discovery (/v1/models, /models, /v1/models/{id}) & Telemetry (/health, /v1/metrics)
class HttpApiServer {
public:
    HttpApiServer(Qwen4DecodeEngine& engine,
                  const BpeTokenizer& tokenizer,
                  const HttpServerConfig& cfg = {},
                  Qwen4VisionEncoder* vision_encoder = nullptr);
    ~HttpApiServer();

    HttpApiServer(const HttpApiServer&) = delete;
    HttpApiServer& operator=(const HttpApiServer&) = delete;

    // Bind & listen on cfg.host:cfg.port. Returns actual bound port (useful when cfg.port == 0).
    int start_listening();

    // Blocking accept loop (call stop() from another thread or signal handler to exit cleanly).
    void serve_forever(int control_fd = -1);

    // Stop accept loop and close listen socket (async-signal-safe).
    void stop();

    using ModelSwitchFn = std::function<bool(const ModelSpec& target, std::string& err_out)>;
    void set_model_switch_callback(ModelSwitchFn fn);
    std::string active_model_id() const;

    int bound_port() const { return bound_port_; }
    ApiTelemetry telemetry() const;
    ConversationStore& conversation_store() { return conv_store_; }
    const ConversationStore& conversation_store() const { return conv_store_; }

private:
    struct EngineMetrics {
        PrefixCacheStats prefix;
        EngramStats engram;
        bool has_engram = false;
        uint64_t graphs = 0;
        uint64_t drafted = 0;
        uint64_t accepted = 0;
        int context = 0;
    };
    EngineMetrics engine_metrics();
    void refresh_engine_metrics_locked();
    // Consolidated live view used by /v1/metrics ("live") and the /stats dashboard.
    struct LiveView {
        uint64_t active_requests = 0;
        int phase = 2;                 // 0 = prefill, 1 = decode, 2 = idle
        uint64_t prompt_tokens = 0;
        uint64_t generated_tokens = 0;
        uint64_t prefilled_tokens = 0; // last completed request: tokens actually prefilled
        uint64_t prefill_total = 0;    // current/last request: tokens needing prefill
        uint64_t prefill_done = 0;
        double prefill_ms = 0.0;
        double prefill_tok_s = 0.0;
        double decode_tok_s = 0.0;
        double ttft_ms = 0.0;
        double decode_ms = 0.0;
        double total_ms = 0.0;
        uint64_t last_finished_unix_ms = 0;
    };
    LiveView live_view();
    std::string build_stats_json();
    void handle_connection(int client_fd);
    int effective_max_context_tokens() const;
    int effective_max_output_tokens() const;
    Qwen4VisionEncoder* active_vision_encoder();
    const ModelSpec* find_model(std::string_view id) const;
    const ModelSpec* resolve_request_model(const std::string& requested,
                                           std::string& out_model_id,
                                           bool& out_not_found) const;
    bool ensure_model_loaded_locked(const ModelSpec& target, std::string& err_out);
    GenerateResult generate_request(bool queued, const std::vector<int32_t>& prompt,
                                    const GenerateOptions& options,
                                    const std::function<void(int32_t)>& on_token = {});

    Qwen4DecodeEngine& engine_;
    const BpeTokenizer& tokenizer_;
    HttpServerConfig cfg_;
    std::vector<ModelSpec> models_;
    std::string active_model_id_;
    ModelSwitchFn model_switch_fn_;
    Qwen4VisionEncoder* vision_encoder_ = nullptr;
    std::unique_ptr<Qwen4VisionEncoder> fallback_vision_encoder_;
    ConversationStore conv_store_;

    std::atomic<int> listen_fd_{-1};
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<int> active_conns_{0};
    std::atomic<uint64_t> req_seq_{0};

    std::mutex engine_mu_;
    mutable std::mutex stats_mu_;
    uint64_t live_request_seq_ = 0;      // guarded by stats_mu_
    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    ApiTelemetry telemetry_{};
    EngineMetrics metrics_{};

    struct VisionCacheImpl;
    std::unique_ptr<VisionCacheImpl> vis_cache_;
    struct GenerationQueue;
    std::unique_ptr<GenerationQueue> generation_queue_;
};

}  // namespace qwen4
