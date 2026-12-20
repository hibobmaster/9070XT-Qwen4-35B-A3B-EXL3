#include <poll.h>
#include "server/http_api.hpp"
#include "server/hw_telemetry.hpp"
#include "dashboard_html.inc"

#include "server/json_utils.hpp"
#include "server/output_parser.hpp"
#include "vision/image_decoder.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <list>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4 {

namespace {

// ============================================================================
// String, URL, and Header Utilities
// ============================================================================

std::string to_lower_ascii(std::string_view sv) {
    std::string s(sv);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_ws(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string url_decode(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '%' && i + 2 < sv.size()) {
            int hi = hex_val(sv[i + 1]);
            int lo = hex_val(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        } else if (sv[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(sv[i]);
    }
    return out;
}

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query) {
    std::unordered_map<std::string, std::string> params;
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string_view pair = (amp == std::string_view::npos)
                                    ? query.substr(pos)
                                    : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string_view::npos) {
            params[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
        } else if (!pair.empty()) {
            params[url_decode(pair)] = "";
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return params;
}

std::string hex_u64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string make_id(const char* prefix, uint64_t seq) {
    return std::string(prefix) + std::to_string(seq);
}

std::string make_thinking_signature(std::string_view reasoning, uint64_t seq) {
    const uint64_t h = fnv1a_64(reinterpret_cast<const uint8_t*>(reasoning.data()), reasoning.size());
    return "sig_qwen4_" + std::to_string(seq) + "_" + hex_u64(h);
}

const char* tier_to_str(PrefixMatchResult::Tier t) {
    switch (t) {
        case PrefixMatchResult::Tier::Tier0LiveGpu:  return "tier0_live_gpu";
        case PrefixMatchResult::Tier::Tier1Snapshot: return "tier1_snapshot";
        default:                                     return "miss";
    }
}

// ============================================================================
// HTTP/1.1 Transport, CORS, Chunked Framing, and Client Disconnect Detection
// ============================================================================

constexpr const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, OpenAI-Beta\r\n"
    "Access-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\n";

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_http_response(int fd,
                        int status,
                        const char* status_text,
                        const char* content_type,
                        const std::string& body,
                        bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << kCorsHeaders
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << body;
    std::string resp = oss.str();
    return send_all(fd, resp.data(), resp.size());
}

bool send_sse_headers(int fd, bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Transfer-Encoding: chunked\r\n"
        << kCorsHeaders
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
    std::string hdr = oss.str();
    return send_all(fd, hdr.data(), hdr.size());
}

bool send_http_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    return send_all(fd, hdr, static_cast<size_t>(hlen)) &&
           send_all(fd, payload.data(), payload.size()) &&
           send_all(fd, "\r\n", 2);
}

bool send_http_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

bool is_client_disconnected(int fd) {
    char buf = 0;
    ssize_t n = ::recv(fd, &buf, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return false;
        }
        return true;
    }
    return false;
}

bool send_openai_error(int fd,
                       int status,
                       const char* status_text,
                       const std::string& message,
                       const char* type,
                       const char* code,
                       bool keep_alive) {
    JsonValue err = JsonValue::make_object();
    err.set("message", message);
    err.set("type", type);
    err.set("param", nullptr);
    if (code && code[0] != '\0') {
        err.set("code", code);
    } else {
        err.set("code", nullptr);
    }
    JsonValue root = JsonValue::make_object();
    root.set("error", std::move(err));
    return send_http_response(fd, status, status_text, "application/json", dump_json(root), keep_alive);
}

bool send_anthropic_error(int fd,
                          int status,
                          const char* status_text,
                          const char* type,
                          const std::string& message,
                          bool keep_alive) {
    JsonValue err = JsonValue::make_object();
    err.set("type", type);
    err.set("message", message);
    JsonValue root = JsonValue::make_object();
    root.set("type", "error");
    root.set("error", std::move(err));
    return send_http_response(fd, status, status_text, "application/json", dump_json(root), keep_alive);
}

bool send_protocol_error(int fd,
                         bool is_anthropic,
                         int status,
                         const char* status_text,
                         const std::string& message,
                         const char* type,
                         const char* code,
                         bool keep_alive) {
    if (is_anthropic) {
        return send_anthropic_error(fd, status, status_text, type, message, keep_alive);
    }
    return send_openai_error(fd, status, status_text, message, type, code, keep_alive);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string version;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    bool keep_alive = true;
};

bool recv_more(int fd,
               std::string& io_buf,
               int timeout_sec,
               const std::atomic<bool>& running,
               bool check_running_slice) {
    if (check_running_slice) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
        while (running.load(std::memory_order_acquire)) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            int wait_ms = static_cast<int>(std::min<int64_t>(
                200, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
            if (wait_ms <= 0) wait_ms = 1;
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) continue;
            if (pfd.revents & (POLLERR | POLLNVAL)) return false;
            break;
        }
        if (!running.load(std::memory_order_acquire)) return false;
    }

    char tmp[16384];
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    io_buf.append(tmp, static_cast<size_t>(n));
    return true;
}

bool read_http_request(int fd,
                       std::string& io_buf,
                       size_t max_body_bytes,
                       int timeout_sec,
                       const std::atomic<bool>& running,
                       HttpRequest& out,
                       int& out_err_status,
                       std::string& out_err_msg) {
    out = HttpRequest{};
    out_err_status = 0;
    out_err_msg.clear();

    size_t hdr_end = std::string::npos;
    while ((hdr_end = io_buf.find("\r\n\r\n")) == std::string::npos) {
        if (io_buf.size() > 65536) {
            out_err_status = 431;
            out_err_msg = "Request header fields too large";
            return false;
        }
        if (!recv_more(fd, io_buf, timeout_sec, running, io_buf.empty())) {
            return false;
        }
    }

    const std::string hdrs = io_buf.substr(0, hdr_end);
    io_buf.erase(0, hdr_end + 4);

    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    std::istringstream rl(req_line);
    std::string raw_target;
    if (!(rl >> out.method >> raw_target >> out.version)) {
        out_err_status = 400;
        out_err_msg = "Malformed HTTP request line";
        return false;
    }
    size_t qpos = raw_target.find('?');
    if (qpos == std::string::npos) {
        out.path = std::move(raw_target);
    } else {
        out.path = raw_target.substr(0, qpos);
        out.query = raw_target.substr(qpos + 1);
    }

    out.keep_alive = (out.version == "HTTP/1.1");
    bool has_content_length = false;
    size_t content_length = 0;
    bool is_chunked = false;
    bool expect_continue = false;

    size_t pos = (line_end == std::string::npos) ? hdrs.size() : line_end + 2;
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string name = to_lower_ascii(trim_ws(std::string_view(line).substr(0, colon)));
            std::string val = trim_ws(std::string_view(line).substr(colon + 1));
            if (!name.empty()) {
                auto it = out.headers.find(name);
                if (it == out.headers.end()) {
                    out.headers.emplace(name, val);
                } else {
                    it->second += ", " + val;
                }
            }
            if (name == "content-length") {
                has_content_length = true;
                char* endp = nullptr;
                unsigned long long clv = std::strtoull(val.c_str(), &endp, 10);
                if (val.empty() || endp == val.c_str()) {
                    out_err_status = 400;
                    out_err_msg = "Invalid Content-Length header";
                    return false;
                }
                content_length = static_cast<size_t>(clv);
            } else if (name == "transfer-encoding") {
                if (to_lower_ascii(val).find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
            } else if (name == "connection") {
                std::string lv = to_lower_ascii(val);
                if (lv.find("close") != std::string::npos) out.keep_alive = false;
                else if (lv.find("keep-alive") != std::string::npos) out.keep_alive = true;
            } else if (name == "expect") {
                if (to_lower_ascii(val).find("100-continue") != std::string::npos) {
                    expect_continue = true;
                }
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    if (expect_continue && (is_chunked || content_length > 0)) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) {
            return false;
        }
    }

    if (is_chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = io_buf.find("\r\n")) == std::string::npos) {
                if (io_buf.size() > 8192) {
                    out_err_status = 400;
                    out_err_msg = "Malformed chunk header";
                    return false;
                }
                if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
            }
            std::string size_line = io_buf.substr(0, crlf);
            io_buf.erase(0, crlf + 2);

            size_t semi = size_line.find(';');
            std::string hex_part = trim_ws(semi == std::string::npos
                                               ? std::string_view(size_line)
                                               : std::string_view(size_line).substr(0, semi));
            if (hex_part.empty()) {
                out_err_status = 400;
                out_err_msg = "Empty chunk size";
                return false;
            }
            char* endp = nullptr;
            unsigned long long chunk_sz_ull = std::strtoull(hex_part.c_str(), &endp, 16);
            if (endp == hex_part.c_str() || *endp != '\0') {
                out_err_status = 400;
                out_err_msg = "Invalid chunk size";
                return false;
            }
            size_t chunk_sz = static_cast<size_t>(chunk_sz_ull);
            if (chunk_sz == 0) {
                // Consume optional trailer lines until blank line
                while (true) {
                    size_t tcrlf = std::string::npos;
                    while ((tcrlf = io_buf.find("\r\n")) == std::string::npos) {
                        if (io_buf.size() > 16384) return false;
                        if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
                    }
                    bool is_empty = (tcrlf == 0);
                    io_buf.erase(0, tcrlf + 2);
                    if (is_empty) break;
                }
                break;
            }

            if (chunk_sz > max_body_bytes || out.body.size() > max_body_bytes - chunk_sz) {
                out_err_status = 413;
                out_err_msg = "Request body exceeds max_body_bytes";
                return false;
            }
            while (io_buf.size() < chunk_sz + 2) {
                if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
            }
            out.body.append(io_buf.data(), chunk_sz);
            if (io_buf[chunk_sz] != '\r' || io_buf[chunk_sz + 1] != '\n') {
                out_err_status = 400;
                out_err_msg = "Missing CRLF after chunk payload";
                return false;
            }
            io_buf.erase(0, chunk_sz + 2);
        }
    } else if (has_content_length) {
        if (content_length > max_body_bytes) {
            out_err_status = 413;
            out_err_msg = "Request body exceeds max_body_bytes";
            return false;
        }
        while (io_buf.size() < content_length) {
            if (!recv_more(fd, io_buf, timeout_sec, running, false)) return false;
        }
        if (content_length > 0) {
            out.body.assign(io_buf.data(), content_length);
            io_buf.erase(0, content_length);
        }
    }

    return true;
}

// ============================================================================
// Vision Decoding & Caching Helpers
// ============================================================================

struct PendingImage {
    PreprocessedImage pre;
    std::array<uint8_t, 32> sha256{};
};

struct VisionCacheEntry {
    const Qwen4VisionEncoder* encoder = nullptr;
    std::array<uint8_t, 32> sha256{};
    int grid_h = 0;
    int grid_w = 0;
    VisualEmbedSpan span;
};

}  // namespace

struct HttpApiServer::VisionCacheImpl {
    static constexpr size_t kMaxEntries = 32;

    std::vector<VisualEmbedSpan> encode_all_locked(Qwen4VisionEncoder* encoder,
                                                   const std::vector<PendingImage>& pending,
                                                   const std::vector<ImageSpan>& spans) {
        std::vector<VisualEmbedSpan> out;
        if (!encoder || spans.empty()) return out;
        out.reserve(spans.size());

        for (const auto& ispan : spans) {
            if (ispan.image_index >= pending.size()) {
                throw std::runtime_error("Image index out of bounds during prompt encoding");
            }
            const PendingImage& pi = pending[ispan.image_index];
            VisualEmbedSpan ves;
            if (!lookup(encoder, pi.sha256, pi.pre.grid_h, pi.pre.grid_w, ves)) {
                ves = encoder->encode(pi.pre, ispan.start_token_pos);
                insert(encoder, pi.sha256, pi.pre.grid_h, pi.pre.grid_w, ves);
            }
            ves.start_pos = ispan.start_token_pos;
            out.push_back(std::move(ves));
        }
        return out;
    }

    void clear() { entries_.clear(); }

private:
    bool lookup(const Qwen4VisionEncoder* enc,
                const std::array<uint8_t, 32>& sha,
                int gh,
                int gw,
                VisualEmbedSpan& out) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->encoder == enc && it->grid_h == gh && it->grid_w == gw && it->sha256 == sha) {
                out = it->span;
                entries_.splice(entries_.begin(), entries_, it);
                return true;
            }
        }
        return false;
    }

    void insert(const Qwen4VisionEncoder* enc,
                const std::array<uint8_t, 32>& sha,
                int gh,
                int gw,
                const VisualEmbedSpan& span) {
        if (entries_.size() >= kMaxEntries) {
            entries_.pop_back();
        }
        entries_.push_front(VisionCacheEntry{enc, sha, gh, gw, span});
    }

    std::list<VisionCacheEntry> entries_;
};

namespace {

bool decode_and_queue_image_uri(std::string_view uri_or_b64,
                                bool vision_enabled,
                                std::vector<ContentPart>& parts,
                                std::vector<PendingImage>& pending_images,
                                std::string& err) {
    if (!vision_enabled) {
        err = "Vision inputs are disabled on this server (--no-vision)";
        return false;
    }
    DecodedImage dec;
    std::string derr;
    if (!decode_image_from_uri_or_base64(uri_or_b64, dec, &derr)) {
        err = derr.empty() ? "Failed to decode image" : derr;
        return false;
    }
    PreprocessedImage pre = preprocess_image_for_qwen4(dec);
    const size_t img_idx = pending_images.size();
    const size_t ntok = static_cast<size_t>(std::max(0, pre.num_visual_tokens()));
    PendingImage pi;
    pi.pre = std::move(pre);
    pi.sha256 = dec.sha256;
    pending_images.push_back(std::move(pi));
    parts.push_back(ContentPart{ContentPart::Type::Image, "", img_idx, ntok});
    return true;
}

bool decode_and_queue_raw_base64_image(std::string_view b64,
                                       bool vision_enabled,
                                       std::vector<ContentPart>& parts,
                                       std::vector<PendingImage>& pending_images,
                                       std::string& err) {
    if (!vision_enabled) {
        err = "Vision inputs are disabled on this server (--no-vision)";
        return false;
    }
    std::vector<uint8_t> raw;
    std::string derr;
    if (!base64_decode(b64, raw, &derr)) {
        err = derr.empty() ? "Invalid base64 image data" : derr;
        return false;
    }
    DecodedImage dec;
    if (!decode_image(raw, dec, &derr)) {
        err = derr.empty() ? "Unsupported or corrupt image data" : derr;
        return false;
    }
    PreprocessedImage pre = preprocess_image_for_qwen4(dec);
    const size_t img_idx = pending_images.size();
    const size_t ntok = static_cast<size_t>(std::max(0, pre.num_visual_tokens()));
    PendingImage pi;
    pi.pre = std::move(pre);
    pi.sha256 = dec.sha256;
    pending_images.push_back(std::move(pi));
    parts.push_back(ContentPart{ContentPart::Type::Image, "", img_idx, ntok});
    return true;
}

// ============================================================================
// Tool Parsing & Tool Choice Helpers
// ============================================================================

bool parse_openai_tool(const JsonValue& item, ToolDefinition& out) {
    if (!item.is_object()) return false;
    const JsonValue* fn = item.find("function");
    const JsonValue& src = (fn && fn->is_object()) ? *fn : item;
    out.name = get_string(src, "name");
    if (out.name.empty()) return false;
    out.description = get_string(src, "description");
    if (const JsonValue* p = src.find("parameters"); p && p->is_object()) {
        out.parameters_json = dump_json(*p);
    } else if (p && p->is_string()) {
        out.parameters_json = p->as_string();
    } else {
        out.parameters_json = "{\"type\":\"object\",\"properties\":{}}";
    }
    out.raw_openai_json.clear();
    return true;
}

bool parse_anthropic_tool(const JsonValue& item, ToolDefinition& out) {
    if (!item.is_object()) return false;
    out.name = get_string(item, "name");
    if (out.name.empty()) return false;
    out.description = get_string(item, "description");
    if (const JsonValue* p = item.find("input_schema"); p && p->is_object()) {
        out.parameters_json = dump_json(*p);
    } else if (const JsonValue* p2 = item.find("parameters"); p2 && p2->is_object()) {
        out.parameters_json = dump_json(*p2);
    } else {
        out.parameters_json = "{\"type\":\"object\",\"properties\":{}}";
    }
    out.raw_openai_json.clear();
    return true;
}

void apply_tool_choice(const JsonValue* tc_val,
                       std::vector<ToolDefinition>& tools,
                       std::string& out_mode) {
    out_mode = "auto";
    if (!tc_val || tc_val->is_null()) return;

    std::string forced_name;
    if (tc_val->is_string()) {
        out_mode = tc_val->as_string();
        if (out_mode == "none") {
            tools.clear();
        }
        return;
    }
    if (tc_val->is_object()) {
        const std::string t = get_string(*tc_val, "type");
        if (t == "none") {
            out_mode = "none";
            tools.clear();
            return;
        }
        if (t == "required" || t == "any") {
            out_mode = t;
            return;
        }
        if (t == "function" || t == "tool") {
            if (const JsonValue* fn = tc_val->find("function"); fn && fn->is_object()) {
                forced_name = get_string(*fn, "name");
            } else {
                forced_name = get_string(*tc_val, "name");
            }
            if (!forced_name.empty()) {
                out_mode = t;
                std::vector<ToolDefinition> filtered;
                for (auto& td : tools) {
                    if (td.name == forced_name) filtered.push_back(std::move(td));
                }
                if (!filtered.empty()) tools = std::move(filtered);
            }
        }
    }
}

GenerateOptions generation_options(const HttpServerConfig& cfg, const BpeTokenizer& tokenizer,
                                   const JsonValue& body, int max_new, const SamplingParams& sampling) {
    GenerateOptions opts;
    opts.max_new_tokens = max_new;
    opts.eos_id = tokenizer.eos_token_id();
    opts.im_end_id = tokenizer.im_end_token_id();
    opts.use_hip_graph = cfg.use_hip_graph;
    opts.use_batched_prefill = cfg.use_batched_prefill;
    opts.use_prefix_cache = get_bool(body, "use_prefix_cache", cfg.use_prefix_cache);
    opts.use_speculative_decode = get_bool(body, "use_speculative_decode", cfg.use_speculative_decode);
    opts.sampling = sampling;
    return opts;
}

SamplingParams default_sampling_for_mode(bool thinking_mode, uint64_t seed) {
    SamplingParams sp{};
    sp.top_k = 20;
    sp.min_p = 0.0f;
    sp.repetition_penalty = 1.0f;
    sp.seed = seed;
    if (thinking_mode) {
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.presence_penalty = 0.0f;
    } else {
        sp.temperature = 0.7f;
        sp.top_p = 0.80f;
        sp.presence_penalty = 1.5f;
    }
    return sp;
}

std::string resolve_default_effort(const HttpServerConfig& cfg) {
    std::string norm = normalize_thinking_effort(cfg.default_thinking_effort);
    return norm.empty() ? std::string("high") : norm;
}

void parse_sampling_fields(const JsonValue& body, SamplingParams& sp) {
    if (const JsonValue* v = body.find("temperature"); v && v->is_number()) {
        sp.temperature = static_cast<float>(std::clamp(v->as_double(), 0.0, 5.0));
        if (sp.temperature <= 0.0f && !body.find("presence_penalty")) {
            sp.presence_penalty = 0.0f;
        }
    }
    if (const JsonValue* v = body.find("top_p"); v && v->is_number()) {
        sp.top_p = static_cast<float>(std::clamp(v->as_double(), 0.0, 1.0));
    }
    if (const JsonValue* v = body.find("top_k"); v && v->is_int()) {
        sp.top_k = static_cast<int>(std::clamp<int64_t>(v->as_int(), 0, 64));
    }
    if (const JsonValue* v = body.find("min_p"); v && v->is_number()) {
        sp.min_p = static_cast<float>(std::clamp(v->as_double(), 0.0, 1.0));
    }
    if (const JsonValue* v = body.find("presence_penalty"); v && v->is_number()) {
        sp.presence_penalty = static_cast<float>(std::clamp(v->as_double(), -2.0, 4.0));
    }
    if (const JsonValue* v = body.find("repetition_penalty"); v && v->is_number()) {
        sp.repetition_penalty = static_cast<float>(std::clamp(v->as_double(), 0.5, 4.0));
    }
    if (const JsonValue* v = body.find("seed"); v && v->is_int()) {
        sp.seed = static_cast<uint64_t>(v->as_int());
    }
}

void parse_thinking_object(const JsonValue& tv,
                           std::string& raw_effort,
                           int& enable_thinking_tri,
                           bool& has_thinking_config) {
    has_thinking_config = true;
    if (tv.is_string()) {
        raw_effort = tv.as_string();
        return;
    }
    if (tv.is_bool()) {
        enable_thinking_tri = tv.as_bool() ? 1 : 0;
        return;
    }
    if (!tv.is_object()) return;

    const std::string t_type = get_string(tv, "type");
    std::string t_level = get_string(tv, "level");
    if (t_level.empty()) t_level = get_string(tv, "effort");
    int64_t budget = -1;
    if (const JsonValue* b = tv.find("budget_tokens"); b && b->is_int()) {
        budget = b->as_int();
    }

    if (!t_level.empty()) {
        raw_effort = t_level;
    } else if (t_type == "disabled" || budget == 0) {
        raw_effort = "off";
        enable_thinking_tri = 0;
    } else if (budget > 0) {
        raw_effort = (budget <= 2048) ? "low" : ((budget <= 8192) ? "high" : "xhigh");
        enable_thinking_tri = 1;
    } else if (t_type == "enabled" || t_type == "adaptive") {
        enable_thinking_tri = 1;
    }
}

void parse_thinking_controls(const JsonValue& body,
                             std::string& raw_effort,
                             int& enable_thinking_tri,
                             bool& has_thinking_config) {
    for (const char* k : {"reasoning_effort", "thinking_level", "effort"}) {
        if (const JsonValue* v = body.find(k); v && v->is_string()) {
            raw_effort = v->as_string();
            has_thinking_config = true;
        }
    }
    if (const JsonValue* v = body.find("enable_thinking"); v && v->is_bool()) {
        enable_thinking_tri = v->as_bool() ? 1 : 0;
        has_thinking_config = true;
    }
    if (const JsonValue* v = body.find("thinking")) {
        parse_thinking_object(*v, raw_effort, enable_thinking_tri, has_thinking_config);
    }
    if (const JsonValue* v = body.find("reasoning"); v && v->is_object()) {
        has_thinking_config = true;
        if (const JsonValue* ev = v->find("effort"); ev && ev->is_string()) {
            raw_effort = ev->as_string();
        }
    }
    if (const JsonValue* v = body.find("output_config"); v && v->is_object()) {
        if (const JsonValue* ev = v->find("effort"); ev && ev->is_string()) {
            raw_effort = ev->as_string();
            has_thinking_config = true;
        }
    }
    if (const JsonValue* v = body.find("chat_template_kwargs"); v && v->is_object()) {
        if (const JsonValue* eb = v->find("enable_thinking"); eb && eb->is_bool()) {
            enable_thinking_tri = eb->as_bool() ? 1 : 0;
            has_thinking_config = true;
        }
        for (const char* k : {"reasoning_effort", "thinking_level", "effort"}) {
            if (const JsonValue* ev = v->find(k); ev && ev->is_string()) {
                raw_effort = ev->as_string();
                has_thinking_config = true;
            }
        }
    }
}

void parse_stop_sequences(const JsonValue* v, std::vector<std::string>& out) {
    if (!v || v->is_null()) return;
    if (v->is_string()) {
        if (!v->as_string().empty()) out.push_back(v->as_string());
    } else if (v->is_array()) {
        for (const auto& elem : v->as_array()) {
            if (elem.is_string() && !elem.as_string().empty()) {
                out.push_back(elem.as_string());
            }
        }
    }
}

std::string resolve_response_format_instruction(const JsonValue* rf) {
    if (!rf || !rf->is_object()) return "";
    const std::string t = get_string(*rf, "type");
    if (t == "json_object") {
        return "You must respond with a valid JSON object only.";
    }
    if (t == "json_schema") {
        if (const JsonValue* js = rf->find("json_schema"); js && js->is_object()) {
            return "You must respond with valid JSON conforming to this schema: " + dump_json(*js);
        }
        return "You must respond with valid JSON conforming to the requested schema.";
    }
    return "";
}

// ============================================================================
// OpenAI Content, ConversationItem, and Prompt Conversion Helpers
// ============================================================================

bool parse_openai_content_parts_into(const JsonValue& content_val,
                                     bool vision_enabled,
                                     std::vector<ContentPart>& parts,
                                     std::string& plain_text,
                                     std::vector<PendingImage>& pending_images,
                                     std::string& err) {
    if (content_val.is_null()) return true;
    if (content_val.is_string()) {
        const std::string& s = content_val.as_string();
        plain_text += s;
        if (!s.empty()) {
            parts.push_back(ContentPart{ContentPart::Type::Text, s, 0, 0});
        }
        return true;
    }
    if (!content_val.is_array()) {
        err = "content must be a string, array, or null";
        return false;
    }
    for (const auto& elem : content_val.as_array()) {
        if (elem.is_string()) {
            plain_text += elem.as_string();
            parts.push_back(ContentPart{ContentPart::Type::Text, elem.as_string(), 0, 0});
            continue;
        }
        if (!elem.is_object()) continue;
        const std::string ptype = get_string(elem, "type");
        if (ptype == "image_url" || ptype == "input_image") {
            std::string img_url;
            if (const JsonValue* iu = elem.find("image_url")) {
                if (iu->is_string()) img_url = iu->as_string();
                else if (iu->is_object()) img_url = get_string(*iu, "url");
            }
            if (img_url.empty()) img_url = get_string(elem, "url");
            if (img_url.empty()) {
                err = "image part missing image_url";
                return false;
            }
            if (!decode_and_queue_image_uri(img_url, vision_enabled, parts, pending_images, err)) {
                return false;
            }
        } else if (ptype == "input_text" || ptype == "output_text" || ptype == "text" ||
                   ptype == "summary_text" || ptype == "reasoning_text" || ptype == "refusal" ||
                   ptype.empty()) {
            std::string t = get_string(elem, "text");
            if (t.empty() && ptype == "refusal") t = get_string(elem, "refusal");
            plain_text += t;
            if (!t.empty()) {
                parts.push_back(ContentPart{ContentPart::Type::Text, t, 0, 0});
            }
        }
    }
    return true;
}

std::string extract_text_from_openai_json_field(const JsonValue& val) {
    if (val.is_string()) return val.as_string();
    if (val.is_array()) {
        std::string out;
        for (const auto& elem : val.as_array()) {
            if (elem.is_string()) {
                out += elem.as_string();
            } else if (elem.is_object()) {
                std::string t = get_string(elem, "text");
                if (t.empty()) t = get_string(elem, "summary");
                if (t.empty()) t = get_string(elem, "content");
                out += t;
            }
        }
        return out;
    }
    return "";
}

bool parse_json_to_conversation_item(const JsonValue& obj,
                                     const ConversationStore& store,
                                     const std::string& active_conv_id,
                                     const std::string& active_prev_resp_id,
                                     ConversationItem& out,
                                     std::string& err) {
    if (!obj.is_object()) {
        err = "item must be a JSON object";
        return false;
    }

    std::string type = get_string(obj, "type");
    if (type == "item_reference") {
        const std::string ref_id = get_string(obj, "id");
        if (ref_id.empty()) {
            err = "item_reference missing id";
            return false;
        }
        if (!active_conv_id.empty()) {
            if (auto found = store.get_item(active_conv_id, ref_id)) {
                out = *found;
                return true;
            }
        }
        if (!active_prev_resp_id.empty()) {
            std::vector<ConversationItem> hist;
            if (store.resolve_history_chain(active_prev_resp_id, hist)) {
                for (const auto& hi : hist) {
                    if (hi.id == ref_id) {
                        out = hi;
                        return true;
                    }
                }
            }
        }
        err = "referenced item not found: " + ref_id;
        return false;
    }

    if (type.empty()) type = "message";
    out = ConversationItem{};
    out.id = get_string(obj, "id");
    out.type = type;
    out.raw_item = obj;
    if (const JsonValue* meta = obj.find("metadata"); meta && meta->is_object()) {
        out.metadata = *meta;
    }

    if (type == "message") {
        out.role = get_string(obj, "role", "user");
        if (const JsonValue* c = obj.find("content")) {
            out.content = extract_text_from_openai_json_field(*c);
        }
        out.reasoning = get_string(obj, "reasoning_content");
        if (out.reasoning.empty()) out.reasoning = get_string(obj, "reasoning");
    } else if (type == "function_call") {
        out.role = "assistant";
        out.name = get_string(obj, "name");
        out.call_id = get_string(obj, "call_id");
        if (out.call_id.empty()) out.call_id = out.id;
        if (const JsonValue* args = obj.find("arguments")) {
            out.arguments_json = args->is_string() ? args->as_string() : dump_json(*args);
        } else {
            out.arguments_json = "{}";
        }
    } else if (type == "function_call_output") {
        out.role = "tool";
        out.call_id = get_string(obj, "call_id");
        if (const JsonValue* o = obj.find("output")) {
            out.content = extract_text_from_openai_json_field(*o);
        } else if (const JsonValue* c = obj.find("content")) {
            out.content = extract_text_from_openai_json_field(*c);
        }
    } else if (type == "reasoning") {
        out.role = "assistant";
        if (const JsonValue* c = obj.find("content")) {
            out.reasoning = extract_text_from_openai_json_field(*c);
        }
        if (out.reasoning.empty()) {
            if (const JsonValue* s = obj.find("summary")) {
                out.reasoning = extract_text_from_openai_json_field(*s);
            }
        }
    } else if (type == "compaction" || type == "compaction_summary") {
        out.type = type;
        out.role = get_string(obj, "role", "assistant");
        if (const JsonValue* s = obj.find("summary")) {
            out.content = extract_text_from_openai_json_field(*s);
        }
        if (out.content.empty()) {
            if (const JsonValue* c = obj.find("content")) {
                out.content = extract_text_from_openai_json_field(*c);
            }
        }
        if (out.content.empty()) {
            out.content = get_string(obj, "encrypted_content");
        }
    } else {
        out.role = get_string(obj, "role", "user");
        if (const JsonValue* c = obj.find("content")) {
            out.content = extract_text_from_openai_json_field(*c);
        }
    }
    return true;
}

JsonValue serialize_conversation_item(const ConversationItem& item) {
    if (item.type == "message") {
        JsonValue obj = JsonValue::make_object();
        obj.set("id", item.id);
        obj.set("type", "message");
        obj.set("role", item.role.empty() ? "user" : item.role);
        if (item.raw_item.is_object()) {
            if (const JsonValue* c = item.raw_item.find("content"); c && (c->is_array() || c->is_string())) {
                obj.set("content", *c);
            } else {
                obj.set("content", item.content);
            }
        } else {
            obj.set("content", item.content);
        }
        if (item.role == "assistant") {
            obj.set("status", "completed");
        }
        if (!item.metadata.empty()) {
            obj.set("metadata", item.metadata);
        }
        return obj;
    }
    if (item.type == "function_call") {
        JsonValue obj = JsonValue::make_object();
        obj.set("id", item.id);
        obj.set("type", "function_call");
        obj.set("status", "completed");
        obj.set("call_id", item.call_id.empty() ? item.id : item.call_id);
        obj.set("name", item.name);
        obj.set("arguments", item.arguments_json.empty() ? "{}" : item.arguments_json);
        return obj;
    }
    if (item.type == "function_call_output") {
        JsonValue obj = JsonValue::make_object();
        obj.set("id", item.id);
        obj.set("type", "function_call_output");
        obj.set("call_id", item.call_id);
        if (item.raw_item.is_object()) {
            if (const JsonValue* o = item.raw_item.find("output")) {
                obj.set("output", *o);
                return obj;
            }
        }
        obj.set("output", item.content);
        return obj;
    }
    if (item.type == "reasoning") {
        JsonValue obj = JsonValue::make_object();
        obj.set("id", item.id);
        obj.set("type", "reasoning");
        obj.set("status", "completed");
        JsonValue sum = JsonValue::make_array();
        JsonValue sp = JsonValue::make_object();
        sp.set("type", "summary_text");
        sp.set("text", item.reasoning);
        sum.push_back(std::move(sp));
        obj.set("summary", std::move(sum));
        JsonValue cnt = JsonValue::make_array();
        JsonValue rp = JsonValue::make_object();
        rp.set("type", "reasoning_text");
        rp.set("text", item.reasoning);
        cnt.push_back(std::move(rp));
        obj.set("content", std::move(cnt));
        return obj;
    }
    if (item.type == "compaction" || item.type == "compaction_summary") {
        JsonValue obj = JsonValue::make_object();
        obj.set("id", item.id);
        obj.set("type", item.type);
        obj.set("encrypted_content", item.content);
        obj.set("summary", item.content);
        obj.set("content", item.content);
        return obj;
    }
    JsonValue obj = item.raw_item.is_object() ? item.raw_item : JsonValue::make_object();
    obj.set("id", item.id);
    obj.set("type", item.type);
    if (!item.role.empty()) obj.set("role", item.role);
    if (!item.content.empty()) obj.set("content", item.content);
    return obj;
}

JsonValue serialize_conversation(const Conversation& conv) {
    JsonValue obj = JsonValue::make_object();
    obj.set("id", conv.id);
    obj.set("object", "conversation");
    obj.set("created_at", conv.created_at);
    obj.set("updated_at", conv.updated_at);
    obj.set("metadata", conv.metadata.is_object() ? conv.metadata : JsonValue::make_object());
    return obj;
}

bool conversation_items_to_chat_messages(const std::vector<ConversationItem>& items,
                                         bool vision_enabled,
                                         std::vector<ChatMessage>& out_msgs,
                                         std::vector<PendingImage>& pending_images,
                                         std::string& err) {
    auto flush_asst = [&](std::optional<ChatMessage>& pending_asst) {
        if (pending_asst.has_value()) {
            out_msgs.push_back(std::move(*pending_asst));
            pending_asst.reset();
        }
    };
    std::optional<ChatMessage> pending_asst;

    for (const auto& item : items) {
        if (item.type == "reasoning") {
            if (!pending_asst.has_value()) pending_asst.emplace("assistant", "");
            if (!pending_asst->reasoning.empty() && !item.reasoning.empty()) {
                pending_asst->reasoning += "\n";
            }
            pending_asst->reasoning += item.reasoning;
            continue;
        }
        if (item.type == "function_call") {
            if (!pending_asst.has_value()) pending_asst.emplace("assistant", "");
            pending_asst->tool_calls.push_back(ToolCallRecord{
                item.call_id.empty() ? item.id : item.call_id,
                item.name,
                item.arguments_json.empty() ? "{}" : item.arguments_json,
            });
            continue;
        }
        if (item.type == "function_call_output") {
            flush_asst(pending_asst);
            ChatMessage tm;
            tm.role = "tool";
            tm.tool_call_id = item.call_id;
            if (item.raw_item.is_object()) {
                if (const JsonValue* o = item.raw_item.find("output")) {
                    if (!parse_openai_content_parts_into(*o, vision_enabled, tm.parts, tm.content,
                                                         pending_images, err)) {
                        return false;
                    }
                    if (tm.parts.size() <= 1 && (tm.parts.empty() || tm.parts[0].type == ContentPart::Type::Text)) {
                        tm.parts.clear();
                    }
                } else {
                    tm.content = item.content;
                }
            } else {
                tm.content = item.content;
            }
            out_msgs.push_back(std::move(tm));
            continue;
        }
        if (item.type == "compaction" || item.type == "compaction_summary") {
            flush_asst(pending_asst);
            if (!item.content.empty()) {
                // Replay the model's summary as conversation history. Treating
                // it as a system directive can hide prior facts from recall.
                out_msgs.emplace_back("assistant", "Previous conversation summary:\n" + item.content);
            }
            continue;
        }

        // Message item
        const std::string role = item.role.empty() ? "user" : item.role;
        if (role == "assistant") {
            if (!pending_asst.has_value()) pending_asst.emplace("assistant", "");
            if (!item.reasoning.empty()) {
                if (!pending_asst->reasoning.empty()) pending_asst->reasoning += "\n";
                pending_asst->reasoning += item.reasoning;
            }
            if (item.raw_item.is_object()) {
                if (const JsonValue* c = item.raw_item.find("content")) {
                    std::vector<ContentPart> parsed_parts;
                    std::string parsed_txt;
                    if (!parse_openai_content_parts_into(*c, vision_enabled, parsed_parts, parsed_txt,
                                                         pending_images, err)) {
                        return false;
                    }
                    bool has_img = false;
                    for (const auto& pt : parsed_parts) {
                        if (pt.type == ContentPart::Type::Image) has_img = true;
                    }
                    if (has_img) {
                        pending_asst->parts.insert(pending_asst->parts.end(),
                                                   parsed_parts.begin(), parsed_parts.end());
                    }
                    pending_asst->content += parsed_txt;
                } else {
                    pending_asst->content += item.content;
                }
            } else {
                pending_asst->content += item.content;
            }
            continue;
        }

        flush_asst(pending_asst);
        ChatMessage cm;
        cm.role = role;
        if (item.raw_item.is_object()) {
            if (const JsonValue* c = item.raw_item.find("content")) {
                if (!parse_openai_content_parts_into(*c, vision_enabled, cm.parts, cm.content,
                                                     pending_images, err)) {
                    return false;
                }
                bool has_img = false;
                for (const auto& pt : cm.parts) {
                    if (pt.type == ContentPart::Type::Image) has_img = true;
                }
                if (!has_img) cm.parts.clear();
            } else {
                cm.content = item.content;
            }
        } else {
            cm.content = item.content;
        }
        out_msgs.push_back(std::move(cm));
    }

    flush_asst(pending_asst);
    return true;
}

// ============================================================================
// Unified Prompt Encoding, Context Truncation, and Compaction Helpers
// ============================================================================

void encode_prompt_unified(const BpeTokenizer& tok,
                           const std::vector<ChatMessage>& msgs,
                           const std::vector<ToolDefinition>& tools,
                           const std::string& resolved_effort,
                           bool use_qwen4_tpl,
                           bool preserve_thinking,
                           bool add_generation_prompt,
                           std::vector<int32_t>& out_ids,
                           std::vector<size_t>& out_boundaries,
                           std::vector<ImageSpan>& out_image_spans) {
    out_ids.clear();
    out_boundaries.clear();
    out_image_spans.clear();

    if (tok.is_loaded()) {
        if (!use_qwen4_tpl && tools.empty()) {
            bool simple_chat = true;
            for (const auto& m : msgs) {
                if (!m.parts.empty() || !m.tool_calls.empty() || m.role == "tool" ||
                    m.role == "developer" || !m.reasoning.empty()) {
                    simple_chat = false;
                    break;
                }
            }
            if (simple_chat) {
                out_ids = tok.encode_chat_messages(msgs, &out_boundaries, add_generation_prompt);
                return;
            }
        }
        EncodedPrompt ep = tok.encode_qwen4_prompt(
            msgs, tools, resolved_effort.empty() ? "off" : resolved_effort,
            add_generation_prompt, preserve_thinking);
        out_ids = std::move(ep.token_ids);
        out_boundaries = std::move(ep.boundaries);
        out_image_spans = std::move(ep.image_spans);
        return;
    }

    // Synthetic fallback when no tokenizer.json is loaded
    auto append_text = [&](std::string_view sv) {
        for (unsigned char c : sv) out_ids.push_back(static_cast<int32_t>(c) + 10);
    };
    if (!tools.empty()) {
        append_text("tools:");
        for (const auto& t : tools) {
            append_text(t.name);
            append_text(t.parameters_json);
        }
        append_text("\n");
        out_boundaries.push_back(out_ids.size());
    }
    for (const auto& m : msgs) {
        append_text(m.role);
        append_text(":");
        if (!m.parts.empty()) {
            for (const auto& pt : m.parts) {
                if (pt.type == ContentPart::Type::Text) {
                    append_text(pt.text);
                } else {
                    out_ids.push_back(tok.vision_start_token_id());
                    const size_t sp = out_ids.size();
                    out_ids.insert(out_ids.end(), pt.num_visual_tokens, tok.image_pad_token_id());
                    out_image_spans.push_back(ImageSpan{pt.image_index, sp, pt.num_visual_tokens});
                    out_ids.push_back(tok.vision_end_token_id());
                }
            }
        } else {
            append_text(m.content);
        }
        for (const auto& tc : m.tool_calls) {
            append_text(tc.name);
            append_text(tc.arguments_json);
        }
        append_text("\n");
        out_boundaries.push_back(out_ids.size());
    }
    if (use_qwen4_tpl && !resolved_effort.empty()) {
        append_text("effort:" + resolved_effort + "\n");
    }
}

bool truncate_messages_auto(const BpeTokenizer& tok,
                            const std::vector<ChatMessage>& orig_msgs,
                            const std::vector<ToolDefinition>& tools,
                            const std::string& resolved_effort,
                            int max_ctx,
                            int requested_max_out,
                            std::vector<int32_t>& out_ids,
                            std::vector<size_t>& out_boundaries,
                            std::vector<ImageSpan>& out_image_spans) {
    // Preserve leading system/developer messages and at least the trailing user/tool message.
    size_t head_sys_end = 0;
    while (head_sys_end < orig_msgs.size() &&
           (orig_msgs[head_sys_end].role == "system" || orig_msgs[head_sys_end].role == "developer")) {
        ++head_sys_end;
    }
    if (head_sys_end + 1 >= orig_msgs.size()) {
        return false;
    }

    const int reserve_out = std::clamp(requested_max_out, 16, std::max(16, max_ctx / 4));
    const size_t max_prompt_tokens = (max_ctx > reserve_out + 8)
                                         ? static_cast<size_t>(max_ctx - reserve_out - 4)
                                         : static_cast<size_t>(std::max(1, max_ctx - 5));

    auto build_sliced = [&](size_t drop_count) {
        std::vector<ChatMessage> sliced;
        sliced.reserve(orig_msgs.size() - drop_count);
        for (size_t i = 0; i < head_sys_end; ++i) {
            sliced.push_back(orig_msgs[i]);
        }
        size_t start = head_sys_end + drop_count;
        // Skip orphaned leading tool messages when their assistant tool_call was dropped
        while (start + 1 < orig_msgs.size() && orig_msgs[start].role == "tool") {
            ++start;
        }
        for (size_t i = start; i < orig_msgs.size(); ++i) {
            sliced.push_back(orig_msgs[i]);
        }
        return sliced;
    };

    const size_t max_drop = orig_msgs.size() - head_sys_end - 1;
    size_t lo = 1;
    size_t hi = max_drop;
    size_t best = SIZE_MAX;

    while (lo <= hi) {
        const size_t mid = lo + (hi - lo) / 2;
        auto cand = build_sliced(mid);
        std::vector<int32_t> ids;
        std::vector<size_t> bnd;
        std::vector<ImageSpan> isp;
        encode_prompt_unified(tok, cand, tools, resolved_effort, true, true, true, ids, bnd, isp);
        if (ids.size() <= max_prompt_tokens) {
            best = mid;
            if (mid == 1) break;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    if (best == SIZE_MAX) return false;
    auto final_msgs = build_sliced(best);
    encode_prompt_unified(tok, final_msgs, tools, resolved_effort, true, true, true,
                          out_ids, out_boundaries, out_image_spans);
    return out_ids.size() + 5 <= static_cast<size_t>(max_ctx);
}

std::string build_transcript_from_items(const std::vector<ConversationItem>& items) {
    std::ostringstream oss;
    for (const auto& it : items) {
        if (it.type == "function_call") {
            oss << "assistant [tool_call " << it.name << "]: " << it.arguments_json << "\n";
        } else if (it.type == "function_call_output") {
            oss << "tool [" << it.call_id << "]: " << it.content << "\n";
        } else if (it.type == "reasoning") {
            if (!it.reasoning.empty()) oss << "assistant [thinking]: " << it.reasoning << "\n";
        } else {
            if (!it.content.empty()) {
                oss << (it.role.empty() ? "user" : it.role) << ": " << it.content << "\n";
            }
        }
    }
    return oss.str();
}

bool contains_key_identifier(std::string_view line) {
    bool has_digit = false;
    bool has_upper = false;
    bool has_sep = false;
    for (unsigned char c : line) {
        if (std::isdigit(c)) has_digit = true;
        if (std::isupper(c)) has_upper = true;
        if (c == '-' || c == '_' || c == ':' || c == '/' || c == '.') has_sep = true;
    }
    return (has_digit && (has_upper || has_sep)) || (has_upper && has_sep);
}

std::string extractive_compact_summary(const std::vector<ConversationItem>& items,
                                       const std::string& instructions) {
    size_t total_chars = 0;
    std::vector<std::string> prioritized;
    std::vector<std::string> regular;

    for (const auto& it : items) {
        std::string txt = it.content;
        if (it.type == "function_call") {
            txt = it.name + "(" + it.arguments_json + ")";
        }
        total_chars += txt.size();
        if (txt.empty()) continue;

        // Deduplicate repeated noisy chunks and keep key statements compact
        std::istringstream iss(txt);
        std::string line;
        while (std::getline(iss, line)) {
            std::string trimmed = trim_ws(line);
            if (trimmed.empty()) continue;
            if (trimmed.size() > 180) {
                // Compress repetitive long lines by keeping head & tail
                trimmed = trimmed.substr(0, 120) + " ...";
            }
            const std::string tagged = (it.role.empty() ? it.type : it.role) + ": " + trimmed;
            if (contains_key_identifier(trimmed)) {
                if (std::find(prioritized.begin(), prioritized.end(), tagged) == prioritized.end()) {
                    prioritized.push_back(tagged);
                }
            } else {
                if (std::find(regular.begin(), regular.end(), tagged) == regular.end()) {
                    regular.push_back(tagged);
                }
            }
        }
    }

    std::string out = "[Compacted summary of " + std::to_string(items.size()) + " items]";
    if (!instructions.empty()) {
        out += " (" + instructions.substr(0, 80) + ")";
    }
    const size_t target_cap = (total_chars > 200) ? std::max<size_t>(160, total_chars / 2) : 512;

    for (const auto& s : prioritized) {
        if (out.size() + s.size() + 3 > target_cap && out.size() > 80) break;
        out += "\n- " + s;
    }
    for (const auto& s : regular) {
        if (out.size() + s.size() + 3 > target_cap) break;
        out += "\n- " + s;
    }
    return out;
}

std::string build_model_card_json(const HttpServerConfig& cfg,
                                  const ModelSpec& spec,
                                  bool is_active,
                                  int ctx_win,
                                  int max_out,
                                  int64_t created_ts) {
    const int max_in = std::max(0, ctx_win - max_out);
    const bool vis_on = cfg.vision_enabled && spec.vision_enabled;

    JsonValue mods = JsonValue::make_array();
    mods.push_back("text");
    if (vis_on) mods.push_back("image");

    JsonValue out_mods = JsonValue::make_array();
    out_mods.push_back("text");

    JsonValue arch = JsonValue::make_object();
    arch.set("modality", vis_on ? "text+image->text" : "text->text");
    arch.set("input_modalities", mods);
    arch.set("output_modalities", out_mods);

    JsonValue limits = JsonValue::make_object();
    limits.set("max_input_tokens", max_in);
    limits.set("max_output_tokens", max_out);
    limits.set("context_window", ctx_win);

    JsonValue top_provider = JsonValue::make_object();
    top_provider.set("context_length", ctx_win);
    top_provider.set("max_completion_tokens", max_out);

    JsonValue metadata = JsonValue::make_object();
    metadata.set("context_window", ctx_win);
    metadata.set("max_output_tokens", max_out);
    metadata.set("input_modalities", mods);
    metadata.set("output_modalities", out_mods);
    metadata.set("reasoning", true);
    metadata.set("active", is_active);

    JsonValue caps = JsonValue::make_object();
    caps.set("vision", vis_on);
    caps.set("tools", true);
    caps.set("reasoning", true);
    caps.set("streaming", true);

    JsonValue efforts = JsonValue::make_array();
    // "medium" remains an input alias for "high". Advertising it as an
    // intermediate level would silently opt discovery clients into high.
    for (const char* e : {"none", "low", "high", "xhigh"}) {
        efforts.push_back(e);
    }

    JsonValue endpoints = JsonValue::make_array();
    endpoints.push_back("openai");
    endpoints.push_back("openai-responses");
    endpoints.push_back("anthropic");

    JsonValue m = JsonValue::make_object();
    m.set("id", spec.id);
    m.set("object", "model");
    m.set("created", created_ts);
    m.set("owned_by", "qwen4-hip");
    m.set("name", spec.id);
    m.set("max_model_len", ctx_win);
    m.set("context_length", ctx_win);
    m.set("context_window", ctx_win);
    m.set("max_output_tokens", max_out);
    m.set("max_completion_tokens", max_out);
    m.set("max_tokens", max_out);
    m.set("input", mods);
    m.set("output", out_mods);
    m.set("input_modalities", mods);
    m.set("output_modalities", out_mods);
    m.set("architecture", std::move(arch));
    m.set("limits", std::move(limits));
    m.set("top_provider", std::move(top_provider));
    m.set("metadata", std::move(metadata));
    m.set("capabilities", std::move(caps));
    const std::string def_effort = resolve_default_effort(cfg);
    const std::string def_level = (def_effort == "off") ? std::string("none") : def_effort;

    m.set("reasoning", true);
    m.set("supported_efforts", efforts);
    m.set("supported_reasoning_levels", std::move(efforts));
    m.set("default_reasoning_level", def_level);
    m.set("default_effort", def_level);
    m.set("supported_endpoint_types", std::move(endpoints));
    return dump_json(m);
}

size_t estimate_reasoning_tokens(const BpeTokenizer& tok, std::string_view reasoning, size_t max_toks) {
    if (reasoning.empty()) return 0;
    size_t cnt = tok.is_loaded() ? tok.encode_plain(reasoning).size()
                                 : std::max<size_t>(1, reasoning.size() / 4);
    return std::min(cnt, max_toks);
}

// Builds a prompt from raw text/items for summarization/compaction and executes engine or synthetic fallback.
std::string run_summarization(Qwen4DecodeEngine& engine,
                              const BpeTokenizer& tokenizer,
                              std::mutex& engine_mu,
                              const HttpServerConfig& cfg,
                              int max_ctx,
                              const std::vector<ConversationItem>& items,
                              const std::string& instructions,
                              size_t& out_in_tokens,
                              size_t& out_out_tokens,
                              const std::function<bool(std::string&)>& ensure_loaded_locked = {},
                              std::string* out_switch_err = nullptr) {
    if (out_switch_err) out_switch_err->clear();
    std::string transcript = build_transcript_from_items(items);
    if (transcript.empty()) {
        out_in_tokens = 0;
        out_out_tokens = 0;
        return "";
    }

    std::string sys_msg =
        "You are a lossless context compaction assistant. Summarize the conversation concisely while "
        "preserving every exact identifier, code, token, key, hostname, port, file path, number, URL, "
        "and decision verbatim. Output only the concise summary.";
    // Ignore oversized agent system prompts forwarded as `instructions` (e.g. coding-agent boilerplate),
    // while honoring focused compaction directives.
    if (!instructions.empty() && instructions.size() <= 1200) {
        sys_msg += "\nAdditional instructions: " + instructions;
    }

    std::vector<ChatMessage> sum_msgs = {
        {"system", sys_msg},
        {"user", "Compact this conversation:\n\n" + transcript},
    };
    std::vector<int32_t> pids;
    std::vector<size_t> bnd;
    std::vector<ImageSpan> isp;
    encode_prompt_unified(tokenizer, sum_msgs, {}, "off", true, false, true, pids, bnd, isp);
    out_in_tokens = pids.size();

    if (cfg.synthetic_mode || static_cast<int>(pids.size()) + 16 > max_ctx) {
        if (ensure_loaded_locked) {
            std::lock_guard<std::mutex> lk(engine_mu);
            std::string sw_err;
            if (!ensure_loaded_locked(sw_err)) {
                if (out_switch_err) *out_switch_err = sw_err.empty() ? "Failed to switch model" : sw_err;
                out_in_tokens = 0;
                out_out_tokens = 0;
                return "";
            }
        }
        const std::string eff_inst = (instructions.size() <= 1200) ? instructions : std::string{};
        std::string summary = extractive_compact_summary(items, eff_inst);
        out_out_tokens = tokenizer.is_loaded() ? tokenizer.encode_plain(summary).size()
                                               : std::max<size_t>(1, summary.size() / 4);
        return summary;
    }

    GenerateOptions gopts;
    const int room = std::max(16, max_ctx - static_cast<int>(pids.size()) - 8);
    gopts.max_new_tokens = std::min(1024, room);
    gopts.eos_id = tokenizer.eos_token_id();
    gopts.im_end_id = tokenizer.im_end_token_id();
    gopts.use_hip_graph = cfg.use_hip_graph;
    gopts.use_prefix_cache = cfg.use_prefix_cache;
    gopts.use_batched_prefill = cfg.use_batched_prefill;
    gopts.use_speculative_decode = cfg.use_speculative_decode;
    gopts.sampling.temperature = 0.0f;
    gopts.checkpoint_positions = std::move(bnd);

    GenerateResult gres;
    {
        std::lock_guard<std::mutex> lk(engine_mu);
        if (ensure_loaded_locked) {
            std::string sw_err;
            if (!ensure_loaded_locked(sw_err)) {
                if (out_switch_err) *out_switch_err = sw_err.empty() ? "Failed to switch model" : sw_err;
                out_in_tokens = 0;
                out_out_tokens = 0;
                return "";
            }
        }
        gres = engine.generate_with_stats(pids, gopts);
    }

    std::string raw_reply = tokenizer.is_loaded()
                                ? tokenizer.decode(gres.tokens, /*skip_special_tokens=*/true)
                                : extractive_compact_summary(items, instructions);
    ParserConfig pcfg;
    pcfg.expect_thinking_prefix = false;
    ParsedOutput parsed = Qwen4OutputParser::parse_batch(raw_reply, pcfg);
    std::string summary = trim_ws(parsed.text);
    if (summary.empty()) {
        summary = extractive_compact_summary(items, instructions);
    }
    out_out_tokens = gres.tokens.size();
    return summary;
}

}  // namespace

// ============================================================================
// HttpApiServer Implementation
// ============================================================================

// Only one thread submits HIP work. Connection handlers wait on their own
// futures, so a completed stream can close while the remaining rows decode.
struct HttpApiServer::GenerationQueue {
    std::mutex mu;
    std::condition_variable_any ready;
    std::deque<std::shared_ptr<GenerationJob>> pending;
    std::jthread worker;

    explicit GenerationQueue(HttpApiServer& server)
        : worker([this, &server](std::stop_token stop) {
            while (!stop.stop_requested()) {
                std::unique_lock lk(mu);
                if (!ready.wait(lk, stop, [&] { return !pending.empty(); })) break;
                lk.unlock();
                std::lock_guard exclusive(server.engine_mu_);
                // Periodically release the engine for image and compaction requests.
                int remaining = server.cfg_.max_concurrent_conns;
                server.engine_.generate_continuous([&](size_t room) -> std::shared_ptr<GenerationJob> {
                    std::lock_guard guard(mu);
                    if (pending.empty() || !remaining) return {};
                    const auto& job = *pending.front();
                    const size_t required = job.prompt.size() + job.options.max_new_tokens +
                                            Qwen4DecodeEngine::kMaxDecodeM;
                    if (required > room) return {};
                    --remaining;
                    auto next = std::move(pending.front());
                    pending.pop_front();
                    return next;
                });
            }
        }) {}
};

GenerateResult HttpApiServer::generate_request(bool queued, const std::vector<int32_t>& prompt,
                                               const GenerateOptions& options,
                                               const std::function<void(int32_t)>& on_token) {
    // Live activity telemetry for dashboards: records the current phase
    // (prefill/decode/idle), token counters and rolling speeds. The newest
    // request owns live_*; older ones only bump active_requests.
    using LiveClock = std::chrono::steady_clock;
    const LiveClock::time_point t_start = LiveClock::now();
    const uint64_t prompt_tokens = prompt.size();
    uint64_t rid = 0;
    {
        std::lock_guard<std::mutex> slk(stats_mu_);
        rid = ++live_request_seq_;
        ++telemetry_.active_requests;
        telemetry_.live_request_id = rid;
        telemetry_.live_phase = 0;  // prefill
        telemetry_.live_prompt_tokens = prompt_tokens;
        telemetry_.live_prefilled_tokens = 0;
        telemetry_.live_generated_tokens = 0;
        telemetry_.live_ttft_ms = 0.0;
        telemetry_.live_decode_ms = 0.0;
        telemetry_.live_total_ms = 0.0;
        telemetry_.live_prefill_ms = 0.0;
        telemetry_.live_prefill_tok_s = 0.0;
        telemetry_.live_decode_tok_s = 0.0;
    }
    uint64_t generated = 0;
    LiveClock::time_point t_first{};
    const bool streaming_tokens = static_cast<bool>(on_token);
    std::function<void(int32_t)> wrapped_on_token;
    if (streaming_tokens) {
        wrapped_on_token = [&](int32_t tok) {
            const LiveClock::time_point now = LiveClock::now();
            if (generated == 0) t_first = now;
            ++generated;
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                if (telemetry_.live_request_id == rid) {
                    telemetry_.live_phase = 1;  // decode
                    telemetry_.live_generated_tokens = generated;
                    if (generated == 1) {
                        const double ttft = std::chrono::duration<double, std::milli>(now - t_start).count();
                        telemetry_.live_ttft_ms = ttft;
                        // Real prefill throughput: tokens actually prefilled / prefill-only time.
                        // (Never prompt_tokens/ttft: prefix-cache hits would inflate it.)
                        const uint64_t pft = engine_.last_prefill_tokens();
                        const double pms = engine_.last_prefill_ms();
                        telemetry_.live_prefill_tok_s = (pft >= 16 && pms > 0.0)
                            ? (1000.0 * static_cast<double>(pft) / pms) : 0.0;
                        telemetry_.live_prefill_ms = pms;
                        telemetry_.live_decode_ms = 0.0;
                    } else {
                        const double dec = std::chrono::duration<double, std::milli>(now - t_first).count();
                        telemetry_.live_decode_ms = dec;
                        telemetry_.live_decode_tok_s = (dec > 0.0)
                            ? (1000.0 * static_cast<double>(generated - 1) / dec) : 0.0;
                    }
                    telemetry_.live_total_ms =
                        std::chrono::duration<double, std::milli>(now - t_start).count();
                }
            }
            on_token(tok);
        };
    }
    auto abort_live = [&]() {
        std::lock_guard<std::mutex> slk(stats_mu_);
        if (telemetry_.active_requests > 0) --telemetry_.active_requests;
        if (telemetry_.live_request_id == rid) telemetry_.live_phase = 2;
    };
    auto publish_final = [&](const GenerateResult& gres) {
        std::lock_guard<std::mutex> slk(stats_mu_);
        if (telemetry_.active_requests > 0) --telemetry_.active_requests;
        if (telemetry_.live_request_id != rid) return;
        telemetry_.live_phase = 2;  // idle
        telemetry_.live_prompt_tokens = gres.prompt_tokens ? gres.prompt_tokens : prompt_tokens;
        telemetry_.live_prefilled_tokens = gres.prefilled_tokens;
        telemetry_.live_generated_tokens = gres.tokens.size();
        telemetry_.live_ttft_ms = gres.ttft_ms;
        telemetry_.live_decode_ms = gres.decode_ms;
        telemetry_.live_total_ms = gres.total_ms;
        telemetry_.live_prefill_ms = gres.prefill_ms;
        telemetry_.live_prefill_tok_s = (gres.prefilled_tokens >= 16 && gres.prefill_ms > 0.0)
            ? (1000.0 * static_cast<double>(gres.prefilled_tokens) / gres.prefill_ms) : 0.0;
        telemetry_.live_decode_tok_s = (gres.decode_ms > 0.0 && gres.tokens.size() > 1)
            ? (1000.0 * static_cast<double>(gres.tokens.size() - 1) / gres.decode_ms) : 0.0;
        telemetry_.last_finished_unix_ms = static_cast<uint64_t>(std::chrono::duration_cast<
            std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    };
    try {
        const auto& engine_cb = streaming_tokens ? wrapped_on_token : on_token;
        GenerateResult gres;
        if (!queued) {
            gres = engine_.generate_with_stats(prompt, options, engine_cb);
        } else {
            auto job = std::make_shared<GenerationJob>(prompt, options, engine_cb);
            auto result = job->result.get_future();
            {
                std::lock_guard guard(generation_queue_->mu);
                generation_queue_->pending.push_back(std::move(job));
            }
            generation_queue_->ready.notify_one();
            gres = result.get();
        }
        publish_final(gres);
        return gres;
    } catch (...) {
        abort_live();
        throw;
    }
}

HttpApiServer::HttpApiServer(
    Qwen4DecodeEngine& engine,
    const BpeTokenizer& tokenizer,
    const HttpServerConfig& cfg,
    Qwen4VisionEncoder* vision_encoder)
    : engine_(engine),
      tokenizer_(tokenizer),
      cfg_(cfg),
      vision_encoder_(vision_encoder),
      conv_store_(ConversationStoreConfig{
          .max_conversations = std::max<size_t>(1, cfg.max_conversations),
          .max_responses = std::max<size_t>(1, cfg.max_responses),
      }),
      vis_cache_(std::make_unique<VisionCacheImpl>()) {
    if (cfg_.models.empty()) {
        models_.push_back(ModelSpec{cfg_.model_name, "", cfg_.vision_enabled});
    } else {
        models_ = cfg_.models;
    }
    if (find_model(cfg_.model_name)) {
        active_model_id_ = cfg_.model_name;
    } else {
        active_model_id_ = models_.front().id;
    }
    if (cfg_.vision_enabled && vision_encoder_ == nullptr) {
        fallback_vision_encoder_ = std::make_unique<Qwen4VisionEncoder>();
        fallback_vision_encoder_->init_synthetic();
        vision_encoder_ = fallback_vision_encoder_.get();
    }
    refresh_engine_metrics_locked();
    if (engine_.config().max_decode_batch > 1 && models_.size() == 1 && cfg_.use_hip_graph) {
        generation_queue_ = std::make_unique<GenerationQueue>(*this);
    }
}

void HttpApiServer::set_model_switch_callback(ModelSwitchFn fn) {
    std::lock_guard<std::mutex> lk(engine_mu_);
    model_switch_fn_ = std::move(fn);
}

std::string HttpApiServer::active_model_id() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return active_model_id_;
}

const ModelSpec* HttpApiServer::find_model(std::string_view id) const {
    for (const auto& m : models_) {
        if (m.id == id) return &m;
    }
    return nullptr;
}

const ModelSpec* HttpApiServer::resolve_request_model(const std::string& requested,
                                                      std::string& out_model_id,
                                                      bool& out_not_found) const {
    out_not_found = false;
    if (requested.empty()) {
        const std::string active = active_model_id();
        const ModelSpec* m = find_model(active);
        if (!m) m = &models_.front();
        out_model_id = m->id;
        return m;
    }
    if (const ModelSpec* m = find_model(requested)) {
        out_model_id = m->id;
        return m;
    }
    if (models_.size() > 1) {
        out_not_found = true;
        return nullptr;
    }
    out_model_id = requested;
    return &models_.front();
}

bool HttpApiServer::ensure_model_loaded_locked(const ModelSpec& target, std::string& err_out) {
    if (active_model_id() == target.id) {
        return true;
    }
    if (vis_cache_) {
        vis_cache_->clear();
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (model_switch_fn_) {
        if (!model_switch_fn_(target, err_out)) {
            return false;
        }
    } else {
        engine_.clear_prefix_cache();
        engine_.reset_ngram_draft_cache();
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> slk(stats_mu_);
        active_model_id_ = target.id;
        refresh_engine_metrics_locked();
        ++telemetry_.model_switches;
        telemetry_.last_model_switch_ms = ms;
    }
    std::printf("[SERVER] Switched active model -> %s in %.1f ms\n", target.id.c_str(), ms);
    std::fflush(stdout);
    return true;
}

HttpApiServer::~HttpApiServer() {
    stop();
    std::unique_lock<std::mutex> lk(conn_mu_);
    conn_cv_.wait(lk, [&]() { return active_conns_.load(std::memory_order_acquire) == 0; });
}

int HttpApiServer::effective_max_context_tokens() const {
    std::lock_guard lk(stats_mu_);
    const int eng_max = metrics_.context;
    if (cfg_.max_context_tokens > 0 && eng_max > 0) {
        return std::min(cfg_.max_context_tokens, eng_max);
    }
    return eng_max > 0 ? eng_max : std::max(1, cfg_.max_context_tokens);
}

int HttpApiServer::effective_max_output_tokens() const {
    const int ctx = effective_max_context_tokens();
    const int out = (cfg_.max_output_tokens > 0) ? cfg_.max_output_tokens : 65536;
    return std::min(out, ctx);
}

Qwen4VisionEncoder* HttpApiServer::active_vision_encoder() {
    if (!cfg_.vision_enabled) return nullptr;
    return vision_encoder_;
}

int HttpApiServer::start_listening() {
    if (listen_fd_.load(std::memory_order_acquire) >= 0) return bound_port_;

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("socket");
        return -1;
    }
    int opt = 1;
    (void)setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        qw_close_socket(srv);
        return -1;
    }
    if (::listen(srv, 64) < 0) {
        std::perror("listen");
        qw_close_socket(srv);
        return -1;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(srv, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }
    listen_fd_.store(srv, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    return bound_port_;
}

void HttpApiServer::stop() {
    running_.store(false, std::memory_order_release);
    int fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        qw_close_socket(fd);
    }
}

void HttpApiServer::serve_forever(int control_fd) {
    if (listen_fd_.load(std::memory_order_acquire) < 0 && start_listening() < 0) return;

    while (running_.load(std::memory_order_acquire)) {
        int lfd = listen_fd_.load(std::memory_order_acquire);
        if (lfd < 0) break;
        if (control_fd >= 0) {
            pollfd fds[] = {{static_cast<SOCKET>(control_fd), POLLIN, 0}, {static_cast<SOCKET>(lfd), POLLIN, 0}};
            int n = ::poll(fds, 2, -1);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0 || fds[0].revents || !(fds[1].revents & POLLIN)) break;
        }
        int cli = ::accept(lfd, nullptr, nullptr);
        if (cli < 0) {
            if (!running_.load(std::memory_order_acquire)) break;
            if (errno == EINTR) continue;
            if (errno == EBADF || errno == EINVAL) break;
            continue;
        }

        int one = 1;
        (void)setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        struct timeval tv{};
        tv.tv_sec = cfg_.socket_timeout_sec;
        tv.tv_usec = 0;
        (void)setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        if (active_conns_.load(std::memory_order_relaxed) >= cfg_.max_concurrent_conns) {
            (void)send_openai_error(cli, 503, "Service Unavailable",
                                    "Server busy: too many concurrent connections",
                                    "server_error", "server_busy", false);
            qw_close_socket(cli);
            continue;
        }

        active_conns_.fetch_add(1, std::memory_order_relaxed);
        std::thread([this, cli]() {
            handle_connection(cli);
            qw_close_socket(cli);
            // The destructor can release the last reference as soon as it
            // observes zero. Finish touching this server under its wait lock.
            std::lock_guard<std::mutex> clk(conn_mu_);
            if (active_conns_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                conn_cv_.notify_all();
            }
        }).detach();
    }
}

ApiTelemetry HttpApiServer::telemetry() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return telemetry_;
}

HttpApiServer::LiveView HttpApiServer::live_view() {
    LiveView v;
    ApiTelemetry tel;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        tel = telemetry_;
    }
    v.active_requests = tel.active_requests;
    v.phase = tel.live_phase;
    v.prompt_tokens = tel.live_prompt_tokens;
    v.generated_tokens = tel.live_generated_tokens;
    v.prefilled_tokens = tel.live_prefilled_tokens;
    v.decode_tok_s = tel.live_decode_tok_s;
    v.ttft_ms = tel.live_ttft_ms;
    v.decode_ms = tel.live_decode_ms;
    v.total_ms = tel.live_total_ms;
    v.last_finished_unix_ms = tel.last_finished_unix_ms;
    const bool active = tel.active_requests > 0;
    if (tel.live_phase == 0 && active) {
        // Prefilling right now: read the engine's lock-free progress atomics.
        const auto pl = engine_.prefill_live_info();
        if (pl.active) {
            v.prefill_total = pl.total_tokens;
            v.prefill_done = pl.done_tokens;
            v.prefill_ms = pl.elapsed_ms;
            if (pl.done_tokens >= 16 && pl.elapsed_ms >= 50.0) {
                v.prefill_tok_s = 1000.0 * static_cast<double>(pl.done_tokens) / pl.elapsed_ms;
            }
        }
    } else if (tel.live_phase == 1 && active) {
        // Prefill just finished for the request being decoded.
        const uint64_t t = engine_.last_prefill_tokens();
        const double ms = engine_.last_prefill_ms();
        v.prefill_total = t;
        v.prefill_done = t;
        v.prefill_ms = ms;
        v.prefill_tok_s = (t >= 16 && ms > 0.0)
            ? (1000.0 * static_cast<double>(t) / ms) : 0.0;
    } else {
        v.prefill_total = tel.live_prefilled_tokens;
        v.prefill_done = tel.live_prefilled_tokens;
        v.prefill_ms = tel.live_prefill_ms;
        v.prefill_tok_s = tel.live_prefill_tok_s;
    }
    return v;
}

std::string HttpApiServer::build_stats_json() {
    const LiveView v = live_view();
    const ApiTelemetry tel = telemetry();
    const EngineMetrics snap = engine_metrics();
    const HwTelemetry hw = read_hw_telemetry();
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    const double total_gib = static_cast<double>(total_b) / 1073741824.0;
    const double free_gib = static_cast<double>(free_b) / 1073741824.0;
    const double used_gib = std::max(0.0, total_gib - free_gib);
    const double vram_pct = total_gib > 0.0 ? (100.0 * used_gib / total_gib) : 0.0;
    const int cap = effective_max_context_tokens();
    const uint64_t ctx_tokens = v.prompt_tokens + v.generated_tokens;
    const double ctx_pct = cap > 0 ? (100.0 * static_cast<double>(ctx_tokens) / static_cast<double>(cap)) : 0.0;
    const uint64_t cached_tokens =
        v.prompt_tokens > v.prefill_total ? (v.prompt_tokens - v.prefill_total) : 0;
    const char* phase = (v.phase == 1) ? "decode" : ((v.phase == 0) ? "prefill" : "idle");
    const double avg_tok_s = (tel.total_decode_ms > 0.0)
        ? (1000.0 * static_cast<double>(tel.completion_tokens_total) / tel.total_decode_ms) : 0.0;
    const double avg_ttft_ms = tel.requests_total
        ? (tel.total_ttft_ms / static_cast<double>(tel.requests_total)) : 0.0;
    const uint64_t drafted = snap.drafted;
    const uint64_t accepted = snap.accepted;
    const double spec_pct = drafted
        ? (100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
    const double now_sec = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string model_id = active_model_id();

    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(1);
    o << "{"
      << "\"ts\":" << now_sec << ","
      << "\"refresh_ms\":1000,"
      << "\"online\":true,"
      << "\"model\":\"" << json_escape(model_id) << "\","
      << "\"gpu\":\"gfx1201\","
      << "\"vram_total_gib\":" << total_gib << ","
      << "\"vram_free_gib\":" << free_gib << ","
      << "\"vram_used_gib\":" << used_gib << ","
      << "\"vram_used_pct\":" << vram_pct << ","
      << "\"has_ram\":" << (hw.has_ram ? "true" : "false") << ","
      << "\"ram_total_bytes\":" << hw.ram_total_bytes << ","
      << "\"ram_used_bytes\":" << hw.ram_used_bytes << ","
      << "\"ram_pct\":" << hw.ram_pct << ","
      << "\"has_dgpu\":" << (hw.has_dgpu ? "true" : "false") << ","
      << "\"dgpu_power_w\":" << hw.dgpu_power_w << ","
      << "\"dgpu_temp_edge_c\":" << hw.dgpu_temp_edge_c << ","
      << "\"dgpu_temp_mem_c\":" << hw.dgpu_temp_mem_c << ","
      << "\"dgpu_temp_hotspot_c\":" << hw.dgpu_temp_hotspot_c << ","
      << "\"dgpu_fan_rpm\":" << hw.dgpu_fan_rpm << ","
      << "\"dgpu_fan_pct\":" << hw.dgpu_fan_pct << ","
      << "\"dgpu_activity_pct\":" << hw.dgpu_activity_pct << ","
      << "\"dgpu_gfxclk_mhz\":" << hw.dgpu_gfxclk_mhz << ","
      << "\"dgpu_memclk_mhz\":" << hw.dgpu_memclk_mhz << ","
      << "\"has_igpu\":" << (hw.has_igpu ? "true" : "false") << ","
      << "\"cpu_power_w\":" << hw.cpu_power_w << ","
      << "\"igpu_power_w\":" << hw.igpu_gfx_power_w << ","
      << "\"cpu_soc_power_w\":" << hw.cpu_soc_power_w << ","
      << "\"cpu_temp_c\":" << hw.cpu_temp_c << ","
      << "\"cpu_soc_temp_c\":" << hw.cpu_soc_temp_c << ","
      << "\"phase\":\"" << phase << "\","
      << "\"active_requests\":" << v.active_requests << ","
      << "\"prompt_tokens\":" << v.prompt_tokens << ","
      << "\"prefilled_tokens\":" << v.prefilled_tokens << ","
      << "\"prefill_total\":" << v.prefill_total << ","
      << "\"prefill_done\":" << v.prefill_done << ","
      << "\"prefill_ms\":" << v.prefill_ms << ","
      << "\"prefill_tok_s\":" << v.prefill_tok_s << ","
      << "\"cached_tokens\":" << cached_tokens << ","
      << "\"generated_tokens\":" << v.generated_tokens << ","
      << "\"ctx_tokens\":" << ctx_tokens << ","
      << "\"ctx_capacity\":" << cap << ","
      << "\"ctx_pct\":" << ctx_pct << ","
      << "\"ttft_ms\":" << v.ttft_ms << ","
      << "\"decode_ms\":" << v.decode_ms << ","
      << "\"total_ms\":" << v.total_ms << ","
      << "\"decode_tok_s\":" << v.decode_tok_s << ","
      << "\"requests_total\":" << tel.requests_total << ","
      << "\"completion_tokens_total\":" << tel.completion_tokens_total << ","
      << "\"avg_ttft_ms\":" << avg_ttft_ms << ","
      << "\"avg_decode_tok_s\":" << avg_tok_s << ","
      << "\"spec_drafted\":" << drafted << ","
      << "\"spec_accepted\":" << accepted << ","
      << "\"spec_accept_pct\":" << spec_pct << ","
      << "\"kv_pages_used\":" << snap.prefix.kv_pages_used << ","
      << "\"kv_pages_total\":" << snap.prefix.kv_pages_total << ","
      << "\"last_finished_unix_ms\":" << v.last_finished_unix_ms
      << "}";
    return o.str();
}

void HttpApiServer::refresh_engine_metrics_locked() {
    metrics_.prefix = engine_.prefix_cache_stats();
    metrics_.engram = engine_.engram_stats();
    metrics_.has_engram = engine_.has_engram();
    metrics_.graphs = engine_.hip_graph_captures();
    metrics_.drafted = engine_.speculative_drafted_total();
    metrics_.accepted = engine_.speculative_accepted_total();
    metrics_.context = engine_.config().max_seq_len;
}

HttpApiServer::EngineMetrics HttpApiServer::engine_metrics() {
    // During generation the worker mutates page vectors and counters. Keep
    // probes responsive by returning the last coherent snapshot when busy.
    std::unique_lock engine_lock(engine_mu_, std::try_to_lock);
    std::lock_guard stats_lock(stats_mu_);
    if (engine_lock.owns_lock()) refresh_engine_metrics_locked();
    return metrics_;
}

void HttpApiServer::handle_connection(int cli) {
    std::string io_buf;
    io_buf.reserve(8192);
    const int64_t model_created_ts = 1740000000;

    while (running_.load(std::memory_order_acquire)) {
        HttpRequest req;
        int read_err_status = 0;
        std::string read_err_msg;
        if (!read_http_request(cli, io_buf, cfg_.max_body_bytes, cfg_.socket_timeout_sec,
                               running_, req, read_err_status, read_err_msg)) {
            if (read_err_status == 413) {
                (void)send_openai_error(cli, 413, "Payload Too Large", read_err_msg,
                                        "invalid_request_error", "request_too_large", false);
            } else if (read_err_status == 431) {
                (void)send_openai_error(cli, 431, "Request Header Fields Too Large", read_err_msg,
                                        "invalid_request_error", "headers_too_large", false);
            } else if (read_err_status == 400) {
                (void)send_openai_error(cli, 400, "Bad Request", read_err_msg,
                                        "invalid_request_error", "invalid_request", false);
            }
            break;
        }

        const bool managed = !cfg_.lease_key.empty();
        if (managed) req.keep_alive = false;
        // The static dashboard shell is not secret; its /stats/data fetch still
        // requires the bearer key (the page receives it via ?key=... or asks).
        const bool stats_page_request =
            req.method == "GET" &&
            (req.path == "/stats" || req.path == "/stats/" || req.path == "/dashboard");
        const char* key = managed ? cfg_.lease_key.c_str() : std::getenv("QWEN4_SESSION_KEY");
        if (key && *key && !stats_page_request) {
            const auto auth = req.headers.find("authorization");
            if (auth == req.headers.end() || auth->second != std::string("Bearer ") + key) {
                (void)send_openai_error(cli, 401, "Unauthorized", "Session key required",
                                        "authentication_error", "unauthorized", false);
                break;
            }
        }
        const std::string& path = req.path;
        const bool is_anthropic_route = (path.rfind("/v1/messages", 0) == 0);
        const auto query = parse_query_params(req.query);

        if (req.method == "OPTIONS") {
            if (!send_http_response(cli, 204, "No Content", "text/plain", "", req.keep_alive)) break;
            if (!req.keep_alive) break;
            continue;
        }

        // --------------------------------------------------------------------
        // System & Discovery Endpoints
        // --------------------------------------------------------------------
        if (req.method == "GET" && (path == "/stats" || path == "/stats/" || path == "/dashboard")) {
            (void)send_http_response(cli, 200, "OK", "text/html; charset=utf-8",
                                     std::string(kDashboardHtml), req.keep_alive);
        } else if (req.method == "GET" && (path == "/stats/data" || path == "/dashboard/data")) {
            const std::string body = build_stats_json();
            (void)send_http_response(cli, 200, "OK", "application/json", body, req.keep_alive);
        } else if (req.method == "GET" && path == "/health") {
            size_t free_b = 0, total_b = 0;
            (void)hipMemGetInfo(&free_b, &total_b);
            const auto snapshot = engine_metrics();
            const auto& pcs = snapshot.prefix;
            const auto& es = snapshot.engram;
            const std::string active_id = active_model_id();
            char head_buf[512];
            std::snprintf(head_buf, sizeof(head_buf),
                          "{\"status\":\"ok\",\"gpu\":\"gfx1201\",\"tokenizer\":%s,"
                          "\"vision_enabled\":%s,\"vram_free_gib\":%.2f,\"vram_total_gib\":%.2f,"
                          "\"prefix_cache_enabled\":%s,\"prefix_token_hit_rate_pct\":%.2f,"
                          "\"engram_hit_rate_pct\":%.2f",
                          tokenizer_.is_loaded() ? "true" : "false",
                          cfg_.vision_enabled ? "true" : "false",
                          free_b / 1073741824.0, total_b / 1073741824.0,
                          cfg_.use_prefix_cache ? "true" : "false",
                          pcs.token_hit_rate(),
                          es.hit_rate());
            std::string body = head_buf;
            body += ",\"active_model\":\"" + json_escape(active_id) +
                    "\",\"models_count\":" + std::to_string(models_.size()) + "}";
            if (!send_http_response(cli, 200, "OK", "application/json", body, req.keep_alive)) break;
        } else if (req.method == "GET" && (path == "/v1/models" || path == "/models")) {
            const std::string active_id = active_model_id();
            std::string body = "{\"object\":\"list\",\"data\":[";
            for (size_t i = 0; i < models_.size(); ++i) {
                if (i > 0) body += ",";
                body += build_model_card_json(
                    cfg_, models_[i], models_[i].id == active_id,
                    effective_max_context_tokens(), effective_max_output_tokens(), model_created_ts);
            }
            body += "]}";
            if (!send_http_response(cli, 200, "OK", "application/json", body, req.keep_alive)) break;
        } else if (req.method == "GET" &&
                   (path.rfind("/v1/models/", 0) == 0 || path.rfind("/models/", 0) == 0)) {
            const size_t prefix_len = (path.rfind("/v1/models/", 0) == 0) ? 11 : 8;
            const std::string req_model_id = url_decode(std::string_view(path).substr(prefix_len));
            const ModelSpec* spec = find_model(req_model_id);
            if (!spec) {
                if (!send_openai_error(cli, 404, "Not Found",
                                       "The model '" + req_model_id + "' does not exist",
                                       "invalid_request_error", "model_not_found", req.keep_alive)) {
                    break;
                }
            } else {
                const std::string active_id = active_model_id();
                const std::string card = build_model_card_json(
                    cfg_, *spec, spec->id == active_id,
                    effective_max_context_tokens(), effective_max_output_tokens(), model_created_ts);
                if (!send_http_response(cli, 200, "OK", "application/json", card, req.keep_alive)) break;
            }
        } else if (req.method == "GET" && path == "/v1/metrics") {
            const auto snapshot = engine_metrics();
            const auto& pcs = snapshot.prefix;
            const auto& es = snapshot.engram;
            auto tcs = tokenizer_.cache_stats();
            auto tel = telemetry();
            const std::string active_id = active_model_id();
            const double avg_ttft = tel.requests_total ? (tel.total_ttft_ms / tel.requests_total) : 0.0;
            const double avg_tok_s = (tel.total_decode_ms > 0.0)
                ? (1000.0 * static_cast<double>(tel.completion_tokens_total) / tel.total_decode_ms)
                : 0.0;
            const double avg_restore = pcs.tier1_snapshot_hits
                ? (pcs.total_restore_ms / static_cast<double>(pcs.tier1_snapshot_hits))
                : 0.0;
            const double avg_nvme_us = es.nvme_reads
                ? (es.total_nvme_us / static_cast<double>(es.nvme_reads))
                : 0.0;
            const int live_ctx_capacity = effective_max_context_tokens();
            const LiveView lv = live_view();
            const char* live_phase = (lv.phase == 1) ? "decode"
                                   : (lv.phase == 0) ? "prefill" : "idle";

            std::ostringstream oss;
            oss << "{"
                << "\"requests_total\":" << tel.requests_total << ","
                << "\"requests_streaming\":" << tel.requests_streaming << ","
                << "\"completion_tokens_total\":" << tel.completion_tokens_total << ","
                << "\"avg_ttft_ms\":" << avg_ttft << ","
                << "\"avg_decode_tok_s\":" << avg_tok_s << ","
                << "\"live\":{"
                <<   "\"active_requests\":" << lv.active_requests << ","
                <<   "\"phase\":\"" << live_phase << "\","
                <<   "\"prompt_tokens\":" << lv.prompt_tokens << ","
                <<   "\"prefilled_tokens\":" << lv.prefilled_tokens << ","
                <<   "\"prefill_total\":" << lv.prefill_total << ","
                <<   "\"prefill_done\":" << lv.prefill_done << ","
                <<   "\"prefill_ms\":" << lv.prefill_ms << ","
                <<   "\"generated_tokens\":" << lv.generated_tokens << ","
                <<   "\"ctx_tokens\":" << (lv.prompt_tokens + lv.generated_tokens) << ","
                <<   "\"ctx_capacity\":" << live_ctx_capacity << ","
                <<   "\"ttft_ms\":" << lv.ttft_ms << ","
                <<   "\"decode_ms\":" << lv.decode_ms << ","
                <<   "\"total_ms\":" << lv.total_ms << ","
                <<   "\"prefill_tok_s\":" << lv.prefill_tok_s << ","
                <<   "\"decode_tok_s\":" << lv.decode_tok_s << ","
                <<   "\"last_finished_unix_ms\":" << lv.last_finished_unix_ms
                << "},"
                << "\"prefix_cache\":{"
                <<   "\"enabled\":" << (cfg_.use_prefix_cache ? "true" : "false") << ","
                <<   "\"total_requests\":" << pcs.total_requests << ","
                <<   "\"prefix_hits\":" << pcs.prefix_hits << ","
                <<   "\"tier0_live_hits\":" << pcs.tier0_live_hits << ","
                <<   "\"tier1_snapshot_hits\":" << pcs.tier1_snapshot_hits << ","
                <<   "\"exact_prompt_hits\":" << pcs.exact_prompt_hits << ","
                <<   "\"effort_switch_hits\":" << pcs.effort_switch_hits << ","
                <<   "\"continuation_replays\":" << pcs.continuation_replays << ","
                <<   "\"request_hit_rate_pct\":" << pcs.request_hit_rate() << ","
                <<   "\"total_prompt_tokens\":" << pcs.total_prompt_tokens << ","
                <<   "\"total_cached_tokens\":" << pcs.total_cached_tokens << ","
                <<   "\"token_hit_rate_pct\":" << pcs.token_hit_rate() << ","
                <<   "\"active_snapshots\":" << pcs.active_snapshots << ","
                <<   "\"max_snapshots\":" << pcs.max_snapshots << ","
                <<   "\"snapshots_saved\":" << pcs.snapshots_saved << ","
                <<   "\"snapshots_evicted\":" << pcs.snapshots_evicted << ","
                <<   "\"cow_page_copies\":" << pcs.cow_page_copies << ","
                <<   "\"kv_pages_used\":" << pcs.kv_pages_used << ","
                <<   "\"kv_pages_total\":" << pcs.kv_pages_total << ","
                <<   "\"avg_restore_ms\":" << avg_restore
                << "},"
                << "\"engram_cache\":{"
                <<   "\"enabled\":" << (snapshot.has_engram ? "true" : "false") << ","
                <<   "\"lookups\":" << es.lookups << ","
                <<   "\"cache_hits\":" << es.cache_hits << ","
                <<   "\"hit_rate_pct\":" << es.hit_rate() << ","
                <<   "\"nvme_reads\":" << es.nvme_reads << ","
                <<   "\"ghost_hits\":" << es.ghost_hits << ","
                <<   "\"small_promotions\":" << es.small_promotions << ","
                <<   "\"inline_fast_batches\":" << es.inline_fast_batches << ","
                <<   "\"avg_nvme_us\":" << avg_nvme_us
                << "},"
                << "\"tokenizer_cache\":{"
                <<   "\"lookups\":" << tcs.lookups << ","
                <<   "\"hits\":" << tcs.hits << ","
                <<   "\"hit_rate_pct\":" << tcs.hit_rate() << ","
                <<   "\"entries\":" << tcs.entries
                << "},"
                << "\"engine\":{"
                <<   "\"max_decode_batch\":" << (generation_queue_ ? engine_.config().max_decode_batch : 1) << ","
                <<   "\"batched_decode_tokens\":" << tel.batched_decode_tokens << ","
                <<   "\"hip_graph_captures\":" << snapshot.graphs << ","
                <<   "\"use_hip_graph\":" << (cfg_.use_hip_graph ? "true" : "false") << ","
                <<   "\"use_batched_prefill\":" << (cfg_.use_batched_prefill ? "true" : "false") << ","
                <<   "\"use_speculative_decode\":" << (cfg_.use_speculative_decode ? "true" : "false") << ","
                <<   "\"speculative_drafted\":" << snapshot.drafted << ","
                <<   "\"speculative_accepted\":" << snapshot.accepted << ","
                <<   "\"max_seq_len\":" << effective_max_context_tokens() << ","
                <<   "\"max_output_tokens\":" << effective_max_output_tokens() << ","
                <<   "\"vision_enabled\":" << (cfg_.vision_enabled ? "true" : "false") << ","
                <<   "\"active_model\":\"" << json_escape(active_id) << "\","
                <<   "\"model_switches\":" << tel.model_switches << ","
                <<   "\"last_model_switch_ms\":" << tel.last_model_switch_ms
                << "}"
                << "}";
            if (!send_http_response(cli, 200, "OK", "application/json", oss.str(), req.keep_alive)) break;
        }

        // --------------------------------------------------------------------
        // OpenAI Chat Completions & Legacy Text Completions
        // --------------------------------------------------------------------
        else if (req.method == "POST" &&
                 (path == "/v1/chat/completions" || path == "/v1/completions")) {
            const bool is_chat = (path == "/v1/chat/completions");
            JsonValue body = JsonValue::make_object();
            if (!req.body.empty()) {
                std::string jerr;
                if (!parse_json(req.body, body, &jerr) || !body.is_object()) {
                    if (!send_openai_error(cli, 400, "Bad Request",
                                           "Invalid JSON request body: " + jerr,
                                           "invalid_request_error", "invalid_json", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            }

            const std::string req_model = get_string(body, "model");
            std::string model_id;
            bool model_not_found = false;
            const ModelSpec* target_model = resolve_request_model(req_model, model_id, model_not_found);
            if (model_not_found || !target_model) {
                if (!send_openai_error(cli, 404, "Not Found",
                                       "The model '" + req_model + "' does not exist",
                                       "invalid_request_error", "model_not_found", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }
            const bool req_vision_enabled = cfg_.vision_enabled && target_model->vision_enabled;
            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string cmpl_id = (is_chat ? "chatcmpl-qwen4-" : "cmpl-qwen4-") + std::to_string(req_id);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

            int max_tokens = std::min(8192, effective_max_output_tokens());
            bool has_explicit_max = false;
            for (const char* mk : {"max_completion_tokens", "max_tokens"}) {
                if (const JsonValue* mv = body.find(mk); mv && mv->is_int()) {
                    max_tokens = static_cast<int>(std::clamp<int64_t>(
                        mv->as_int(), 1, static_cast<int64_t>(effective_max_output_tokens())));
                    has_explicit_max = true;
                    break;
                }
            }

            const bool stream = get_bool(body, "stream", false);
            bool stream_include_usage = true;
            if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
                stream_include_usage = get_bool(*so, "include_usage", true);
            }

            std::string raw_effort;
            int enable_thinking_tri = -1;
            bool has_thinking_config = false;
            parse_thinking_controls(body, raw_effort, enable_thinking_tri, has_thinking_config);

            std::vector<std::string> stop_seqs;
            parse_stop_sequences(body.find("stop"), stop_seqs);

            std::vector<ToolDefinition> tools;
            if (const JsonValue* tv = body.find("tools"); tv && tv->is_array()) {
                for (const auto& titem : tv->as_array()) {
                    ToolDefinition td;
                    if (parse_openai_tool(titem, td)) {
                        tools.push_back(std::move(td));
                    }
                }
            }
            std::string tool_choice_mode;
            apply_tool_choice(body.find("tool_choice"), tools, tool_choice_mode);
            const bool parallel_tool_calls = get_bool(body, "parallel_tool_calls", true);

            std::string rf_inst = resolve_response_format_instruction(body.find("response_format"));

            // Optional conversation binding on Chat Completions
            std::string conv_id;
            if (const JsonValue* cv = body.find("conversation")) {
                if (cv->is_string()) conv_id = cv->as_string();
                else if (cv->is_object()) conv_id = get_string(*cv, "id");
            }

            std::vector<PendingImage> pending_images;
            std::vector<ChatMessage> messages;
            std::vector<ConversationItem> new_conv_items;
            std::string parse_err;

            if (!conv_id.empty()) {
                auto conv = conv_store_.get_conversation(conv_id);
                if (!conv.has_value()) {
                    if (!send_openai_error(cli, 404, "Not Found",
                                           "Conversation not found: " + conv_id,
                                           "invalid_request_error", "not_found", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                if (!conversation_items_to_chat_messages(conv->items, req_vision_enabled,
                                                         messages, pending_images, parse_err)) {
                    if (!send_openai_error(cli, 400, "Bad Request", parse_err,
                                           "invalid_request_error", "invalid_request", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            }

            std::string raw_prompt;
            if (is_chat) {
                if (const JsonValue* mv = body.find("messages"); mv && mv->is_array()) {
                    for (const auto& mobj : mv->as_array()) {
                        if (!mobj.is_object()) continue;
                        ChatMessage msg;
                        msg.role = get_string(mobj, "role");
                        if (msg.role.empty()) continue;
                        msg.name = get_string(mobj, "name");
                        msg.tool_call_id = get_string(mobj, "tool_call_id");
                        msg.reasoning = get_string(mobj, "reasoning_content");
                        if (msg.reasoning.empty()) msg.reasoning = get_string(mobj, "reasoning");

                        if (const JsonValue* cv = mobj.find("content")) {
                            if (!parse_openai_content_parts_into(*cv, req_vision_enabled,
                                                                 msg.parts, msg.content,
                                                                 pending_images, parse_err)) {
                                break;
                            }
                            bool has_img = false;
                            for (const auto& pt : msg.parts) {
                                if (pt.type == ContentPart::Type::Image) has_img = true;
                            }
                            if (!has_img) msg.parts.clear();
                        }

                        if (const JsonValue* tcs = mobj.find("tool_calls"); tcs && tcs->is_array()) {
                            for (const auto& tc : tcs->as_array()) {
                                if (!tc.is_object()) continue;
                                ToolCallRecord rec;
                                rec.id = get_string(tc, "id");
                                if (const JsonValue* fn = tc.find("function"); fn && fn->is_object()) {
                                    rec.name = get_string(*fn, "name");
                                    if (const JsonValue* av = fn->find("arguments")) {
                                        rec.arguments_json = av->is_string() ? av->as_string() : dump_json(*av);
                                    }
                                } else {
                                    rec.name = get_string(tc, "name");
                                    if (const JsonValue* av = tc.find("arguments")) {
                                        rec.arguments_json = av->is_string() ? av->as_string() : dump_json(*av);
                                    }
                                }
                                if (!rec.name.empty()) msg.tool_calls.push_back(std::move(rec));
                            }
                        }

                        if (!conv_id.empty()) {
                            ConversationItem ci;
                            ci.type = (msg.role == "tool") ? "function_call_output" : "message";
                            ci.role = msg.role;
                            ci.content = msg.content;
                            ci.reasoning = msg.reasoning;
                            ci.call_id = msg.tool_call_id;
                            ci.raw_item = mobj;
                            new_conv_items.push_back(std::move(ci));
                        }
                        messages.push_back(std::move(msg));
                    }
                }
                if (!parse_err.empty()) {
                    if (!send_openai_error(cli, 400, "Bad Request", parse_err,
                                           "invalid_request_error", "invalid_image", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                if (!rf_inst.empty()) {
                    messages.emplace_back("system", rf_inst);
                }
            } else {
                if (const JsonValue* pv = body.find("prompt")) {
                    if (pv->is_string()) raw_prompt = pv->as_string();
                    else if (pv->is_array() && !pv->empty() && pv->at(0).is_string()) {
                        raw_prompt = pv->at(0).as_string();
                    }
                }
            }

            const bool use_qwen4_thinking_tpl = is_chat;
            const std::string def_effort = resolve_default_effort(cfg_);
            const std::string resolved_effort = has_thinking_config
                ? normalize_thinking_effort(raw_effort, enable_thinking_tri)
                : def_effort;
            const std::string final_effort = resolved_effort.empty() ? def_effort : resolved_effort;

            const uint64_t req_seed =
                static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                (req_id * 0x9E3779B97F4A7C15ULL);
            SamplingParams sampling = default_sampling_for_mode(
                is_chat && (final_effort != "off"), req_seed);
            parse_sampling_fields(body, sampling);

            // 1. CPU-side tokenization (unlocked)
            std::vector<int32_t> prompt_ids;
            std::vector<size_t> boundaries;
            std::vector<ImageSpan> image_spans;

            if (is_chat) {
                if (messages.empty()) {
                    messages = {{"system", "You are a helpful assistant."}, {"user", "Hello!"}};
                }
                try {
                    encode_prompt_unified(tokenizer_, messages, tools, final_effort,
                                          use_qwen4_thinking_tpl, /*preserve_thinking=*/true,
                                          /*add_generation_prompt=*/true,
                                          prompt_ids, boundaries, image_spans);
                } catch (const std::exception& ex) {
                    if (!send_openai_error(cli, 400, "Bad Request", ex.what(),
                                           "invalid_request_error", "invalid_messages", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            } else {
                std::string p = raw_prompt.empty() ? "Hello!" : raw_prompt;
                if (tokenizer_.is_loaded()) {
                    prompt_ids = tokenizer_.encode(p);
                } else {
                    prompt_ids.reserve(p.size());
                    for (unsigned char c : p) prompt_ids.push_back(static_cast<int32_t>(c) + 10);
                }
            }

            if (prompt_ids.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request", "Prompt cannot be empty",
                                       "invalid_request_error", "empty_prompt", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context_tokens();
            const int available = max_ctx - static_cast<int>(prompt_ids.size()) - 4;
            if (available < 1) {
                const std::string msg =
                    "This model's maximum context length is " + std::to_string(max_ctx) +
                    " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) +
                    " tokens. Please reduce the length of the messages.";
                if (!send_openai_error(cli, 400, "Bad Request", msg,
                                       "invalid_request_error", "context_length_exceeded", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            int eff_max_new = std::min(max_tokens, available);
            if (!has_explicit_max && max_tokens > available - 20 && available > 20) {
                eff_max_new = available - 20;
            }

            auto gopts = generation_options(cfg_, tokenizer_, body, eff_max_new, sampling);
            gopts.checkpoint_positions = std::move(boundaries);

            ParserConfig pcfg;
            pcfg.expect_thinking_prefix = is_chat && use_qwen4_thinking_tpl && (final_effort != "off");
            pcfg.stop_seqs = stop_seqs;
            pcfg.tools = tools;
            pcfg.call_id_prefix = "call_qwen4_" + std::to_string(req_id) + "_";

            Qwen4OutputParser parser(pcfg);
            GenerateResult gres;
            bool stream_ok = true;
            bool headers_sent = false;
            bool stop_triggered = false;

            gopts.should_abort = [&]() -> bool {
                if (stop_triggered || !stream_ok || !running_.load(std::memory_order_relaxed)) {
                    return true;
                }
                return is_client_disconnected(cli);
            };

            bool switch_failed = false;
            try {
                const bool queued = generation_queue_ && image_spans.empty();
                std::unique_lock eng_lk(engine_mu_, std::defer_lock);
                if (!queued) eng_lk.lock();
                std::string switch_err;
                if (!queued && !ensure_model_loaded_locked(*target_model, switch_err)) {
                    switch_failed = true;
                    throw std::runtime_error(switch_err.empty() ? "Failed to switch model" : switch_err);
                }
                if (!image_spans.empty()) {
                    gopts.visual_spans = vis_cache_->encode_all_locked(
                        active_vision_encoder(), pending_images, image_spans);
                }

                if (stream) {
                    stream_ok = send_sse_headers(cli, req.keep_alive);
                    headers_sent = true;
                    if (stream_ok && is_chat) {
                        JsonValue delta = JsonValue::make_object();
                        delta.set("role", "assistant");
                        delta.set("content", "");
                        JsonValue choice = JsonValue::make_object();
                        choice.set("index", 0);
                        choice.set("delta", std::move(delta));
                        choice.set("finish_reason", nullptr);
                        JsonValue choices = JsonValue::make_array();
                        choices.push_back(std::move(choice));
                        JsonValue chunk = JsonValue::make_object();
                        chunk.set("id", cmpl_id);
                        chunk.set("object", "chat.completion.chunk");
                        chunk.set("created", created_ts);
                        chunk.set("model", model_id);
                        chunk.set("choices", std::move(choices));
                        stream_ok = send_http_chunk(cli, "data: " + dump_json(chunk) + "\n\n");
                    }

                    size_t streamed_tc_idx = 0;
                    OutputCallbacks cbs;
                    if (is_chat) {
                        cbs.on_reasoning_delta = [&](std::string_view sv) {
                            if (!stream_ok || sv.empty()) return;
                            JsonValue delta = JsonValue::make_object();
                            delta.set("reasoning_content", std::string(sv));
                            JsonValue choice = JsonValue::make_object();
                            choice.set("index", 0);
                            choice.set("delta", std::move(delta));
                            choice.set("finish_reason", nullptr);
                            JsonValue choices = JsonValue::make_array();
                            choices.push_back(std::move(choice));
                            JsonValue chunk = JsonValue::make_object();
                            chunk.set("id", cmpl_id);
                            chunk.set("object", "chat.completion.chunk");
                            chunk.set("created", created_ts);
                            chunk.set("model", model_id);
                            chunk.set("choices", std::move(choices));
                            stream_ok = send_http_chunk(cli, "data: " + dump_json(chunk) + "\n\n");
                        };
                        cbs.on_text_delta = [&](std::string_view sv) {
                            if (!stream_ok || sv.empty()) return;
                            JsonValue delta = JsonValue::make_object();
                            delta.set("content", std::string(sv));
                            JsonValue choice = JsonValue::make_object();
                            choice.set("index", 0);
                            choice.set("delta", std::move(delta));
                            choice.set("finish_reason", nullptr);
                            JsonValue choices = JsonValue::make_array();
                            choices.push_back(std::move(choice));
                            JsonValue chunk = JsonValue::make_object();
                            chunk.set("id", cmpl_id);
                            chunk.set("object", "chat.completion.chunk");
                            chunk.set("created", created_ts);
                            chunk.set("model", model_id);
                            chunk.set("choices", std::move(choices));
                            stream_ok = send_http_chunk(cli, "data: " + dump_json(chunk) + "\n\n");
                        };
                        cbs.on_tool_call = [&](const ParsedToolCall& tc) {
                            if (!stream_ok) return;
                            if (!parallel_tool_calls && streamed_tc_idx >= 1) return;
                            JsonValue fn = JsonValue::make_object();
                            fn.set("name", tc.name);
                            fn.set("arguments", tc.arguments_json);
                            JsonValue tc_obj = JsonValue::make_object();
                            tc_obj.set("index", static_cast<int64_t>(streamed_tc_idx++));
                            tc_obj.set("id", tc.id);
                            tc_obj.set("type", "function");
                            tc_obj.set("function", std::move(fn));
                            JsonValue tc_arr = JsonValue::make_array();
                            tc_arr.push_back(std::move(tc_obj));
                            JsonValue delta = JsonValue::make_object();
                            delta.set("tool_calls", std::move(tc_arr));
                            JsonValue choice = JsonValue::make_object();
                            choice.set("index", 0);
                            choice.set("delta", std::move(delta));
                            choice.set("finish_reason", nullptr);
                            JsonValue choices = JsonValue::make_array();
                            choices.push_back(std::move(choice));
                            JsonValue chunk = JsonValue::make_object();
                            chunk.set("id", cmpl_id);
                            chunk.set("object", "chat.completion.chunk");
                            chunk.set("created", created_ts);
                            chunk.set("model", model_id);
                            chunk.set("choices", std::move(choices));
                            stream_ok = send_http_chunk(cli, "data: " + dump_json(chunk) + "\n\n");
                        };
                    }

                    gres = generate_request(queued, prompt_ids, gopts, [&](int32_t tok_id) {
                        if (!stream_ok || stop_triggered) return;
                        std::string piece = tokenizer_.is_loaded()
                            ? tokenizer_.decode({tok_id}, /*skip_special_tokens=*/true)
                            : ("tok" + std::to_string(tok_id) + " ");
                        if (is_chat) {
                            if (!parser.feed(piece, cbs)) {
                                stop_triggered = true;
                            }
                        } else {
                            if (!parser.feed(piece, cbs)) {
                                stop_triggered = true;
                            }
                            if (!piece.empty() && !stop_triggered) {
                                JsonValue choice = JsonValue::make_object();
                                choice.set("index", 0);
                                choice.set("text", piece);
                                choice.set("finish_reason", nullptr);
                                JsonValue choices = JsonValue::make_array();
                                choices.push_back(std::move(choice));
                                JsonValue chunk = JsonValue::make_object();
                                chunk.set("id", cmpl_id);
                                chunk.set("object", "text_completion");
                                chunk.set("created", created_ts);
                                chunk.set("model", model_id);
                                chunk.set("choices", std::move(choices));
                                stream_ok = send_http_chunk(cli, "data: " + dump_json(chunk) + "\n\n");
                            }
                        }
                    });
                    if (stream_ok && !stop_triggered) {
                        parser.finish(cbs);
                    }
                } else {
                    gres = generate_request(queued, prompt_ids, gopts);
                }
            } catch (const std::exception& ex) {
                if (!headers_sent) {
                    const std::string what = ex.what();
                    if (switch_failed) {
                        (void)send_openai_error(cli, 500, "Internal Server Error",
                                                what.empty() ? "Failed to switch model" : what,
                                                "server_error", "model_switch_failed", req.keep_alive);
                    } else if (what.find("max_seq_len") != std::string::npos) {
                        (void)send_openai_error(cli, 400, "Bad Request",
                                                "Prompt exceeds maximum context length of " +
                                                    std::to_string(max_ctx) + " tokens",
                                                "invalid_request_error", "context_length_exceeded",
                                                req.keep_alive);
                    } else {
                        (void)send_openai_error(cli, 500, "Internal Server Error", what,
                                                "server_error", "internal_error", false);
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                break;
            }

            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++telemetry_.requests_total;
                if (stream) ++telemetry_.requests_streaming;
                telemetry_.completion_tokens_total += gres.tokens.size();
                telemetry_.batched_decode_tokens += gres.batched_decode_tokens;
                telemetry_.total_ttft_ms += gres.ttft_ms;
                telemetry_.total_decode_ms += gres.decode_ms;
            }

            std::string reply_text;
            std::string reasoning_text;
            std::string content_text;
            std::vector<ParsedToolCall> tool_calls;
            bool stopped_by_seq = parser.stopped();

            if (stream) {
                reasoning_text = parser.accumulated_reasoning();
                content_text = parser.accumulated_text();
                tool_calls = parser.tool_calls();
                if (!parallel_tool_calls && tool_calls.size() > 1) tool_calls.resize(1);
            } else {
                if (tokenizer_.is_loaded()) {
                    reply_text = tokenizer_.decode(gres.tokens, /*skip_special_tokens=*/true);
                } else {
                    std::ostringstream rs;
                    for (size_t i = 0; i < gres.tokens.size(); ++i) {
                        if (i) rs << ' ';
                        rs << gres.tokens[i];
                    }
                    reply_text = rs.str();
                }
                if (is_chat) {
                    ParsedOutput po = Qwen4OutputParser::parse_batch(reply_text, pcfg);
                    reasoning_text = std::move(po.reasoning);
                    content_text = std::move(po.text);
                    tool_calls = std::move(po.tool_calls);
                    if (!parallel_tool_calls && tool_calls.size() > 1) tool_calls.resize(1);
                    stopped_by_seq = po.stopped;
                } else {
                    for (const auto& st : stop_seqs) {
                        size_t sp = reply_text.find(st);
                        if (sp != std::string::npos) {
                            reply_text.resize(sp);
                            stopped_by_seq = true;
                        }
                    }
                    content_text = reply_text;
                }
            }

            const char* finish_reason = "stop";
            if (!tool_calls.empty()) finish_reason = "tool_calls";
            else if (!stopped_by_seq && static_cast<int>(gres.tokens.size()) >= gopts.max_new_tokens) {
                finish_reason = "length";
            }

            const size_t reasoning_toks = estimate_reasoning_tokens(tokenizer_, reasoning_text, gres.tokens.size());

            if (!conv_id.empty()) {
                ConversationItem asst_ci;
                asst_ci.type = "message";
                asst_ci.role = "assistant";
                asst_ci.content = content_text;
                asst_ci.reasoning = reasoning_text;
                new_conv_items.push_back(std::move(asst_ci));
                for (const auto& tc : tool_calls) {
                    ConversationItem fc_ci;
                    fc_ci.type = "function_call";
                    fc_ci.role = "assistant";
                    fc_ci.call_id = tc.id;
                    fc_ci.name = tc.name;
                    fc_ci.arguments_json = tc.arguments_json;
                    new_conv_items.push_back(std::move(fc_ci));
                }
                (void)conv_store_.add_items(conv_id, std::move(new_conv_items));
            }

            auto make_usage_json = [&]() {
                JsonValue ptd = JsonValue::make_object();
                ptd.set("cached_tokens", static_cast<int64_t>(gres.cached_tokens));
                JsonValue ctd = JsonValue::make_object();
                ctd.set("reasoning_tokens", static_cast<int64_t>(reasoning_toks));
                JsonValue u = JsonValue::make_object();
                u.set("prompt_tokens", static_cast<int64_t>(gres.prompt_tokens));
                u.set("completion_tokens", static_cast<int64_t>(gres.tokens.size()));
                u.set("total_tokens", static_cast<int64_t>(gres.prompt_tokens + gres.tokens.size()));
                u.set("prompt_tokens_details", std::move(ptd));
                u.set("completion_tokens_details", std::move(ctd));
                return u;
            };

            if (stream) {
                if (!stream_ok) break;
                JsonValue choice = JsonValue::make_object();
                choice.set("index", 0);
                if (is_chat) choice.set("delta", JsonValue::make_object());
                else choice.set("text", "");
                choice.set("finish_reason", finish_reason);
                JsonValue choices = JsonValue::make_array();
                choices.push_back(std::move(choice));

                JsonValue final_chunk = JsonValue::make_object();
                final_chunk.set("id", cmpl_id);
                final_chunk.set("object", is_chat ? "chat.completion.chunk" : "text_completion");
                final_chunk.set("created", created_ts);
                final_chunk.set("model", model_id);
                final_chunk.set("choices", std::move(choices));
                if (stream_include_usage) {
                    final_chunk.set("usage", make_usage_json());
                }
                std::string tail = "data: " + dump_json(final_chunk) + "\n\ndata: [DONE]\n\n";
                if (!send_http_chunk(cli, tail) || !send_http_chunk_end(cli)) break;
            } else {
                const double decode_tok_s = (gres.decode_ms > 0.0 && gres.tokens.size() > 1)
                    ? (1000.0 * static_cast<double>(gres.tokens.size() - 1) / gres.decode_ms)
                    : 0.0;

                JsonValue root = JsonValue::make_object();
                root.set("id", cmpl_id);
                root.set("object", is_chat ? "chat.completion" : "text_completion");
                root.set("created", created_ts);
                root.set("model", model_id);

                JsonValue choices = JsonValue::make_array();
                JsonValue choice = JsonValue::make_object();
                choice.set("index", 0);
                if (is_chat) {
                    JsonValue msg_obj = JsonValue::make_object();
                    msg_obj.set("role", "assistant");
                    msg_obj.set("content", content_text);
                    if (!reasoning_text.empty()) {
                        msg_obj.set("reasoning_content", reasoning_text);
                    }
                    if (!tool_calls.empty()) {
                        JsonValue tc_arr = JsonValue::make_array();
                        for (const auto& tc : tool_calls) {
                            JsonValue fn = JsonValue::make_object();
                            fn.set("name", tc.name);
                            fn.set("arguments", tc.arguments_json);
                            JsonValue tc_obj = JsonValue::make_object();
                            tc_obj.set("id", tc.id);
                            tc_obj.set("type", "function");
                            tc_obj.set("function", std::move(fn));
                            tc_arr.push_back(std::move(tc_obj));
                        }
                        msg_obj.set("tool_calls", std::move(tc_arr));
                    }
                    choice.set("message", std::move(msg_obj));
                } else {
                    choice.set("text", content_text);
                }
                choice.set("finish_reason", finish_reason);
                choices.push_back(std::move(choice));
                root.set("choices", std::move(choices));
                root.set("usage", make_usage_json());

                JsonValue timings = JsonValue::make_object();
                timings.set("ttft_ms", gres.ttft_ms);
                timings.set("decode_ms", gres.decode_ms);
                timings.set("total_ms", gres.total_ms);
                timings.set("decode_tok_s", decode_tok_s);
                timings.set("prefilled_tokens", static_cast<int64_t>(gres.prefilled_tokens));
                timings.set("effort_spliced", gres.effort_spliced);
                timings.set("continuation_replayed", gres.continuation_replayed);
                timings.set("speculative_drafted", static_cast<int64_t>(gres.speculative_drafted));
                timings.set("speculative_accepted", static_cast<int64_t>(gres.speculative_accepted));
                timings.set("verification_steps", static_cast<int64_t>(gres.verification_steps));
                timings.set("verification_ms", gres.verification_ms);
                JsonValue positions = JsonValue::make_array();
                for (const auto& counts : gres.mtp_positions) {
                    JsonValue item = JsonValue::make_object();
                    item.set("proposed", static_cast<int64_t>(counts.proposed));
                    item.set("reached", static_cast<int64_t>(counts.reached));
                    item.set("accepted", static_cast<int64_t>(counts.accepted));
                    positions.push_back(std::move(item));
                }
                timings.set("mtp_positions", std::move(positions));
                timings.set("batched_decode_tokens", static_cast<int64_t>(gres.batched_decode_tokens));
                if (use_qwen4_thinking_tpl) {
                    timings.set("reasoning_effort", final_effort);
                }
                timings.set("cache_tier", tier_to_str(gres.cache_tier));
                root.set("timings", std::move(timings));

                if (!send_http_response(cli, 200, "OK", "application/json", dump_json(root), req.keep_alive)) break;
            }
        }

        // --------------------------------------------------------------------
        // OpenAI Responses API (/v1/responses*)
        // --------------------------------------------------------------------
        else if (req.method == "POST" &&
                 (path == "/v1/responses" ||
                  path == "/v1/responses/input_tokens" ||
                  path == "/v1/responses/compact")) {
            const bool is_input_tokens = (path == "/v1/responses/input_tokens");
            const bool is_compact = (path == "/v1/responses/compact");

            JsonValue body = JsonValue::make_object();
            if (!req.body.empty()) {
                std::string jerr;
                if (!parse_json(req.body, body, &jerr) || !body.is_object()) {
                    if (!send_openai_error(cli, 400, "Bad Request",
                                           "Invalid JSON request body: " + jerr,
                                           "invalid_request_error", "invalid_json", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            }

            const std::string req_model = get_string(body, "model");
            std::string model_id;
            bool model_not_found = false;
            const ModelSpec* target_model = resolve_request_model(req_model, model_id, model_not_found);
            if (model_not_found || !target_model) {
                if (!send_openai_error(cli, 404, "Not Found",
                                       "The model '" + req_model + "' does not exist",
                                       "invalid_request_error", "model_not_found", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }
            const bool req_vision_enabled = cfg_.vision_enabled && target_model->vision_enabled;
            const std::string instructions = get_string(body, "instructions");
            const std::string prev_resp_id = get_string(body, "previous_response_id");

            std::string conv_id;
            if (const JsonValue* cv = body.find("conversation")) {
                if (cv->is_string()) conv_id = cv->as_string();
                else if (cv->is_object()) conv_id = get_string(*cv, "id");
            }
            if (!prev_resp_id.empty() && !conv_id.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request",
                                       "previous_response_id and conversation are mutually exclusive",
                                       "invalid_request_error", "invalid_request", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            std::vector<ConversationItem> history_items;
            if (!prev_resp_id.empty()) {
                std::string herr;
                if (!conv_store_.resolve_history_chain(prev_resp_id, history_items, &herr)) {
                    const int st = (herr.find("not found") != std::string::npos) ? 404 : 400;
                    if (!send_openai_error(cli, st, st == 404 ? "Not Found" : "Bad Request", herr,
                                           "invalid_request_error", st == 404 ? "not_found" : "invalid_request",
                                           req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            } else if (!conv_id.empty()) {
                auto conv = conv_store_.get_conversation(conv_id);
                if (!conv.has_value()) {
                    if (!send_openai_error(cli, 404, "Not Found",
                                           "Conversation not found: " + conv_id,
                                           "invalid_request_error", "not_found", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                history_items = std::move(conv->items);
            }

            std::vector<ConversationItem> input_items;
            std::string item_err;
            if (const JsonValue* iv = body.find("input")) {
                if (iv->is_string()) {
                    ConversationItem ci;
                    ci.type = "message";
                    ci.role = "user";
                    ci.content = iv->as_string();
                    ci.raw_item = JsonValue::make_object();
                    ci.raw_item.set("type", "message");
                    ci.raw_item.set("role", "user");
                    ci.raw_item.set("content", iv->as_string());
                    input_items.push_back(std::move(ci));
                } else if (iv->is_array()) {
                    for (const auto& elem : iv->as_array()) {
                        ConversationItem ci;
                        if (!parse_json_to_conversation_item(elem, conv_store_, conv_id,
                                                             prev_resp_id, ci, item_err)) {
                            break;
                        }
                        input_items.push_back(std::move(ci));
                    }
                } else if (!iv->is_null()) {
                    item_err = "input must be a string or an array of items";
                }
            }
            if (!item_err.empty()) {
                if (!send_openai_error(cli, 400, "Bad Request", item_err,
                                       "invalid_request_error", "invalid_input", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            if (is_compact) {
                std::vector<ConversationItem> to_compact = std::move(history_items);
                to_compact.insert(to_compact.end(), input_items.begin(), input_items.end());
                size_t in_tok = 0, out_tok = 0;
                std::string switch_err;
                const std::string summary = run_summarization(
                    engine_, tokenizer_, engine_mu_, cfg_, effective_max_context_tokens(),
                    to_compact, instructions, in_tok, out_tok,
                    [&](std::string& err) { return ensure_model_loaded_locked(*target_model, err); },
                    &switch_err);
                if (!switch_err.empty()) {
                    if (!send_openai_error(cli, 500, "Internal Server Error", switch_err,
                                           "server_error", "model_switch_failed", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }

                const uint64_t cmp_seq = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
                const std::string cmp_id = make_id("cmp_qwen4_", cmp_seq);
                const std::string cmp_item_id = make_id("cmp_item_", cmp_seq);

                JsonValue cmp_item = JsonValue::make_object();
                cmp_item.set("id", cmp_item_id);
                cmp_item.set("type", "compaction");
                cmp_item.set("encrypted_content", summary);
                cmp_item.set("summary", summary);
                cmp_item.set("content", summary);

                JsonValue output = JsonValue::make_array();
                output.push_back(std::move(cmp_item));

                JsonValue usage = JsonValue::make_object();
                usage.set("input_tokens", static_cast<int64_t>(in_tok));
                usage.set("output_tokens", static_cast<int64_t>(out_tok));
                usage.set("total_tokens", static_cast<int64_t>(in_tok + out_tok));

                JsonValue resp = JsonValue::make_object();
                resp.set("id", cmp_id);
                resp.set("object", "response.compaction");
                resp.set("created_at", static_cast<int64_t>(std::time(nullptr)));
                resp.set("output", std::move(output));
                resp.set("usage", std::move(usage));
                if (!send_http_response(cli, 200, "OK", "application/json", dump_json(resp), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            // Tools & Controls
            std::vector<ToolDefinition> tools;
            if (const JsonValue* tv = body.find("tools"); tv && tv->is_array()) {
                for (const auto& titem : tv->as_array()) {
                    ToolDefinition td;
                    if (parse_openai_tool(titem, td)) tools.push_back(std::move(td));
                }
            }
            std::string tool_choice_mode;
            apply_tool_choice(body.find("tool_choice"), tools, tool_choice_mode);
            const bool parallel_tool_calls = get_bool(body, "parallel_tool_calls", true);

            std::string rf_inst;
            if (const JsonValue* text_obj = body.find("text"); text_obj && text_obj->is_object()) {
                rf_inst = resolve_response_format_instruction(text_obj->find("format"));
            }

            std::string raw_effort;
            int enable_thinking_tri = -1;
            bool has_thinking_config = false;
            parse_thinking_controls(body, raw_effort, enable_thinking_tri, has_thinking_config);
            const std::string def_effort = resolve_default_effort(cfg_);
            const std::string norm_effort = has_thinking_config
                ? normalize_thinking_effort(raw_effort, enable_thinking_tri)
                : def_effort;
            const std::string final_effort = norm_effort.empty() ? def_effort : norm_effort;

            int max_output_tokens = effective_max_output_tokens();
            bool has_explicit_max = false;
            if (const JsonValue* mv = body.find("max_output_tokens"); mv && mv->is_int()) {
                max_output_tokens = static_cast<int>(std::clamp<int64_t>(
                    mv->as_int(), 1, static_cast<int64_t>(effective_max_output_tokens())));
                has_explicit_max = true;
            }
            const bool stream = get_bool(body, "stream", false);
            const bool store = get_bool(body, "store", true);
            const std::string truncation = get_string(body, "truncation", "disabled");

            const uint64_t req_seed =
                static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                (req_seq_.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL);
            SamplingParams sampling = default_sampling_for_mode(final_effort != "off", req_seed);
            parse_sampling_fields(body, sampling);

            // Convert history + input items into ChatMessages (decoding images unlocked)
            std::vector<ConversationItem> combined_items = std::move(history_items);
            combined_items.insert(combined_items.end(), input_items.begin(), input_items.end());

            std::vector<PendingImage> pending_images;
            std::vector<ChatMessage> chat_msgs;
            if (!instructions.empty()) {
                chat_msgs.emplace_back("system", instructions);
            }
            std::string conv_err;
            if (!conversation_items_to_chat_messages(combined_items, req_vision_enabled,
                                                     chat_msgs, pending_images, conv_err)) {
                if (!send_openai_error(cli, 400, "Bad Request", conv_err,
                                       "invalid_request_error", "invalid_image", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }
            if (!rf_inst.empty()) {
                chat_msgs.emplace_back("system", rf_inst);
            }
            if (chat_msgs.empty()) {
                chat_msgs.emplace_back("user", "Hello!");
            }

            std::vector<int32_t> prompt_ids;
            std::vector<size_t> boundaries;
            std::vector<ImageSpan> image_spans;
            try {
                encode_prompt_unified(tokenizer_, chat_msgs, tools, final_effort,
                                      /*use_qwen4_tpl=*/true, /*preserve_thinking=*/true,
                                      /*add_generation_prompt=*/true,
                                      prompt_ids, boundaries, image_spans);
            } catch (const std::exception& ex) {
                if (!send_openai_error(cli, 400, "Bad Request", ex.what(),
                                       "invalid_request_error", "invalid_input", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            if (is_input_tokens) {
                JsonValue res = JsonValue::make_object();
                res.set("object", "response.input_tokens");
                res.set("input_tokens", static_cast<int64_t>(prompt_ids.size()));
                if (!send_http_response(cli, 200, "OK", "application/json", dump_json(res), req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context_tokens();
            if (static_cast<int>(prompt_ids.size()) + 5 > max_ctx) {
                if (truncation == "auto") {
                    if (!truncate_messages_auto(tokenizer_, chat_msgs, tools, final_effort,
                                                max_ctx, max_output_tokens,
                                                prompt_ids, boundaries, image_spans)) {
                        const std::string msg =
                            "This model's maximum context length is " + std::to_string(max_ctx) +
                            " tokens and input could not be truncated to fit.";
                        if (!send_openai_error(cli, 400, "Bad Request", msg,
                                               "invalid_request_error", "context_length_exceeded",
                                               req.keep_alive)) {
                            break;
                        }
                        if (!req.keep_alive) break;
                        continue;
                    }
                } else {
                    const std::string msg =
                        "This model's maximum context length is " + std::to_string(max_ctx) +
                        " tokens. However, your input resulted in " + std::to_string(prompt_ids.size()) +
                        " tokens. Please reduce the length of the input.";
                    if (!send_openai_error(cli, 400, "Bad Request", msg,
                                           "invalid_request_error", "context_length_exceeded",
                                           req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            }

            const int available = max_ctx - static_cast<int>(prompt_ids.size()) - 4;
            int eff_max_new = std::min(max_output_tokens, available);
            if (!has_explicit_max && max_output_tokens > available - 20 && available > 20) {
                eff_max_new = available - 20;
            }

            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string resp_id = make_id("resp_qwen4_", req_id);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

            auto gopts = generation_options(cfg_, tokenizer_, body, eff_max_new, sampling);
            gopts.checkpoint_positions = std::move(boundaries);

            ParserConfig pcfg;
            pcfg.expect_thinking_prefix = (final_effort != "off");
            pcfg.tools = tools;
            pcfg.call_id_prefix = "call_qwen4_" + std::to_string(req_id) + "_";

            Qwen4OutputParser parser(pcfg);
            GenerateResult gres;
            bool stream_ok = true;
            bool headers_sent = false;
            gopts.should_abort = [&]() -> bool {
                return !stream_ok || !running_.load(std::memory_order_relaxed) || is_client_disconnected(cli);
            };

            auto build_response_envelope = [&](const std::string& status_str,
                                               const JsonValue& output_arr,
                                               const std::string& output_text_str,
                                               const GenerateResult* gr,
                                               size_t reas_toks) {
                JsonValue obj = JsonValue::make_object();
                obj.set("id", resp_id);
                obj.set("object", "response");
                obj.set("created_at", created_ts);
                obj.set("status", status_str);
                obj.set("error", nullptr);
                if (status_str == "incomplete") {
                    JsonValue inc = JsonValue::make_object();
                    inc.set("reason", "max_output_tokens");
                    obj.set("incomplete_details", std::move(inc));
                } else {
                    obj.set("incomplete_details", nullptr);
                }
                if (instructions.empty()) obj.set("instructions", nullptr);
                else obj.set("instructions", instructions);
                if (prev_resp_id.empty()) obj.set("previous_response_id", nullptr);
                else obj.set("previous_response_id", prev_resp_id);
                if (!conv_id.empty()) {
                    JsonValue co = JsonValue::make_object();
                    co.set("id", conv_id);
                    obj.set("conversation", std::move(co));
                } else {
                    obj.set("conversation", nullptr);
                }
                obj.set("model", model_id);
                obj.set("output", output_arr);
                obj.set("output_text", output_text_str);
                obj.set("parallel_tool_calls", parallel_tool_calls);
                obj.set("tool_choice", tool_choice_mode);
                obj.set("truncation", truncation);
                if (const JsonValue* md = body.find("metadata"); md && md->is_object()) {
                    obj.set("metadata", *md);
                } else {
                    obj.set("metadata", JsonValue::make_object());
                }
                if (gr) {
                    JsonValue itd = JsonValue::make_object();
                    itd.set("cached_tokens", static_cast<int64_t>(gr->cached_tokens));
                    JsonValue otd = JsonValue::make_object();
                    otd.set("reasoning_tokens", static_cast<int64_t>(reas_toks));
                    JsonValue u = JsonValue::make_object();
                    u.set("input_tokens", static_cast<int64_t>(gr->prompt_tokens));
                    u.set("input_tokens_details", std::move(itd));
                    u.set("output_tokens", static_cast<int64_t>(gr->tokens.size()));
                    u.set("output_tokens_details", std::move(otd));
                    u.set("total_tokens", static_cast<int64_t>(gr->prompt_tokens + gr->tokens.size()));
                    obj.set("usage", std::move(u));
                } else {
                    obj.set("usage", nullptr);
                }
                return obj;
            };

            JsonValue streamed_output_arr = JsonValue::make_array();
            int64_t sse_seq = 0;

            auto emit_resp_sse = [&](const std::string& ev_type, JsonValue payload) {
                if (!stream_ok) return;
                payload.set("type", ev_type);
                payload.set("sequence_number", sse_seq++);
                std::string frame = "event: " + ev_type + "\ndata: " + dump_json(payload) + "\n\n";
                stream_ok = send_http_chunk(cli, frame);
            };

            bool switch_failed = false;
            try {
                const bool queued = generation_queue_ && image_spans.empty();
                std::unique_lock eng_lk(engine_mu_, std::defer_lock);
                if (!queued) eng_lk.lock();
                std::string switch_err;
                if (!queued && !ensure_model_loaded_locked(*target_model, switch_err)) {
                    switch_failed = true;
                    throw std::runtime_error(switch_err.empty() ? "Failed to switch model" : switch_err);
                }
                if (!image_spans.empty()) {
                    gopts.visual_spans = vis_cache_->encode_all_locked(
                        active_vision_encoder(), pending_images, image_spans);
                }

                if (stream) {
                    stream_ok = send_sse_headers(cli, req.keep_alive);
                    headers_sent = true;

                    {
                        JsonValue ev = JsonValue::make_object();
                        ev.set("response", build_response_envelope(
                                             "in_progress", JsonValue::make_array(), "", nullptr, 0));
                        emit_resp_sse("response.created", std::move(ev));
                    }
                    {
                        JsonValue ev = JsonValue::make_object();
                        ev.set("response", build_response_envelope(
                                             "in_progress", JsonValue::make_array(), "", nullptr, 0));
                        emit_resp_sse("response.in_progress", std::move(ev));
                    }

                    enum class OpenItem { None, Reasoning, Message };
                    OpenItem open_item = OpenItem::None;
                    int64_t next_out_idx = 0;
                    int64_t cur_out_idx = -1;
                    std::string cur_item_id;
                    std::string cur_item_text;
                    size_t streamed_tc_count = 0;

                    auto close_open_item = [&]() {
                        if (open_item == OpenItem::Reasoning) {
                            {
                                JsonValue ev = JsonValue::make_object();
                                ev.set("item_id", cur_item_id);
                                ev.set("output_index", cur_out_idx);
                                ev.set("content_index", 0);
                                ev.set("text", cur_item_text);
                                emit_resp_sse("response.reasoning_text.done", std::move(ev));
                            }
                            JsonValue rs_item = JsonValue::make_object();
                            rs_item.set("id", cur_item_id);
                            rs_item.set("type", "reasoning");
                            rs_item.set("status", "completed");
                            JsonValue sum_arr = JsonValue::make_array();
                            JsonValue sum_p = JsonValue::make_object();
                            sum_p.set("type", "summary_text");
                            sum_p.set("text", cur_item_text);
                            sum_arr.push_back(std::move(sum_p));
                            rs_item.set("summary", std::move(sum_arr));
                            JsonValue cnt_arr = JsonValue::make_array();
                            JsonValue cnt_p = JsonValue::make_object();
                            cnt_p.set("type", "reasoning_text");
                            cnt_p.set("text", cur_item_text);
                            cnt_arr.push_back(std::move(cnt_p));
                            rs_item.set("content", std::move(cnt_arr));
                            streamed_output_arr.push_back(rs_item);
                            {
                                JsonValue ev = JsonValue::make_object();
                                ev.set("output_index", cur_out_idx);
                                ev.set("item", std::move(rs_item));
                                emit_resp_sse("response.output_item.done", std::move(ev));
                            }
                        } else if (open_item == OpenItem::Message) {
                            {
                                JsonValue ev = JsonValue::make_object();
                                ev.set("item_id", cur_item_id);
                                ev.set("output_index", cur_out_idx);
                                ev.set("content_index", 0);
                                ev.set("text", cur_item_text);
                                emit_resp_sse("response.output_text.done", std::move(ev));
                            }
                            JsonValue part = JsonValue::make_object();
                            part.set("type", "output_text");
                            part.set("text", cur_item_text);
                            part.set("annotations", JsonValue::make_array());
                            {
                                JsonValue ev = JsonValue::make_object();
                                ev.set("item_id", cur_item_id);
                                ev.set("output_index", cur_out_idx);
                                ev.set("content_index", 0);
                                ev.set("part", part);
                                emit_resp_sse("response.content_part.done", std::move(ev));
                            }
                            JsonValue msg_item = JsonValue::make_object();
                            msg_item.set("id", cur_item_id);
                            msg_item.set("type", "message");
                            msg_item.set("status", "completed");
                            msg_item.set("role", "assistant");
                            JsonValue cnt = JsonValue::make_array();
                            cnt.push_back(std::move(part));
                            msg_item.set("content", std::move(cnt));
                            streamed_output_arr.push_back(msg_item);
                            {
                                JsonValue ev = JsonValue::make_object();
                                ev.set("output_index", cur_out_idx);
                                ev.set("item", std::move(msg_item));
                                emit_resp_sse("response.output_item.done", std::move(ev));
                            }
                        }
                        open_item = OpenItem::None;
                        cur_item_id.clear();
                        cur_item_text.clear();
                    };

                    auto open_message_item = [&]() {
                        if (open_item == OpenItem::Message) return;
                        close_open_item();
                        open_item = OpenItem::Message;
                        cur_out_idx = next_out_idx++;
                        cur_item_id = make_id("msg_qwen4_", req_id * 100 + static_cast<uint64_t>(cur_out_idx));
                        cur_item_text.clear();

                        JsonValue init_item = JsonValue::make_object();
                        init_item.set("id", cur_item_id);
                        init_item.set("type", "message");
                        init_item.set("status", "in_progress");
                        init_item.set("role", "assistant");
                        init_item.set("content", JsonValue::make_array());
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("output_index", cur_out_idx);
                            ev.set("item", std::move(init_item));
                            emit_resp_sse("response.output_item.added", std::move(ev));
                        }
                        JsonValue init_part = JsonValue::make_object();
                        init_part.set("type", "output_text");
                        init_part.set("text", "");
                        init_part.set("annotations", JsonValue::make_array());
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("item_id", cur_item_id);
                            ev.set("output_index", cur_out_idx);
                            ev.set("content_index", 0);
                            ev.set("part", std::move(init_part));
                            emit_resp_sse("response.content_part.added", std::move(ev));
                        }
                    };

                    OutputCallbacks cbs;
                    cbs.on_reasoning_delta = [&](std::string_view sv) {
                        if (!stream_ok || sv.empty()) return;
                        if (open_item != OpenItem::Reasoning) {
                            close_open_item();
                            open_item = OpenItem::Reasoning;
                            cur_out_idx = next_out_idx++;
                            cur_item_id = make_id("rs_qwen4_", req_id * 100 + static_cast<uint64_t>(cur_out_idx));
                            cur_item_text.clear();
                            JsonValue init_item = JsonValue::make_object();
                            init_item.set("id", cur_item_id);
                            init_item.set("type", "reasoning");
                            init_item.set("status", "in_progress");
                            init_item.set("summary", JsonValue::make_array());
                            init_item.set("content", JsonValue::make_array());
                            JsonValue ev = JsonValue::make_object();
                            ev.set("output_index", cur_out_idx);
                            ev.set("item", std::move(init_item));
                            emit_resp_sse("response.output_item.added", std::move(ev));
                        }
                        cur_item_text.append(sv);
                        JsonValue ev = JsonValue::make_object();
                        ev.set("item_id", cur_item_id);
                        ev.set("output_index", cur_out_idx);
                        ev.set("content_index", 0);
                        ev.set("delta", std::string(sv));
                        emit_resp_sse("response.reasoning_text.delta", std::move(ev));
                    };
                    cbs.on_text_delta = [&](std::string_view sv) {
                        if (!stream_ok || sv.empty()) return;
                        open_message_item();
                        cur_item_text.append(sv);
                        JsonValue ev = JsonValue::make_object();
                        ev.set("item_id", cur_item_id);
                        ev.set("output_index", cur_out_idx);
                        ev.set("content_index", 0);
                        ev.set("delta", std::string(sv));
                        emit_resp_sse("response.output_text.delta", std::move(ev));
                    };
                    cbs.on_tool_call = [&](const ParsedToolCall& tc) {
                        if (!stream_ok) return;
                        if (!parallel_tool_calls && streamed_tc_count >= 1) return;
                        ++streamed_tc_count;
                        close_open_item();
                        const int64_t oidx = next_out_idx++;
                        const std::string fc_id = make_id("fc_qwen4_", req_id * 100 + static_cast<uint64_t>(oidx));

                        JsonValue init_fc = JsonValue::make_object();
                        init_fc.set("id", fc_id);
                        init_fc.set("type", "function_call");
                        init_fc.set("status", "in_progress");
                        init_fc.set("call_id", tc.id);
                        init_fc.set("name", tc.name);
                        init_fc.set("arguments", "");
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("output_index", oidx);
                            ev.set("item", std::move(init_fc));
                            emit_resp_sse("response.output_item.added", std::move(ev));
                        }
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("item_id", fc_id);
                            ev.set("output_index", oidx);
                            ev.set("delta", tc.arguments_json);
                            emit_resp_sse("response.function_call_arguments.delta", std::move(ev));
                        }
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("item_id", fc_id);
                            ev.set("output_index", oidx);
                            ev.set("name", tc.name);
                            ev.set("arguments", tc.arguments_json);
                            emit_resp_sse("response.function_call_arguments.done", std::move(ev));
                        }
                        JsonValue done_fc = JsonValue::make_object();
                        done_fc.set("id", fc_id);
                        done_fc.set("type", "function_call");
                        done_fc.set("status", "completed");
                        done_fc.set("call_id", tc.id);
                        done_fc.set("name", tc.name);
                        done_fc.set("arguments", tc.arguments_json);
                        streamed_output_arr.push_back(done_fc);
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("output_index", oidx);
                            ev.set("item", std::move(done_fc));
                            emit_resp_sse("response.output_item.done", std::move(ev));
                        }
                    };

                    gres = generate_request(queued, prompt_ids, gopts, [&](int32_t tok_id) {
                        if (!stream_ok) return;
                        std::string piece = tokenizer_.is_loaded()
                            ? tokenizer_.decode({tok_id}, /*skip_special_tokens=*/true)
                            : ("tok" + std::to_string(tok_id) + " ");
                        (void)parser.feed(piece, cbs);
                    });
                    if (stream_ok) {
                        parser.finish(cbs);
                        close_open_item();
                        if (streamed_output_arr.empty()) {
                            open_message_item();
                            close_open_item();
                        }
                    }
                } else {
                    gres = generate_request(queued, prompt_ids, gopts);
                }
            } catch (const std::exception& ex) {
                if (!headers_sent) {
                    const std::string what = ex.what();
                    if (switch_failed) {
                        (void)send_openai_error(cli, 500, "Internal Server Error",
                                                what.empty() ? "Failed to switch model" : what,
                                                "server_error", "model_switch_failed", req.keep_alive);
                    } else if (what.find("max_seq_len") != std::string::npos) {
                        (void)send_openai_error(cli, 400, "Bad Request",
                                                "Input exceeds maximum context length of " +
                                                    std::to_string(max_ctx) + " tokens",
                                                "invalid_request_error", "context_length_exceeded",
                                                req.keep_alive);
                    } else {
                        (void)send_openai_error(cli, 500, "Internal Server Error", what,
                                                "server_error", "internal_error", false);
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                break;
            }

            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++telemetry_.requests_total;
                if (stream) ++telemetry_.requests_streaming;
                telemetry_.completion_tokens_total += gres.tokens.size();
                telemetry_.batched_decode_tokens += gres.batched_decode_tokens;
                telemetry_.total_ttft_ms += gres.ttft_ms;
                telemetry_.total_decode_ms += gres.decode_ms;
            }

            std::string reasoning_text;
            std::string content_text;
            std::vector<ParsedToolCall> tool_calls;
            if (stream) {
                reasoning_text = parser.accumulated_reasoning();
                content_text = parser.accumulated_text();
                tool_calls = parser.tool_calls();
            } else {
                std::string raw_reply = tokenizer_.is_loaded()
                    ? tokenizer_.decode(gres.tokens, /*skip_special_tokens=*/true)
                    : std::string{};
                if (!tokenizer_.is_loaded()) {
                    std::ostringstream rs;
                    for (size_t i = 0; i < gres.tokens.size(); ++i) {
                        if (i) rs << ' ';
                        rs << gres.tokens[i];
                    }
                    raw_reply = rs.str();
                }
                ParsedOutput po = Qwen4OutputParser::parse_batch(raw_reply, pcfg);
                reasoning_text = std::move(po.reasoning);
                content_text = std::move(po.text);
                tool_calls = std::move(po.tool_calls);
            }
            if (!parallel_tool_calls && tool_calls.size() > 1) tool_calls.resize(1);

            const bool hit_limit = tool_calls.empty() &&
                                   (static_cast<int>(gres.tokens.size()) >= gopts.max_new_tokens);
            const std::string final_status = hit_limit ? "incomplete" : "completed";
            const size_t reasoning_toks = estimate_reasoning_tokens(tokenizer_, reasoning_text, gres.tokens.size());

            JsonValue output_arr = stream ? std::move(streamed_output_arr) : JsonValue::make_array();
            std::vector<ConversationItem> out_conv_items;

            if (!reasoning_text.empty()) {
                ConversationItem ci;
                ci.id = make_id("rs_qwen4_", req_id * 100);
                ci.type = "reasoning";
                ci.role = "assistant";
                ci.reasoning = reasoning_text;
                out_conv_items.push_back(ci);
                if (!stream) output_arr.push_back(serialize_conversation_item(ci));
            }
            if (!content_text.empty() || tool_calls.empty()) {
                ConversationItem ci;
                ci.id = make_id("msg_qwen4_", req_id * 100 + 1);
                ci.type = "message";
                ci.role = "assistant";
                ci.content = content_text;
                out_conv_items.push_back(ci);
                if (!stream) {
                    JsonValue msg_item = JsonValue::make_object();
                    msg_item.set("id", ci.id);
                    msg_item.set("type", "message");
                    msg_item.set("status", "completed");
                    msg_item.set("role", "assistant");
                    JsonValue part = JsonValue::make_object();
                    part.set("type", "output_text");
                    part.set("text", content_text);
                    part.set("annotations", JsonValue::make_array());
                    JsonValue cnt = JsonValue::make_array();
                    cnt.push_back(std::move(part));
                    msg_item.set("content", std::move(cnt));
                    output_arr.push_back(std::move(msg_item));
                }
            }
            for (size_t idx = 0; idx < tool_calls.size(); ++idx) {
                const auto& tc = tool_calls[idx];
                ConversationItem ci;
                ci.id = make_id("fc_qwen4_", req_id * 100 + 2 + idx);
                ci.type = "function_call";
                ci.role = "assistant";
                ci.call_id = tc.id;
                ci.name = tc.name;
                ci.arguments_json = tc.arguments_json;
                out_conv_items.push_back(ci);
                if (!stream) output_arr.push_back(serialize_conversation_item(ci));
            }

            JsonValue resp_obj = build_response_envelope(
                final_status, output_arr, content_text, &gres, reasoning_toks);

            if (store) {
                StoredResponse sr;
                sr.id = resp_id;
                sr.model = model_id;
                sr.status = final_status;
                sr.previous_response_id = prev_resp_id;
                sr.conversation_id = conv_id;
                sr.instructions = instructions;
                sr.input_items = input_items;
                sr.output_items = out_conv_items;
                sr.response_json = resp_obj;
                sr.created_at = created_ts;
                (void)conv_store_.save_response(std::move(sr));
            }
            if (!conv_id.empty()) {
                std::vector<ConversationItem> to_append = input_items;
                to_append.insert(to_append.end(), out_conv_items.begin(), out_conv_items.end());
                if (!to_append.empty()) {
                    (void)conv_store_.add_items(conv_id, std::move(to_append));
                }
            }

            if (stream) {
                if (!stream_ok) break;
                JsonValue ev = JsonValue::make_object();
                ev.set("response", std::move(resp_obj));
                emit_resp_sse(hit_limit ? "response.incomplete" : "response.completed", std::move(ev));
                if (!stream_ok || !send_http_chunk_end(cli)) break;
            } else {
                if (!send_http_response(cli, 200, "OK", "application/json",
                                        dump_json(resp_obj), req.keep_alive)) {
                    break;
                }
            }
        } else if (req.method == "GET" &&
                   path.rfind("/v1/responses/", 0) == 0 &&
                   path.size() > 14) {
            const std::string rest = path.substr(14);
            const std::string suffix = "/input_items";
            if (rest.size() > suffix.size() &&
                rest.compare(rest.size() - suffix.size(), suffix.size(), suffix) == 0) {
                const std::string resp_id = url_decode(rest.substr(0, rest.size() - suffix.size()));
                std::vector<ConversationItem> items;
                std::string rerr;
                if (!conv_store_.get_response_input_items(resp_id, items, &rerr)) {
                    if (!send_openai_error(cli, 404, "Not Found", rerr,
                                           "invalid_request_error", "not_found", req.keep_alive)) {
                        break;
                    }
                } else {
                    JsonValue arr = JsonValue::make_array();
                    for (const auto& it : items) arr.push_back(serialize_conversation_item(it));
                    JsonValue out = JsonValue::make_object();
                    out.set("object", "list");
                    out.set("data", std::move(arr));
                    out.set("first_id", items.empty() ? JsonValue(nullptr) : JsonValue(items.front().id));
                    out.set("last_id", items.empty() ? JsonValue(nullptr) : JsonValue(items.back().id));
                    out.set("has_more", false);
                    if (!send_http_response(cli, 200, "OK", "application/json",
                                            dump_json(out), req.keep_alive)) {
                        break;
                    }
                }
            } else if (rest.find('/') == std::string::npos) {
                const std::string resp_id = url_decode(rest);
                auto sr = conv_store_.get_response(resp_id);
                if (!sr.has_value()) {
                    if (!send_openai_error(cli, 404, "Not Found",
                                           "Response not found: " + resp_id,
                                           "invalid_request_error", "not_found", req.keep_alive)) {
                        break;
                    }
                } else {
                    if (!send_http_response(cli, 200, "OK", "application/json",
                                            dump_json(sr->response_json), req.keep_alive)) {
                        break;
                    }
                }
            } else {
                if (!send_openai_error(cli, 404, "Not Found", "Unknown endpoint: " + path,
                                       "invalid_request_error", "not_found", req.keep_alive)) {
                    break;
                }
            }
        } else if (req.method == "DELETE" &&
                   path.rfind("/v1/responses/", 0) == 0 &&
                   path.size() > 14 &&
                   path.find('/', 14) == std::string::npos) {
            const std::string resp_id = url_decode(path.substr(14));
            if (!conv_store_.delete_response(resp_id)) {
                if (!send_openai_error(cli, 404, "Not Found",
                                       "Response not found: " + resp_id,
                                       "invalid_request_error", "not_found", req.keep_alive)) {
                    break;
                }
            } else {
                JsonValue out = JsonValue::make_object();
                out.set("id", resp_id);
                out.set("object", "response.deleted");
                out.set("deleted", true);
                if (!send_http_response(cli, 200, "OK", "application/json",
                                        dump_json(out), req.keep_alive)) {
                    break;
                }
            }
        }

        // --------------------------------------------------------------------
        // OpenAI Conversations API (/v1/conversations*)
        // --------------------------------------------------------------------
        else if (path == "/v1/conversations") {
            if (req.method == "POST") {
                JsonValue body = JsonValue::make_object();
                if (!req.body.empty()) {
                    std::string jerr;
                    if (!parse_json(req.body, body, &jerr) || !body.is_object()) {
                        if (!send_openai_error(cli, 400, "Bad Request",
                                               "Invalid JSON request body: " + jerr,
                                               "invalid_request_error", "invalid_json", req.keep_alive)) {
                            break;
                        }
                        if (!req.keep_alive) break;
                        continue;
                    }
                }
                JsonValue meta = JsonValue::make_object();
                if (const JsonValue* mv = body.find("metadata"); mv && mv->is_object()) {
                    meta = *mv;
                }
                std::vector<ConversationItem> init_items;
                std::string ierr;
                if (const JsonValue* iv = body.find("items"); iv && iv->is_array()) {
                    for (const auto& elem : iv->as_array()) {
                        ConversationItem ci;
                        if (!parse_json_to_conversation_item(elem, conv_store_, "", "", ci, ierr)) {
                            break;
                        }
                        init_items.push_back(std::move(ci));
                    }
                }
                if (!ierr.empty()) {
                    if (!send_openai_error(cli, 400, "Bad Request", ierr,
                                           "invalid_request_error", "invalid_item", req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                Conversation conv = conv_store_.create_conversation(std::move(meta), std::move(init_items));
                if (!send_http_response(cli, 200, "OK", "application/json",
                                        dump_json(serialize_conversation(conv)), req.keep_alive)) {
                    break;
                }
            } else if (req.method == "GET") {
                size_t limit = 100;
                if (auto it = query.find("limit"); it != query.end() && !it->second.empty()) {
                    limit = static_cast<size_t>(std::max<long long>(1, std::atoll(it->second.c_str())));
                }
                std::string order = "desc";
                if (auto it = query.find("order"); it != query.end() && !it->second.empty()) {
                    order = it->second;
                }
                std::string after = query.count("after") ? query.at("after") : "";
                std::string before = query.count("before") ? query.at("before") : "";
                auto listed = conv_store_.list_conversations(limit, order, after, before);
                JsonValue data = JsonValue::make_array();
                for (const auto& c : listed.conversations) {
                    data.push_back(serialize_conversation(c));
                }
                JsonValue out = JsonValue::make_object();
                out.set("object", "list");
                out.set("data", std::move(data));
                out.set("first_id", listed.first_id.empty() ? JsonValue(nullptr) : JsonValue(listed.first_id));
                out.set("last_id", listed.last_id.empty() ? JsonValue(nullptr) : JsonValue(listed.last_id));
                out.set("has_more", listed.has_more);
                if (!send_http_response(cli, 200, "OK", "application/json",
                                        dump_json(out), req.keep_alive)) {
                    break;
                }
            } else {
                if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                       "invalid_request_error", "method_not_allowed", req.keep_alive)) {
                    break;
                }
            }
        } else if (path.rfind("/v1/conversations/", 0) == 0 && path.size() > 18) {
            const std::string rest = path.substr(18);
            const size_t slash1 = rest.find('/');

            if (slash1 == std::string::npos) {
                const std::string conv_id = url_decode(rest);
                if (req.method == "GET") {
                    auto conv = conv_store_.get_conversation(conv_id);
                    if (!conv.has_value()) {
                        if (!send_openai_error(cli, 404, "Not Found",
                                               "Conversation not found: " + conv_id,
                                               "invalid_request_error", "not_found", req.keep_alive)) {
                            break;
                        }
                    } else if (!send_http_response(cli, 200, "OK", "application/json",
                                                   dump_json(serialize_conversation(*conv)),
                                                   req.keep_alive)) {
                        break;
                    }
                } else if (req.method == "POST" || req.method == "PATCH") {
                    JsonValue body = JsonValue::make_object();
                    if (!req.body.empty()) {
                        std::string jerr;
                        if (!parse_json(req.body, body, &jerr) || !body.is_object()) {
                            if (!send_openai_error(cli, 400, "Bad Request",
                                                   "Invalid JSON body: " + jerr,
                                                   "invalid_request_error", "invalid_json",
                                                   req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }
                    }
                    const JsonValue* mp = body.find("metadata");
                    JsonValue patch = (mp && mp->is_object()) ? *mp : JsonValue::make_object();
                    auto upd = conv_store_.update_conversation_metadata(conv_id, patch, false);
                    if (!upd.has_value()) {
                        if (!send_openai_error(cli, 404, "Not Found",
                                               "Conversation not found: " + conv_id,
                                               "invalid_request_error", "not_found", req.keep_alive)) {
                            break;
                        }
                    } else if (!send_http_response(cli, 200, "OK", "application/json",
                                                   dump_json(serialize_conversation(*upd)),
                                                   req.keep_alive)) {
                        break;
                    }
                } else if (req.method == "DELETE") {
                    if (!conv_store_.delete_conversation(conv_id)) {
                        if (!send_openai_error(cli, 404, "Not Found",
                                               "Conversation not found: " + conv_id,
                                               "invalid_request_error", "not_found", req.keep_alive)) {
                            break;
                        }
                    } else {
                        JsonValue out = JsonValue::make_object();
                        out.set("id", conv_id);
                        out.set("object", "conversation.deleted");
                        out.set("deleted", true);
                        if (!send_http_response(cli, 200, "OK", "application/json",
                                                dump_json(out), req.keep_alive)) {
                            break;
                        }
                    }
                } else {
                    if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                           "invalid_request_error", "method_not_allowed", req.keep_alive)) {
                        break;
                    }
                }
            } else {
                const std::string conv_id = url_decode(rest.substr(0, slash1));
                const std::string sub = rest.substr(slash1);

                if (sub == "/compact" && req.method == "POST") {
                    auto conv = conv_store_.get_conversation(conv_id);
                    if (!conv.has_value()) {
                        if (!send_openai_error(cli, 404, "Not Found",
                                               "Conversation not found: " + conv_id,
                                               "invalid_request_error", "not_found", req.keep_alive)) {
                            break;
                        }
                        if (!req.keep_alive) break;
                        continue;
                    }
                    JsonValue body = JsonValue::make_object();
                    if (!req.body.empty()) {
                        std::string jerr;
                        if (!parse_json(req.body, body, &jerr) || !body.is_object()) {
                            if (!send_openai_error(cli, 400, "Bad Request",
                                                   "Invalid JSON body: " + jerr,
                                                   "invalid_request_error", "invalid_json",
                                                   req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }
                    }
                    const std::string req_model = get_string(body, "model");
                    std::string model_id;
                    bool model_not_found = false;
                    const ModelSpec* target_model = resolve_request_model(req_model, model_id, model_not_found);
                    if (model_not_found || !target_model) {
                        if (!send_openai_error(cli, 404, "Not Found",
                                               "The model '" + req_model + "' does not exist",
                                               "invalid_request_error", "model_not_found", req.keep_alive)) {
                            break;
                        }
                        if (!req.keep_alive) break;
                        continue;
                    }
                    const std::string instructions = get_string(body, "instructions");
                    const size_t items_before = conv->items.size();
                    size_t in_tok = 0, out_tok = 0;
                    std::string switch_err;
                    const std::string summary = run_summarization(
                        engine_, tokenizer_, engine_mu_, cfg_, effective_max_context_tokens(),
                        conv->items, instructions, in_tok, out_tok,
                        [&](std::string& err) { return ensure_model_loaded_locked(*target_model, err); },
                        &switch_err);
                    if (!switch_err.empty()) {
                        if (!send_openai_error(cli, 500, "Internal Server Error", switch_err,
                                               "server_error", "model_switch_failed", req.keep_alive)) {
                            break;
                        }
                        if (!req.keep_alive) break;
                        continue;
                    }

                    ConversationItem compacted;
                    compacted.type = "compaction";
                    compacted.role = "assistant";
                    compacted.content = summary;

                    std::string rerr;
                    std::vector<ConversationItem> new_items = {std::move(compacted)};
                    if (!conv_store_.replace_items(conv_id, std::move(new_items), &rerr)) {
                        if (!send_openai_error(cli, 404, "Not Found", rerr,
                                               "invalid_request_error", "not_found", req.keep_alive)) {
                            break;
                        }
                        if (!req.keep_alive) break;
                        continue;
                    }

                    auto updated_conv = conv_store_.get_conversation(conv_id);
                    JsonValue data = JsonValue::make_array();
                    if (updated_conv.has_value()) {
                        for (const auto& it : updated_conv->items) {
                            data.push_back(serialize_conversation_item(it));
                        }
                    }
                    JsonValue usage = JsonValue::make_object();
                    usage.set("input_tokens", static_cast<int64_t>(in_tok));
                    usage.set("output_tokens", static_cast<int64_t>(out_tok));
                    usage.set("total_tokens", static_cast<int64_t>(in_tok + out_tok));

                    JsonValue out = JsonValue::make_object();
                    out.set("id", conv_id);
                    out.set("object", "conversation.compaction");
                    out.set("created_at", static_cast<int64_t>(std::time(nullptr)));
                    out.set("items_before", static_cast<int64_t>(items_before));
                    out.set("items_after", static_cast<int64_t>(data.size()));
                    out.set("data", std::move(data));
                    out.set("usage", std::move(usage));
                    if (!send_http_response(cli, 200, "OK", "application/json",
                                            dump_json(out), req.keep_alive)) {
                        break;
                    }
                } else if (sub == "/items") {
                    if (req.method == "GET") {
                        ListItemsOptions opts;
                        if (auto it = query.find("limit"); it != query.end() && !it->second.empty()) {
                            opts.limit = static_cast<size_t>(std::max<long long>(
                                1, std::atoll(it->second.c_str())));
                        }
                        if (auto it = query.find("order"); it != query.end() && !it->second.empty()) {
                            opts.order = it->second;
                        }
                        if (auto it = query.find("after"); it != query.end()) opts.after = it->second;
                        if (auto it = query.find("before"); it != query.end()) opts.before = it->second;

                        ListItemsResult res;
                        std::string lerr;
                        if (!conv_store_.list_items(conv_id, opts, res, &lerr)) {
                            if (!send_openai_error(cli, 404, "Not Found", lerr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) {
                                break;
                            }
                        } else {
                            JsonValue data = JsonValue::make_array();
                            for (const auto& it : res.items) {
                                data.push_back(serialize_conversation_item(it));
                            }
                            JsonValue out = JsonValue::make_object();
                            out.set("object", "list");
                            out.set("data", std::move(data));
                            out.set("first_id", res.first_id.empty() ? JsonValue(nullptr) : JsonValue(res.first_id));
                            out.set("last_id", res.last_id.empty() ? JsonValue(nullptr) : JsonValue(res.last_id));
                            out.set("has_more", res.has_more);
                            if (!send_http_response(cli, 200, "OK", "application/json",
                                                    dump_json(out), req.keep_alive)) {
                                break;
                            }
                        }
                    } else if (req.method == "POST") {
                        JsonValue body = JsonValue::make_object();
                        std::string jerr;
                        if (req.body.empty() || !parse_json(req.body, body, &jerr) || !body.is_object()) {
                            if (!send_openai_error(cli, 400, "Bad Request",
                                                   "Invalid JSON body: " + jerr,
                                                   "invalid_request_error", "invalid_json",
                                                   req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }
                        const JsonValue* iv = body.find("items");
                        if (!iv || !iv->is_array()) {
                            if (!send_openai_error(cli, 400, "Bad Request",
                                                   "'items' array is required",
                                                   "invalid_request_error", "invalid_request",
                                                   req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }
                        std::vector<ConversationItem> items;
                        std::string ierr;
                        for (const auto& elem : iv->as_array()) {
                            ConversationItem ci;
                            if (!parse_json_to_conversation_item(elem, conv_store_, conv_id,
                                                                 "", ci, ierr)) {
                                break;
                            }
                            items.push_back(std::move(ci));
                        }
                        if (!ierr.empty()) {
                            if (!send_openai_error(cli, 400, "Bad Request", ierr,
                                                   "invalid_request_error", "invalid_item",
                                                   req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }

                        AddItemsOptions aopts;
                        if (const JsonValue* idxv = body.find("index")) {
                            if (!idxv->is_int() || idxv->as_int() < 0) {
                                if (!send_openai_error(cli, 400, "Bad Request",
                                                       "index must be a non-negative integer",
                                                       "invalid_request_error", "invalid_index",
                                                       req.keep_alive)) {
                                    break;
                                }
                                if (!req.keep_alive) break;
                                continue;
                            }
                            aopts.index = static_cast<size_t>(idxv->as_int());
                        }
                        aopts.after_item_id = get_string(body, "after_item_id");
                        if (aopts.after_item_id.empty()) {
                            if (auto it = query.find("after"); it != query.end()) {
                                aopts.after_item_id = it->second;
                            }
                        }
                        aopts.before_item_id = get_string(body, "before_item_id");

                        std::vector<ConversationItem> added;
                        std::string aerr;
                        if (!conv_store_.add_items(conv_id, std::move(items), aopts, &added, &aerr)) {
                            const int st = (aerr.find("conversation not found") != std::string::npos) ? 404 : 400;
                            if (!send_openai_error(cli, st, st == 404 ? "Not Found" : "Bad Request", aerr,
                                                   "invalid_request_error",
                                                   st == 404 ? "not_found" : "invalid_request",
                                                   req.keep_alive)) {
                                break;
                            }
                        } else {
                            JsonValue data = JsonValue::make_array();
                            for (const auto& it : added) data.push_back(serialize_conversation_item(it));
                            JsonValue out = JsonValue::make_object();
                            out.set("object", "list");
                            out.set("data", std::move(data));
                            out.set("first_id", added.empty() ? JsonValue(nullptr) : JsonValue(added.front().id));
                            out.set("last_id", added.empty() ? JsonValue(nullptr) : JsonValue(added.back().id));
                            out.set("has_more", false);
                            if (!send_http_response(cli, 200, "OK", "application/json",
                                                    dump_json(out), req.keep_alive)) {
                                break;
                            }
                        }
                    } else {
                        if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                               "invalid_request_error", "method_not_allowed", req.keep_alive)) {
                            break;
                        }
                    }
                } else if (sub.rfind("/items/", 0) == 0 && sub.size() > 7 &&
                           sub.find('/', 7) == std::string::npos) {
                    const std::string item_id = url_decode(sub.substr(7));
                    if (req.method == "GET") {
                        auto item = conv_store_.get_item(conv_id, item_id);
                        if (!item.has_value()) {
                            if (!send_openai_error(cli, 404, "Not Found",
                                                   "Item not found: " + item_id,
                                                   "invalid_request_error", "not_found", req.keep_alive)) {
                                break;
                            }
                        } else if (!send_http_response(cli, 200, "OK", "application/json",
                                                       dump_json(serialize_conversation_item(*item)),
                                                       req.keep_alive)) {
                            break;
                        }
                    } else if (req.method == "PATCH") {
                        JsonValue body = JsonValue::make_object();
                        std::string jerr;
                        if (req.body.empty() || !parse_json(req.body, body, &jerr) || !body.is_object()) {
                            if (!send_openai_error(cli, 400, "Bad Request",
                                                   "Invalid JSON body: " + jerr,
                                                   "invalid_request_error", "invalid_json",
                                                   req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }
                        auto existing = conv_store_.get_item(conv_id, item_id);
                        if (!existing.has_value()) {
                            if (!send_openai_error(cli, 404, "Not Found",
                                                   "Conversation or item not found",
                                                   "invalid_request_error", "not_found", req.keep_alive)) {
                                break;
                            }
                            if (!req.keep_alive) break;
                            continue;
                        }
                        ItemPatch patch;
                        JsonValue new_raw = existing->raw_item.is_object()
                                                ? existing->raw_item
                                                : JsonValue::make_object();
                        if (const JsonValue* v = body.find("type"); v && v->is_string()) {
                            patch.type = v->as_string();
                            new_raw.set("type", *v);
                        }
                        if (const JsonValue* v = body.find("role"); v && v->is_string()) {
                            patch.role = v->as_string();
                            new_raw.set("role", *v);
                        }
                        if (const JsonValue* v = body.find("content")) {
                            patch.content = extract_text_from_openai_json_field(*v);
                            new_raw.set("content", *v);
                        }
                        if (const JsonValue* v = body.find("reasoning"); v && v->is_string()) {
                            patch.reasoning = v->as_string();
                            new_raw.set("reasoning", *v);
                        }
                        if (const JsonValue* v = body.find("name"); v && v->is_string()) {
                            patch.name = v->as_string();
                            new_raw.set("name", *v);
                        }
                        if (const JsonValue* v = body.find("call_id"); v && v->is_string()) {
                            patch.call_id = v->as_string();
                            new_raw.set("call_id", *v);
                        }
                        if (const JsonValue* v = body.find("arguments")) {
                            std::string aj = v->is_string() ? v->as_string() : dump_json(*v);
                            patch.arguments_json = aj;
                            new_raw.set("arguments", aj);
                        }
                        if (const JsonValue* v = body.find("metadata"); v && v->is_object()) {
                            patch.metadata = *v;
                        }
                        patch.raw_item = std::move(new_raw);

                        ConversationItem updated;
                        std::string uerr;
                        if (!conv_store_.update_item(conv_id, item_id, patch, &updated, &uerr)) {
                            if (!send_openai_error(cli, 404, "Not Found", uerr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) {
                                break;
                            }
                        } else if (!send_http_response(cli, 200, "OK", "application/json",
                                                       dump_json(serialize_conversation_item(updated)),
                                                       req.keep_alive)) {
                            break;
                        }
                    } else if (req.method == "DELETE") {
                        std::string derr;
                        if (!conv_store_.delete_item(conv_id, item_id, &derr)) {
                            if (!send_openai_error(cli, 404, "Not Found", derr,
                                                   "invalid_request_error", "not_found", req.keep_alive)) {
                                break;
                            }
                        } else {
                            JsonValue out = JsonValue::make_object();
                            out.set("id", item_id);
                            out.set("object", "conversation.item.deleted");
                            out.set("deleted", true);
                            if (!send_http_response(cli, 200, "OK", "application/json",
                                                    dump_json(out), req.keep_alive)) {
                                break;
                            }
                        }
                    } else {
                        if (!send_openai_error(cli, 405, "Method Not Allowed", "Method not allowed",
                                               "invalid_request_error", "method_not_allowed",
                                               req.keep_alive)) {
                            break;
                        }
                    }
                } else {
                    if (!send_openai_error(cli, 404, "Not Found", "Unknown endpoint: " + path,
                                           "invalid_request_error", "not_found", req.keep_alive)) {
                        break;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Anthropic Messages API (/v1/messages & /v1/messages/count_tokens)
        // --------------------------------------------------------------------
        else if (req.method == "POST" &&
                 (path == "/v1/messages" || path == "/v1/messages/count_tokens")) {
            const bool is_count_tokens = (path == "/v1/messages/count_tokens");
            JsonValue body = JsonValue::make_object();
            if (!req.body.empty()) {
                std::string jerr;
                if (!parse_json(req.body, body, &jerr) || !body.is_object()) {
                    if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error",
                                              "Invalid JSON request body: " + jerr, req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
            }

            const std::string req_model = get_string(body, "model");
            std::string model_id;
            bool model_not_found = false;
            const ModelSpec* target_model = resolve_request_model(req_model, model_id, model_not_found);
            if (model_not_found || !target_model) {
                if (!send_anthropic_error(cli, 404, "Not Found", "not_found_error",
                                          "The model '" + req_model + "' does not exist", req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }
            const bool req_vision_enabled = cfg_.vision_enabled && target_model->vision_enabled;
            int max_tokens = std::min(8192, effective_max_output_tokens());
            bool has_explicit_max = false;
            if (const JsonValue* mv = body.find("max_tokens"); mv && mv->is_int()) {
                max_tokens = static_cast<int>(std::clamp<int64_t>(
                    mv->as_int(), 1, static_cast<int64_t>(effective_max_output_tokens())));
                has_explicit_max = true;
            }
            const bool stream = get_bool(body, "stream", false);

            std::vector<std::string> stop_seqs;
            parse_stop_sequences(body.find("stop_sequences"), stop_seqs);

            std::string raw_effort;
            int enable_thinking_tri = -1;
            bool has_thinking_config = false;
            parse_thinking_controls(body, raw_effort, enable_thinking_tri, has_thinking_config);
            const std::string def_effort = resolve_default_effort(cfg_);
            const std::string norm_effort = has_thinking_config
                ? normalize_thinking_effort(raw_effort, enable_thinking_tri)
                : def_effort;
            const std::string final_effort = norm_effort.empty() ? def_effort : norm_effort;

            const uint64_t req_seed =
                static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                (req_seq_.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL);
            SamplingParams sampling = default_sampling_for_mode(final_effort != "off", req_seed);
            parse_sampling_fields(body, sampling);

            std::vector<ToolDefinition> tools;
            if (const JsonValue* tv = body.find("tools"); tv && tv->is_array()) {
                for (const auto& titem : tv->as_array()) {
                    ToolDefinition td;
                    if (parse_anthropic_tool(titem, td)) tools.push_back(std::move(td));
                }
            }
            std::string tool_choice_mode;
            apply_tool_choice(body.find("tool_choice"), tools, tool_choice_mode);

            std::vector<PendingImage> pending_images;
            std::vector<ChatMessage> messages;
            std::string parse_err;

            if (const JsonValue* sys = body.find("system")) {
                if (sys->is_string() && !sys->as_string().empty()) {
                    messages.emplace_back("system", sys->as_string());
                } else if (sys->is_array()) {
                    std::string sys_txt;
                    for (const auto& blk : sys->as_array()) {
                        if (blk.is_object() && get_string(blk, "type") == "text") {
                            if (!sys_txt.empty()) sys_txt += "\n";
                            sys_txt += get_string(blk, "text");
                        }
                    }
                    if (!sys_txt.empty()) messages.emplace_back("system", sys_txt);
                }
            }

            if (const JsonValue* mv = body.find("messages"); mv && mv->is_array()) {
                for (const auto& mobj : mv->as_array()) {
                    if (!mobj.is_object()) continue;
                    const std::string role = get_string(mobj, "role");
                    if (role.empty()) continue;

                    const JsonValue* cv = mobj.find("content");
                    if (!cv || cv->is_null()) continue;
                    if (cv->is_string()) {
                        messages.emplace_back(role, cv->as_string());
                        continue;
                    }
                    if (!cv->is_array()) {
                        parse_err = "Anthropic message content must be a string or array";
                        break;
                    }

                    if (role == "assistant") {
                        ChatMessage am("assistant", "");
                        for (const auto& blk : cv->as_array()) {
                            if (!blk.is_object()) continue;
                            const std::string btype = get_string(blk, "type");
                            if (btype == "text") {
                                am.content += get_string(blk, "text");
                            } else if (btype == "thinking") {
                                if (!am.reasoning.empty()) am.reasoning += "\n";
                                am.reasoning += get_string(blk, "thinking");
                            } else if (btype == "redacted_thinking") {
                                // Preserved silently without failing
                            } else if (btype == "tool_use") {
                                ToolCallRecord tc;
                                tc.id = get_string(blk, "id");
                                tc.name = get_string(blk, "name");
                                if (const JsonValue* inv = blk.find("input")) {
                                    tc.arguments_json = inv->is_string() ? inv->as_string() : dump_json(*inv);
                                } else {
                                    tc.arguments_json = "{}";
                                }
                                if (!tc.name.empty()) am.tool_calls.push_back(std::move(tc));
                            } else if (btype == "compaction") {
                                const std::string cmp_txt = get_string(blk, "content");
                                if (!cmp_txt.empty()) am.content += cmp_txt;
                            }
                        }
                        messages.push_back(std::move(am));
                    } else {
                        // user (or system/developer): split tool_result blocks into tool ChatMessages
                        std::vector<ContentPart> user_parts;
                        std::string user_text;
                        for (const auto& blk : cv->as_array()) {
                            if (!blk.is_object()) continue;
                            const std::string btype = get_string(blk, "type");
                            if (btype == "tool_result") {
                                ChatMessage tm;
                                tm.role = "tool";
                                tm.tool_call_id = get_string(blk, "tool_use_id");
                                if (const JsonValue* trc = blk.find("content")) {
                                    if (trc->is_string()) {
                                        tm.content = trc->as_string();
                                    } else if (trc->is_array()) {
                                        for (const auto& sub : trc->as_array()) {
                                            if (!sub.is_object()) continue;
                                            const std::string st = get_string(sub, "type");
                                            if (st == "text") {
                                                std::string s = get_string(sub, "text");
                                                tm.content += s;
                                                if (!s.empty()) {
                                                    tm.parts.push_back(ContentPart{ContentPart::Type::Text, s, 0, 0});
                                                }
                                            } else if (st == "image") {
                                                if (const JsonValue* src = sub.find("source"); src && src->is_object()) {
                                                    const std::string srct = get_string(*src, "type");
                                                    if (srct == "base64") {
                                                        if (!decode_and_queue_raw_base64_image(
                                                                get_string(*src, "data"), req_vision_enabled,
                                                                tm.parts, pending_images, parse_err)) {
                                                            break;
                                                        }
                                                    } else if (srct == "url") {
                                                        if (!decode_and_queue_image_uri(
                                                                get_string(*src, "url"), req_vision_enabled,
                                                                tm.parts, pending_images, parse_err)) {
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        bool has_img = false;
                                        for (const auto& pt : tm.parts) {
                                            if (pt.type == ContentPart::Type::Image) has_img = true;
                                        }
                                        if (!has_img) tm.parts.clear();
                                    }
                                }
                                if (!parse_err.empty()) break;
                                messages.push_back(std::move(tm));
                            } else if (btype == "text") {
                                std::string s = get_string(blk, "text");
                                user_text += s;
                                if (!s.empty()) {
                                    user_parts.push_back(ContentPart{ContentPart::Type::Text, s, 0, 0});
                                }
                            } else if (btype == "image") {
                                if (const JsonValue* src = blk.find("source"); src && src->is_object()) {
                                    const std::string srct = get_string(*src, "type");
                                    if (srct == "base64") {
                                        if (!decode_and_queue_raw_base64_image(
                                                get_string(*src, "data"), req_vision_enabled,
                                                user_parts, pending_images, parse_err)) {
                                            break;
                                        }
                                    } else if (srct == "url") {
                                        if (!decode_and_queue_image_uri(
                                                get_string(*src, "url"), req_vision_enabled,
                                                user_parts, pending_images, parse_err)) {
                                            break;
                                        }
                                    } else {
                                        parse_err = "Unsupported image source type: " + srct;
                                        break;
                                    }
                                } else {
                                    parse_err = "Image block missing source object";
                                    break;
                                }
                            } else if (btype == "compaction") {
                                std::string s = get_string(blk, "content");
                                if (!s.empty()) {
                                    user_text += s;
                                    user_parts.push_back(ContentPart{ContentPart::Type::Text, s, 0, 0});
                                }
                            }
                        }
                        if (!parse_err.empty()) break;
                        if (!user_parts.empty() || !user_text.empty()) {
                            ChatMessage um;
                            um.role = role;
                            um.content = std::move(user_text);
                            bool has_img = false;
                            for (const auto& pt : user_parts) {
                                if (pt.type == ContentPart::Type::Image) has_img = true;
                            }
                            if (has_img) um.parts = std::move(user_parts);
                            messages.push_back(std::move(um));
                        }
                    }
                    if (!parse_err.empty()) break;
                }
            }

            if (!parse_err.empty()) {
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error",
                                          parse_err, req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            if (messages.empty()) {
                messages.emplace_back("user", "Hello!");
            }

            std::vector<int32_t> prompt_ids;
            std::vector<size_t> boundaries;
            std::vector<ImageSpan> image_spans;
            try {
                encode_prompt_unified(tokenizer_, messages, tools, final_effort,
                                      /*use_qwen4_tpl=*/true, /*preserve_thinking=*/true,
                                      /*add_generation_prompt=*/true,
                                      prompt_ids, boundaries, image_spans);
            } catch (const std::exception& ex) {
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error",
                                          ex.what(), req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            if (is_count_tokens) {
                JsonValue res = JsonValue::make_object();
                res.set("input_tokens", static_cast<int64_t>(prompt_ids.size()));
                if (!send_http_response(cli, 200, "OK", "application/json",
                                        dump_json(res), req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            const int max_ctx = effective_max_context_tokens();
            if (static_cast<int>(prompt_ids.size()) + 5 > max_ctx) {
                const std::string msg = "prompt is too long: " + std::to_string(prompt_ids.size()) +
                                        " tokens > " + std::to_string(max_ctx) + " maximum";
                if (!send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error",
                                          msg, req.keep_alive)) {
                    break;
                }
                if (!req.keep_alive) break;
                continue;
            }

            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string msg_id = make_id("msg_qwen4_", req_id);

            // Handle Anthropic native compaction ({type:"summarize"})
            const JsonValue* cmp_req = body.find("compaction");
            if (cmp_req && cmp_req->is_object() &&
                (get_string(*cmp_req, "type") == "summarize" || get_string(*cmp_req, "type").empty())) {
                const std::string cmp_inst = get_string(*cmp_req, "instructions");
                std::vector<ConversationItem> cmp_items;
                for (const auto& m : messages) {
                    ConversationItem ci;
                    ci.role = m.role;
                    ci.content = m.content;
                    ci.type = (m.role == "tool") ? "function_call_output" : "message";
                    cmp_items.push_back(std::move(ci));
                }
                size_t in_tok = 0, out_tok = 0;
                std::string switch_err;
                const std::string summary = run_summarization(
                    engine_, tokenizer_, engine_mu_, cfg_, max_ctx,
                    cmp_items, cmp_inst, in_tok, out_tok,
                    [&](std::string& err) { return ensure_model_loaded_locked(*target_model, err); },
                    &switch_err);
                if (!switch_err.empty()) {
                    if (!send_anthropic_error(cli, 500, "Internal Server Error", "api_error",
                                              switch_err, req.keep_alive)) {
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                const std::string cmp_sig = make_thinking_signature(summary, req_id);

                JsonValue cmp_blk = JsonValue::make_object();
                cmp_blk.set("type", "compaction");
                cmp_blk.set("content", summary);
                cmp_blk.set("signature", cmp_sig);
                cmp_blk.set("encrypted_content", summary);

                JsonValue usage = JsonValue::make_object();
                usage.set("input_tokens", static_cast<int64_t>(in_tok));
                usage.set("cache_creation_input_tokens", 0);
                usage.set("cache_read_input_tokens", 0);
                usage.set("output_tokens", static_cast<int64_t>(out_tok));

                if (stream) {
                    if (!send_sse_headers(cli, req.keep_alive)) break;
                    bool sok = true;
                    auto send_ant = [&](const char* etype, JsonValue p) {
                        if (!sok) return;
                        p.set("type", etype);
                        sok = send_http_chunk(cli, std::string("event: ") + etype + "\ndata: " + dump_json(p) + "\n\n");
                    };
                    JsonValue start_msg = JsonValue::make_object();
                    start_msg.set("id", msg_id);
                    start_msg.set("type", "message");
                    start_msg.set("role", "assistant");
                    start_msg.set("model", model_id);
                    start_msg.set("content", JsonValue::make_array());
                    start_msg.set("stop_reason", nullptr);
                    start_msg.set("stop_sequence", nullptr);
                    JsonValue start_usage = JsonValue::make_object();
                    start_usage.set("input_tokens", static_cast<int64_t>(in_tok));
                    start_usage.set("cache_creation_input_tokens", 0);
                    start_usage.set("cache_read_input_tokens", 0);
                    start_usage.set("output_tokens", 0);
                    start_msg.set("usage", std::move(start_usage));
                    {
                        JsonValue ev = JsonValue::make_object();
                        ev.set("message", std::move(start_msg));
                        send_ant("message_start", std::move(ev));
                    }
                    {
                        JsonValue ev = JsonValue::make_object();
                        ev.set("index", 0);
                        ev.set("content_block", cmp_blk);
                        send_ant("content_block_start", std::move(ev));
                    }
                    {
                        JsonValue ev = JsonValue::make_object();
                        ev.set("index", 0);
                        send_ant("content_block_stop", std::move(ev));
                    }
                    {
                        JsonValue d = JsonValue::make_object();
                        d.set("stop_reason", "compaction");
                        d.set("stop_sequence", nullptr);
                        JsonValue ev = JsonValue::make_object();
                        ev.set("delta", std::move(d));
                        ev.set("usage", usage);
                        send_ant("message_delta", std::move(ev));
                    }
                    send_ant("message_stop", JsonValue::make_object());
                    if (!sok || !send_http_chunk_end(cli)) break;
                } else {
                    JsonValue content_arr = JsonValue::make_array();
                    content_arr.push_back(std::move(cmp_blk));
                    JsonValue resp = JsonValue::make_object();
                    resp.set("id", msg_id);
                    resp.set("type", "message");
                    resp.set("role", "assistant");
                    resp.set("model", model_id);
                    resp.set("content", std::move(content_arr));
                    resp.set("stop_reason", "compaction");
                    resp.set("stop_sequence", nullptr);
                    resp.set("usage", std::move(usage));
                    if (!send_http_response(cli, 200, "OK", "application/json",
                                            dump_json(resp), req.keep_alive)) {
                        break;
                    }
                }
                if (!req.keep_alive) break;
                continue;
            }

            const int available = max_ctx - static_cast<int>(prompt_ids.size()) - 4;
            int eff_max_new = std::min(max_tokens, available);
            if (!has_explicit_max && max_tokens > available - 20 && available > 20) {
                eff_max_new = available - 20;
            }

            auto gopts = generation_options(cfg_, tokenizer_, body, eff_max_new, sampling);
            gopts.checkpoint_positions = std::move(boundaries);

            ParserConfig pcfg;
            pcfg.expect_thinking_prefix = (final_effort != "off");
            pcfg.stop_seqs = stop_seqs;
            pcfg.tools = tools;
            pcfg.call_id_prefix = "toolu_qwen4_" + std::to_string(req_id) + "_";

            Qwen4OutputParser parser(pcfg);
            GenerateResult gres;
            bool stream_ok = true;
            bool headers_sent = false;
            bool stop_triggered = false;

            gopts.should_abort = [&]() -> bool {
                if (stop_triggered || !stream_ok || !running_.load(std::memory_order_relaxed)) {
                    return true;
                }
                return is_client_disconnected(cli);
            };

            auto emit_ant_sse = [&](const char* etype, JsonValue payload) {
                if (!stream_ok) return;
                payload.set("type", etype);
                std::string frame = std::string("event: ") + etype + "\ndata: " + dump_json(payload) + "\n\n";
                stream_ok = send_http_chunk(cli, frame);
            };

            int64_t next_block_idx = 0;

            bool switch_failed = false;
            try {
                const bool queued = generation_queue_ && image_spans.empty();
                std::unique_lock eng_lk(engine_mu_, std::defer_lock);
                if (!queued) eng_lk.lock();
                std::string switch_err;
                if (!queued && !ensure_model_loaded_locked(*target_model, switch_err)) {
                    switch_failed = true;
                    throw std::runtime_error(switch_err.empty() ? "Failed to switch model" : switch_err);
                }
                if (!image_spans.empty()) {
                    gopts.visual_spans = vis_cache_->encode_all_locked(
                        active_vision_encoder(), pending_images, image_spans);
                }

                if (stream) {
                    stream_ok = send_sse_headers(cli, req.keep_alive);
                    headers_sent = true;

                    {
                        JsonValue start_usage = JsonValue::make_object();
                        start_usage.set("input_tokens", static_cast<int64_t>(prompt_ids.size()));
                        start_usage.set("cache_creation_input_tokens", 0);
                        start_usage.set("cache_read_input_tokens", 0);
                        start_usage.set("output_tokens", 0);
                        JsonValue start_msg = JsonValue::make_object();
                        start_msg.set("id", msg_id);
                        start_msg.set("type", "message");
                        start_msg.set("role", "assistant");
                        start_msg.set("model", model_id);
                        start_msg.set("content", JsonValue::make_array());
                        start_msg.set("stop_reason", nullptr);
                        start_msg.set("stop_sequence", nullptr);
                        start_msg.set("usage", std::move(start_usage));
                        JsonValue ev = JsonValue::make_object();
                        ev.set("message", std::move(start_msg));
                        emit_ant_sse("message_start", std::move(ev));
                    }

                    enum class OpenBlock { None, Thinking, Text };
                    OpenBlock open_blk = OpenBlock::None;
                    int64_t cur_blk_idx = -1;

                    auto close_open_blk = [&]() {
                        if (open_blk == OpenBlock::None) return;
                        if (open_blk == OpenBlock::Thinking) {
                            JsonValue sd = JsonValue::make_object();
                            sd.set("type", "signature_delta");
                            sd.set("signature", make_thinking_signature(parser.accumulated_reasoning(), req_id));
                            JsonValue ev = JsonValue::make_object();
                            ev.set("index", cur_blk_idx);
                            ev.set("delta", std::move(sd));
                            emit_ant_sse("content_block_delta", std::move(ev));
                        }
                        JsonValue stop_ev = JsonValue::make_object();
                        stop_ev.set("index", cur_blk_idx);
                        emit_ant_sse("content_block_stop", std::move(stop_ev));
                        open_blk = OpenBlock::None;
                        cur_blk_idx = -1;
                    };

                    OutputCallbacks cbs;
                    cbs.on_reasoning_delta = [&](std::string_view sv) {
                        if (!stream_ok || sv.empty()) return;
                        if (open_blk != OpenBlock::Thinking) {
                            close_open_blk();
                            open_blk = OpenBlock::Thinking;
                            cur_blk_idx = next_block_idx++;
                            JsonValue cb = JsonValue::make_object();
                            cb.set("type", "thinking");
                            cb.set("thinking", "");
                            JsonValue ev = JsonValue::make_object();
                            ev.set("index", cur_blk_idx);
                            ev.set("content_block", std::move(cb));
                            emit_ant_sse("content_block_start", std::move(ev));
                        }
                        JsonValue td = JsonValue::make_object();
                        td.set("type", "thinking_delta");
                        td.set("thinking", std::string(sv));
                        JsonValue ev = JsonValue::make_object();
                        ev.set("index", cur_blk_idx);
                        ev.set("delta", std::move(td));
                        emit_ant_sse("content_block_delta", std::move(ev));
                    };
                    cbs.on_text_delta = [&](std::string_view sv) {
                        if (!stream_ok || sv.empty()) return;
                        if (open_blk != OpenBlock::Text) {
                            close_open_blk();
                            open_blk = OpenBlock::Text;
                            cur_blk_idx = next_block_idx++;
                            JsonValue cb = JsonValue::make_object();
                            cb.set("type", "text");
                            cb.set("text", "");
                            JsonValue ev = JsonValue::make_object();
                            ev.set("index", cur_blk_idx);
                            ev.set("content_block", std::move(cb));
                            emit_ant_sse("content_block_start", std::move(ev));
                        }
                        JsonValue td = JsonValue::make_object();
                        td.set("type", "text_delta");
                        td.set("text", std::string(sv));
                        JsonValue ev = JsonValue::make_object();
                        ev.set("index", cur_blk_idx);
                        ev.set("delta", std::move(td));
                        emit_ant_sse("content_block_delta", std::move(ev));
                    };
                    cbs.on_tool_call = [&](const ParsedToolCall& tc) {
                        if (!stream_ok) return;
                        close_open_blk();
                        const int64_t tidx = next_block_idx++;
                        JsonValue cb = JsonValue::make_object();
                        cb.set("type", "tool_use");
                        cb.set("id", tc.id);
                        cb.set("name", tc.name);
                        cb.set("input", JsonValue::make_object());
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("index", tidx);
                            ev.set("content_block", std::move(cb));
                            emit_ant_sse("content_block_start", std::move(ev));
                        }
                        {
                            JsonValue jd = JsonValue::make_object();
                            jd.set("type", "input_json_delta");
                            jd.set("partial_json", tc.arguments_json.empty() ? "{}" : tc.arguments_json);
                            JsonValue ev = JsonValue::make_object();
                            ev.set("index", tidx);
                            ev.set("delta", std::move(jd));
                            emit_ant_sse("content_block_delta", std::move(ev));
                        }
                        {
                            JsonValue ev = JsonValue::make_object();
                            ev.set("index", tidx);
                            emit_ant_sse("content_block_stop", std::move(ev));
                        }
                    };

                    gres = generate_request(queued, prompt_ids, gopts, [&](int32_t tok_id) {
                        if (!stream_ok || stop_triggered) return;
                        std::string piece = tokenizer_.is_loaded()
                            ? tokenizer_.decode({tok_id}, /*skip_special_tokens=*/true)
                            : ("tok" + std::to_string(tok_id) + " ");
                        if (!parser.feed(piece, cbs)) {
                            stop_triggered = true;
                        }
                    });
                    if (stream_ok && !stop_triggered) {
                        parser.finish(cbs);
                    }
                    if (stream_ok) {
                        close_open_blk();
                        if (next_block_idx == 0) {
                            const int64_t bidx = next_block_idx++;
                            JsonValue cb = JsonValue::make_object();
                            cb.set("type", "text");
                            cb.set("text", "");
                            JsonValue s_ev = JsonValue::make_object();
                            s_ev.set("index", bidx);
                            s_ev.set("content_block", std::move(cb));
                            emit_ant_sse("content_block_start", std::move(s_ev));
                            JsonValue e_ev = JsonValue::make_object();
                            e_ev.set("index", bidx);
                            emit_ant_sse("content_block_stop", std::move(e_ev));
                        }
                    }
                } else {
                    gres = generate_request(queued, prompt_ids, gopts);
                }
            } catch (const std::exception& ex) {
                if (!headers_sent) {
                    const std::string what = ex.what();
                    if (switch_failed) {
                        (void)send_anthropic_error(cli, 500, "Internal Server Error", "api_error",
                                                   what.empty() ? "Failed to switch model" : what,
                                                   req.keep_alive);
                    } else if (what.find("max_seq_len") != std::string::npos) {
                        (void)send_anthropic_error(cli, 400, "Bad Request", "invalid_request_error",
                                                   "prompt is too long: " + std::to_string(prompt_ids.size()) +
                                                       " tokens > " + std::to_string(max_ctx) + " maximum",
                                                   req.keep_alive);
                    } else {
                        (void)send_anthropic_error(cli, 500, "Internal Server Error", "api_error",
                                                   what, false);
                        break;
                    }
                    if (!req.keep_alive) break;
                    continue;
                }
                break;
            }

            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++telemetry_.requests_total;
                if (stream) ++telemetry_.requests_streaming;
                telemetry_.completion_tokens_total += gres.tokens.size();
                telemetry_.batched_decode_tokens += gres.batched_decode_tokens;
                telemetry_.total_ttft_ms += gres.ttft_ms;
                telemetry_.total_decode_ms += gres.decode_ms;
            }

            std::string reasoning_text;
            std::string content_text;
            std::vector<ParsedToolCall> tool_calls;
            bool stopped_by_seq = parser.stopped();
            std::string matched_stop = parser.matched_stop_sequence();

            if (stream) {
                reasoning_text = parser.accumulated_reasoning();
                content_text = parser.accumulated_text();
                tool_calls = parser.tool_calls();
            } else {
                std::string raw_reply = tokenizer_.is_loaded()
                    ? tokenizer_.decode(gres.tokens, /*skip_special_tokens=*/true)
                    : std::string{};
                if (!tokenizer_.is_loaded()) {
                    std::ostringstream rs;
                    for (size_t i = 0; i < gres.tokens.size(); ++i) {
                        if (i) rs << ' ';
                        rs << gres.tokens[i];
                    }
                    raw_reply = rs.str();
                }
                ParsedOutput po = Qwen4OutputParser::parse_batch(raw_reply, pcfg);
                reasoning_text = std::move(po.reasoning);
                content_text = std::move(po.text);
                tool_calls = std::move(po.tool_calls);
                stopped_by_seq = po.stopped;
                matched_stop = std::move(po.matched_stop_sequence);
            }

            const char* stop_reason = "end_turn";
            if (!tool_calls.empty()) stop_reason = "tool_use";
            else if (stopped_by_seq) stop_reason = "stop_sequence";
            else if (static_cast<int>(gres.tokens.size()) >= gopts.max_new_tokens) stop_reason = "max_tokens";

            const size_t reasoning_toks = estimate_reasoning_tokens(tokenizer_, reasoning_text, gres.tokens.size());

            JsonValue usage = JsonValue::make_object();
            usage.set("input_tokens", static_cast<int64_t>(gres.prompt_tokens));
            usage.set("cache_creation_input_tokens", 0);
            usage.set("cache_read_input_tokens", static_cast<int64_t>(gres.cached_tokens));
            usage.set("output_tokens", static_cast<int64_t>(gres.tokens.size()));
            JsonValue otd = JsonValue::make_object();
            otd.set("reasoning_tokens", static_cast<int64_t>(reasoning_toks));
            otd.set("thinking_tokens", static_cast<int64_t>(reasoning_toks));
            usage.set("output_tokens_details", std::move(otd));

            if (stream) {
                if (!stream_ok) break;
                JsonValue delta = JsonValue::make_object();
                delta.set("stop_reason", stop_reason);
                delta.set("stop_sequence", matched_stop.empty() ? JsonValue(nullptr) : JsonValue(matched_stop));
                JsonValue md_ev = JsonValue::make_object();
                md_ev.set("delta", std::move(delta));
                md_ev.set("usage", std::move(usage));
                emit_ant_sse("message_delta", std::move(md_ev));
                emit_ant_sse("message_stop", JsonValue::make_object());
                if (!stream_ok || !send_http_chunk_end(cli)) break;
            } else {
                JsonValue content_arr = JsonValue::make_array();
                if (!reasoning_text.empty()) {
                    JsonValue tb = JsonValue::make_object();
                    tb.set("type", "thinking");
                    tb.set("thinking", reasoning_text);
                    tb.set("signature", make_thinking_signature(reasoning_text, req_id));
                    content_arr.push_back(std::move(tb));
                }
                if (!content_text.empty() || tool_calls.empty()) {
                    JsonValue tb = JsonValue::make_object();
                    tb.set("type", "text");
                    tb.set("text", content_text);
                    content_arr.push_back(std::move(tb));
                }
                for (const auto& tc : tool_calls) {
                    JsonValue ub = JsonValue::make_object();
                    ub.set("type", "tool_use");
                    ub.set("id", tc.id);
                    ub.set("name", tc.name);
                    ub.set("input", tc.arguments_obj.is_object() ? tc.arguments_obj : JsonValue::make_object());
                    content_arr.push_back(std::move(ub));
                }

                JsonValue resp = JsonValue::make_object();
                resp.set("id", msg_id);
                resp.set("type", "message");
                resp.set("role", "assistant");
                resp.set("model", model_id);
                resp.set("content", std::move(content_arr));
                resp.set("stop_reason", stop_reason);
                resp.set("stop_sequence", matched_stop.empty() ? JsonValue(nullptr) : JsonValue(matched_stop));
                resp.set("usage", std::move(usage));
                if (!send_http_response(cli, 200, "OK", "application/json",
                                        dump_json(resp), req.keep_alive)) {
                    break;
                }
            }
        } else {
            if (!send_protocol_error(cli, is_anthropic_route, 404, "Not Found",
                                     "Unknown endpoint: " + req.method + " " + path,
                                     "invalid_request_error", "not_found", req.keep_alive)) {
                break;
            }
        }

        if (!req.keep_alive) break;
    }
}

}  // namespace qwen4
