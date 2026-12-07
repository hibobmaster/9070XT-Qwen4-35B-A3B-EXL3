#include "server/http_api.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>
#include <thread>
#include <vector>

namespace qwen4 {

namespace {

// ============================================================================
// Minimal, fast, zero-dependency JSON helpers for OpenAI API payloads
// ============================================================================
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

class JsonCursor {
public:
    JsonCursor(const char* data, size_t len) : s_(data), n_(len) {}

    void skip_ws() {
        while (p_ < n_ && static_cast<unsigned char>(s_[p_]) <= 32) ++p_;
    }

    char peek() {
        skip_ws();
        return p_ < n_ ? s_[p_] : '\0';
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < n_ && s_[p_] == c) { ++p_; return true; }
        return false;
    }

    static int hex(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    }

    bool parse_string(std::string& out) {
        out.clear();
        if (!consume('"')) return false;
        while (p_ < n_) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\' && p_ < n_) {
                char e = s_[p_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u':
                        if (p_ + 4 <= n_) {
                            uint32_t cp = (hex(s_[p_]) << 12) | (hex(s_[p_ + 1]) << 8) |
                                          (hex(s_[p_ + 2]) << 4) | hex(s_[p_ + 3]);
                            p_ += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= n_ &&
                                s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                                uint32_t lo = (hex(s_[p_ + 2]) << 12) | (hex(s_[p_ + 3]) << 8) |
                                              (hex(s_[p_ + 4]) << 4) | hex(s_[p_ + 5]);
                                p_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                            out += cp_to_utf8(cp);
                        }
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int(int64_t& out) {
        skip_ws();
        if (p_ >= n_) return false;
        size_t start = p_;
        if (s_[p_] == '-') ++p_;
        while (p_ < n_ && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        if (p_ == start) return false;
        out = std::strtoll(s_ + start, nullptr, 10);
        // Skip optional fractional/exponent part
        if (p_ < n_ && (s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E')) {
            while (p_ < n_ && s_[p_] != ',' && s_[p_] != '}' && s_[p_] != ']' &&
                   static_cast<unsigned char>(s_[p_]) > 32) ++p_;
        }
        return true;
    }

    bool parse_double(double& out) {
        skip_ws();
        if (p_ >= n_) return false;
        char* endp = nullptr;
        out = std::strtod(s_ + p_, &endp);
        if (endp == s_ + p_) return false;
        p_ = static_cast<size_t>(endp - s_);
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) {
            p_ += 4; out = true; return true;
        }
        if (p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) {
            p_ += 5; out = false; return true;
        }
        return false;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            std::string tmp;
            (void)parse_string(tmp);
        } else if (c == '{') {
            ++p_;
            if (consume('}')) return;
            while (p_ < n_) {
                std::string k;
                if (!parse_string(k)) break;
                if (!consume(':')) break;
                skip_value();
                if (consume(',')) continue;
                (void)consume('}');
                break;
            }
        } else if (c == '[') {
            ++p_;
            if (consume(']')) return;
            while (p_ < n_) {
                skip_value();
                if (consume(',')) continue;
                (void)consume(']');
                break;
            }
        } else {
            while (p_ < n_ && s_[p_] != ',' && s_[p_] != '}' && s_[p_] != ']' &&
                   static_cast<unsigned char>(s_[p_]) > 32) {
                ++p_;
            }
        }
    }

private:
    const char* s_;
    size_t n_;
    size_t p_ = 0;
};

struct ParsedCompletionReq {
    std::string model;
    std::vector<ChatMessage> messages;
    std::string raw_prompt;
    int max_tokens = 256;
    bool stream = false;
    bool has_use_prefix_cache_override = false;
    bool use_prefix_cache_override = true;
    bool has_use_speculative_override = false;
    bool use_speculative_override = true;
    bool has_thinking_config = false;
    std::string raw_effort;
    int enable_thinking_tri = -1;  // -1 = unset, 0 = false, 1 = true
    SamplingParams sampling{};
    std::vector<std::string> stop_seqs;
};

bool parse_completion_json(const std::string& body, ParsedCompletionReq& req) {
    JsonCursor js(body.data(), body.size());
    if (!js.consume('{')) return false;
    if (js.consume('}')) return true;

    while (true) {
        std::string key;
        if (!js.parse_string(key) || !js.consume(':')) return false;

        if (key == "model") {
            (void)js.parse_string(req.model);
        } else if (key == "prompt") {
            if (js.peek() == '"') (void)js.parse_string(req.raw_prompt);
            else js.skip_value();
        } else if (key == "max_tokens" || key == "max_completion_tokens") {
            int64_t v = 256;
            if (js.parse_int(v)) {
                req.max_tokens = static_cast<int>(std::clamp<int64_t>(v, 1, 32768));
            } else {
                js.skip_value();
            }
        } else if (key == "stream") {
            bool b = false;
            if (js.parse_bool(b)) req.stream = b;
            else js.skip_value();
        } else if (key == "temperature") {
            double v = 0.0;
            if (js.parse_double(v)) req.sampling.temperature = static_cast<float>(std::clamp(v, 0.0, 5.0));
            else js.skip_value();
        } else if (key == "top_p") {
            double v = 1.0;
            if (js.parse_double(v)) req.sampling.top_p = static_cast<float>(std::clamp(v, 0.0, 1.0));
            else js.skip_value();
        } else if (key == "top_k") {
            int64_t v = 0;
            if (js.parse_int(v)) req.sampling.top_k = static_cast<int>(std::clamp<int64_t>(v, 0, 64));
            else js.skip_value();
        } else if (key == "min_p") {
            double v = 0.0;
            if (js.parse_double(v)) req.sampling.min_p = static_cast<float>(std::clamp(v, 0.0, 1.0));
            else js.skip_value();
        } else if (key == "presence_penalty") {
            double v = 0.0;
            if (js.parse_double(v)) req.sampling.presence_penalty = static_cast<float>(std::clamp(v, -2.0, 4.0));
            else js.skip_value();
        } else if (key == "repetition_penalty") {
            double v = 1.0;
            if (js.parse_double(v)) req.sampling.repetition_penalty = static_cast<float>(std::clamp(v, 0.5, 4.0));
            else js.skip_value();
        } else if (key == "seed") {
            int64_t v = 42;
            if (js.parse_int(v)) req.sampling.seed = static_cast<uint64_t>(v);
            else js.skip_value();
        } else if (key == "use_prefix_cache") {
            bool b = true;
            if (js.parse_bool(b)) {
                req.has_use_prefix_cache_override = true;
                req.use_prefix_cache_override = b;
            } else {
                js.skip_value();
            }
        } else if (key == "use_speculative_decode") {
            bool b = true;
            if (js.parse_bool(b)) {
                req.has_use_speculative_override = true;
                req.use_speculative_override = b;
            } else {
                js.skip_value();
            }
        } else if (key == "reasoning_effort" || key == "thinking_level" || key == "effort") {
            if (js.peek() == '"') {
                (void)js.parse_string(req.raw_effort);
                req.has_thinking_config = true;
            } else {
                js.skip_value();
            }
        } else if (key == "enable_thinking") {
            bool b = false;
            if (js.parse_bool(b)) {
                req.enable_thinking_tri = b ? 1 : 0;
                req.has_thinking_config = true;
            } else {
                js.skip_value();
            }
        } else if (key == "thinking") {
            if (js.peek() == '"') {
                (void)js.parse_string(req.raw_effort);
                req.has_thinking_config = true;
            } else if (js.peek() == 't' || js.peek() == 'f') {
                bool b = false;
                if (js.parse_bool(b)) {
                    req.enable_thinking_tri = b ? 1 : 0;
                    req.has_thinking_config = true;
                }
            } else if (js.consume('{')) {
                req.has_thinking_config = true;
                if (!js.consume('}')) {
                    std::string t_type, t_level;
                    int64_t budget = -1;
                    while (true) {
                        std::string tk;
                        if (!js.parse_string(tk) || !js.consume(':')) break;
                        if (tk == "type" && js.peek() == '"') (void)js.parse_string(t_type);
                        else if ((tk == "level" || tk == "effort") && js.peek() == '"') (void)js.parse_string(t_level);
                        else if (tk == "budget_tokens") { if (!js.parse_int(budget)) js.skip_value(); }
                        else js.skip_value();
                        if (js.consume(',')) continue;
                        (void)js.consume('}');
                        break;
                    }
                    if (!t_level.empty()) {
                        req.raw_effort = t_level;
                    } else if (t_type == "disabled" || budget == 0) {
                        req.raw_effort = "off";
                        req.enable_thinking_tri = 0;
                    } else if (budget > 0) {
                        req.raw_effort = (budget <= 2048) ? "low" : ((budget <= 8192) ? "high" : "xhigh");
                        req.enable_thinking_tri = 1;
                    } else if (t_type == "enabled") {
                        req.enable_thinking_tri = 1;
                    }
                }
            } else {
                js.skip_value();
            }
        } else if (key == "chat_template_kwargs") {
            if (js.consume('{')) {
                if (!js.consume('}')) {
                    while (true) {
                        std::string ck;
                        if (!js.parse_string(ck) || !js.consume(':')) break;
                        if (ck == "enable_thinking") {
                            bool b = false;
                            if (js.parse_bool(b)) {
                                req.enable_thinking_tri = b ? 1 : 0;
                                req.has_thinking_config = true;
                            } else {
                                js.skip_value();
                            }
                        } else if ((ck == "reasoning_effort" || ck == "thinking_level" || ck == "effort") &&
                                   js.peek() == '"') {
                            (void)js.parse_string(req.raw_effort);
                            req.has_thinking_config = true;
                        } else {
                            js.skip_value();
                        }
                        if (js.consume(',')) continue;
                        (void)js.consume('}');
                        break;
                    }
                }
            } else {
                js.skip_value();
            }
        } else if (key == "stop") {
            if (js.peek() == '"') {
                std::string s;
                if (js.parse_string(s) && !s.empty()) req.stop_seqs.push_back(std::move(s));
            } else if (js.consume('[')) {
                if (!js.consume(']')) {
                    while (true) {
                        std::string s;
                        if (js.peek() == '"' && js.parse_string(s) && !s.empty()) {
                            req.stop_seqs.push_back(std::move(s));
                        } else {
                            js.skip_value();
                        }
                        if (js.consume(',')) continue;
                        (void)js.consume(']');
                        break;
                    }
                }
            } else {
                js.skip_value();
            }
        } else if (key == "messages") {
            if (js.consume('[')) {
                if (!js.consume(']')) {
                    while (true) {
                        ChatMessage msg;
                        if (js.consume('{')) {
                            if (!js.consume('}')) {
                                while (true) {
                                    std::string mk;
                                    if (!js.parse_string(mk) || !js.consume(':')) break;
                                    if (mk == "role") {
                                        (void)js.parse_string(msg.role);
                                    } else if (mk == "content") {
                                        if (js.peek() == '"') {
                                            (void)js.parse_string(msg.content);
                                        } else if (js.consume('[')) {
                                            // Support OpenAI content parts: [{"type":"text","text":"..."}]
                                            if (!js.consume(']')) {
                                                while (true) {
                                                    if (js.consume('{')) {
                                                        if (!js.consume('}')) {
                                                            while (true) {
                                                                std::string pk;
                                                                if (!js.parse_string(pk) || !js.consume(':')) break;
                                                                if (pk == "text" && js.peek() == '"') {
                                                                    std::string part;
                                                                    (void)js.parse_string(part);
                                                                    msg.content += part;
                                                                } else {
                                                                    js.skip_value();
                                                                }
                                                                if (js.consume(',')) continue;
                                                                (void)js.consume('}');
                                                                break;
                                                            }
                                                        }
                                                    } else {
                                                        js.skip_value();
                                                    }
                                                    if (js.consume(',')) continue;
                                                    (void)js.consume(']');
                                                    break;
                                                }
                                            }
                                        } else {
                                            js.skip_value();
                                        }
                                    } else if (mk == "reasoning_content" || mk == "reasoning") {
                                        if (js.peek() == '"') (void)js.parse_string(msg.reasoning);
                                        else js.skip_value();
                                    } else {
                                        js.skip_value();
                                    }
                                    if (js.consume(',')) continue;
                                    (void)js.consume('}');
                                    break;
                                }
                            }
                        } else {
                            js.skip_value();
                        }
                        if (!msg.role.empty()) {
                            req.messages.push_back(std::move(msg));
                        }
                        if (js.consume(',')) continue;
                        (void)js.consume(']');
                        break;
                    }
                }
            } else {
                js.skip_value();
            }
        } else {
            js.skip_value();
        }

        if (js.consume(',')) continue;
        return js.consume('}');
    }
}

// ============================================================================
// HTTP/1.1 Framing Helpers (Keep-Alive, Full Content-Length, Chunked SSE)
// ============================================================================
bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_http_response(int fd, int status, const char* status_text,
                        const char* content_type, const std::string& body,
                        bool keep_alive)
{
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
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
        << "Access-Control-Allow-Origin: *\r\n"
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

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    std::string body;
    bool keep_alive = true;
};

// Reads one complete HTTP/1.1 request from `fd`, preserving any pipelined leftover bytes in `io_buf`.
bool read_http_request(int fd, std::string& io_buf, size_t max_body_bytes, HttpRequest& out) {
    out = HttpRequest{};
    size_t hdr_end = std::string::npos;
    char tmp[8192];

    while ((hdr_end = io_buf.find("\r\n\r\n")) == std::string::npos) {
        if (io_buf.size() > 65536) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        io_buf.append(tmp, static_cast<size_t>(n));
    }

    const std::string hdrs = io_buf.substr(0, hdr_end);
    io_buf.erase(0, hdr_end + 4);

    // Request line
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    std::istringstream rl(req_line);
    if (!(rl >> out.method >> out.path >> out.version)) return false;

    out.keep_alive = (out.version == "HTTP/1.1");
    size_t content_length = 0;

    // Parse headers
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : line_end + 2;
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string name = to_lower_ascii(line.substr(0, colon));
            std::string val = line.substr(colon + 1);
            size_t vs = val.find_first_not_of(" \t");
            if (vs != std::string::npos) val.erase(0, vs);
            else val.clear();

            if (name == "content-length") {
                content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
            } else if (name == "connection") {
                std::string lv = to_lower_ascii(val);
                if (lv.find("close") != std::string::npos) out.keep_alive = false;
                else if (lv.find("keep-alive") != std::string::npos) out.keep_alive = true;
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    if (content_length > max_body_bytes) return false;

    while (io_buf.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        io_buf.append(tmp, static_cast<size_t>(n));
    }

    if (content_length > 0) {
        out.body.assign(io_buf.data(), content_length);
        io_buf.erase(0, content_length);
    }
    return true;
}

const char* tier_to_str(PrefixMatchResult::Tier t) {
    switch (t) {
        case PrefixMatchResult::Tier::Tier0LiveGpu:  return "tier0_live_gpu";
        case PrefixMatchResult::Tier::Tier1Snapshot: return "tier1_snapshot";
        default:                                     return "miss";
    }
}

}  // namespace

HttpApiServer::HttpApiServer(
    Qwen4DecodeEngine& engine,
    const BpeTokenizer& tokenizer,
    const HttpServerConfig& cfg)
    : engine_(engine), tokenizer_(tokenizer), cfg_(cfg) {}

HttpApiServer::~HttpApiServer() {
    stop();
}

int HttpApiServer::start_listening() {
    if (listen_fd_ >= 0) return bound_port_;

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
        ::close(srv);
        return -1;
    }
    if (::listen(srv, 64) < 0) {
        std::perror("listen");
        ::close(srv);
        return -1;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(srv, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }
    listen_fd_ = srv;
    running_.store(true, std::memory_order_release);
    return bound_port_;
}

void HttpApiServer::stop() {
    running_.store(false, std::memory_order_release);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void HttpApiServer::serve_forever() {
    if (listen_fd_ < 0 && start_listening() < 0) return;

    while (running_.load(std::memory_order_acquire)) {
        int cli = ::accept(listen_fd_, nullptr, nullptr);
        if (cli < 0) {
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }

        // Disable Nagle's algorithm for low-latency SSE streaming & small JSON API responses
        int one = 1;
        (void)setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        struct timeval tv{};
        tv.tv_sec = cfg_.socket_timeout_sec;
        tv.tv_usec = 0;
        (void)setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        if (active_conns_.load(std::memory_order_relaxed) >= cfg_.max_concurrent_conns) {
            (void)send_http_response(cli, 503, "Service Unavailable", "application/json",
                                     "{\"error\":\"server_busy\"}", false);
            ::close(cli);
            continue;
        }

        active_conns_.fetch_add(1, std::memory_order_relaxed);
        std::thread([this, cli]() {
            handle_connection(cli);
            ::close(cli);
            active_conns_.fetch_sub(1, std::memory_order_relaxed);
        }).detach();
    }
}

ApiTelemetry HttpApiServer::telemetry() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return telemetry_;
}

void HttpApiServer::handle_connection(int cli) {
    std::string io_buf;
    io_buf.reserve(8192);

    while (running_.load(std::memory_order_acquire)) {
        HttpRequest req;
        if (!read_http_request(cli, io_buf, cfg_.max_body_bytes, req)) {
            break;
        }

        // Strip query string if present
        std::string path = req.path;
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path.resize(qpos);

        if (req.method == "OPTIONS") {
            if (!send_http_response(cli, 204, "No Content", "text/plain", "", req.keep_alive)) break;
            if (!req.keep_alive) break;
            continue;
        }

        if (req.method == "GET" && path == "/health") {
            size_t free_b = 0, total_b = 0;
            (void)hipMemGetInfo(&free_b, &total_b);
            auto pcs = engine_.prefix_cache_stats();
            auto es  = engine_.engram_stats();
            char body[512];
            std::snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"gpu\":\"gfx1201\",\"tokenizer\":%s,"
                          "\"vram_free_gib\":%.2f,\"vram_total_gib\":%.2f,"
                          "\"prefix_cache_enabled\":%s,\"prefix_token_hit_rate_pct\":%.2f,"
                          "\"engram_hit_rate_pct\":%.2f}",
                          tokenizer_.is_loaded() ? "true" : "false",
                          free_b / 1073741824.0, total_b / 1073741824.0,
                          cfg_.use_prefix_cache ? "true" : "false",
                          pcs.token_hit_rate(),
                          es.hit_rate());
            if (!send_http_response(cli, 200, "OK", "application/json", body, req.keep_alive)) break;
        } else if (req.method == "GET" && path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg_.model_name)
                << "\",\"object\":\"model\"}]}";
            if (!send_http_response(cli, 200, "OK", "application/json", oss.str(), req.keep_alive)) break;
        } else if (req.method == "GET" && path == "/v1/metrics") {
            auto pcs = engine_.prefix_cache_stats();
            auto es  = engine_.engram_stats();
            auto tcs = tokenizer_.cache_stats();
            auto tel = telemetry();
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

            std::ostringstream oss;
            oss << "{"
                << "\"requests_total\":" << tel.requests_total << ","
                << "\"requests_streaming\":" << tel.requests_streaming << ","
                << "\"completion_tokens_total\":" << tel.completion_tokens_total << ","
                << "\"avg_ttft_ms\":" << avg_ttft << ","
                << "\"avg_decode_tok_s\":" << avg_tok_s << ","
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
                <<   "\"enabled\":" << (engine_.has_engram() ? "true" : "false") << ","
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
                <<   "\"hip_graph_captures\":" << engine_.hip_graph_captures() << ","
                <<   "\"use_hip_graph\":" << (cfg_.use_hip_graph ? "true" : "false") << ","
                <<   "\"use_batched_prefill\":" << (cfg_.use_batched_prefill ? "true" : "false") << ","
                <<   "\"use_speculative_decode\":" << (cfg_.use_speculative_decode ? "true" : "false") << ","
                <<   "\"speculative_drafted\":" << engine_.speculative_drafted_total() << ","
                <<   "\"speculative_accepted\":" << engine_.speculative_accepted_total() << ","
                <<   "\"max_seq_len\":" << engine_.config().max_seq_len
                << "}"
                << "}";
            if (!send_http_response(cli, 200, "OK", "application/json", oss.str(), req.keep_alive)) break;
        } else if (req.method == "POST" &&
                   (path == "/v1/chat/completions" || path == "/v1/completions"))
        {
            const bool is_chat = (path == "/v1/chat/completions");
            ParsedCompletionReq creq;
            if (!req.body.empty()) {
                (void)parse_completion_json(req.body, creq);
            }
            const std::string model_id = creq.model.empty() ? cfg_.model_name : creq.model;
            const uint64_t req_id = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::string cmpl_id = (is_chat ? "chatcmpl-qwen4-" : "cmpl-qwen4-") + std::to_string(req_id);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

            // 1. CPU-side tokenization (runs concurrently with GPU inference of any earlier request!)
            std::vector<int32_t> prompt_ids;
            std::vector<size_t> boundaries;
            bool has_msg_reasoning = false;
            for (const auto& m : creq.messages) {
                if (!m.reasoning.empty()) {
                    has_msg_reasoning = true;
                    break;
                }
            }
            const bool use_qwen4_thinking_tpl = creq.has_thinking_config || has_msg_reasoning;
            const std::string resolved_effort = use_qwen4_thinking_tpl
                ? normalize_thinking_effort(creq.raw_effort, creq.enable_thinking_tri)
                : std::string("off");

            if (tokenizer_.is_loaded()) {
                if (is_chat) {
                    if (creq.messages.empty()) {
                        creq.messages = {{"system", "You are a helpful assistant."}, {"user", "Hello!"}};
                    }
                    if (use_qwen4_thinking_tpl) {
                        prompt_ids = tokenizer_.encode_qwen4_messages(
                            creq.messages, resolved_effort, &boundaries, true);
                    } else {
                        prompt_ids = tokenizer_.encode_chat_messages(creq.messages, &boundaries, true);
                    }
                } else {
                    std::string p = creq.raw_prompt.empty() ? "Hello!" : creq.raw_prompt;
                    prompt_ids = tokenizer_.encode(p);
                }
            } else {
                // Synthetic fallback without tokenizer.json: deterministic byte-level token IDs
                // (Places optional thinking directive strictly at the active turn tail so prior turns stay cached!)
                std::string text;
                if (is_chat) {
                    for (const auto& m : creq.messages) {
                        text += m.role + ":" + m.content + "\n";
                        boundaries.push_back(text.size());
                    }
                    if (use_qwen4_thinking_tpl) {
                        text += "effort:" + resolved_effort + "\n";
                    }
                } else {
                    text = creq.raw_prompt;
                    if (use_qwen4_thinking_tpl) {
                        text += "\neffort:" + resolved_effort + "\n";
                    }
                }
                if (text.empty()) text = "Hello!";
                prompt_ids.reserve(text.size());
                for (unsigned char c : text) prompt_ids.push_back(static_cast<int32_t>(c) + 10);
            }

            if (prompt_ids.empty()) {
                if (!send_http_response(cli, 400, "Bad Request", "application/json",
                                        "{\"error\":\"empty_prompt\"}", req.keep_alive)) break;
                if (!req.keep_alive) break;
                continue;
            }

            GenerateOptions gopts;
            gopts.max_new_tokens = creq.max_tokens;
            gopts.eos_id = tokenizer_.eos_token_id();
            gopts.im_end_id = tokenizer_.im_end_token_id();
            gopts.use_hip_graph = cfg_.use_hip_graph;
            gopts.use_prefix_cache = creq.has_use_prefix_cache_override
                                         ? creq.use_prefix_cache_override
                                         : cfg_.use_prefix_cache;
            gopts.use_batched_prefill = cfg_.use_batched_prefill;
            gopts.use_speculative_decode = creq.has_use_speculative_override
                                               ? creq.use_speculative_override
                                               : cfg_.use_speculative_decode;
            gopts.sampling = creq.sampling;
            gopts.checkpoint_positions = std::move(boundaries);

            // 2. Execute inference under engine mutex (streaming tokens live over SSE when stream=true!)
            GenerateResult gres;
            bool stream_ok = true;
            if (creq.stream) {
                stream_ok = send_sse_headers(cli, req.keep_alive);
            }

            try {
                std::lock_guard<std::mutex> eng_lk(engine_mu_);
                if (creq.stream && stream_ok) {
                    gres = engine_.generate_with_stats(prompt_ids, gopts, [&](int32_t tok_id) {
                        if (!stream_ok) return;
                        std::string piece = tokenizer_.is_loaded()
                                                ? tokenizer_.decode_token(tok_id)
                                                : ("tok" + std::to_string(tok_id) + " ");
                        std::ostringstream chunk;
                        if (is_chat) {
                            chunk << "data: {\"id\":\"" << cmpl_id
                                  << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                                  << ",\"model\":\"" << json_escape(model_id)
                                  << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                  << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
                        } else {
                            chunk << "data: {\"id\":\"" << cmpl_id
                                  << "\",\"object\":\"text_completion\",\"created\":" << created_ts
                                  << ",\"model\":\"" << json_escape(model_id)
                                  << "\",\"choices\":[{\"index\":0,\"text\":\""
                                  << json_escape(piece) << "\",\"finish_reason\":null}]}\n\n";
                        }
                        stream_ok = send_http_chunk(cli, chunk.str());
                    });
                } else {
                    gres = engine_.generate_with_stats(prompt_ids, gopts);
                }
            } catch (const std::exception& ex) {
                if (!creq.stream) {
                    std::string err = std::string("{\"error\":\"") + json_escape(ex.what()) + "\"}";
                    (void)send_http_response(cli, 500, "Internal Server Error", "application/json",
                                             err, false);
                }
                break;
            }

            // Record server-level API telemetry
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++telemetry_.requests_total;
                if (creq.stream) ++telemetry_.requests_streaming;
                telemetry_.completion_tokens_total += gres.tokens.size();
                telemetry_.total_ttft_ms += gres.ttft_ms;
                telemetry_.total_decode_ms += gres.decode_ms;
            }

            const char* finish_reason =
                (static_cast<int>(gres.tokens.size()) >= gopts.max_new_tokens) ? "length" : "stop";
            const double decode_tok_s = (gres.decode_ms > 0.0 && gres.tokens.size() > 1)
                ? (1000.0 * static_cast<double>(gres.tokens.size() - 1) / gres.decode_ms)
                : 0.0;

            if (creq.stream) {
                if (!stream_ok) break;
                std::ostringstream final_chunk;
                if (is_chat) {
                    final_chunk << "data: {\"id\":\"" << cmpl_id
                                << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                                << ",\"model\":\"" << json_escape(model_id)
                                << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                                << finish_reason << "\"}],"
                                << "\"usage\":{\"prompt_tokens\":" << gres.prompt_tokens
                                << ",\"completion_tokens\":" << gres.tokens.size()
                                << ",\"total_tokens\":" << (gres.prompt_tokens + gres.tokens.size())
                                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gres.cached_tokens
                                << "}}}\n\ndata: [DONE]\n\n";
                } else {
                    final_chunk << "data: {\"id\":\"" << cmpl_id
                                << "\",\"object\":\"text_completion\",\"created\":" << created_ts
                                << ",\"model\":\"" << json_escape(model_id)
                                << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\""
                                << finish_reason << "\"}],"
                                << "\"usage\":{\"prompt_tokens\":" << gres.prompt_tokens
                                << ",\"completion_tokens\":" << gres.tokens.size()
                                << ",\"total_tokens\":" << (gres.prompt_tokens + gres.tokens.size())
                                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gres.cached_tokens
                                << "}}}\n\ndata: [DONE]\n\n";
                }
                if (!send_http_chunk(cli, final_chunk.str()) || !send_http_chunk_end(cli)) break;
            } else {
                std::string reply_text;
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

                // Apply optional stop sequences cleanly
                for (const auto& st : creq.stop_seqs) {
                    size_t sp = reply_text.find(st);
                    if (sp != std::string::npos) {
                        reply_text.resize(sp);
                        finish_reason = "stop";
                    }
                }

                std::string content_text = reply_text;
                std::string reasoning_text;
                bool has_parsed_reasoning = false;
                if (is_chat) {
                    const size_t close_pos = reply_text.find("</think>");
                    if (close_pos != std::string::npos) {
                        has_parsed_reasoning = true;
                        reasoning_text = reply_text.substr(0, close_pos);
                        if (reasoning_text.rfind("<think>", 0) == 0) {
                            reasoning_text.erase(0, 7);
                        }
                        while (!reasoning_text.empty() &&
                               (reasoning_text.front() == '\n' || reasoning_text.front() == '\r')) {
                            reasoning_text.erase(reasoning_text.begin());
                        }
                        while (!reasoning_text.empty() &&
                               (reasoning_text.back() == '\n' || reasoning_text.back() == '\r')) {
                            reasoning_text.pop_back();
                        }
                        content_text = reply_text.substr(close_pos + 8);
                        int stripped_nl = 0;
                        while (!content_text.empty() && content_text.front() == '\n' && stripped_nl < 2) {
                            content_text.erase(content_text.begin());
                            ++stripped_nl;
                        }
                    }
                }

                std::ostringstream oss;
                if (is_chat) {
                    oss << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion\","
                        << "\"created\":" << created_ts << ","
                        << "\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                        << "\"content\":\"" << json_escape(content_text) << "\"";
                    if (has_parsed_reasoning) {
                        oss << ",\"reasoning_content\":\"" << json_escape(reasoning_text) << "\"";
                    }
                    oss << "},\"finish_reason\":\"" << finish_reason << "\"}],";
                } else {
                    oss << "{\"id\":\"" << cmpl_id << "\",\"object\":\"text_completion\","
                        << "\"created\":" << created_ts << ","
                        << "\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(reply_text) << "\","
                        << "\"finish_reason\":\"" << finish_reason << "\"}],";
                }
                oss << "\"usage\":{\"prompt_tokens\":" << gres.prompt_tokens
                    << ",\"completion_tokens\":" << gres.tokens.size()
                    << ",\"total_tokens\":" << (gres.prompt_tokens + gres.tokens.size())
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gres.cached_tokens << "}},"
                    << "\"timings\":{\"ttft_ms\":" << gres.ttft_ms
                    << ",\"decode_ms\":" << gres.decode_ms
                    << ",\"total_ms\":" << gres.total_ms
                    << ",\"decode_tok_s\":" << decode_tok_s
                    << ",\"prefilled_tokens\":" << gres.prefilled_tokens
                    << ",\"effort_spliced\":" << (gres.effort_spliced ? "true" : "false")
                    << ",\"continuation_replayed\":" << (gres.continuation_replayed ? "true" : "false")
                    << ",\"speculative_drafted\":" << gres.speculative_drafted
                    << ",\"speculative_accepted\":" << gres.speculative_accepted;
                if (use_qwen4_thinking_tpl) {
                    oss << ",\"reasoning_effort\":\"" << json_escape(resolved_effort) << "\"";
                }
                oss << ",\"cache_tier\":\"" << tier_to_str(gres.cache_tier) << "\"}}";

                if (!send_http_response(cli, 200, "OK", "application/json", oss.str(), req.keep_alive)) break;
            }
        } else {
            if (!send_http_response(cli, 404, "Not Found", "application/json",
                                    "{\"error\":\"not_found\"}", req.keep_alive)) break;
        }

        if (!req.keep_alive) break;
    }
}

}  // namespace qwen4
