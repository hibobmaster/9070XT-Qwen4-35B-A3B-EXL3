#include "model/qwen4_model.hpp"
#include "server/http_api.hpp"
#include "server/json_utils.hpp"
#include "server/output_parser.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "vision/image_decoder.hpp"
#include "vision/qwen4_vision.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace qwen4;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

// ============================================================================
// HTTP/1.1 & SSE Client Helpers (Loopback TCP)
// ============================================================================

struct RawHttpReply {
    int status = 0;
    std::string headers_raw;
    std::string body;
};

struct SseParsedEvent {
    std::string event;
    std::string data_raw;
    JsonValue data;
    bool has_json = false;
};

int connect_loopback(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_raw(int fd, const std::string& raw) {
    size_t sent = 0;
    while (sent < raw.size()) {
        ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

RawHttpReply http_call_raw(int fd,
                           const std::string& raw_request,
                           std::string& rx_buf) {
    RawHttpReply reply;
    if (!send_raw(fd, raw_request)) return reply;

    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while ((hdr_end = rx_buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return reply;
        rx_buf.append(tmp, static_cast<size_t>(n));
    }

    reply.headers_raw = rx_buf.substr(0, hdr_end);
    rx_buf.erase(0, hdr_end + 4);

    size_t line_end = reply.headers_raw.find("\r\n");
    std::string status_line = (line_end == std::string::npos)
                                  ? reply.headers_raw
                                  : reply.headers_raw.substr(0, line_end);
    {
        std::istringstream iss(status_line);
        std::string ver;
        iss >> ver >> reply.status;
    }

    std::string low_hdrs = to_lower_str(reply.headers_raw);
    if (low_hdrs.find("transfer-encoding: chunked") != std::string::npos) {
        std::string decoded;
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = rx_buf.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    reply.body = decoded;
                    return reply;
                }
                rx_buf.append(tmp, static_cast<size_t>(n));
            }
            size_t chunk_sz = static_cast<size_t>(std::strtoull(rx_buf.substr(0, crlf).c_str(), nullptr, 16));
            rx_buf.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (rx_buf.size() < 2) {
                    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n <= 0) break;
                    rx_buf.append(tmp, static_cast<size_t>(n));
                }
                if (rx_buf.size() >= 2) rx_buf.erase(0, 2);
                break;
            }
            while (rx_buf.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    reply.body = decoded;
                    return reply;
                }
                rx_buf.append(tmp, static_cast<size_t>(n));
            }
            decoded.append(rx_buf.data(), chunk_sz);
            rx_buf.erase(0, chunk_sz + 2);
        }
        reply.body = std::move(decoded);
        return reply;
    }

    size_t cl = 0;
    size_t cl_pos = low_hdrs.find("content-length:");
    if (cl_pos != std::string::npos) {
        cl = static_cast<size_t>(std::strtoull(low_hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }
    while (rx_buf.size() < cl) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        rx_buf.append(tmp, static_cast<size_t>(n));
    }
    const size_t take = std::min(cl, rx_buf.size());
    reply.body.assign(rx_buf.data(), take);
    rx_buf.erase(0, take);
    return reply;
}

RawHttpReply http_call(int port,
                       const std::string& method,
                       const std::string& path,
                       const std::string& body = "",
                       const std::vector<std::pair<std::string, std::string>>& extra_headers = {}) {
    int fd = connect_loopback(port);
    if (fd < 0) return RawHttpReply{};

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Connection: close\r\n";
    if (!body.empty() || method == "POST" || method == "PATCH") {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    for (const auto& [k, v] : extra_headers) {
        req << k << ": " << v << "\r\n";
    }
    req << "\r\n" << body;

    std::string rx;
    RawHttpReply r = http_call_raw(fd, req.str(), rx);
    ::close(fd);
    return r;
}

RawHttpReply http_call_chunked(int port,
                               const std::string& method,
                               const std::string& path,
                               const std::vector<std::string>& chunks) {
    int fd = connect_loopback(port);
    if (fd < 0) return RawHttpReply{};

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Transfer-Encoding: chunked\r\n"
        << "Connection: close\r\n\r\n";
    for (const auto& c : chunks) {
        char sz[32];
        std::snprintf(sz, sizeof(sz), "%zx\r\n", c.size());
        req << sz << c << "\r\n";
    }
    req << "0\r\n\r\n";

    std::string rx;
    RawHttpReply r = http_call_raw(fd, req.str(), rx);
    ::close(fd);
    return r;
}

std::vector<SseParsedEvent> parse_sse_events(const std::string& sse_body) {
    CHECK(is_valid_utf8(sse_body));
    std::vector<SseParsedEvent> events;
    std::istringstream iss(sse_body);
    std::string line;
    std::string cur_ev;
    std::string cur_data;

    auto flush = [&]() {
        if (cur_ev.empty() && cur_data.empty()) return;
        SseParsedEvent ev;
        ev.event = cur_ev.empty() ? "message" : cur_ev;
        ev.data_raw = cur_data;
        CHECK(is_valid_utf8(cur_data));
        if (!cur_data.empty() && cur_data != "[DONE]") {
            ev.has_json = parse_json(cur_data, ev.data);
        }
        events.push_back(std::move(ev));
        cur_ev.clear();
        cur_data.clear();
    };

    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            flush();
            continue;
        }
        if (line.rfind("event:", 0) == 0) {
            cur_ev = line.substr(6);
            while (!cur_ev.empty() && cur_ev.front() == ' ') cur_ev.erase(cur_ev.begin());
        } else if (line.rfind("data:", 0) == 0) {
            std::string d = line.substr(5);
            while (!d.empty() && d.front() == ' ') d.erase(d.begin());
            if (!cur_data.empty()) cur_data += "\n";
            cur_data += d;
        }
    }
    flush();
    return events;
}

// ============================================================================
// Image Builders (PNG, WebP, BMP, plus disk JPEG asset loader)
// ============================================================================

std::string b64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        uint32_t b0 = data[i];
        uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0;
        uint32_t b2 = (i + 2 < data.size()) ? data[i + 2] : 0;
        uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(v >> 18) & 63]);
        out.push_back(kTbl[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kTbl[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < data.size()) ? kTbl[v & 63] : '=');
    }
    return out;
}

void put_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
    v.push_back(static_cast<uint8_t>(x & 0xFF));
}

void put_le16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
}

void put_le32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFF));
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFF));
}

std::vector<uint8_t> make_solid_png(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    const size_t rb = static_cast<size_t>(w) * 3;
    std::vector<uint8_t> raw(static_cast<size_t>(h) * (rb + 1), 0);
    for (int y = 0; y < h; ++y) {
        uint8_t* row = raw.data() + static_cast<size_t>(y) * (rb + 1);
        row[0] = 0;
        for (int x = 0; x < w; ++x) {
            row[1 + x * 3 + 0] = r;
            row[1 + x * 3 + 1] = g;
            row[1 + x * 3 + 2] = b;
        }
    }
    uLongf cb = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(cb);
    compress2(comp.data(), &cb, raw.data(), static_cast<uLong>(raw.size()), 6);
    comp.resize(cb);

    std::vector<uint8_t> png = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    auto add_chunk = [&](const char t[4], const std::vector<uint8_t>& d) {
        put_be32(png, static_cast<uint32_t>(d.size()));
        png.insert(png.end(), t, t + 4);
        png.insert(png.end(), d.begin(), d.end());
        uLong crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, reinterpret_cast<const Bytef*>(t), 4);
        if (!d.empty()) crc = crc32(crc, d.data(), static_cast<uInt>(d.size()));
        put_be32(png, static_cast<uint32_t>(crc));
    };
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, static_cast<uint32_t>(w));
    put_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    add_chunk("IHDR", ihdr);
    add_chunk("IDAT", comp);
    add_chunk("IEND", {});
    return png;
}

std::vector<uint8_t> make_solid_bmp(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    const size_t stride = ((static_cast<size_t>(w) * 3 + 3) / 4) * 4;
    const size_t pix_bytes = stride * static_cast<size_t>(h);
    std::vector<uint8_t> bmp = {'B', 'M'};
    put_le32(bmp, static_cast<uint32_t>(54 + pix_bytes));
    put_le32(bmp, 0);
    put_le32(bmp, 54);
    put_le32(bmp, 40);
    put_le32(bmp, static_cast<uint32_t>(w));
    put_le32(bmp, static_cast<uint32_t>(h));
    put_le16(bmp, 1);
    put_le16(bmp, 24);
    put_le32(bmp, 0);
    put_le32(bmp, static_cast<uint32_t>(pix_bytes));
    put_le32(bmp, 2835);
    put_le32(bmp, 2835);
    put_le32(bmp, 0);
    put_le32(bmp, 0);
    bmp.resize(54 + pix_bytes, 0);
    for (int y = 0; y < h; ++y) {
        uint8_t* dst = bmp.data() + 54 + static_cast<size_t>(y) * stride;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = b;
            dst[x * 3 + 1] = g;
            dst[x * 3 + 2] = r;
        }
    }
    return bmp;
}

std::vector<uint8_t> make_solid_webp(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> vp8l;
    vp8l.push_back(0x2F);
    const uint32_t hdr = (static_cast<uint32_t>(w - 1) & 0x3FFFu) |
                         ((static_cast<uint32_t>(h - 1) & 0x3FFFu) << 14);
    put_le32(vp8l, hdr);
    uint64_t bb = 0;
    int bc = 0;
    auto put_bits = [&](uint32_t val, int n) {
        bb |= (static_cast<uint64_t>(val) << bc);
        bc += n;
        while (bc >= 8) {
            vp8l.push_back(static_cast<uint8_t>(bb & 0xFFu));
            bb >>= 8;
            bc -= 8;
        }
    };
    put_bits(0, 1);
    put_bits(0, 1);
    put_bits(0, 1);
    for (uint8_t sym : {g, r, b, uint8_t(255)}) {
        put_bits(1, 1);
        put_bits(0, 1);
        put_bits(1, 1);
        put_bits(sym, 8);
    }
    put_bits(1, 1);
    put_bits(0, 1);
    put_bits(0, 1);
    put_bits(0, 1);
    if (bc > 0) vp8l.push_back(static_cast<uint8_t>(bb & 0xFFu));
    const uint32_t sz = static_cast<uint32_t>(vp8l.size());
    if (vp8l.size() & 1u) vp8l.push_back(0);
    std::vector<uint8_t> webp = {'R', 'I', 'F', 'F'};
    put_le32(webp, static_cast<uint32_t>(4 + 8 + vp8l.size()));
    webp.insert(webp.end(), {'W', 'E', 'B', 'P', 'V', 'P', '8', 'L'});
    put_le32(webp, sz);
    webp.insert(webp.end(), vp8l.begin(), vp8l.end());
    return webp;
}

std::vector<uint8_t> read_file_bytes(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    auto sz = ifs.tellg();
    if (sz <= 0) return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

// ============================================================================
// Server Lifecycle Fixture
// ============================================================================

struct TestServerGuard {
    HttpApiServer server;
    int port = 0;
    std::thread thr;

    TestServerGuard(Qwen4DecodeEngine& eng,
                    const BpeTokenizer& tok,
                    const HttpServerConfig& cfg,
                    Qwen4VisionEncoder* vis = nullptr)
        : server(eng, tok, cfg, vis) {
        port = server.start_listening();
        CHECK(port > 0);
        thr = std::thread([this]() { server.serve_forever(); });
    }
    ~TestServerGuard() {
        server.stop();
        if (thr.joinable()) thr.join();
    }
};

// ============================================================================
// 1. Transport (Keep-Alive, Chunked, CORS, Errors) & Model Discovery
// ============================================================================

bool test_transport_and_discovery(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;

    HttpServerConfig default_cfg;
    CHECK(default_cfg.max_output_tokens == 65536);
    CHECK(default_cfg.default_thinking_effort == "high");

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.model_name = "Qwen4-Test-Model";
    scfg.max_context_tokens = 2048;
    scfg.max_output_tokens = 1024;
    scfg.max_body_bytes = 64 * 1024;  // 64 KiB cap for 413 test
    scfg.synthetic_mode = true;

    Qwen4VisionEncoder vis;
    vis.init_synthetic();
    TestServerGuard guard(eng, tok, scfg, &vis);

    // 1. OPTIONS CORS preflight headers
    {
        auto opt = http_call(guard.port, "OPTIONS", "/v1/messages");
        CHECK(opt.status == 204);
        std::string low = to_lower_str(opt.headers_raw);
        CHECK(low.find("access-control-allow-origin: *") != std::string::npos);
        CHECK(low.find("authorization") != std::string::npos);
        CHECK(low.find("x-api-key") != std::string::npos);
        CHECK(low.find("anthropic-version") != std::string::npos);
        CHECK(low.find("anthropic-beta") != std::string::npos);
        CHECK(low.find("openai-beta") != std::string::npos);
        CHECK(low.find("patch") != std::string::npos);
        CHECK(low.find("delete") != std::string::npos);
    }

    // 2. GET /health, /v1/models, /models, /v1/models/{id}, 404 unknown model
    {
        auto h = http_call(guard.port, "GET", "/health");
        CHECK(h.status == 200);
        JsonValue hj;
        CHECK(parse_json(h.body, hj));
        CHECK(get_string(hj, "status") == "ok");
        CHECK(get_bool(hj, "vision_enabled") == true);

        for (const char* mpath : {"/v1/models", "/models"}) {
            auto mr = http_call(guard.port, "GET", mpath);
            CHECK(mr.status == 200);
            JsonValue mj;
            CHECK(parse_json(mr.body, mj));
            CHECK(get_string(mj, "object") == "list");
            CHECK(mj.contains("data") && at(mj, "data").size() == 1);
            const auto& entry = at(at(mj, "data"), 0);
            CHECK(get_string(entry, "id") == "Qwen4-Test-Model");
            CHECK(get_string(entry, "object") == "model");
            CHECK(get_string(entry, "name") == "Qwen4-Test-Model");
            CHECK(get_int(entry, "max_model_len") == 2048);
            CHECK(get_int(entry, "context_length") == 2048);
            CHECK(get_int(entry, "context_window") == 2048);
            CHECK(get_int(entry, "max_output_tokens") == 1024);
            CHECK(get_int(entry, "max_completion_tokens") == 1024);
            CHECK(get_int(entry, "max_tokens") == 1024);
            CHECK(get_bool(entry, "reasoning") == true);
            CHECK(at(entry, "input_modalities").size() == 2);
            CHECK(at(entry, "output_modalities").size() == 1);
            CHECK(entry.contains("architecture") && entry.contains("limits") &&
                  entry.contains("metadata") && entry.contains("capabilities"));
            CHECK(get_int(at(entry, "limits"), "max_input_tokens") +
                      get_int(at(entry, "limits"), "max_output_tokens") == 2048);
            for (const auto* key : {"supported_efforts", "supported_reasoning_levels"}) {
                CHECK(dump_json(at(entry, key)) == R"(["none","low","high","xhigh"])");
            }
            CHECK(normalize_thinking_effort("medium") == "high");
            CHECK(get_string(entry, "default_reasoning_level") == "high");
            CHECK(get_string(entry, "default_effort") == "high");
            CHECK(entry.contains("supported_endpoint_types") && at(entry, "supported_endpoint_types").size() == 3);
        }

        auto single = http_call(guard.port, "GET", "/v1/models/Qwen4-Test-Model");
        CHECK(single.status == 200);
        JsonValue sj;
        CHECK(parse_json(single.body, sj));
        CHECK(get_string(sj, "id") == "Qwen4-Test-Model");

        auto missing = http_call(guard.port, "GET", "/v1/models/does-not-exist");
        CHECK(missing.status == 404);
        JsonValue errj;
        CHECK(parse_json(missing.body, errj));
        CHECK(get_string(at(errj, "error"), "code") == "model_not_found");
    }

    // 3. Transfer-Encoding: chunked request body
    {
        const std::string p1 = "{\"model\":\"Qwen4-Test-Model\",\"max_tokens\":4,";
        const std::string p2 = "\"messages\":[{\"role\":\"user\",\"content\":\"Chunked test\"}]}";
        auto cr = http_call_chunked(guard.port, "POST", "/v1/chat/completions", {p1, p2});
        CHECK(cr.status == 200);
        JsonValue cj;
        CHECK(parse_json(cr.body, cj));
        CHECK(get_string(cj, "object") == "chat.completion");
    }

    // 4. Structured error formats & 413 payload limit
    {
        auto bad_oai = http_call(guard.port, "POST", "/v1/chat/completions", "{bad json");
        CHECK(bad_oai.status == 400);
        JsonValue ej;
        CHECK(parse_json(bad_oai.body, ej));
        CHECK(ej.contains("error") && is_null(at(at(ej, "error"), "param")));

        auto bad_ant = http_call(guard.port, "POST", "/v1/messages", "{bad json");
        CHECK(bad_ant.status == 400);
        JsonValue aej;
        CHECK(parse_json(bad_ant.body, aej));
        CHECK(get_string(aej, "type") == "error");
        CHECK(get_string(at(aej, "error"), "type") == "invalid_request_error");

        std::string huge_body(70 * 1024, 'x');
        auto too_big = http_call(guard.port, "POST", "/v1/chat/completions", huge_body);
        CHECK(too_big.status == 413);
    }

    // 5. --no-vision server advertises text-only & rejects images
    {
        HttpServerConfig nv_cfg = scfg;
        nv_cfg.vision_enabled = false;
        TestServerGuard nv_guard(eng, tok, nv_cfg, nullptr);

        auto mr = http_call(nv_guard.port, "GET", "/v1/models");
        JsonValue mj;
        CHECK(parse_json(mr.body, mj));
        const auto& entry = at(at(mj, "data"), 0);
        CHECK(at(entry, "input_modalities").size() == 1);
        CHECK(at(at(entry, "input_modalities"), 0).as_string() == "text");

        auto png = make_solid_png(64, 64, 255, 0, 0);
        std::string img_body =
            "{\"model\":\"Qwen4-Test-Model\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\","
            "\"content\":[{\"type\":\"text\",\"text\":\"hi\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," +
            b64_encode(png) + "\"}}]}]}";
        auto rej = http_call(nv_guard.port, "POST", "/v1/chat/completions", img_body);
        CHECK(rej.status == 400);
    }

    std::printf("[TEST_TRANSPORT_AND_DISCOVERY] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

// ============================================================================
// 2. OpenAI Chat Completions, Legacy Completions, Streaming, Overflow, Disconnect
// ============================================================================

bool test_openai_chat_and_completions(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;
    eng.clear_prefix_cache();
    eng.reset_prefix_cache_stats();

    HttpServerConfig default_cfg;
    CHECK(default_cfg.max_output_tokens == 65536);
    CHECK(default_cfg.default_thinking_effort == "high");

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.model_name = "Qwen4-35B-A3B-EXL3-16GB";
    scfg.max_context_tokens = 1024;
    scfg.max_output_tokens = 256;
    scfg.synthetic_mode = true;

    Qwen4VisionEncoder vis;
    vis.init_synthetic();
    TestServerGuard guard(eng, tok, scfg, &vis);

    // 1. Legacy POST /v1/completions (non-streaming + streaming + stop)
    {
        auto r = http_call(guard.port, "POST", "/v1/completions",
                           R"({"model":"Qwen4-35B-A3B-EXL3-16GB","prompt":"Once upon a time","max_tokens":6})");
        CHECK(r.status == 200);
        JsonValue j;
        CHECK(parse_json(r.body, j));
        CHECK(get_string(j, "object") == "text_completion");
        CHECK(at(j, "choices").size() == 1);
        CHECK(at(j, "usage").contains("prompt_tokens_details"));

        auto rs = http_call(guard.port, "POST", "/v1/completions",
                            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","prompt":"Once upon a time","max_tokens":5,"stream":true})");
        CHECK(rs.status == 200);
        auto evs = parse_sse_events(rs.body);
        CHECK(!evs.empty() && evs.back().data_raw == "[DONE]");
    }

    // 2. Chat Completions with flat tools, tool history, thinking effort, response_format, and SSE
    {
        const std::string body_think = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 8,
            "reasoning_effort": "high",
            "response_format": {"type": "json_object"},
            "tools": [
                {"type":"function","name":"lookup","description":"Lookup item","parameters":{"type":"object","properties":{"k":{"type":"string"}},"required":["k"]}}
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "messages": [
                {"role":"system","content":"You are precise."},
                {"role":"user","content":"Check key A"},
                {"role":"assistant","content":null,"reasoning_content":"Need lookup","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"k\":\"A\"}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"value=42"},
                {"role":"user","content":"Return result"}
            ]
        })";
        auto r = http_call(guard.port, "POST", "/v1/chat/completions", body_think);
        CHECK(r.status == 200);
        JsonValue j;
        CHECK(parse_json(r.body, j));
        CHECK(get_string(j, "object") == "chat.completion");
        const auto& msg = at(at(at(j, "choices"), 0), "message");
        CHECK(get_string(msg, "role") == "assistant");
        CHECK(msg.contains("reasoning_content") && !get_string(msg, "reasoning_content").empty());
        CHECK(get_int(at(at(j, "usage"), "completion_tokens_details"), "reasoning_tokens") > 0);

        // Streaming SSE with stream_options + reasoning_content + delta.role + [DONE]
        const std::string body_stream = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 6,
            "stream": true,
            "stream_options": {"include_usage": true},
            "reasoning_effort": "low",
            "messages": [{"role":"user","content":"Think briefly"}]
        })";
        auto rs = http_call(guard.port, "POST", "/v1/chat/completions", body_stream);
        CHECK(rs.status == 200);
        auto evs = parse_sse_events(rs.body);
        CHECK(!evs.empty() && evs.back().data_raw == "[DONE]");
        bool saw_role = false, saw_reas = false, saw_finish = false, saw_usage = false;
        for (const auto& ev : evs) {
            if (!ev.has_json) continue;
            if (ev.data.contains("usage") && !at(ev.data, "usage").is_null()) {
                saw_usage = true;
                CHECK(at(ev.data, "usage").contains("prompt_tokens_details"));
                CHECK(at(ev.data, "usage").contains("completion_tokens_details"));
            }
            if (ev.data.contains("choices") && !at(ev.data, "choices").empty()) {
                const auto& ch = at(at(ev.data, "choices"), 0);
                if (!at(ch, "finish_reason").is_null()) saw_finish = true;
                const auto& d = at(ch, "delta");
                if (get_string(d, "role") == "assistant") saw_role = true;
                if (!get_string(d, "reasoning_content").empty()) saw_reas = true;
            }
        }
        CHECK(saw_role && saw_reas && saw_finish && saw_usage);

        // Omitted thinking config uses server default effort ("high")
        const std::string body_default_high = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 6,
            "messages": [
                {"role":"system","content":"Reply directly."},
                {"role":"user","content":"909"}
            ]
        })";
        auto rdef = http_call(guard.port, "POST", "/v1/chat/completions", body_default_high);
        CHECK(rdef.status == 200);
        JsonValue jdef;
        CHECK(parse_json(rdef.body, jdef));
        CHECK(get_string(at(jdef, "timings"), "reasoning_effort") == "high");
        const auto& stats = at(jdef, "timings");
        const auto& positions = at(stats, "mtp_positions").as_array();
        CHECK(positions.size() == 3);
        CHECK(at(stats, "verification_ms").as_double() >= 0);
        int64_t reached_limit = get_int(stats, "verification_steps");
        int64_t proposed = 0, accepted = 0;
        for (const auto& counts : positions) {
            const auto reached = get_int(counts, "reached");
            CHECK(reached <= reached_limit && reached <= get_int(counts, "proposed"));
            reached_limit = get_int(counts, "accepted");
            CHECK(reached_limit >= 0 && reached_limit <= reached);
            proposed += get_int(counts, "proposed");
            accepted += reached_limit;
        }
        CHECK(proposed <= get_int(stats, "speculative_drafted"));
        CHECK(accepted <= get_int(stats, "speculative_accepted"));

        // Explicit reasoning_effort="off" suppresses thinking and omits reasoning_content
        const std::string body_off = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 6,
            "reasoning_effort": "off",
            "temperature": 0.0,
            "messages": [
                {"role":"system","content":"Reply directly."},
                {"role":"user","content":"909"}
            ]
        })";
        auto rp = http_call(guard.port, "POST", "/v1/chat/completions", body_off);
        CHECK(rp.status == 200);
        JsonValue jp;
        CHECK(parse_json(rp.body, jp));
        CHECK(get_string(at(jp, "timings"), "reasoning_effort") == "off");
        CHECK(!at(at(at(jp, "choices"), 0), "message").contains("reasoning_content"));
    }

    // 3. Context overflow returns HTTP 400 with OpenAI code: context_length_exceeded
    {
        std::string big_text;
        for (int i = 0; i < 400; ++i) big_text += "alpha beta gamma delta epsilon ";
        JsonValue req = JsonValue::make_object();
        req.set("model", "Qwen4-35B-A3B-EXL3-16GB");
        req.set("max_tokens", 16);
        JsonValue msgs = JsonValue::make_array();
        JsonValue u = JsonValue::make_object();
        u.set("role", "user");
        u.set("content", big_text);
        msgs.push_back(std::move(u));
        req.set("messages", std::move(msgs));

        auto r = http_call(guard.port, "POST", "/v1/chat/completions", dump_json(req));
        CHECK(r.status == 400);
        JsonValue ej;
        CHECK(parse_json(r.body, ej));
        CHECK(get_string(at(ej, "error"), "code") == "context_length_exceeded");
        CHECK(get_string(at(ej, "error"), "type") == "invalid_request_error");
        CHECK(is_null(at(at(ej, "error"), "param")));
    }

    // 4. Client disconnect mid-stream triggers clean abort without crashing
    {
        int fd = connect_loopback(guard.port);
        CHECK(fd >= 0);
        const std::string body =
            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":120,"stream":true,"messages":[{"role":"user","content":"Count"}]})";
        std::ostringstream req;
        req << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            << "Content-Type: application/json\r\nContent-Length: " << body.size()
            << "\r\nConnection: close\r\n\r\n" << body;
        CHECK(send_raw(fd, req.str()));
        char buf[512];
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        CHECK(n > 0);
        ::close(fd);
        // Subsequent request still succeeds cleanly
        auto ok_after = http_call(guard.port, "GET", "/health");
        CHECK(ok_after.status == 200);
    }

    // 5. Chat Completions with conversation binding + tool_choice="none" & forced function
    {
        auto r_conv = http_call(guard.port, "POST", "/v1/conversations",
                                R"({"items":[{"type":"message","role":"user","content":"Remember ALPHA-7"}]})");
        CHECK(r_conv.status == 200);
        JsonValue cj;
        CHECK(parse_json(r_conv.body, cj));
        const std::string cid = get_string(cj, "id");

        const std::string body =
            "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"max_tokens\":4,\"conversation\":\"" + cid +
            "\",\"tools\":[{\"type\":\"function\",\"name\":\"fn_a\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}],"
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"fn_a\"}},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Turn 2\"}]}";
        auto rc = http_call(guard.port, "POST", "/v1/chat/completions", body);
        CHECK(rc.status == 200);

        auto items_r = http_call(guard.port, "GET", "/v1/conversations/" + cid + "/items?order=asc");
        CHECK(items_r.status == 200);
        JsonValue ij;
        CHECK(parse_json(items_r.body, ij));
        CHECK(at(ij, "data").size() >= 3);  // initial + Turn 2 user + assistant
        (void)http_call(guard.port, "DELETE", "/v1/conversations/" + cid);
    }

    std::printf("[TEST_OPENAI_CHAT_AND_COMPLETIONS] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

// ============================================================================
// 3. Multimodal PNG, WebP, BMP, JPEG Across All 3 Protocols + Prefix Isolation
// ============================================================================

bool test_multimodal_formats_and_protocols(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;
    eng.clear_prefix_cache();
    eng.reset_prefix_cache_stats();

    HttpServerConfig default_cfg;
    CHECK(default_cfg.max_output_tokens == 65536);
    CHECK(default_cfg.default_thinking_effort == "high");

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.max_context_tokens = 2048;
    scfg.max_output_tokens = 64;
    scfg.synthetic_mode = true;

    Qwen4VisionEncoder vis;
    vis.init_synthetic();
    TestServerGuard guard(eng, tok, scfg, &vis);

    auto red_png = make_solid_png(128, 128, 255, 0, 0);
    auto blue_png = make_solid_png(128, 128, 0, 0, 255);
    auto red_webp = make_solid_webp(128, 128, 255, 0, 0);
    auto red_bmp = make_solid_bmp(128, 128, 255, 0, 0);
    auto red_jpg = read_file_bytes("scripts/omp_test_assets/red_128.jpg");
    CHECK(!red_jpg.empty());

    struct ImgCase {
        const char* label;
        const char* mime;
        std::string b64;
    };
    const std::vector<ImgCase> cases = {
        {"png", "image/png", b64_encode(red_png)},
        {"webp", "image/webp", b64_encode(red_webp)},
        {"bmp", "image/bmp", b64_encode(red_bmp)},
        {"jpeg", "image/jpeg", b64_encode(red_jpg)},
    };

    for (const auto& ic : cases) {
        const std::string data_uri = std::string("data:") + ic.mime + ";base64," + ic.b64;

        // OpenAI Chat Completions
        {
            std::string body =
                R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":4,"messages":[{"role":"user","content":[{"type":"text","text":"Describe: "},{"type":"image_url","image_url":{"url":")" +
                data_uri + R"("}}]}]})";
            auto r = http_call(guard.port, "POST", "/v1/chat/completions", body);
            CHECK(r.status == 200);
            CHECK(eng.last_rope_delta() < 0);
        }

        // OpenAI Responses
        {
            std::string body =
                R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_output_tokens":4,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Describe: "},{"type":"input_image","image_url":")" +
                data_uri + R"("}]}]})";
            auto r = http_call(guard.port, "POST", "/v1/responses", body);
            CHECK(r.status == 200);
            CHECK(eng.last_rope_delta() < 0);
        }

        // Anthropic Messages (base64 source)
        {
            std::string body =
                R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":4,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":")" +
                std::string(ic.mime) + R"(","data":")" + ic.b64 +
                R"("}},{"type":"text","text":"Describe."}]}]})";
            auto r = http_call(guard.port, "POST", "/v1/messages", body);
            CHECK(r.status == 200);
            CHECK(eng.last_rope_delta() < 0);
        }
    }

    // Prefix cache isolation between different images (same dimensions/tokens, different pixels)
    eng.clear_prefix_cache();
    auto make_img_req = [&](const std::string& b64, const std::string& q) {
        return std::string(
            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":4,"messages":[{"role":"system","content":"Vision assistant."},{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)") +
            b64 + R"("}},{"type":"text","text":")" + q + R"("}]}]})";
    };
    auto r1 = http_call(guard.port, "POST", "/v1/chat/completions", make_img_req(b64_encode(red_png), "Q1"));
    auto r2 = http_call(guard.port, "POST", "/v1/chat/completions", make_img_req(b64_encode(red_png), "Q1"));
    auto r3 = http_call(guard.port, "POST", "/v1/chat/completions", make_img_req(b64_encode(blue_png), "Q1"));
    CHECK(r1.status == 200 && r2.status == 200 && r3.status == 200);
    JsonValue j1, j2, j3;
    CHECK(parse_json(r1.body, j1) && parse_json(r2.body, j2) && parse_json(r3.body, j3));
    const int64_t c1 = get_int(at(at(j1, "usage"), "prompt_tokens_details"), "cached_tokens");
    const int64_t c2 = get_int(at(at(j2, "usage"), "prompt_tokens_details"), "cached_tokens");
    const int64_t c3 = get_int(at(at(j3, "usage"), "prompt_tokens_details"), "cached_tokens");
    CHECK(c1 == 0);
    CHECK(c2 >= 64);  // Same red image hit all visual + text tokens!
    CHECK(c3 < 64);   // Different blue image MUST NOT hit red image's 64 visual tokens!

    // Remote URL rejected (zero-network policy)
    {
        auto r_net = http_call(
            guard.port, "POST", "/v1/chat/completions",
            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":4,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/test.png"}}]}]})");
        CHECK(r_net.status == 400);
    }

    std::printf("[TEST_MULTIMODAL_ALL_FORMATS] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

// An agent sends all screenshots of the conversation again with each request, and there can be dozens of them.
bool test_vision_cache(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;
    eng.clear_prefix_cache();

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.max_context_tokens = 2048;
    scfg.max_output_tokens = 64;
    scfg.synthetic_mode = true;

    Qwen4VisionEncoder vis;
    vis.init_synthetic();
    TestServerGuard guard(eng, tok, scfg, &vis);

    constexpr int kPrompts = 5, kImages = 8;
    auto prompt = [&](int first, const char* scheme = "data:") {
        std::string body = R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":[)";
        for (int i = first; i < first + kImages; ++i) {
            body += std::string(R"({"type":"image_url","image_url":{"url":")") + scheme + "image/png;base64," +
                    b64_encode(make_solid_png(64, 64, static_cast<uint8_t>(5 * i), 128, 0)) + R"("}},)";
        }
        return body + R"({"type":"text","text":"Compare."}]}]})";
    };
    auto cache_stat = [&](const char* key) {
        JsonValue j;
        CHECK(parse_json(http_call(guard.port, "GET", "/v1/metrics", "").body, j));
        return get_int(at(j, "vision_cache"), key);
    };
    auto text = [&](const RawHttpReply& r) {
        JsonValue j;
        CHECK(r.status == 200 && parse_json(r.body, j));
        const JsonValue* choices = j.find("choices");
        return choices ? dump_json(*choices) : std::string();
    };

    // The second round comes from the cache, with the same answers.
    std::vector<std::string> answers;
    for (int round = 0; round < 2; ++round) {
        eng.clear_prefix_cache();
        for (int p = 0; p < kPrompts; ++p) {
            const std::string answer = text(http_call(guard.port, "POST", "/v1/chat/completions", prompt(p * kImages)));
            if (round == 0) answers.push_back(answer);
            else CHECK(answer == answers[static_cast<size_t>(p)]);
        }
        CHECK(cache_stat("encoded_images") == kPrompts * kImages);
        CHECK(cache_stat("hits") == round * kPrompts * kImages);
    }
    CHECK(http_call(guard.port, "POST", "/v1/chat/completions", prompt(0, "DATA:")).status == 200);
    CHECK(cache_stat("encoded_images") == kPrompts * kImages);

    // Connections look images up while another request adds new ones.
    std::vector<std::thread> clients;
    std::atomic<int> served{0};
    for (int c = 0; c < 4; ++c) {
        clients.emplace_back([&, c]() {
            for (int i = 0; i < 3; ++i) {
                served += http_call(guard.port, "POST", "/v1/chat/completions", prompt(3 * (c + i))).status == 200;
            }
        });
    }
    for (auto& c : clients) c.join();
    CHECK(served == 12);

    std::printf("[TEST_VISION_CACHE] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

// ============================================================================
// 4. OpenAI Conversations API CRUD + Mid-Insertion + PATCH/DELETE + Compaction
// ============================================================================

bool test_openai_conversations_api(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;

    HttpServerConfig default_cfg;
    CHECK(default_cfg.max_output_tokens == 65536);
    CHECK(default_cfg.default_thinking_effort == "high");

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.max_context_tokens = 2048;
    scfg.max_output_tokens = 128;
    scfg.synthetic_mode = true;

    TestServerGuard guard(eng, tok, scfg);

    // 1. Create conversation with metadata + 2 initial items
    auto rc = http_call(guard.port, "POST", "/v1/conversations",
                        R"({"metadata":{"owner":"bob","env":"test"},"items":[{"type":"message","role":"user","content":"Item A"},{"type":"message","role":"user","content":"Item C"}]})");
    CHECK(rc.status == 200);
    JsonValue cj;
    CHECK(parse_json(rc.body, cj));
    const std::string conv_id = get_string(cj, "id");
    CHECK(conv_id.rfind("conv_", 0) == 0);
    CHECK(get_string(at(cj, "metadata"), "owner") == "bob");

    // 2. Update metadata (PATCH null deletes key) & GET conversation
    auto rmeta = http_call(guard.port, "POST", "/v1/conversations/" + conv_id,
                           R"({"metadata":{"env":"prod","owner":null}})");
    CHECK(rmeta.status == 200);
    JsonValue mj;
    CHECK(parse_json(rmeta.body, mj));
    CHECK(!at(mj, "metadata").contains("owner"));
    CHECK(get_string(at(mj, "metadata"), "env") == "prod");

    // 3. List conversations
    auto rlist_c = http_call(guard.port, "GET", "/v1/conversations?limit=10&order=desc");
    CHECK(rlist_c.status == 200);
    JsonValue lcj;
    CHECK(parse_json(rlist_c.body, lcj));
    CHECK(get_string(lcj, "object") == "list" && !at(lcj, "data").empty());

    // 4. List initial items
    auto ri0 = http_call(guard.port, "GET", "/v1/conversations/" + conv_id + "/items?order=asc");
    CHECK(ri0.status == 200);
    JsonValue li0;
    CHECK(parse_json(ri0.body, li0));
    CHECK(at(li0, "data").size() == 2);
    const std::string id_a = get_string(at(at(li0, "data"), 0), "id");
    const std::string id_c = get_string(at(at(li0, "data"), 1), "id");

    // 5. Mid-insert by index=1, after_item_id, before_item_id
    auto r_idx = http_call(guard.port, "POST", "/v1/conversations/" + conv_id + "/items",
                           R"({"index":1,"items":[{"type":"message","role":"user","content":"Item B_idx"}]})");
    CHECK(r_idx.status == 200);
    JsonValue idxj;
    CHECK(parse_json(r_idx.body, idxj));
    const std::string id_b = get_string(at(at(idxj, "data"), 0), "id");

    auto r_after = http_call(guard.port, "POST", "/v1/conversations/" + conv_id + "/items",
                             "{\"after_item_id\":\"" + id_b +
                                 "\",\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"Item B2_after\"}]}");
    CHECK(r_after.status == 200);
    JsonValue aftj;
    CHECK(parse_json(r_after.body, aftj));
    const std::string id_b2 = get_string(at(at(aftj, "data"), 0), "id");

    auto r_before = http_call(guard.port, "POST", "/v1/conversations/" + conv_id + "/items",
                              "{\"before_item_id\":\"" + id_c +
                                  "\",\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"Item B3_before\"}]}");
    CHECK(r_before.status == 200);

    // Invalid anchor -> 400
    auto r_bad = http_call(guard.port, "POST", "/v1/conversations/" + conv_id + "/items",
                           R"({"index":999,"items":[{"type":"message","role":"user","content":"X"}]})");
    CHECK(r_bad.status == 400);

    // Verify order & pagination (limit + after)
    auto ri1 = http_call(guard.port, "GET", "/v1/conversations/" + conv_id + "/items?order=asc&limit=10");
    CHECK(ri1.status == 200);
    JsonValue li1;
    CHECK(parse_json(ri1.body, li1));
    CHECK(at(li1, "data").size() == 5);
    CHECK(get_string(at(at(li1, "data"), 0), "content") == "Item A");
    CHECK(get_string(at(at(li1, "data"), 1), "content") == "Item B_idx");
    CHECK(get_string(at(at(li1, "data"), 2), "content") == "Item B2_after");
    CHECK(get_string(at(at(li1, "data"), 3), "content") == "Item B3_before");
    CHECK(get_string(at(at(li1, "data"), 4), "content") == "Item C");

    auto ripage = http_call(guard.port, "GET",
                            "/v1/conversations/" + conv_id + "/items?order=asc&limit=2&after=" + id_a);
    CHECK(ripage.status == 200);
    JsonValue pagej;
    CHECK(parse_json(ripage.body, pagej));
    CHECK(at(pagej, "data").size() == 2 && get_bool(pagej, "has_more") == true);
    CHECK(get_string(at(at(pagej, "data"), 0), "id") == id_b);

    // 6. GET, PATCH, DELETE item
    auto rpatch = http_call(guard.port, "PATCH",
                            "/v1/conversations/" + conv_id + "/items/" + id_c,
                            R"({"content":"Item C_PATCHED","metadata":{"edited":true}})");
    CHECK(rpatch.status == 200);
    auto rget_i = http_call(guard.port, "GET", "/v1/conversations/" + conv_id + "/items/" + id_c);
    CHECK(rget_i.status == 200);
    JsonValue igj;
    CHECK(parse_json(rget_i.body, igj));
    CHECK(get_string(igj, "content") == "Item C_PATCHED");
    CHECK(get_bool(at(igj, "metadata"), "edited") == true);

    auto rdel_i = http_call(guard.port, "DELETE", "/v1/conversations/" + conv_id + "/items/" + id_b2);
    CHECK(rdel_i.status == 200);
    auto rget_gone = http_call(guard.port, "GET", "/v1/conversations/" + conv_id + "/items/" + id_b2);
    CHECK(rget_gone.status == 404);

    // 7. Add noisy log & compact conversation -> reduces item count and chars while preserving keys
    std::string long_log = "Log status check nominal. ";
    for (int i = 0; i < 20; ++i) long_log += "Log status check nominal. ";
    auto radd_log = http_call(guard.port, "POST", "/v1/conversations/" + conv_id + "/items",
                              R"({"items":[{"type":"message","role":"user","content":")" + long_log +
                                  R"("},{"type":"message","role":"user","content":"Secret TOKEN-KEY-9941"}]})");
    CHECK(radd_log.status == 200);

    auto rcmp = http_call(guard.port, "POST", "/v1/conversations/" + conv_id + "/compact", "{}");
    CHECK(rcmp.status == 200);
    JsonValue cmpj;
    CHECK(parse_json(rcmp.body, cmpj));
    CHECK(get_int(cmpj, "items_before") == 6);
    CHECK(get_int(cmpj, "items_after") == 1);
    const std::string cmp_txt = get_string(at(at(cmpj, "data"), 0), "summary");
    CHECK(cmp_txt.find("TOKEN-KEY-9941") != std::string::npos);

    // 8. Delete conversation
    auto rdel_c = http_call(guard.port, "DELETE", "/v1/conversations/" + conv_id);
    CHECK(rdel_c.status == 200);
    auto rget_c_gone = http_call(guard.port, "GET", "/v1/conversations/" + conv_id);
    CHECK(rget_c_gone.status == 404);

    std::printf("[TEST_OPENAI_CONVERSATIONS_API] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

// ============================================================================
// 5. OpenAI Responses API (Chaining, SSE, input_tokens, Truncation, Compact)
// ============================================================================

bool test_openai_responses_api(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;

    HttpServerConfig default_cfg;
    CHECK(default_cfg.max_output_tokens == 65536);
    CHECK(default_cfg.default_thinking_effort == "high");

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.max_context_tokens = 512;
    scfg.max_output_tokens = 128;
    scfg.synthetic_mode = true;

    TestServerGuard guard(eng, tok, scfg);

    // 1. POST /v1/responses + GET /v1/responses/{id} + GET .../input_items + previous_response_id chain
    auto r1 = http_call(guard.port, "POST", "/v1/responses",
                        R"({"model":"Qwen4-35B-A3B-EXL3-16GB","instructions":"Be terse.","input":"Turn 1 alpha","max_output_tokens":6,"store":true})");
    CHECK(r1.status == 200);
    JsonValue j1;
    CHECK(parse_json(r1.body, j1));
    const std::string id1 = get_string(j1, "id");
    CHECK(id1.rfind("resp_", 0) == 0);
    CHECK(get_string(j1, "object") == "response");
    CHECK(get_string(j1, "status") == "completed" || get_string(j1, "status") == "incomplete");
    const int64_t in1 = get_int(at(j1, "usage"), "input_tokens");

    auto rg1 = http_call(guard.port, "GET", "/v1/responses/" + id1);
    CHECK(rg1.status == 200);
    auto rii1 = http_call(guard.port, "GET", "/v1/responses/" + id1 + "/input_items");
    CHECK(rii1.status == 200);
    JsonValue ii1;
    CHECK(parse_json(rii1.body, ii1));
    CHECK(at(ii1, "data").size() == 1);

    // Chain turn 2 via previous_response_id + tools + function_call_output + reasoning
    auto r2 = http_call(guard.port, "POST", "/v1/responses",
                        "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"previous_response_id\":\"" + id1 +
                            "\",\"reasoning\":{\"effort\":\"low\"},\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"Turn 2 beta\"}],\"max_output_tokens\":6}");
    CHECK(r2.status == 200);
    JsonValue j2;
    CHECK(parse_json(r2.body, j2));
    const std::string id2 = get_string(j2, "id");
    const int64_t in2 = get_int(at(j2, "usage"), "input_tokens");
    CHECK(in2 > in1);
    bool has_reasoning_item = false;
    for (const auto& it : at(j2, "output").as_array()) {
        if (get_string(it, "type") == "reasoning") has_reasoning_item = true;
    }
    CHECK(has_reasoning_item);

    // Mutual exclusivity of previous_response_id & conversation -> 400
    auto r_excl = http_call(guard.port, "POST", "/v1/responses",
                            "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"previous_response_id\":\"" + id1 +
                                "\",\"conversation\":\"conv_1\",\"input\":\"hi\"}");
    CHECK(r_excl.status == 400);

    auto rdel = http_call(guard.port, "DELETE", "/v1/responses/" + id2);
    CHECK(rdel.status == 200);
    auto rget_del = http_call(guard.port, "GET", "/v1/responses/" + id2);
    CHECK(rget_del.status == 404);

    // 2. SSE streaming with monotonic sequence_number and mandatory terminal response.completed/incomplete
    {
        auto rs = http_call(
            guard.port, "POST", "/v1/responses",
            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","stream":true,"reasoning":{"effort":"low"},"input":"Stream test","max_output_tokens":6})");
        CHECK(rs.status == 200);
        auto evs = parse_sse_events(rs.body);
        CHECK(!evs.empty());
        int64_t prev_seq = -1;
        bool saw_created = false, saw_added = false, saw_reas_delta = false, saw_terminal = false;
        for (const auto& ev : evs) {
            CHECK(ev.has_json);
            if (!ev.has_json) continue;
            const int64_t sq = get_int(ev.data, "sequence_number", -1);
            CHECK(sq == prev_seq + 1);
            prev_seq = sq;
            const std::string t = get_string(ev.data, "type");
            if (t == "response.created") saw_created = true;
            if (t == "response.output_item.added") saw_added = true;
            if (t == "response.reasoning_text.delta") saw_reas_delta = true;
            if (t == "response.completed" || t == "response.incomplete") saw_terminal = true;
        }
        CHECK(saw_created && saw_added && saw_reas_delta && saw_terminal);
    }

    // 3. POST /v1/responses/input_tokens
    {
        auto it1 = http_call(guard.port, "POST", "/v1/responses/input_tokens",
                             R"({"model":"Qwen4-35B-A3B-EXL3-16GB","input":"Short"})");
        auto it2 = http_call(guard.port, "POST", "/v1/responses/input_tokens",
                             R"({"model":"Qwen4-35B-A3B-EXL3-16GB","input":"Short alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"})");
        CHECK(it1.status == 200 && it2.status == 200);
        JsonValue j1t, j2t;
        CHECK(parse_json(it1.body, j1t) && parse_json(it2.body, j2t));
        CHECK(get_int(j2t, "input_tokens") > get_int(j1t, "input_tokens"));
    }

    // 4. Truncation: "disabled" -> 400 overflow; "auto" -> 200 trimmed fit!
    {
        JsonValue items = JsonValue::make_array();
        for (int i = 0; i < 40; ++i) {
            JsonValue um = JsonValue::make_object();
            um.set("type", "message");
            um.set("role", "user");
            um.set("content", "Turn " + std::to_string(i) + ": alpha beta gamma delta epsilon zeta eta theta iota kappa.");
            items.push_back(std::move(um));
        }
        JsonValue body = JsonValue::make_object();
        body.set("model", "Qwen4-35B-A3B-EXL3-16GB");
        body.set("input", items);
        body.set("max_output_tokens", 16);
        body.set("truncation", "disabled");
        auto r_dis = http_call(guard.port, "POST", "/v1/responses", dump_json(body));
        CHECK(r_dis.status == 400);
        JsonValue ej;
        CHECK(parse_json(r_dis.body, ej));
        CHECK(get_string(at(ej, "error"), "code") == "context_length_exceeded");

        body.set("truncation", "auto");
        auto r_auto = http_call(guard.port, "POST", "/v1/responses", dump_json(body));
        CHECK(r_auto.status == 200);
    }

    // 5. POST /v1/responses/compact + replay output into /v1/responses
    {
        auto rc = http_call(
            guard.port, "POST", "/v1/responses/compact",
            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","instructions":"Keep codes","input":[{"type":"message","role":"user","content":"Primary key COMPACT-KEY-7712"},{"type":"message","role":"assistant","content":"Saved COMPACT-KEY-7712"}]})");
        CHECK(rc.status == 200);
        JsonValue cj;
        CHECK(parse_json(rc.body, cj));
        CHECK(!at(cj, "output").empty());
        const auto& citem = at(at(cj, "output"), 0);
        CHECK(get_string(citem, "type") == "compaction");
        CHECK(!get_string(citem, "encrypted_content").empty());
        CHECK(at(cj, "usage").contains("input_tokens") && at(cj, "usage").contains("output_tokens"));

        JsonValue follow = JsonValue::make_object();
        follow.set("model", "Qwen4-35B-A3B-EXL3-16GB");
        follow.set("max_output_tokens", 4);
        JsonValue fi = at(cj, "output");
        JsonValue uq = JsonValue::make_object();
        uq.set("type", "message");
        uq.set("role", "user");
        uq.set("content", "Repeat the key");
        fi.push_back(std::move(uq));
        follow.set("input", std::move(fi));
        auto rf = http_call(guard.port, "POST", "/v1/responses", dump_json(follow));
        CHECK(rf.status == 200);

        // A replayed summary has the same prompt as an earlier assistant turn.
        // System instructions and assistant turns have different framing.
        JsonValue replay;
        CHECK(parse_json(rf.body, replay));
        JsonValue prior = JsonValue::make_object();
        prior.set("type", "message");
        prior.set("role", "assistant");
        prior.set("content", "Previous conversation summary:\n" + get_string(citem, "summary"));
        follow["input"].as_array_mut().front() = std::move(prior);
        auto count = http_call(guard.port, "POST", "/v1/responses/input_tokens", dump_json(follow));
        CHECK(count.status == 200);
        JsonValue expected;
        CHECK(parse_json(count.body, expected));
        CHECK(get_int(at(replay, "usage"), "input_tokens") == get_int(expected, "input_tokens"));

        // Long coding-agent system prompt in `instructions` does not drown out key facts on /responses/compact
        const std::string long_inst(1600, 'A');
        JsonValue cmp_req = JsonValue::make_object();
        cmp_req.set("model", "Qwen4-35B-A3B-EXL3-16GB");
        cmp_req.set("instructions", long_inst);
        JsonValue cmp_in = JsonValue::make_array();
        JsonValue u1 = JsonValue::make_object();
        u1.set("type", "message");
        u1.set("role", "user");
        u1.set("content", "Record deployment DB host: db-aurora-42");
        cmp_in.push_back(std::move(u1));
        JsonValue a1 = JsonValue::make_object();
        a1.set("type", "message");
        a1.set("role", "assistant");
        a1.set("content", "OK");
        cmp_in.push_back(std::move(a1));
        cmp_req.set("input", std::move(cmp_in));
        auto rc_long = http_call(guard.port, "POST", "/v1/responses/compact", dump_json(cmp_req));
        CHECK(rc_long.status == 200);
        JsonValue clj;
        CHECK(parse_json(rc_long.body, clj));
        CHECK(!at(clj, "output").empty());
        const auto& clitem = at(at(clj, "output"), 0);
        CHECK(get_string(clitem, "type") == "compaction");
        CHECK(get_string(clitem, "encrypted_content").find("db-aurora-42") != std::string::npos);
        CHECK(get_string(clitem, "encrypted_content").find(long_inst.substr(0, 40)) == std::string::npos);
    }

    // 6. Conversation binding + item_reference in POST /v1/responses
    {
        auto r_conv = http_call(guard.port, "POST", "/v1/conversations",
                                R"({"items":[{"id":"item_ref_1","type":"message","role":"user","content":"Stored ref fact BETA-55"}]})");
        CHECK(r_conv.status == 200);
        JsonValue cj;
        CHECK(parse_json(r_conv.body, cj));
        const std::string cid = get_string(cj, "id");

        auto rr = http_call(
            guard.port, "POST", "/v1/responses",
            "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"conversation\":{\"id\":\"" + cid +
                "\"},\"input\":[{\"type\":\"item_reference\",\"id\":\"item_ref_1\"},{\"type\":\"message\",\"role\":\"user\",\"content\":\"Recall\"}],\"max_output_tokens\":4}");
        CHECK(rr.status == 200);
        (void)http_call(guard.port, "DELETE", "/v1/conversations/" + cid);
    }

    std::printf("[TEST_OPENAI_RESPONSES_API] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

// ============================================================================
// 6. Anthropic Messages API (Messages, count_tokens, Thinking+Sig, Compaction, Overflow)
// ============================================================================

bool test_anthropic_messages_api(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;

    HttpServerConfig default_cfg;
    CHECK(default_cfg.max_output_tokens == 65536);
    CHECK(default_cfg.default_thinking_effort == "high");

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.max_context_tokens = 512;
    scfg.max_output_tokens = 128;
    scfg.synthetic_mode = true;

    TestServerGuard guard(eng, tok, scfg);

    // 1. Non-streaming with system blocks, tool_use + tool_result + thinking + redacted_thinking + signature
    {
        const std::string body = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 8,
            "system": [{"type":"text","text":"System rule A"}],
            "tools": [{"name":"read_file","description":"Read file","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}],
            "thinking": {"type":"enabled","budget_tokens":1024},
            "messages": [
                {"role":"user","content":"Read foo.txt"},
                {"role":"assistant","content":[{"type":"thinking","thinking":"Checking","signature":"sig_old"},{"type":"redacted_thinking","data":"abc"},{"type":"tool_use","id":"tu_1","name":"read_file","input":{"path":"foo.txt"}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"tu_1","content":"hello world"}]}
            ]
        })";
        auto r = http_call(guard.port, "POST", "/v1/messages", body,
                           {{"anthropic-version", "2023-06-01"}});
        CHECK(r.status == 200);
        JsonValue j;
        CHECK(parse_json(r.body, j));
        CHECK(get_string(j, "id").rfind("msg_", 0) == 0);
        CHECK(get_string(j, "type") == "message");
        CHECK(get_string(j, "role") == "assistant");
        bool saw_thinking_sig = false;
        for (const auto& blk : at(j, "content").as_array()) {
            if (get_string(blk, "type") == "thinking" && !get_string(blk, "signature").empty()) {
                saw_thinking_sig = true;
            }
        }
        CHECK(saw_thinking_sig);
        CHECK(j.contains("usage") && at(j, "usage").contains("input_tokens") &&
              at(j, "usage").contains("output_tokens"));
    }

    // 2. Strict Anthropic SSE with thinking_delta + signature_delta
    {
        const std::string body = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 6,
            "stream": true,
            "thinking": {"type":"enabled","budget_tokens":1024},
            "messages": [{"role":"user","content":"Think carefully"}]
        })";
        auto rs = http_call(guard.port, "POST", "/v1/messages", body,
                            {{"anthropic-version", "2023-06-01"}});
        CHECK(rs.status == 200);
        auto evs = parse_sse_events(rs.body);
        bool saw_start = false, saw_bstart = false, saw_tdelta = false, saw_sdelta = false,
             saw_bstop = false, saw_mdelta = false, saw_mstop = false;
        for (const auto& ev : evs) {
            CHECK(ev.has_json);
            if (!ev.has_json) continue;
            CHECK(ev.event == get_string(ev.data, "type"));
            if (ev.event == "message_start") saw_start = true;
            if (ev.event == "content_block_start") saw_bstart = true;
            if (ev.event == "content_block_delta") {
                const std::string dt = get_string(at(ev.data, "delta"), "type");
                if (dt == "thinking_delta") saw_tdelta = true;
                if (dt == "signature_delta" && !get_string(at(ev.data, "delta"), "signature").empty()) {
                    saw_sdelta = true;
                }
            }
            if (ev.event == "content_block_stop") saw_bstop = true;
            if (ev.event == "message_delta") saw_mdelta = true;
            if (ev.event == "message_stop") saw_mstop = true;
        }
        CHECK(saw_start && saw_bstart && saw_tdelta && saw_sdelta && saw_bstop && saw_mdelta && saw_mstop);
    }

    // 3. POST /v1/messages/count_tokens
    {
        auto c1 = http_call(guard.port, "POST", "/v1/messages/count_tokens",
                            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","messages":[{"role":"user","content":"Hi"}]})");
        auto c2 = http_call(guard.port, "POST", "/v1/messages/count_tokens",
                            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","system":"System instructions","messages":[{"role":"user","content":"Hi alpha beta gamma delta epsilon zeta eta theta"}]})");
        CHECK(c1.status == 200 && c2.status == 200);
        JsonValue j1, j2;
        CHECK(parse_json(c1.body, j1) && parse_json(c2.body, j2));
        CHECK(get_int(j1, "input_tokens") > 0 && get_int(j2, "input_tokens") > get_int(j1, "input_tokens"));
    }

    // 4. Anthropic native compaction (both non-streaming & streaming)
    {
        const std::string cmp_body = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 128,
            "compaction": {"type":"summarize"},
            "messages": [
                {"role":"user","content":"Remember SECRET-ANT-4096"},
                {"role":"assistant","content":"Saved SECRET-ANT-4096"}
            ]
        })";
        auto rc = http_call(guard.port, "POST", "/v1/messages", cmp_body,
                            {{"anthropic-version", "2023-06-01"},
                             {"anthropic-beta", "compact-2026-09-04"}});
        CHECK(rc.status == 200);
        JsonValue cj;
        CHECK(parse_json(rc.body, cj));
        CHECK(get_string(cj, "stop_reason") == "compaction");
        CHECK(get_string(at(at(cj, "content"), 0), "type") == "compaction");
        CHECK(get_string(at(at(cj, "content"), 0), "content").find("SECRET-ANT-4096") != std::string::npos);

        const std::string cmp_stream_body = R"({
            "model": "Qwen4-35B-A3B-EXL3-16GB",
            "max_tokens": 128,
            "stream": true,
            "compaction": {"type":"summarize"},
            "messages": [{"role":"user","content":"Remember STREAM-COMPACT-77"}]
        })";
        auto rcs = http_call(guard.port, "POST", "/v1/messages", cmp_stream_body,
                             {{"anthropic-version", "2023-06-01"},
                              {"anthropic-beta", "compact-2026-09-04"}});
        CHECK(rcs.status == 200);
        auto evs = parse_sse_events(rcs.body);
        bool saw_cmp_blk = false, saw_cmp_stop = false;
        for (const auto& ev : evs) {
            if (!ev.has_json) continue;
            if (ev.event == "content_block_start" &&
                get_string(at(ev.data, "content_block"), "type") == "compaction") {
                saw_cmp_blk = true;
            }
            if (ev.event == "message_delta" &&
                get_string(at(ev.data, "delta"), "stop_reason") == "compaction") {
                saw_cmp_stop = true;
            }
        }
        CHECK(saw_cmp_blk && saw_cmp_stop);
    }

    // 5. Anthropic context overflow error format: "prompt is too long: <P> tokens > <N> maximum"
    {
        std::string huge;
        for (int i = 0; i < 300; ++i) huge += "alpha beta gamma delta epsilon ";
        JsonValue req = JsonValue::make_object();
        req.set("model", "Qwen4-35B-A3B-EXL3-16GB");
        req.set("max_tokens", 16);
        JsonValue msgs = JsonValue::make_array();
        JsonValue u = JsonValue::make_object();
        u.set("role", "user");
        u.set("content", huge);
        msgs.push_back(std::move(u));
        req.set("messages", std::move(msgs));

        auto r = http_call(guard.port, "POST", "/v1/messages", dump_json(req));
        CHECK(r.status == 400);
        JsonValue ej;
        CHECK(parse_json(r.body, ej));
        CHECK(get_string(ej, "type") == "error");
        CHECK(get_string(at(ej, "error"), "type") == "invalid_request_error");
        const std::string emsg = get_string(at(ej, "error"), "message");
        CHECK(emsg.find("prompt is too long:") != std::string::npos);
        CHECK(emsg.find("tokens > 512 maximum") != std::string::npos);
    }

    std::printf("[TEST_ANTHROPIC_MESSAGES_API] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

bool test_generation_opt_out(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;
    HttpServerConfig cfg;
    cfg.port = 0;
    cfg.synthetic_mode = true;
    TestServerGuard guard(eng, tok, cfg);
    for (std::string path : {"/v1/chat/completions", "/v1/responses", "/v1/messages"}) {
        const auto stats = eng.prefix_cache_stats();
        const auto drafts = eng.speculative_drafted_total();
        const std::string input = path == "/v1/responses"
            ? R"("input":"List the days of the week.","max_output_tokens":8)"
            : R"("messages":[{"role":"user","content":"List the days of the week."}],"max_tokens":8)";
        auto response = http_call(guard.port, "POST", path,
            R"({"model":"Qwen4-35B-A3B-EXL3-16GB","use_prefix_cache":false,"use_speculative_decode":false,)"
            + input + "}", {{"anthropic-version", "2023-06-01"}});
        CHECK(response.status == 200);
        CHECK(eng.prefix_cache_stats().total_requests == stats.total_requests);
        CHECK(eng.prefix_cache_stats().snapshots_saved == stats.snapshots_saved);
        CHECK(eng.speculative_drafted_total() == drafts);
    }
    std::printf("[TEST_GENERATION_OPT_OUT] %s\n", g_failures == before ? "PASS" : "FAIL");
    return g_failures == before;
}

bool test_multi_model_routing_and_hotswap(Qwen4DecodeEngine& eng, const BpeTokenizer& tok) {
    const int before = g_failures;

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.model_name = "Qwen4-35B-A3B-EXL3-16GB";
    scfg.models = {
        {"Qwen4-35B-A3B-EXL3-16GB", "", true},
        {"Cyber-Frost-35B-EXL3-16GB", "", true},
    };
    scfg.max_context_tokens = 2048;
    scfg.max_output_tokens = 128;
    scfg.synthetic_mode = true;

    Qwen4VisionEncoder vis;
    vis.init_synthetic();
    TestServerGuard guard(eng, tok, scfg, &vis);

    std::atomic<int> switch_calls{0};
    std::atomic<bool> fail_next_switch{false};
    std::vector<std::string> switch_targets;
    std::mutex sw_mu;

    guard.server.set_model_switch_callback([&](const ModelSpec& target, std::string& err_out) -> bool {
        if (fail_next_switch.load(std::memory_order_relaxed)) {
            err_out = "Simulated VRAM load failure";
            return false;
        }
        ++switch_calls;
        {
            std::lock_guard<std::mutex> lk(sw_mu);
            switch_targets.push_back(target.id);
        }
        eng.clear_prefix_cache();
        eng.reset_ngram_draft_cache();
        return true;
    });

    // 1. /v1/models, /models, /v1/models/{id}, /health
    {
        for (const char* mpath : {"/v1/models", "/models"}) {
            auto mr = http_call(guard.port, "GET", mpath);
            CHECK(mr.status == 200);
            JsonValue mj;
            CHECK(parse_json(mr.body, mj));
            CHECK(mj.contains("data") && at(mj, "data").size() == 2);
            CHECK(get_string(at(at(mj, "data"), 0), "id") == "Qwen4-35B-A3B-EXL3-16GB");
            CHECK(get_string(at(at(mj, "data"), 1), "id") == "Cyber-Frost-35B-EXL3-16GB");
        }
        auto cf = http_call(guard.port, "GET", "/v1/models/Cyber-Frost-35B-EXL3-16GB");
        CHECK(cf.status == 200);
        JsonValue cfj;
        CHECK(parse_json(cf.body, cfj));
        CHECK(get_string(cfj, "id") == "Cyber-Frost-35B-EXL3-16GB");
        CHECK(get_bool(at(cfj, "metadata"), "active") == false);

        auto unk = http_call(guard.port, "GET", "/v1/models/does-not-exist");
        CHECK(unk.status == 404);

        auto hr = http_call(guard.port, "GET", "/health");
        CHECK(hr.status == 200);
        JsonValue hj;
        CHECK(parse_json(hr.body, hj));
        CHECK(get_string(hj, "active_model") == "Qwen4-35B-A3B-EXL3-16GB");
        CHECK(get_int(hj, "models_count") == 2);
    }

    // 2. Request to active model triggers 0 switches
    {
        auto r = http_call(guard.port, "POST", "/v1/chat/completions",
                           R"({"model":"Qwen4-35B-A3B-EXL3-16GB","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})");
        CHECK(r.status == 200);
        JsonValue rj;
        CHECK(parse_json(r.body, rj));
        CHECK(get_string(rj, "model") == "Qwen4-35B-A3B-EXL3-16GB");
        CHECK(switch_calls.load() == 0);
    }

    // 3. Switch to Cyber-Frost via Chat Completions, then stay on it across Responses & Anthropic
    {
        auto r = http_call(guard.port, "POST", "/v1/chat/completions",
                           R"({"model":"Cyber-Frost-35B-EXL3-16GB","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})");
        CHECK(r.status == 200);
        JsonValue rj;
        CHECK(parse_json(r.body, rj));
        CHECK(get_string(rj, "model") == "Cyber-Frost-35B-EXL3-16GB");
        CHECK(switch_calls.load() == 1);

        auto rr = http_call(guard.port, "POST", "/v1/responses",
                            R"({"model":"Cyber-Frost-35B-EXL3-16GB","input":"hi","max_output_tokens":4})");
        CHECK(rr.status == 200);
        JsonValue rrj;
        CHECK(parse_json(rr.body, rrj));
        CHECK(get_string(rrj, "model") == "Cyber-Frost-35B-EXL3-16GB");
        CHECK(switch_calls.load() == 1);  // no redundant swap

        auto ar = http_call(guard.port, "POST", "/v1/messages",
                            R"({"model":"Cyber-Frost-35B-EXL3-16GB","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})",
                            {{"anthropic-version", "2023-06-01"}});
        CHECK(ar.status == 200);
        JsonValue arj;
        CHECK(parse_json(ar.body, arj));
        CHECK(get_string(arj, "model") == "Cyber-Frost-35B-EXL3-16GB");
        CHECK(switch_calls.load() == 1);  // still 1!

        auto hr = http_call(guard.port, "GET", "/health");
        JsonValue hj;
        CHECK(parse_json(hr.body, hj));
        CHECK(get_string(hj, "active_model") == "Cyber-Frost-35B-EXL3-16GB");
    }

    // 4. Unknown model returns 404 across OpenAI and Anthropic routes
    {
        auto uo = http_call(guard.port, "POST", "/v1/chat/completions",
                            R"({"model":"nonexistent-model","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})");
        CHECK(uo.status == 404);
        JsonValue uoj;
        CHECK(parse_json(uo.body, uoj));
        CHECK(get_string(at(uoj, "error"), "code") == "model_not_found");

        auto ur = http_call(guard.port, "POST", "/v1/responses",
                            R"({"model":"nonexistent-model","input":"hi","max_output_tokens":4})");
        CHECK(ur.status == 404);

        auto ua = http_call(guard.port, "POST", "/v1/messages",
                            R"({"model":"nonexistent-model","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})",
                            {{"anthropic-version", "2023-06-01"}});
        CHECK(ua.status == 404);
        JsonValue uaj;
        CHECK(parse_json(ua.body, uaj));
        CHECK(get_string(at(uaj, "error"), "type") == "not_found_error");
    }

    // 5. Failed switch returns HTTP 500 JSON (including streaming!) and preserves active_model
    {
        fail_next_switch.store(true, std::memory_order_relaxed);
        auto f_stream = http_call(guard.port, "POST", "/v1/chat/completions",
                                  R"({"model":"Qwen4-35B-A3B-EXL3-16GB","stream":true,"max_tokens":4,"messages":[{"role":"user","content":"hi"}]})");
        CHECK(f_stream.status == 500);
        JsonValue fsj;
        CHECK(parse_json(f_stream.body, fsj));
        CHECK(get_string(at(fsj, "error"), "code") == "model_switch_failed");

        auto f_ant = http_call(guard.port, "POST", "/v1/messages",
                               R"({"model":"Qwen4-35B-A3B-EXL3-16GB","stream":true,"max_tokens":4,"messages":[{"role":"user","content":"hi"}]})",
                               {{"anthropic-version", "2023-06-01"}});
        CHECK(f_ant.status == 500);
        JsonValue faj;
        CHECK(parse_json(f_ant.body, faj));
        CHECK(get_string(at(faj, "error"), "type") == "api_error");

        auto hr = http_call(guard.port, "GET", "/health");
        JsonValue hj;
        CHECK(parse_json(hr.body, hj));
        CHECK(get_string(hj, "active_model") == "Cyber-Frost-35B-EXL3-16GB");

        fail_next_switch.store(false, std::memory_order_relaxed);
    }

    // 6. Switch back to Qwen4 and check /v1/metrics model_switches == 2
    {
        auto back = http_call(guard.port, "POST", "/v1/chat/completions",
                              R"({"model":"Qwen4-35B-A3B-EXL3-16GB","stream":true,"max_tokens":4,"messages":[{"role":"user","content":"hi"}]})");
        CHECK(back.status == 200);
        CHECK(switch_calls.load() == 2);

        auto mr = http_call(guard.port, "GET", "/v1/metrics");
        CHECK(mr.status == 200);
        JsonValue mj;
        CHECK(parse_json(mr.body, mj));
        CHECK(get_string(at(mj, "engine"), "active_model") == "Qwen4-35B-A3B-EXL3-16GB");
        CHECK(get_int(at(mj, "engine"), "model_switches") == 2);
    }

    std::printf("[TEST_MULTI_MODEL_HOTSWAP] %s\n", (g_failures == before) ? "PASS" : "FAIL");
    return g_failures == before;
}

}  // namespace

int main() {
    BpeTokenizer tok;
    const char* env_tok = std::getenv("QWEN4_TOKENIZER_PATH");
    const std::string tok_path = (env_tok && *env_tok)
        ? std::string(env_tok)
        : "build/tokenizer.json";
    tok.load(tok_path);
    std::printf("[TOKENIZER] Loaded %zu tokens from %s\n", tok.vocab_size(), tok_path.c_str());

    Qwen4ModelConfig cfg;
    cfg.num_layers = 40;
    cfg.max_seq_len = 2048;
    cfg.prefix_cache.enabled = true;
    cfg.prefix_cache.max_snapshots = 16;

    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(cfg, nullptr);

    bool ok = true;
    ok &= test_transport_and_discovery(engine, tok);
    ok &= test_openai_chat_and_completions(engine, tok);
    ok &= test_multimodal_formats_and_protocols(engine, tok);
    ok &= test_vision_cache(engine, tok);
    ok &= test_openai_conversations_api(engine, tok);
    ok &= test_openai_responses_api(engine, tok);
    ok &= test_anthropic_messages_api(engine, tok);
    ok &= test_generation_opt_out(engine, tok);
    ok &= test_multi_model_routing_and_hotswap(engine, tok);

    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("API COMPATIBILITY SUITE: %s (failures=%d)\n",
                (ok && g_failures == 0) ? "ALL PASSED" : "FAILED", g_failures);
    return (ok && g_failures == 0) ? 0 : 1;
}
