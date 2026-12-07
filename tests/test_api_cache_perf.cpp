#include "cache/prefix_cache.hpp"
#include "core/hip_utils.hpp"
#include "engram/engram_store.hpp"
#include "kernels/exl3_codebook.cuh"
#include "model/qwen4_model.hpp"
#include "server/http_api.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace qwen4;

namespace {

// Reference 1-bit Clock cache simulator for apples-to-apples comparison against S3-FIFO
double simulate_clock_hit_rate(const std::vector<uint64_t>& trace, size_t cap) {
    std::vector<uint64_t> slot_key(cap, UINT64_MAX);
    std::vector<uint8_t> slot_ref(cap, 0);
    std::unordered_map<uint64_t, uint32_t> map;
    map.reserve(cap * 2);
    size_t hand = 0;
    uint64_t hits = 0;
    for (uint64_t k : trace) {
        auto it = map.find(k);
        if (it != map.end()) {
            ++hits;
            slot_ref[it->second] = 1;
        } else {
            while (slot_ref[hand] != 0) {
                slot_ref[hand] = 0;
                hand = (hand + 1) % cap;
            }
            if (slot_key[hand] != UINT64_MAX) map.erase(slot_key[hand]);
            slot_key[hand] = k;
            slot_ref[hand] = 1;
            map.emplace(k, static_cast<uint32_t>(hand));
            hand = (hand + 1) % cap;
        }
    }
    return 100.0 * static_cast<double>(hits) / static_cast<double>(trace.size());
}

bool test_engram_s3fifo_scan_resistance() {
    const std::string tmp_file = "/home/bobmaster/project/llm-inference/build/test_engram_s3fifo.bin";
    const uint64_t num_rows = 16384;
    const int D = 2048;
    const size_t row_bytes = D * sizeof(uint16_t);
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        std::vector<uint16_t> row(D);
        for (uint64_t r = 0; r < num_rows; ++r) {
            float val = static_cast<float>((r % 97) + 1) * 0.01f;
            uint32_t bits;
            std::memcpy(&bits, &val, 4);
            uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
            std::fill(row.begin(), row.end(), bf16);
            ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row_bytes));
        }
    }

    EngramConfig cfg;
    cfg.lru_cache_bytes = 1024ULL * row_bytes;  // 1024-row cache (4 MiB)
    cfg.use_o_direct = true;

    TieredEngramStore store;
    store.init(tmp_file, num_rows, cfg);

    // 1. Verify M=4 batched gather parity vs M=1 sequential gather
    const int32_t t2[4] = {10, 20, 30, 40};
    const int32_t t1[4] = {20, 30, 40, 50};
    const int32_t t0[4] = {30, 40, 50, 60};
    std::vector<__half> batch_out(4 * D);
    store.gather_batch_to_host(t2, t1, t0, 4, batch_out.data());

    bool batch_ok = true;
    std::vector<__half> single_out(D);
    for (int m = 0; m < 4; ++m) {
        uint64_t rows[32];
        int cnt = 0;
        store.hash_ngrams(t2[m], t1[m], t0[m], rows, cnt);
        store.gather_rows_to_host(rows, cnt, single_out.data());
        for (int d = 0; d < D; ++d) {
            uint16_t a, b;
            std::memcpy(&a, &batch_out[m * D + d], 2);
            std::memcpy(&b, &single_out[d], 2);
            if (a != b) { batch_ok = false; break; }
        }
    }

    // 2. External API mixed workload: 80% hot Zipfian working set (700 rows) + 20% cold one-hit prompt scans
    //    (15,000 unique cold rows cycling sequentially — destroys naive LRU/Clock!)
    store.reset_stats();
    std::mt19937 rng(2026);
    const size_t total_steps = 1500;  // 24,000 lookups (24x cache capacity!)
    std::vector<uint64_t> trace;
    trace.reserve(total_steps * 16);
    uint64_t cold_cursor = 1000;

    for (size_t s = 0; s < total_steps; ++s) {
        uint64_t ids[16];
        for (int i = 0; i < 16; ++i) {
            if ((rng() % 100) < 80) {
                // Skewed hot set (700 rows fit comfortably in 90% Main = 922 rows!)
                ids[i] = rng() % 700;
            } else {
                // One-time cold prompt scan rows
                ids[i] = 1000 + ((cold_cursor++) % 15000);
            }
            trace.push_back(ids[i]);
        }
        store.gather_rows_to_host(ids, 16, single_out.data());
    }

    const double clock_hr = simulate_clock_hit_rate(trace, 1024);
    const auto st = store.stats();
    const double s3_hr = st.hit_rate();
    const bool hr_ok = (s3_hr > clock_hr + 5.0) && (s3_hr > 70.0);

    std::printf("[ENGRAM_S3FIFO] batch_m4_parity=%s | Clock=%.1f%% -> S3-FIFO=%.1f%% (+%.1f pts, ghost_hits=%llu, promos=%llu) %s\n",
                batch_ok ? "EXACT" : "FAIL",
                clock_hr, s3_hr, s3_hr - clock_hr,
                static_cast<unsigned long long>(st.ghost_hits),
                static_cast<unsigned long long>(st.small_promotions),
                (batch_ok && hr_ok) ? "PASS" : "FAIL");

    std::filesystem::remove(tmp_file);
    return batch_ok && hr_ok;
}

bool test_tokenizer_piece_cache_and_boundaries(const BpeTokenizer& tok) {
    const std::vector<ChatMessage> msgs = {
        {"system", "You are Qwen4, a helpful assistant for GPU kernel engineering, distributed caching, and OpenAI API serving."},
        {"user", "Explain how paged INT4 KV caches interact with Gated DeltaNet recurrent states during multi-turn chat."},
        {"assistant", "Full attention layers share 16-token INT4 KV pages via a page table, while DeltaNet layers snapshot their fixed-size FP32 state."},
        {"user", "How fast is restoring a 61.5 MiB recurrent state snapshot over PCIe 5.0 x16?"}
    };

    std::vector<size_t> boundaries;
    auto ids_msg = tok.encode_chat_messages(msgs, &boundaries, true);
    auto ids_flat = tok.encode(tok.format_messages(msgs, true));
    const bool exact_ok = (ids_msg == ids_flat) && (boundaries.size() == msgs.size());

    // Benchmark cold vs warm BPE piece cache on repeated external API JSON/code prompts
    std::string long_prompt;
    for (int i = 0; i < 40; ++i) {
        long_prompt += "The inference engine exposes an OpenAI-compatible HTTP/1.1 API with keep-alive, SSE streaming, and hybrid prefix caching. ";
    }

    tok.clear_cache();
    auto t0 = std::chrono::steady_clock::now();
    auto cold_ids = tok.encode(long_prompt);
    auto t1 = std::chrono::steady_clock::now();
    double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto t2 = std::chrono::steady_clock::now();
    std::vector<int32_t> warm_ids;
    for (int r = 0; r < 20; ++r) {
        warm_ids = tok.encode(long_prompt);
    }
    auto t3 = std::chrono::steady_clock::now();
    double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / 20.0;
    auto cs = tok.cache_stats();

    const bool ok = exact_ok && (cold_ids == warm_ids) && (cs.hit_rate() > 95.0) && (warm_ms < cold_ms);
    std::printf("[TOKENIZER_CACHE] msg_boundary_parity=%s (%zu boundaries) | cold=%.3f ms -> warm=%.3f ms (%.1fx) | hit_rate=%.1f%% %s\n",
                exact_ok ? "EXACT" : "FAIL", boundaries.size(),
                cold_ms, warm_ms, cold_ms / std::max(1e-4, warm_ms),
                cs.hit_rate(), ok ? "PASS" : "FAIL");
    return ok;
}

bool test_persistent_graph_and_batched_prefill(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    // Build a realistic ~160-token prompt
    std::string sys =
        "You are an expert AI coding assistant running on an AMD Radeon RX 9070 XT (gfx1201, RDNA 4). "
        "Provide concise, technically accurate answers about GPU kernels, memory bandwidth, and caching. "
        "Always check alignment, bank conflicts, and PCIe DMA overlap when analyzing performance.";
    std::string user =
        "Summarize how position-independent HIP graphs and batched M=4 prefill reduce TTFT and boost decode throughput.";
    auto prompt_ids = tok.encode(tok.format_chat(sys, user));

    // Warm up HIP graphs once so timing reflects steady-state external API calls
    {
        GenerateOptions warm;
        warm.max_new_tokens = 2;
        warm.use_hip_graph = true;
        warm.use_prefix_cache = false;
        warm.use_batched_prefill = true;
        (void)engine.generate_with_stats(prompt_ids, warm);
    }
    const uint64_t caps_before = engine.hip_graph_captures();

    // Mode 1: Old baseline (eager M=1 prefill + eager M=1 decode, no prefix cache)
    GenerateOptions o_eager;
    o_eager.max_new_tokens = 16;
    o_eager.use_hip_graph = false;
    o_eager.use_prefix_cache = false;
    o_eager.use_batched_prefill = false;
    auto r_eager = engine.generate_with_stats(prompt_ids, o_eager);

    // Mode 2: Persistent HIP Graph + Batched M=4 prefill (no prefix cache)
    GenerateOptions o_fast;
    o_fast.max_new_tokens = 16;
    o_fast.use_hip_graph = true;
    o_fast.use_prefix_cache = false;
    o_fast.use_batched_prefill = true;
    auto r_fast = engine.generate_with_stats(prompt_ids, o_fast);

    const uint64_t caps_after = engine.hip_graph_captures();
    const bool zero_recapture = (caps_after == caps_before);
    const bool parity_ok = (r_eager.tokens == r_fast.tokens) && (r_fast.tokens.size() == 16);

    const double eager_dec_tps = 1000.0 * 15.0 / r_eager.decode_ms;
    const double fast_dec_tps  = 1000.0 * 15.0 / r_fast.decode_ms;
    const double ttft_speedup  = r_eager.ttft_ms / std::max(0.01, r_fast.ttft_ms);

    std::printf("[PREFILL_GRAPH] prompt=%zu tok | parity=%s | graph_recaptures=%llu\n"
                "                Eager M=1: TTFT=%6.1f ms | Decode=%6.1f tok/s\n"
                "                Graph M=4: TTFT=%6.1f ms (%.2fx faster) | Decode=%6.1f tok/s (%.2fx) %s\n",
                prompt_ids.size(), parity_ok ? "EXACT" : "DIFF",
                static_cast<unsigned long long>(caps_after - caps_before),
                r_eager.ttft_ms, eager_dec_tps,
                r_fast.ttft_ms, ttft_speedup, fast_dec_tps, fast_dec_tps / eager_dec_tps,
                (parity_ok && zero_recapture && ttft_speedup > 1.5) ? "PASS" : "FAIL");
    return parity_ok && zero_recapture && (ttft_speedup > 1.5);
}

bool test_hybrid_prefix_cache_parity_and_hitrate(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();

    // Long shared system prompt (non-16-aligned token count to exercise CoW tail page!)
    std::string shared_sys =
        "You are an enterprise code review and architecture assistant. "
        "Follow these strict rules: (1) Always verify memory safety and thread safety. "
        "(2) Highlight cache locality, lock contention, and zero-copy DMA opportunities. "
        "(3) Keep explanations structured and concise with concrete latency numbers. "
        "(4) Prefer standard OpenAI-compatible JSON schemas and SSE chunking for streaming endpoints. "
        "(5) Ensure deterministic behavior across batched prefill, persistent HIP graphs, and cached prefix restores.";

    std::vector<ChatMessage> m_u1 = {
        {"system", shared_sys},
        {"user", "Review our GPU paged KV cache allocator."}
    };
    std::vector<ChatMessage> m_u2 = {
        {"system", shared_sys},
        {"user", "How should we size the pinned host recurrent snapshot pool?"}
    };
    std::vector<ChatMessage> m_u3 = {
        {"system", shared_sys},
        {"user", "What TCP socket options minimize SSE streaming latency?"}
    };

    std::vector<size_t> b_u1, b_u2, b_u3;
    auto p_u1 = tok.encode_chat_messages(m_u1, &b_u1, true);
    auto p_u2 = tok.encode_chat_messages(m_u2, &b_u2, true);
    auto p_u3 = tok.encode_chat_messages(m_u3, &b_u3, true);

    // 1. Compute cold uncached ground-truth reference outputs for U1, U2, U3
    GenerateOptions o_ref;
    o_ref.max_new_tokens = 12;
    o_ref.use_hip_graph = true;
    o_ref.use_prefix_cache = false;
    o_ref.use_batched_prefill = true;

    auto ref_u1 = engine.generate_with_stats(p_u1, o_ref);
    auto ref_u2 = engine.generate_with_stats(p_u2, o_ref);
    auto ref_u3 = engine.generate_with_stats(p_u3, o_ref);

    // Build Turn 2 for User 1: [sys, u1, a1, u1_turn2]
    std::string a1_text = tok.decode(ref_u1.tokens, true);
    std::vector<ChatMessage> m_u1_t2 = {
        {"system", shared_sys},
        {"user", "Review our GPU paged KV cache allocator."},
        {"assistant", a1_text},
        {"user", "Now explain Copy-on-Write for non-page-aligned boundaries."}
    };
    std::vector<size_t> b_u1_t2;
    auto p_u1_t2 = tok.encode_chat_messages(m_u1_t2, &b_u1_t2, true);
    auto ref_u1_t2 = engine.generate_with_stats(p_u1_t2, o_ref);

    // 2. Now run the interleaved multi-user + multi-turn sequence WITH Hybrid Prefix Cache enabled!
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();

    auto run_cached = [&](const std::vector<int32_t>& p, const std::vector<size_t>& b) {
        GenerateOptions o;
        o.max_new_tokens = 12;
        o.use_hip_graph = true;
        o.use_prefix_cache = true;
        o.use_batched_prefill = true;
        o.checkpoint_positions = b;
        return engine.generate_with_stats(p, o);
    };

    // Call 1: User 1 Turn 1 (cold miss -> checkpoints system boundary + end-of-prompt + end-of-turn)
    auto c_u1 = run_cached(p_u1, b_u1);
    // Call 2: User 2 Turn 1 (interleaved different user -> Tier 1 hit on shared system prompt!)
    auto c_u2 = run_cached(p_u2, b_u2);
    // Call 3: User 1 Turn 2 (returns after User 2 -> Tier 1 hit on entire Turn 1!)
    auto c_u1_t2 = run_cached(p_u1_t2, b_u1_t2);
    // Call 4: User 1 Turn 2 exact retry -> Tier 0/1 100% EXACT prompt hit (0 prefill tokens!)
    auto c_u1_t2_exact = run_cached(p_u1_t2, b_u1_t2);
    // Call 5: User 3 Turn 1 -> Tier 1 hit on shared system prompt (despite CoW & prior turns)!
    auto c_u3 = run_cached(p_u3, b_u3);

    // Priority eviction protection test: flood with 10 unique non-shared requests (exceeding 8 slots),
    // then send User 3 again and verify shared system prompt priority boundary STILL hits!
    for (int k = 0; k < 10; ++k) {
        std::vector<ChatMessage> noise = {
            {"user", "One-off unique prompt number " + std::to_string(k * 997 + 12345) +
                     " with unique payload to test priority eviction of cold leaf tails."}
        };
        auto pn = tok.encode_chat_messages(noise, nullptr, true);
        GenerateOptions on;
        on.max_new_tokens = 4;
        on.use_hip_graph = true;
        on.use_prefix_cache = true;
        on.use_batched_prefill = true;
        (void)engine.generate_with_stats(pn, on);
    }
    auto c_u3_after_flood = run_cached(p_u3, b_u3);

    const bool p1 = (c_u1.tokens == ref_u1.tokens);
    const bool p2 = (c_u2.tokens == ref_u2.tokens) && (c_u2.cached_tokens == b_u2[0]);
    const bool p3 = (c_u1_t2.tokens == ref_u1_t2.tokens) && (c_u1_t2.cached_tokens > b_u1[0]);
    const bool p4 = (c_u1_t2_exact.tokens == ref_u1_t2.tokens) && (c_u1_t2_exact.cached_tokens == p_u1_t2.size());
    const bool p5 = (c_u3.tokens == ref_u3.tokens) && (c_u3.cached_tokens == b_u3[0]);
    const bool p6 = (c_u3_after_flood.tokens == ref_u3.tokens) && (c_u3_after_flood.cached_tokens >= b_u3[0]);

    const auto pcs = engine.prefix_cache_stats();
    const bool all_ok = p1 && p2 && p3 && p4 && p5 && p6;

    std::printf("[PREFIX_CACHE]  sys_boundary=%zu tok (mod16=%zu, CoW=%llu)\n"
                "                U1 T1 (cold):   TTFT=%6.1f ms | cached=%3zu/%3zu | parity=%s\n"
                "                U2 T1 (sys):    TTFT=%6.1f ms | cached=%3zu/%3zu | parity=%s (%.1fx TTFT)\n"
                "                U1 T2 (turn1):  TTFT=%6.1f ms | cached=%3zu/%3zu | parity=%s (%.1fx TTFT)\n"
                "                U1 T2 (exact):  TTFT=%6.1f ms | cached=%3zu/%3zu | parity=%s (%.1fx TTFT)\n"
                "                U3 post-flood:  TTFT=%6.1f ms | cached=%3zu/%3zu | priority_protected=%s\n"
                "                Stats: req_hit=%.1f%% | tok_hit=%.1f%% | evictions=%llu %s\n",
                b_u1[0], b_u1[0] % 16, static_cast<unsigned long long>(pcs.cow_page_copies),
                c_u1.ttft_ms, c_u1.cached_tokens, c_u1.prompt_tokens, p1 ? "EXACT" : "FAIL",
                c_u2.ttft_ms, c_u2.cached_tokens, c_u2.prompt_tokens, p2 ? "EXACT" : "FAIL",
                ref_u2.ttft_ms / std::max(0.05, c_u2.ttft_ms),
                c_u1_t2.ttft_ms, c_u1_t2.cached_tokens, c_u1_t2.prompt_tokens, p3 ? "EXACT" : "FAIL",
                ref_u1_t2.ttft_ms / std::max(0.05, c_u1_t2.ttft_ms),
                c_u1_t2_exact.ttft_ms, c_u1_t2_exact.cached_tokens, c_u1_t2_exact.prompt_tokens, p4 ? "EXACT" : "FAIL",
                ref_u1_t2.ttft_ms / std::max(0.05, c_u1_t2_exact.ttft_ms),
                c_u3_after_flood.ttft_ms, c_u3_after_flood.cached_tokens, c_u3_after_flood.prompt_tokens,
                p6 ? "YES" : "NO",
                pcs.request_hit_rate(), pcs.token_hit_rate(),
                static_cast<unsigned long long>(pcs.snapshots_evicted),
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// Simple HTTP/1.1 keep-alive client helper for end-to-end TCP API verification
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

std::string http_roundtrip(int fd, const std::string& method, const std::string& path,
                           const std::string& body, bool keep_alive, std::string& rx_buf)
{
    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
        << body;
    std::string raw = req.str();
    size_t sent = 0;
    while (sent < raw.size()) {
        ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
        if (n <= 0) return "";
        sent += static_cast<size_t>(n);
    }

    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while ((hdr_end = rx_buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return "";
        rx_buf.append(tmp, static_cast<size_t>(n));
    }
    std::string hdrs = rx_buf.substr(0, hdr_end);
    rx_buf.erase(0, hdr_end + 4);

    if (hdrs.find("Transfer-Encoding: chunked") != std::string::npos) {
        std::string decoded;
        while (true) {
            size_t crlf;
            while ((crlf = rx_buf.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return decoded;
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
                if (n <= 0) return decoded;
                rx_buf.append(tmp, static_cast<size_t>(n));
            }
            decoded.append(rx_buf.data(), chunk_sz);
            rx_buf.erase(0, chunk_sz + 2);
        }
        return decoded;
    }

    size_t cl = 0;
    size_t cl_pos = hdrs.find("Content-Length:");
    if (cl_pos != std::string::npos) {
        cl = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }
    while (rx_buf.size() < cl) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        rx_buf.append(tmp, static_cast<size_t>(n));
    }
    std::string resp = rx_buf.substr(0, cl);
    rx_buf.erase(0, cl);
    return resp;
}

bool test_external_http_api_e2e(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;  // Ephemeral port
    scfg.use_hip_graph = true;
    scfg.use_prefix_cache = true;
    scfg.use_batched_prefill = true;

    HttpApiServer server(engine, tok, scfg);
    int port = server.start_listening();
    if (port <= 0) return false;

    std::thread srv_thread([&]() { server.serve_forever(); });

    int fd = connect_loopback(port);
    if (fd < 0) {
        server.stop();
        srv_thread.join();
        return false;
    }

    std::string rx_buf;
    // 1. Keep-alive GET /health + GET /v1/models on the SAME TCP socket
    std::string health = http_roundtrip(fd, "GET", "/health", "", true, rx_buf);
    std::string models = http_roundtrip(fd, "GET", "/v1/models", "", true, rx_buf);

    // 2. External API Call 1: Chat completion with long shared system prompt
    std::string sys =
        "You are an external API assistant for high-throughput LLM serving on AMD RX 9070 XT. "
        "Always respond clearly and accurately about systems performance and caching.";
    std::string body1 =
        "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"max_tokens\":8,\"messages\":["
        "{\"role\":\"system\",\"content\":\"" + sys + "\"},"
        "{\"role\":\"user\",\"content\":\"What is prefix caching?\"}]}";
    std::string resp1 = http_roundtrip(fd, "POST", "/v1/chat/completions", body1, true, rx_buf);

    // 3. External API Call 2 on SAME keep-alive connection: DIFFERENT user, SAME system prompt -> cache hit!
    std::string body2 =
        "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"max_tokens\":8,\"messages\":["
        "{\"role\":\"system\",\"content\":\"" + sys + "\"},"
        "{\"role\":\"user\",\"content\":\"How does S3-FIFO protect hot n-grams?\"}]}";
    std::string resp2 = http_roundtrip(fd, "POST", "/v1/chat/completions", body2, true, rx_buf);

    // 4. External API Call 3: SSE Streaming (stream: true) with SAME system prompt -> cached_tokens > 0 + [DONE]
    std::string body3 =
        "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"max_tokens\":6,\"stream\":true,\"messages\":["
        "{\"role\":\"system\",\"content\":\"" + sys + "\"},"
        "{\"role\":\"user\",\"content\":\"List 3 GPU optimizations.\"}]}";
    std::string resp3 = http_roundtrip(fd, "POST", "/v1/chat/completions", body3, true, rx_buf);

    // 5. External API Call 4: GET /v1/metrics
    std::string metrics = http_roundtrip(fd, "GET", "/v1/metrics", "", false, rx_buf);

    ::close(fd);
    server.stop();
    srv_thread.join();

    bool ok_health  = health.find("\"status\":\"ok\"") != std::string::npos;
    bool ok_models  = models.find("Qwen4-35B-A3B-EXL3-16GB") != std::string::npos;
    bool ok_resp1   = resp1.find("\"cached_tokens\":0") != std::string::npos;
    bool ok_resp2   = (resp2.find("\"prompt_tokens_details\":{\"cached_tokens\":") != std::string::npos) &&
                      (resp2.find("\"cached_tokens\":0") == std::string::npos);
    bool ok_stream  = (resp3.find("chat.completion.chunk") != std::string::npos) &&
                      (resp3.find("data: [DONE]") != std::string::npos) &&
                      (resp3.find("\"cached_tokens\":0") == std::string::npos);
    bool ok_metrics = (metrics.find("\"token_hit_rate_pct\"") != std::string::npos) &&
                      (metrics.find("\"engram_cache\"") != std::string::npos) &&
                      (metrics.find("\"tokenizer_cache\"") != std::string::npos);

    auto pcs = engine.prefix_cache_stats();
    bool all_ok = ok_health && ok_models && ok_resp1 && ok_resp2 && ok_stream && ok_metrics;
    std::printf("[HTTP_API_E2E]  keep-alive=5 reqs/1 TCP conn | SSE=%s | req_hit=%.1f%% | tok_hit=%.1f%% | metrics=%s %s\n",
                ok_stream ? "OK" : "FAIL",
                pcs.request_hit_rate(), pcs.token_hit_rate(),
                ok_metrics ? "OK" : "FAIL",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("================================================================================\n");

    BpeTokenizer tok;
    tok.load("build/tokenizer.json");

    bool ok = true;
    ok &= test_engram_s3fifo_scan_resistance();
    ok &= test_tokenizer_piece_cache_and_boundaries(tok);

    Qwen4ModelConfig cfg;
    cfg.num_layers = 40;
    cfg.max_seq_len = 4096;
    cfg.prefix_cache.enabled = true;
    cfg.prefix_cache.max_snapshots = 8;

    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(cfg, nullptr);

    ok &= test_persistent_graph_and_batched_prefill(engine, tok);
    ok &= test_hybrid_prefix_cache_parity_and_hitrate(engine, tok);
    ok &= test_external_http_api_e2e(engine, tok);

    std::printf("================================================================================\n");
    std::printf("API CACHE & PERFORMANCE SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
