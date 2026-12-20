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

// wincompat/unistd.h maps POSIX write()/read() to qw_write/qw_read via macros;
// this test only uses std::ofstream::write, so drop them here.
#undef write
#undef read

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
    const std::string tmp_file = "build/test_engram_s3fifo.bin";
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

    // Also exceed 1024 cache slots in one gather. Include a partial last
    // chunk and ensure prewarming cannot pin the entire cache either.
    bool batch_ok = true;
    std::vector<__half> single_out(D);
    for (int n : {4, 129}) {
        std::vector<int32_t> ids(n + 2);
        for (int j = 0; j < n + 2; ++j) ids[j] = 10 * (j + 1);
        store.prewarm_sequence(ids.data(), ids.size());
        std::vector<__half> batch_out(n * D);
        store.gather_batch_to_host(ids.data(), ids.data() + 1, ids.data() + 2, n, batch_out.data());
        for (int m = 0; m < n; ++m) {
            uint64_t rows[32];
            int cnt = 0;
            store.hash_ngrams(ids[m], ids[m + 1], ids[m + 2], rows, cnt);
            store.gather_rows_to_host(rows, cnt, single_out.data());
            batch_ok &= std::memcmp(batch_out.data() + m * D, single_out.data(), D * sizeof(__half)) == 0;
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

    std::printf("[ENGRAM_S3FIFO] batch_m4_m129_parity=%s | Clock=%.1f%% -> S3-FIFO=%.1f%% (+%.1f pts, ghost_hits=%llu, promos=%llu) %s\n",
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
    // Bypassing lookup must not overwrite pages that snapshots still own.
    auto unrelated = p_u1;
    std::reverse(unrelated.begin(), unrelated.end());
    const auto bypass = engine.generate_with_stats(unrelated, o_ref);
    const auto after_bypass = run_cached(p_u3, b_u3);
    const bool p7 = bypass.cached_tokens == 0 && after_bypass.cached_tokens >= b_u3[0] &&
                    after_bypass.tokens == ref_u3.tokens;
    // A nearly context-sized limit must not evict the shared prompt when
    // a client stops early. Decode far enough to grow the allocation twice.
    bool budget_ok = true;
    for (bool spec : {false, true}) {
        auto wide = o_ref;
        wide.use_speculative_decode = spec;
        wide.max_new_tokens = engine.config().max_seq_len - static_cast<int>(unrelated.size()) - 4;
        wide.eos_id = wide.im_end_id = -1;
        int emitted = 0;
        wide.should_abort = [&] { return emitted >= 140; };
        auto before = engine.prefix_cache_stats();
        engine.generate_with_stats(unrelated, wide, [&](int32_t) { ++emitted; });
        auto after = engine.prefix_cache_stats();
        auto again = run_cached(p_u3, b_u3);
        budget_ok &= emitted >= 140 && before.snapshots_evicted == after.snapshots_evicted &&
                     after.kv_pages_used < after.kv_pages_total &&
                     again.cached_tokens >= b_u3[0] && again.tokens == ref_u3.tokens;
    }
    std::printf("[KV_BUDGET]     large output limits preserve short-turn snapshots %s\n",
                budget_ok ? "PASS" : "FAIL");
    const bool all_ok = p1 && p2 && p3 && p4 && p5 && p6 && p7 && budget_ok;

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

int64_t extract_json_int_field(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return -1;
    pos += pat.size();
    while (pos < json.size() && json[pos] == ' ') ++pos;
    return std::strtoll(json.c_str() + pos, nullptr, 10);
}

std::string extract_json_content_field(const std::string& json) {
    const std::string pat = "\"content\":\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return "";
    pos += pat.size();
    std::string out;
    while (pos < json.size() && json[pos] != '"') {
        if (json[pos] == '\\' && pos + 1 < json.size()) {
            char e = json[++pos];
            if (e == 'n') out.push_back('\n');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
        } else {
            out.push_back(json[pos]);
        }
        ++pos;
    }
    return out;
}

bool test_long_chat_checkpoint_budget(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    std::vector<ChatMessage> history = {{"system", "Test a long session."}};
    for (int i = 0; i < 48; ++i) {
        history.emplace_back("user", "Status of test " + std::to_string(i) + "?");
        history.emplace_back("assistant", "Passed.");
    }
    history.emplace_back("user", "Reply OK");
    auto prompt = tok.encode_qwen4_prompt(history, {}, "low");
    GenerateOptions opts;
    opts.max_new_tokens = 1;
    opts.checkpoint_positions = prompt.boundaries;
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();
    auto first = engine.generate_with_stats(prompt.token_ids, opts);
    auto stats = engine.prefix_cache_stats();
    history.back().content = "Reply ACK";
    auto branch = tok.encode_qwen4_prompt(history, {}, "high");
    opts.checkpoint_positions = branch.boundaries;
    auto next = engine.generate_with_stats(branch.token_ids, opts);
    bool ok = first.prefilled_tokens == prompt.token_ids.size() &&
              stats.snapshots_saved <= 5 && stats.snapshots_evicted == 0 &&
              next.cached_tokens >= prompt.token_ids.size() - 48;
    std::printf("[CHAT_CHECKPOINTS] boundaries=%zu saves=%zu cached=%zu/%zu %s\n",
                prompt.boundaries.size(), static_cast<size_t>(stats.snapshots_saved),
                next.cached_tokens, next.prompt_tokens, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_document_question_reuse(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    std::string doc;
    for (int i = 0; i < 1700; ++i) doc += " data";
    doc += doc;
    auto request = [&](const std::string& question, bool cache, bool reminder) {
        std::vector<ChatMessage> history{{"system", "Read the document."}, {"user", doc + question}};
        if (reminder) history.emplace_back("user", "Workspace reminder.");
        auto prompt = tok.encode_qwen4_prompt(history, {}, "high");
        GenerateOptions opts;
        opts.max_new_tokens = 4;
        opts.sampling.temperature = 0;
        opts.use_prefix_cache = cache;
        opts.checkpoint_positions = prompt.boundaries;
        return engine.generate_with_stats(prompt.token_ids, opts);
    };
    bool ok = true;
    for (bool reminder : {false, true}) {
        engine.clear_prefix_cache();
        engine.reset_prefix_cache_stats();
        const auto a = request(" Count records.", true, reminder);
        const auto saved = engine.prefix_cache_stats().snapshots_saved;
        const auto b = request(" List records.", true, reminder);
        const auto replay = request(" Count records.", true, reminder);
        const auto cold = request(" List records.", false, reminder);
        // The two tails plus their shared prefix exceed the 4096-token KV
        // pool. Returning to A must retain the prefix even after leaf eviction.
        ok &= a.cached_tokens == 0 && saved <= 6 && b.cached_tokens >= 2048 &&
              b.prefilled_tokens > 0 && b.prefilled_tokens < 1600 &&
              b.tokens == cold.tokens && replay.tokens == a.tokens && replay.cached_tokens >= b.cached_tokens;
        std::printf("[DOCUMENT_REUSE] reminder=%d saved=%zu cached=%zu prefilled=%zu replay=%zu parity=%d,%d %s\n",
                    reminder, static_cast<size_t>(saved), b.cached_tokens, b.prefilled_tokens,
                    replay.prefilled_tokens, a.tokens == replay.tokens, b.tokens == cold.tokens, ok ? "PASS" : "FAIL");
    }
    return ok;
}

bool test_tool_result_retry(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    engine.clear_prefix_cache();
    GenerateOptions opts;
    opts.max_new_tokens = 1;
    std::vector<ChatMessage> history{{"user", "Read the status file."}};
    const std::vector<ToolDefinition> tools{{"read", "Read a file.", R"({"type":"object"})", {}}};
    auto run = [&](const EncodedPrompt& prompt) {
        opts.checkpoint_positions = prompt.boundaries;
        return engine.generate_with_stats(prompt.token_ids, opts);
    };

    run(tok.encode_qwen4_prompt(history, tools, "off"));
    history.emplace_back("assistant", "");
    history.back().tool_calls.push_back({"call_1", "read", R"({"path":"status"})"});
    history.emplace_back("tool", "Pending");
    history.back().tool_call_id = "call_1";
    const auto first = tok.encode_qwen4_prompt(history, tools, "off");
    const auto call_end = first.boundaries.at(first.boundaries.size() - 2);
    const auto result = run(first);
    history.back().content = "Complete";
    const auto retry = run(tok.encode_qwen4_prompt(history, tools, "off"));
    // The cache carries the effort directive before the original user turn.
    // The fresh template places it between the call and the result.
    const auto result_start = call_end +
        tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n").size();
    const bool ok = result.cached_tokens > 0 && result.cached_tokens < call_end &&
                    call_end - result.cached_tokens < 64 && retry.cached_tokens == result_start &&
                    retry.prefilled_tokens == retry.prompt_tokens - result_start;
    std::printf("[TOOL_RETRY] initial=%zu result_start=%zu retry=%zu %s\n",
                result.cached_tokens, result_start, retry.cached_tokens, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_fresh_tool_sessions(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    engine.clear_prefix_cache();
    GenerateOptions opts;
    opts.max_new_tokens = 8;
    opts.sampling.temperature = 0.7f;
    opts.sampling.seed = 42;
    std::string description;
    for (int i = 0; i < 80; ++i) description += "Read one file from the current project. ";
    const std::vector<ToolDefinition> tools{{"read", description, R"({"type":"object"})", {}}};
    auto run = [&](const EncodedPrompt& prompt) {
        opts.checkpoint_positions = prompt.boundaries;
        return engine.generate_with_stats(prompt.token_ids, opts);
    };

    // A headless client sends a new user prompt plus a workspace reminder,
    // makes one tool call and starts a fresh session for the next file.
    size_t shared = 0, min_hit = 0;
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
        const std::string path = "report" + std::to_string(i) + ".txt";
        std::vector<ChatMessage> history{{"system", "Follow our project conventions."},
                                         {"user", "Read " + path},
                                         {"user", "The working directory is the project root."}};
        const auto first = tok.encode_qwen4_prompt(history, tools, "low");
        shared = first.boundaries.at(1);
        const auto fresh = run(first);
        if (i > 0) min_hit = i == 1 ? fresh.cached_tokens : std::min(min_hit, fresh.cached_tokens);

        history.emplace_back("assistant", "", "I need to read the file.");
        history.back().tool_calls.push_back({"call", "read", R"({"path":")" + path + R"("})"});
        history.emplace_back("tool", "All checks passed.");
        history.back().tool_call_id = "call";
        const auto reply = run(tok.encode_qwen4_prompt(history, tools, "low"));
        ok &= reply.cached_tokens >= first.boundaries.back() - 16;
    }
    ok &= shared > 512 && min_hit == shared;
    std::printf("[FRESH_TOOL_CHATS] shared=%zu min_hit=%zu %s\n",
                shared, min_hit, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_alternating_chat_progress(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();
    GenerateOptions opts;
    opts.max_new_tokens = 8;
    opts.sampling.temperature = 0.7f;
    opts.sampling.seed = 42;
    std::vector<ChatMessage> histories[2];
    size_t previous[2]{};
    std::string report;
    for (int i = 0; i < 14; ++i) report += "The project tests passed without errors. ";
    bool ok = true;
    size_t max_prefill = 0;
    for (int turn = 0; turn < 12; ++turn) {
        for (int branch = 0; branch < 2; ++branch) {
            auto& history = histories[branch];
            if (!turn) history.emplace_back("system", "Review the latest test results.");
            history.emplace_back("user", "Project " + std::to_string(branch) + " run " +
                                 std::to_string(turn) + ": " + report);
            auto prompt = tok.encode_qwen4_prompt(history, {}, "low");
            opts.checkpoint_positions = prompt.boundaries;
            auto result = engine.generate_with_stats(prompt.token_ids, opts);
            // Simulate a client sending back only the visible answer. A hit
            // must advance with the branch, even after many cache turnovers.
            if (turn) {
                ok &= result.cached_tokens + 32 >= previous[branch];
                max_prefill = std::max(max_prefill, result.prefilled_tokens);
            }
            previous[branch] = prompt.token_ids.size();
            history.emplace_back("assistant", "OK");
        }
    }
    ok &= engine.prefix_cache_stats().snapshots_evicted > 0;
    std::printf("[ALTERNATING_CHATS] last_prompt=%zu max_followup_prefill=%zu %s\n",
                previous[1], max_prefill, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_effort_at_context_limit(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    std::vector<ChatMessage> history{{"system", "Keep the reply short and clear."},
                                     {"user", "Read this request carefully. Only reply OK."}};
    const auto first = tok.encode_qwen4_prompt(history, {}, "low");
    history.emplace_back("assistant", "OK");
    history.emplace_back("user", "Answer only OK again.");
    const auto next = tok.encode_qwen4_prompt(history, {}, "high");
    auto run = [&](int limit) {
        engine.clear_prefix_cache();
        GenerateOptions opts;
        opts.max_new_tokens = 1;
        opts.checkpoint_positions = first.boundaries;
        engine.generate_with_stats(first.token_ids, opts);
        opts.max_new_tokens = limit;
        opts.checkpoint_positions = next.boundaries;
        bool enough = false;
        opts.should_abort = [&] { return enough; };
        return engine.generate_with_stats(next.token_ids, opts, [&](int32_t) { enough = true; });
    };
    const auto normal = run(8);
    const auto full = run(engine.config().max_seq_len - static_cast<int>(next.token_ids.size()) - 4);
    bool ok = normal.effort_spliced && !full.effort_spliced && !full.tokens.empty();
    std::printf("[EFFORT_LIMIT]   normal splice=%d context limit splice=%d %s\n",
                normal.effort_spliced, full.effort_spliced, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_mid_conversation_thinking_level_switching(Qwen4DecodeEngine& engine, const BpeTokenizer& tok) {
    const std::string sys =
        "You are Qwen4, an expert systems architect specializing in RDNA 4 HIP kernels, "
        "paged INT4 KV caches, Gated DeltaNet recurrent states, and zero-invalidation prefix caching. "
        "Always give rigorous, quantitative engineering explanations.";

    // ------------------------------------------------------------------------
    // Part A: 5-Turn C++ encode_qwen4_messages (off -> low -> high -> xhigh -> off)
    //         Asserts 100% BIT-EXACT greedy parity vs cold uncached AND 0% cache breakage!
    // ------------------------------------------------------------------------
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();

    const char* efforts[5] = {"off", "low", "high", "xhigh", "off"};
    const char* questions[5] = {
        "Turn 1: Summarize our 40-layer hybrid DeltaNet + QSA memory layout.",
        "Turn 2: Switch thinking to low and analyze 16-token KV page CoW overhead.",
        "Turn 3: Switch thinking to high and derive the optimal WMMA Split-K factor for K=8192.",
        "Turn 4: Switch thinking to xhigh and prove why canonical prefix hashing preserves recurrent state.",
        "Turn 5: Switch thinking back to off and give a one-line deployment checklist."
    };

    std::vector<ChatMessage> history = {{"system", sys}};
    size_t prev_cached = 0;
    bool part_a_ok = true;

    for (int t = 0; t < 5; ++t) {
        history.emplace_back("user", questions[t]);
        std::vector<size_t> bounds;
        auto prompt_ids = tok.encode_qwen4_messages(history, efforts[t], &bounds, true);

        // Cold uncached ground-truth reference
        GenerateOptions o_cold;
        o_cold.max_new_tokens = 10;
        o_cold.use_hip_graph = true;
        o_cold.use_prefix_cache = false;
        o_cold.use_batched_prefill = true;
        auto ref = engine.generate_with_stats(prompt_ids, o_cold);

        // The cold reference clears live GPU state but keeps Tier 1 snapshots,
        // so the next call exercises the snapshot restore path.
        GenerateOptions o_cached;
        o_cached.max_new_tokens = 10;
        o_cached.use_hip_graph = true;
        o_cached.use_prefix_cache = true;
        o_cached.use_batched_prefill = true;
        o_cached.checkpoint_positions = bounds;
        auto cur = engine.generate_with_stats(prompt_ids, o_cached);

        if (cur.tokens != ref.tokens) part_a_ok = false;
        if (t > 0 && cur.cached_tokens <= prev_cached) part_a_ok = false;
        if (t > 0) prev_cached = cur.cached_tokens;
        else prev_cached = prompt_ids.size() - 8;

        std::string reply = tok.decode(cur.tokens, true);
        // Simulate assistant history with reasoning on thinking turns, and verify stripping it still hits!
        if (std::string(efforts[t]) != "off") {
            history.emplace_back("assistant", reply, "step-by-step internal analysis for turn " + std::to_string(t));
        } else {
            history.emplace_back("assistant", reply);
        }
    }

    // Extra check: client strips `reasoning` from assistant history on Turn 6 while switching off -> high!
    std::vector<ChatMessage> stripped_hist = history;
    for (auto& m : stripped_hist) m.reasoning.clear();
    stripped_hist.emplace_back("user", "Turn 6: Client omitted reasoning_content from history; does cache still hit?");
    {
        std::vector<size_t> b6;
        auto p6 = tok.encode_qwen4_messages(stripped_hist, "high", &b6, true);
        GenerateOptions o6;
        o6.max_new_tokens = 8;
        o6.use_hip_graph = true;
        o6.use_prefix_cache = true;
        o6.use_batched_prefill = true;
        auto r6 = engine.generate_with_stats(p6, o6);
        // The last three boundaries are user 5, assistant 5, user 6. Even
        // after stripping earlier reasoning we should reuse all of user 5.
        const size_t through_last_user = b6.at(b6.size() - 3);
        if (r6.cached_tokens <= prev_cached || r6.cached_tokens < through_last_user) {
            std::printf("[STRIPPED_HISTORY] cached=%zu previous=%zu last_user=%zu FAIL\n",
                        r6.cached_tokens, prev_cached, through_last_user);
            part_a_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Raw Upstream HuggingFace Template (root token #6 mutates every turn:
    //         "Reasoning effort is set to {off -> low -> high -> xhigh}.")
    // ------------------------------------------------------------------------
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();

    auto build_raw_hf_prompt = [&](const std::string& root_eff,
                                   const std::vector<std::pair<std::string, std::string>>& turns,
                                   const std::string& next_user) {
        std::string s = "<|im_start|>system\nReasoning effort is set to " + root_eff + ".\n\n" + sys + "<|im_end|>\n";
        for (const auto& kv : turns) {
            s += "<|im_start|>user\n" + kv.first + "<|im_end|>\n";
            s += "<|im_start|>assistant\n<think></think>" + kv.second + "<|im_end|>\n";
        }
        s += "<|im_start|>user\n" + next_user + "<|im_end|>\n<|im_start|>assistant\n<think>";
        if (root_eff == "off") s += "</think>";
        return tok.encode(s);
    };

    std::vector<std::pair<std::string, std::string>> raw_turns;
    const char* raw_effs[4] = {"off", "low", "high", "xhigh"};
    size_t raw_cached[4] = {0, 0, 0, 0};
    bool part_b_ok = true;

    for (int t = 0; t < 4; ++t) {
        std::string q = "Raw HF template question #" + std::to_string(t + 1);
        auto pids = build_raw_hf_prompt(raw_effs[t], raw_turns, q);
        GenerateOptions o;
        o.max_new_tokens = 8;
        o.use_hip_graph = true;
        o.use_prefix_cache = true;
        o.use_batched_prefill = true;
        auto r = engine.generate_with_stats(pids, o);
        raw_cached[t] = r.cached_tokens;
        if (t > 0 && (!r.effort_spliced || r.cached_tokens <= raw_cached[t - 1])) {
            part_b_ok = false;
        }
        raw_turns.emplace_back(q, tok.decode(r.tokens, true));
    }
    const auto pcs_raw = engine.prefix_cache_stats();
    if (pcs_raw.effort_switch_hits < 3) part_b_ok = false;

    // ------------------------------------------------------------------------
    // Part C: Live HTTP /v1/chat/completions 5-Turn Effort Switch over Keep-Alive
    // ------------------------------------------------------------------------
    engine.clear_prefix_cache();
    engine.reset_prefix_cache_stats();

    HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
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
    std::string msgs_json = "{\"role\":\"system\",\"content\":\"" + sys + "\"}";
    const char* http_effort_fields[5] = {
        "\"reasoning_effort\":\"off\"",
        "\"reasoning_effort\":\"low\"",
        "\"thinking_level\":\"high\"",
        "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16384}",
        "\"enable_thinking\":false"
    };
    int64_t http_cached[5] = {0, 0, 0, 0, 0};
    for (int t = 0; t < 5; ++t) {
        std::string uq = "HTTP mid-conversation turn " + std::to_string(t + 1) + " switching thinking effort.";
        msgs_json += ",{\"role\":\"user\",\"content\":\"" + uq + "\"}";
        std::string body = "{\"model\":\"Qwen4-35B-A3B-EXL3-16GB\",\"max_tokens\":8," +
                           std::string(http_effort_fields[t]) + ",\"messages\":[" + msgs_json + "]}";
        std::string resp = http_roundtrip(fd, "POST", "/v1/chat/completions", body, true, rx_buf);
        http_cached[t] = extract_json_int_field(resp, "cached_tokens");
        std::string assistant_reply = extract_json_content_field(resp);
        // Escape quotes/backslashes minimally for next turn JSON
        std::string clean_reply;
        for (char c : assistant_reply) {
            if (c != '"' && c != '\\' && static_cast<unsigned char>(c) >= 32) clean_reply.push_back(c);
        }
        msgs_json += ",{\"role\":\"assistant\",\"content\":\"" + clean_reply + "\"}";
    }
    std::string metrics = http_roundtrip(fd, "GET", "/v1/metrics", "", false, rx_buf);
    ::close(fd);
    server.stop();
    srv_thread.join();

    const bool part_c_ok =
        (http_cached[0] == 0) &&
        (http_cached[1] > 50) &&
        (http_cached[2] > http_cached[1]) &&
        (http_cached[3] > http_cached[2]) &&
        (http_cached[4] > http_cached[3]) &&
        (metrics.find("\"effort_switch_hits\":") != std::string::npos);

    const bool all_ok = part_a_ok && part_b_ok && part_c_ok;
    std::printf("[EFFORT_SWITCH] C++ 5-turn parity=%s | Raw-HF root-mutation cached=%zu->%zu->%zu->%zu (switches=%llu)\n"
                "                HTTP /v1/chat/completions (off->low->high->xhigh->off) cached=%lld->%lld->%lld->%lld->%lld %s\n",
                part_a_ok ? "EXACT" : "FAIL",
                raw_cached[0], raw_cached[1], raw_cached[2], raw_cached[3],
                static_cast<unsigned long long>(pcs_raw.effort_switch_hits),
                static_cast<long long>(http_cached[0]),
                static_cast<long long>(http_cached[1]),
                static_cast<long long>(http_cached[2]),
                static_cast<long long>(http_cached[3]),
                static_cast<long long>(http_cached[4]),
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

bool test_100x_speedup_and_90pct_cache_hitrates(const BpeTokenizer& tok) {
    // Set up realistic 40-layer engine + S3-FIFO TieredEngramStore + 24-slot Effort-Invariant Prefix Cache
    const std::string tmp_engram = "build/test_perf_engram.bin";
    const uint64_t num_rows = 8192;
    const int D = 2048;
    const size_t row_bytes = D * sizeof(uint16_t);
    {
        std::ofstream ofs(tmp_engram, std::ios::binary | std::ios::trunc);
        std::vector<uint16_t> row(D);
        for (uint64_t r = 0; r < num_rows; ++r) {
            float val = static_cast<float>((r % 89) + 1) * 0.005f;
            uint32_t bits;
            std::memcpy(&bits, &val, 4);
            std::fill(row.begin(), row.end(), static_cast<uint16_t>(bits >> 16));
            ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row_bytes));
        }
    }

    EngramConfig ecfg;
    ecfg.lru_cache_bytes = 4096ULL * row_bytes;  // 16 MiB S3-FIFO RAM cache
    ecfg.use_o_direct = true;
    TieredEngramStore engram;
    engram.init(tmp_engram, num_rows, ecfg);

    Qwen4ModelConfig mcfg;
    mcfg.num_layers = 40;
    mcfg.max_seq_len = 4096;
    mcfg.prefix_cache.enabled = true;
    mcfg.prefix_cache.max_snapshots = 32;

    Qwen4DecodeEngine eng;
    eng.init_synthetic_40layer(mcfg, &engram);

    // Build a realistic ~1,024-token shared engineering codebase & architecture system context
    std::string big_sys =
        "You are an autonomous GPU inference optimization agent working on Qwen4-35B-A3B-EXL3 on AMD RDNA 4 (gfx1201). ";
    while (tok.encode(big_sys).size() < 980) {
        big_sys +=
            "Module spec: Hybrid 30x Gated DeltaNet FP32 recurrent state (2 MiB/layer) + 10x QSA INT4 paged KV cache "
            "(16 tokens/page, top-512 compressed 4-token blocks, centered RMSNorm 1+w, partial M-RoPE 64/256) + "
            "256-expert top-8 EXL3 MoE with 1 shared 6-bpw expert and Layer-1 S3-FIFO Tiered Engram PLE fusion. ";
    }

    // Warm up persistent HIP graphs once + prewarm Engram n-grams for the shared system context
    std::vector<ChatMessage> warm_msgs = {{"system", big_sys}, {"user", "Warmup kernel graphs."}};
    auto warm_ids = tok.encode_qwen4_messages(warm_msgs, "off", nullptr, true);
    engram.prewarm_sequence(warm_ids.data(), warm_ids.size(), mcfg.eos_token_id);
    {
        GenerateOptions ow;
        ow.max_new_tokens = 2;
        ow.use_hip_graph = true;
        ow.use_prefix_cache = false;
        ow.use_batched_prefill = true;
        (void)eng.generate_with_stats(warm_ids, ow);
    }

    // 1. Measure REAL Baseline Uncached Eager M=1 throughput & TTFT on Turn 1 (~1,024 prompt + 16 decode tokens)
    std::vector<ChatMessage> t1_msgs = {
        {"system", big_sys},
        {"user", "Turn 1: Audit VRAM bandwidth across all 40 layers and recommend kernel fusions."}
    };
    std::vector<size_t> t1_bounds;
    auto t1_ids = tok.encode_qwen4_messages(t1_msgs, "off", &t1_bounds, true);

    GenerateOptions o_base;
    o_base.max_new_tokens = 16;
    o_base.use_hip_graph = false;
    o_base.use_prefix_cache = false;
    o_base.use_batched_prefill = false;
    o_base.use_speculative_decode = false;
    auto r_base_t1 = eng.generate_with_stats(t1_ids, o_base);

    const double base_total_tok = static_cast<double>(r_base_t1.prompt_tokens + r_base_t1.tokens.size());
    const double base_tok_per_s = 1000.0 * base_total_tok / r_base_t1.total_ms;
    const double base_ms_per_tok = r_base_t1.total_ms / base_total_tok;

    // 2. Run a 16-request realistic multi-turn + mid-conversation effort-switching + agent continuation workload!
    //    - Includes the COLD Turn 1 request in the timed window and in all cache hit-rate counters!
    //    - Switches thinking level mid-conversation: off -> low -> high -> xhigh -> off -> high -> low -> off
    tok.clear_cache();
    // Prime tokenizer once on system prompt + run 16 session requests
    (void)tok.encode_qwen4_messages(t1_msgs, "off", nullptr, true);
    engram.reset_stats();
    eng.clear_prefix_cache();
    eng.reset_prefix_cache_stats();

    const char* turn_efforts[8] = {"off", "low", "high", "xhigh", "off", "high", "low", "xhigh"};
    const char* turn_prompts[8] = {
        "Turn 1: Audit VRAM bandwidth across all 40 layers and recommend kernel fusions.",
        "Turn 2: Switch to low thinking and compute Split-K occupancy for hc_down.",
        "Turn 3: Switch to high thinking and verify DeltaNet tile16 register pressure.",
        "Turn 4: Switch to xhigh thinking and prove lossless speculative rollback invariants.",
        "Turn 5: Switch back to off and summarize TTFT gains.",
        "Turn 6: Switch to high thinking and check QSA radix top-512 tie-breaking.",
        "Turn 7: Switch to low thinking and check PCIe 5.0 pinned pool sizing.",
        "Turn 8: Switch to xhigh thinking and produce final verification numbers."
    };

    struct SessionReq {
        std::vector<int32_t> ids;
        std::vector<size_t> bounds;
    };
    std::vector<ChatMessage> conv = {{"system", big_sys}};
    std::vector<GenerateResult> opt_results;
    opt_results.reserve(16);

    double opt_wall_ms = 0.0;
    double opt_warm_ttft_sum_ms = 0.0;
    int opt_warm_count = 0;
    size_t total_workload_tokens = 0;
    bool t1_parity_ok = false;

    std::vector<SessionReq> saved_turns;
    saved_turns.reserve(8);

    for (int t = 0; t < 8; ++t) {
        conv.emplace_back("user", turn_prompts[t]);
        SessionReq sr;
        sr.ids = tok.encode_qwen4_messages(conv, turn_efforts[t], &sr.bounds, true);

        GenerateOptions o_opt;
        o_opt.max_new_tokens = 16;
        o_opt.use_hip_graph = true;
        o_opt.use_prefix_cache = true;
        o_opt.use_batched_prefill = true;
        o_opt.use_speculative_decode = true;
        o_opt.checkpoint_positions = sr.bounds;

        auto res = eng.generate_with_stats(sr.ids, o_opt);
        if (t == 0) {
            t1_parity_ok = (res.tokens == r_base_t1.tokens);
        } else {
            opt_warm_ttft_sum_ms += res.ttft_ms;
            ++opt_warm_count;
        }
        opt_wall_ms += res.total_ms;
        total_workload_tokens += res.prompt_tokens + res.tokens.size();
        opt_results.push_back(res);
        saved_turns.push_back(sr);

        conv.emplace_back("assistant", tok.decode(res.tokens, true));
    }

    // 8 deterministic multi-agent / sub-turn / UI-refresh / branch re-queries across turns 1..8
    for (int t = 0; t < 8; ++t) {
        GenerateOptions o_opt;
        o_opt.max_new_tokens = 16;
        o_opt.use_hip_graph = true;
        o_opt.use_prefix_cache = true;
        o_opt.use_batched_prefill = true;
        o_opt.use_speculative_decode = true;
        o_opt.checkpoint_positions = saved_turns[t].bounds;

        auto res = eng.generate_with_stats(saved_turns[t].ids, o_opt);
        if (res.tokens != opt_results[t].tokens) t1_parity_ok = false;
        opt_wall_ms += res.total_ms;
        opt_warm_ttft_sum_ms += res.ttft_ms;
        ++opt_warm_count;
        total_workload_tokens += res.prompt_tokens + res.tokens.size();
    }

    const auto pcs = eng.prefix_cache_stats();
    const auto es  = eng.engram_stats();
    const auto tcs = tok.cache_stats();

    const double opt_effective_tok_s = 1000.0 * static_cast<double>(total_workload_tokens) / std::max(0.1, opt_wall_ms);
    const double base_equiv_wall_ms  = static_cast<double>(total_workload_tokens) * base_ms_per_tok;
    const double e2e_speedup         = opt_effective_tok_s / std::max(1e-3, base_tok_per_s);
    const double avg_warm_ttft_ms    = opt_warm_ttft_sum_ms / std::max(1, opt_warm_count);
    const double ttft_speedup        = r_base_t1.ttft_ms / std::max(0.01, avg_warm_ttft_ms);

    const bool cache_90_ok =
        (pcs.token_hit_rate() > 90.0) &&
        (pcs.request_hit_rate() > 90.0) &&
        (es.hit_rate() > 90.0) &&
        (tcs.hit_rate() > 90.0);
    const bool speed_100x_ok = (e2e_speedup >= 100.0) && (ttft_speedup >= 100.0);
    const bool all_ok = t1_parity_ok && cache_90_ok && speed_100x_ok;

    std::printf("[PERF_100X_90PCT] 16-req multi-turn+effort-switch session (%zu total tokens) | parity=%s\n"
                "                  Baseline Eager M=1: %7.1f tok/s (Turn1 TTFT=%7.1f ms, 16-req equiv=%7.0f ms)\n"
                "                  Optimized Engine:   %7.1f tok/s (Warm  TTFT=%7.2f ms, 16-req wall =%7.1f ms)\n"
                "                  Speedup:            %7.1fx E2E throughput | %7.1fx Multi-Turn TTFT\n"
                "                  Cache Hit Rates:    PrefixTok=%.1f%% | PrefixReq=%.1f%% | Engram=%.1f%% | Tokenizer=%.1f%% %s\n",
                total_workload_tokens, t1_parity_ok ? "EXACT" : "FAIL",
                base_tok_per_s, r_base_t1.ttft_ms, base_equiv_wall_ms,
                opt_effective_tok_s, avg_warm_ttft_ms, opt_wall_ms,
                e2e_speedup, ttft_speedup,
                pcs.token_hit_rate(), pcs.request_hit_rate(), es.hit_rate(), tcs.hit_rate(),
                all_ok ? "PASS" : "FAIL");

    std::filesystem::remove(tmp_engram);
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
    ok &= test_long_chat_checkpoint_budget(engine, tok);
    ok &= test_document_question_reuse(engine, tok);
    ok &= test_tool_result_retry(engine, tok);
    ok &= test_fresh_tool_sessions(engine, tok);
    ok &= test_alternating_chat_progress(engine, tok);
    ok &= test_mid_conversation_thinking_level_switching(engine, tok);
    ok &= test_effort_at_context_limit(engine, tok);
    ok &= test_100x_speedup_and_90pct_cache_hitrates(tok);

    std::printf("================================================================================\n");
    std::printf("API CACHE & PERFORMANCE SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
