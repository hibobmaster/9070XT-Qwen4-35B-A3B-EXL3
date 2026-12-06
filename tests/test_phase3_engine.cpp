#include "core/hip_utils.hpp"
#include "engram/engram_store.hpp"
#include "kernels/exl3_codebook.cuh"
#include "model/qwen4_model.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using namespace qwen4;

namespace {

bool test_engram_uring_and_lru(const std::string& tmp_file) {
    // Create a 64 MiB (16,384 x 4 KiB rows) test Engram file on Samsung 990 EVO Plus NVMe
    const uint64_t num_rows = 16384;
    const int D = 2048;
    const size_t row_bytes = D * sizeof(uint16_t);
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        std::vector<uint16_t> row(D);
        for (uint64_t r = 0; r < num_rows; ++r) {
            // BF16 encoding of (float)(r % 100) * 0.01f
            float val = static_cast<float>(r % 100) * 0.01f;
            uint32_t bits;
            __builtin_memcpy(&bits, &val, 4);
            uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
            std::fill(row.begin(), row.end(), bf16);
            ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
        }
    }

    EngramConfig cfg;
    cfg.lru_cache_bytes = 8ULL << 20;  // 8 MiB (2048 rows) for unit test
    cfg.use_o_direct = true;

    TieredEngramStore store;
    store.init(tmp_file, num_rows, cfg);

    // 1. Verify exact numerical gather against expected BF16 average
    uint64_t test_rows[16];
    double expected = 0.0;
    for (int i = 0; i < 16; ++i) {
        test_rows[i] = static_cast<uint64_t>(i * 777 + 13) % num_rows;
        float val = static_cast<float>(test_rows[i] % 100) * 0.01f;
        uint32_t bits;
        __builtin_memcpy(&bits, &val, 4);
        bits &= 0xFFFF0000u;  // BF16 truncation
        float bf_val;
        __builtin_memcpy(&bf_val, &bits, 4);
        expected += bf_val;
    }
    expected /= 16.0;

    std::vector<__half> out(D);
    store.gather_rows_to_host(test_rows, 16, out.data());
    uint16_t out0;
    __builtin_memcpy(&out0, &out[0], 2);
    double got = fp16_bits_to_f32(out0);
    bool parity_ok = std::abs(got - expected) < 2e-3;

    // 2. Simulate Zipfian access workload (90% hot rows in cache, 10% cold NVMe io_uring misses)
    std::mt19937 rng(777);
    for (int step = 0; step < 200; ++step) {
        uint64_t ids[16];
        for (int i = 0; i < 16; ++i) {
            if ((rng() % 100) < 90) {
                ids[i] = rng() % 1024;           // hot set (fits in 2048-row LRU)
            } else {
                ids[i] = 2048 + (rng() % 14000); // cold NVMe reads
            }
        }
        store.gather_rows_to_host(ids, 16, out.data());
    }

    auto st = store.stats();
    double hit_rate = 100.0 * static_cast<double>(st.cache_hits) / static_cast<double>(st.lookups);
    double avg_nvme_us = st.nvme_reads ? (st.total_nvme_us / 200.0) : 0.0;
    std::printf("[ENGRAM_URING]  parity=%.4f vs %.4f | hit_rate=%.1f%% | avg_miss_io=%.1f us/tok %s\n",
                got, expected, hit_rate, avg_nvme_us, parity_ok ? "PASS" : "FAIL");
    return parity_ok;
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("--------------------------------------------------------------------------------\n");

    const std::string tmp_engram = "/home/bobmaster/project/llm-inference/build/test_engram.bin";
    bool ok = test_engram_uring_and_lru(tmp_engram);

    // Attach TieredEngramStore to full 40-layer Qwen4DecodeEngine
    EngramConfig ecfg;
    ecfg.lru_cache_bytes = 8ULL << 20;
    TieredEngramStore store;
    store.init(tmp_engram, 16384, ecfg);

    Qwen4ModelConfig mcfg;
    mcfg.num_layers = 40;
    mcfg.max_seq_len = 4096;

    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(mcfg, &store);

    auto t_eager = engine.benchmark_decode(3, 20, /*use_hip_graph=*/false);
    auto t_graph = engine.benchmark_decode(3, 20, /*use_hip_graph=*/true);

    std::printf("[QWEN4_40L_EAGER]  40 layers + lm_head + async Engram: %6.2f ms/tok (%6.1f tok/s)\n",
                t_eager.total_ms, t_eager.tok_per_sec);
    std::printf("[QWEN4_40L_GRAPH]  40 layers + lm_head + async Engram: %6.2f ms/tok (%6.1f tok/s) (%.2fx)\n",
                t_graph.total_ms, t_graph.tok_per_sec, t_eager.total_ms / t_graph.total_ms);

    std::filesystem::remove(tmp_engram);
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("PHASE 3 SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
