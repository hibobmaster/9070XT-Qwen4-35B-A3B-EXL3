#include "core/hip_utils.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_wmma.hpp"
#include "loader/checkpoint_loader.hpp"
#include "model/mtp_speculative.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace qwen4;

namespace {

bool test_wmma_parity_and_tflops() {
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    bool all_ok = true;

    // 1. Parity check for all 5 EXL3 bitrates on gfx1201 native WMMA
    const int M = 64, K = 256, N = 128;
    for (int bpw : {2, 3, 4, 6, 8}) {
        const size_t num_u16 = static_cast<size_t>(K / 16) * (N / 16) * 16 * bpw;
        std::vector<uint16_t> h_trellis(num_u16), h_x(M * K);
        for (auto& v : h_trellis) v = static_cast<uint16_t>(rng());
        for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));

        // CPU reference W_dq and Y = X @ W_dq
        std::vector<float> W(K * N);
        for (int kb = 0; kb < K / 16; ++kb) {
            for (int nb = 0; nb < N / 16; ++nb) {
                uint16_t tile[16][16];
                reconstruct_tile_mcg_host(
                    h_trellis.data() + (static_cast<size_t>(kb) * (N / 16) + nb) * 16 * bpw,
                    bpw, tile);
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        W[(kb * 16 + r) * N + (nb * 16 + c)] = fp16_bits_to_f32(tile[r][c]);
            }
        }
        std::vector<float> ref_y(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) {
                float xmk = fp16_bits_to_f32(h_x[m * K + k]);
                for (int n = 0; n < N; ++n) ref_y[m * N + n] += xmk * W[k * N + n];
            }

        uint16_t* d_t; __half *d_x, *d_y;
        HIP_CHECK(hipMalloc(&d_t, num_u16 * 2));
        HIP_CHECK(hipMalloc(&d_x, M * K * 2));
        HIP_CHECK(hipMalloc(&d_y, M * N * 2));
        HIP_CHECK(hipMemcpy(d_t, h_trellis.data(), num_u16 * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * K * 2, hipMemcpyHostToDevice));

        exl3_wmma_gemm_raw(d_t, d_x, d_y, M, K, N, bpw);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint16_t> gpu_y(M * N);
        HIP_CHECK(hipMemcpy(gpu_y.data(), d_y, M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_t)); HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));

        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < ref_y.size(); ++i) {
            double d = ref_y[i] - fp16_bits_to_f32(gpu_y[i]);
            se += d * d;
            sr += static_cast<double>(ref_y[i]) * ref_y[i];
        }
        double rel_l2 = std::sqrt(se / (sr + 1e-12));
        bool ok = rel_l2 < 1e-3;
        std::printf("[WMMA_GFX12]    bpw=%d [%dx%dx%d]: rel_l2=%.3e %s\n",
                    bpw, M, K, N, rel_l2, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    // 2. Prefill TFLOPs benchmark on RX 9070 XT (M=2048 tokens, K=2048, N=4096 @ 6 bpw)
    const int BM = 2048, BK = 2048, BN = 4096, BBPW = 6;
    const size_t t_bytes = static_cast<size_t>(BK / 16) * (BN / 16) * 16 * BBPW * 2;
    uint16_t* d_t; __half *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_t, t_bytes));
    HIP_CHECK(hipMalloc(&d_x, static_cast<size_t>(BM) * BK * 2));
    HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(BM) * BN * 2));
    HIP_CHECK(hipMemset(d_t, 0x5A, t_bytes));
    HIP_CHECK(hipMemset(d_x, 0x38, static_cast<size_t>(BM) * BK * 2));

    for (int i = 0; i < 10; ++i) exl3_wmma_gemm_raw(d_t, d_x, d_y, BM, BK, BN, BBPW);
    HIP_CHECK(hipDeviceSynchronize());

    GpuTimer t;
    t.start();
    for (int i = 0; i < 50; ++i) exl3_wmma_gemm_raw(d_t, d_x, d_y, BM, BK, BN, BBPW);
    double ms = t.stop_ms() / 50.0;
    double flops = 2.0 * BM * BK * BN;
    double tflops = (flops / 1e12) / (ms / 1e3);
    std::printf("[WMMA_BENCH]    Prefill M=%d [%dx%d @ %dbpw]: %.3f ms (%.1f TFLOPs)\n",
                BM, BK, BN, BBPW, ms, tflops);

    HIP_CHECK(hipFree(d_t)); HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));
    return all_ok;
}

bool test_mtp_controller() {
    MtpSpeculativeController mtp;
    // Case 1: All 3 drafts match -> 4 tokens accepted!
    auto r1 = mtp.verify_greedy({10, 20, 30}, {10, 20, 30, 40});
    // Case 2: 2 drafts match, 3rd mismatches -> 3 tokens accepted (10, 20, 99)
    auto r2 = mtp.verify_greedy({10, 20, 30}, {10, 20, 99, 40});
    // Case 3: 0 drafts match -> 1 exact target token accepted (77)
    auto r3 = mtp.verify_greedy({10, 20, 30}, {77, 20, 30, 40});

    bool ok = (r1.accepted_tokens == std::vector<int32_t>{10, 20, 30, 40}) &&
              (r2.accepted_tokens == std::vector<int32_t>{10, 20, 99}) &&
              (r3.accepted_tokens == std::vector<int32_t>{77});
    std::printf("[MTP_SPEC]      lossless greedy verify: avg=%.2f tok/step (accept=%.1f%%) %s\n",
                mtp.stats().avg_tokens_per_step(), mtp.stats().acceptance_rate() * 100.0,
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_vision_pcie5_streamer() {
    // Benchmark real PCIe 5.0 x16 DMA of 0.85 GiB pinned Vision tower -> RX 9070 XT VRAM
    const size_t vis_bytes = 850ULL << 20;  // 850 MiB
    OnDemandVisionStreamer streamer;
    streamer.init_pinned_host(vis_bytes);
    // Warmup + timed transfer
    (void)streamer.stage_to_gpu();
    float ms = streamer.stage_to_gpu();
    double gbps = (static_cast<double>(vis_bytes) / 1e9) / (ms / 1e3);
    streamer.release_gpu();
    bool ok = (gbps > 20.0);
    std::printf("[VISION_PCIE5]  850 MiB Pinned -> VRAM DMA: %.2f ms (%.1f GB/s) %s\n",
                ms, gbps, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("--------------------------------------------------------------------------------\n");
    bool ok = true;
    ok &= test_wmma_parity_and_tflops();
    ok &= test_mtp_controller();
    ok &= test_vision_pcie5_streamer();
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("PHASE 4 SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
