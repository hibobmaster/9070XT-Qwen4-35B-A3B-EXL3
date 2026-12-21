#include "core/prefill.hpp"
#include "cache/prefix_cache.hpp"
#include "core/hip_graph.hpp"
#include "core/hip_utils.hpp"
#include "kernels/deltanet.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_wmma.hpp"
#include "kernels/hyper_conn.hpp"
#include "kernels/mtp_shortlist.hpp"
#include "kernels/qsa_attention.hpp"
#include "kernels/sampling.hpp"
#include "loader/checkpoint_loader.hpp"
#include "model/mtp_speculative.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <numeric>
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

bool test_wmma_splitk_determinism() {
    struct Shape { int M, K, N; const char* kernel; };
    const Shape shapes[] = {
        {32,  2048, 512, "16x64_sk4"},
        {87,  2048, 512, "64x64_sk4_boundM"},
        {128, 2048, 512, "64x64_sk4"},
        {200, 2048, 512, "64x64_sk4_boundM"},
        {512, 2048, 512, "128x64_k32"},
    };
    constexpr int kBpw = 4;
    constexpr int kLaunches = 4000;
    constexpr int kBatch = 64;
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    bool all_ok = true;
    for (const auto& s : shapes) {
        const size_t tile_u32 = static_cast<size_t>(exl3_tile_u32(kBpw));
        const size_t tiles = static_cast<size_t>(s.K / 16) * (s.N / 16);
        std::vector<uint32_t> h_trellis(tiles * tile_u32);
        for (auto& w : h_trellis) w = rng();

        const size_t x_elems = static_cast<size_t>(s.M) * s.K;
        const size_t out_elems = static_cast<size_t>(s.M) * s.N;
        std::vector<uint16_t> h_x(x_elems);
        for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));

        uint16_t* d_t = nullptr;
        __half* d_x = nullptr;
        __half* d_y = nullptr;
        HIP_CHECK(hipMalloc(&d_t, h_trellis.size() * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_x, x_elems * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(kBatch) * out_elems * sizeof(uint16_t)));
        HIP_CHECK(hipMemcpy(d_t, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), x_elems * sizeof(uint16_t), hipMemcpyHostToDevice));

        std::vector<uint16_t> ref(out_elems), got(static_cast<size_t>(kBatch) * out_elems);
        exl3_wmma_gemm_raw(d_t, d_x, d_y, s.M, s.K, s.N, kBpw, stream, Exl3Codebook::Mul1);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(ref.data(), d_y, out_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

        int nonfinite_ref = 0;
        for (uint16_t h : ref) {
            if ((h & 0x7C00u) == 0x7C00u) ++nonfinite_ref;
        }

        int differing = 0;
        int nonfinite_launches = 0;
        for (int done = 0; done < kLaunches; ) {
            const int n = std::min(kBatch, kLaunches - done);
            for (int i = 0; i < n; ++i) {
                exl3_wmma_gemm_raw(d_t, d_x, d_y + static_cast<size_t>(i) * out_elems,
                                   s.M, s.K, s.N, kBpw, stream, Exl3Codebook::Mul1);
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(got.data(), d_y, static_cast<size_t>(n) * out_elems * sizeof(uint16_t),
                                hipMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                const uint16_t* g = got.data() + static_cast<size_t>(i) * out_elems;
                if (std::memcmp(g, ref.data(), out_elems * sizeof(uint16_t)) != 0) {
                    ++differing;
                    for (size_t e = 0; e < out_elems; ++e) {
                        if ((g[e] & 0x7C00u) == 0x7C00u) {
                            ++nonfinite_launches;
                            break;
                        }
                    }
                }
            }
            done += n;
        }

        HIP_CHECK(hipFree(d_y));
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_t));

        const bool ok = (nonfinite_ref == 0) && (differing == 0);
        std::printf("[WMMA_DETERM]   %-16s [%3dx%dx%d @ %dbpw]: %d/%d diff, nonfinite_ref=%d %s\n",
                    s.kernel, s.M, s.K, s.N, kBpw, differing, kLaunches, nonfinite_ref,
                    ok ? "PASS" : "FAIL");
        if (!ok && nonfinite_launches > 0) {
            std::printf("                (nonfinite values observed in %d differing launches)\n",
                        nonfinite_launches);
        }
        all_ok &= ok;
    }

    HIP_CHECK(hipStreamDestroy(stream));
    return all_ok;
}

bool test_mtp_shortlist() {
    constexpr int K = 2048, B = 257, N = B * 128;  // non-power-of-two block count
    std::mt19937 rng(230);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<uint16_t> trellis((K / 16) * (N / 16) * exl3_tile_u16(6));
    std::vector<uint16_t> x(K), suh(K, f32_to_fp16_bits(1)), svh(N), ref(N), got(N);
    for (auto& v : trellis) v = static_cast<uint16_t>(rng());
    for (auto& v : svh) v = f32_to_fp16_bits(dist(rng));

    std::vector<void*> buffers;
    auto alloc = [&]<typename T>(size_t n, const void* src = nullptr) {
        T* ptr = nullptr;
        HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
        buffers.push_back(ptr);
        if (src) HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(T), hipMemcpyHostToDevice));
        return ptr;
    };
    const Exl3LinearGpu head{
        alloc.operator()<uint16_t>(trellis.size(), trellis.data()),
        alloc.operator()<__half>(K, suh.data()), alloc.operator()<__half>(N, svh.data()),
        K, N, 6, Exl3Codebook::Mul1};
    auto half_buf = [&](size_t n) { return alloc.operator()<__half>(n); };
    auto* d_x = half_buf(K);
    auto* d_ref = half_buf(N);
    auto* d_logits = half_buf(N);
    auto* d_slab = half_buf(MtpShortlist::kBuildRows * N);
    auto* d_rot = half_buf(MtpShortlist::kBuildRows * N);
    MtpShortlist list;
    list.blocks = 31;
    list.signs = alloc.operator()<uint32_t>(MtpShortlist::kWords * N);
    list.scratch = alloc.operator()<MtpShortlist::Scratch>(1);
    SamplingStepMeta meta;
    meta.greedy_only = 0;
    meta.temperature = 1;
    meta.top_k = 20;
    auto* d_meta = alloc.operator()<SamplingStepMeta>(1, &meta);
    auto* d_dist = alloc.operator()<SpecDraftDist>(1);
    auto* d_tok = alloc.operator()<int32_t>(1);
    auto* d_sv = alloc.operator()<float>(kSampleStageBlocks * kSampleStageMaxK);
    auto* d_si = alloc.operator()<int32_t>(kSampleStageBlocks * kSampleStageMaxK);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    list.build(head, d_slab, d_rot, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    HipGraphRunner graph;
    graph.capture(stream, [&](hipStream_t s) {
        list.project(head, d_x, d_logits, s);
        sample_and_export_draft_dist_fp16(d_logits, nullptr, N, d_meta, 0, d_dist, d_tok, s);
    });

    bool ok = true;
    for (int trial = 0; trial < 3; ++trial) {
        std::fill(x.begin(), x.end(), 0);
        if (trial == 0) {
            for (auto& v : x) v = f32_to_fp16_bits(dist(rng));
        } else if (trial == 1) {
            // WHT produces +127 in the first 128 channels and -127 in the last 128.
            x[0] = f32_to_fp16_bits(1);
            x[K - 128] = f32_to_fp16_bits(-1);
        } // Last replay tests an all-zero input, tied scores and stale logits.
        HIP_CHECK(hipMemcpy(d_x, x.data(), K * 2, hipMemcpyHostToDevice));
        exl3_gemv_forward(head, d_x, d_ref, d_rot, nullptr, 1, stream);
        graph.launch(stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        MtpShortlist::Scratch sc;
        SpecDraftDist draft;
        HIP_CHECK(hipMemcpy(&sc, list.scratch, sizeof(sc), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&draft, d_dist, sizeof(draft), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ref.data(), d_ref, N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got.data(), d_logits, N * 2, hipMemcpyDeviceToHost));
        if (trial == 1) {
            std::vector<uint32_t> signs(MtpShortlist::kWords * N);
            HIP_CHECK(hipMemcpy(signs.data(), list.signs, signs.size() * 4, hipMemcpyDeviceToHost));
            for (int b = 0; b < B; ++b) {
                float best = -INFINITY;
                for (int n = b * 128; n < (b + 1) * 128; ++n) {
                    int delta = 0;
                    for (int w = 0; w < 4; ++w) {
                        delta += std::popcount(signs[w * N + n]);
                        delta -= std::popcount(signs[(MtpShortlist::kWords - 4 + w) * N + n]);
                    }
                    best = std::max(best, 254 * delta * fp16_bits_to_f32(svh[n]));
                }
                ok &= best == sc.scores[b];
            }
        }
        std::vector<int> ids(B);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return sc.scores[a] > sc.scores[b]; });
        std::vector<bool> kept(B);
        for (int i = 0; i < list.blocks; ++i) {
            ok &= sc.selected[i] == ids[i];
            kept[ids[i]] = true;
        }
        for (int n = 0; n < N; ++n) ok &= got[n] == (kept[n / 128] ? ref[n] : 0xfc00);
        float sum = 0;
        ok &= draft.count > 0 && draft.count <= meta.top_k;
        for (int i = 0; i < std::min(draft.count, meta.top_k); ++i) {
            const int n = draft.ids[i];
            ok &= n >= 0 && n < N && kept[n / 128];
            sum += draft.probs[i];
        }
        ok &= std::abs(sum - 1.0f) < 1e-5f;

        // Compare the actual MTP proposal distribution with a full scan of
        // the same masked head, including tiny, uneven and maximum shortlists.
        for (int width : {1, 31, 128, 256, 257}) {
            list.blocks = width;
            list.project(head, d_x, d_logits, stream);
            auto proposal = [&](bool compact) {
                sample_and_export_draft_dist_fp16(d_logits, nullptr, N, d_meta, 0, d_dist, d_tok,
                                                  stream, d_sv, d_si, compact ? list.scratch->selected : nullptr,
                                                  width);
                SpecDraftDist out;
                HIP_CHECK(hipStreamSynchronize(stream));
                HIP_CHECK(hipMemcpy(&out, d_dist, sizeof(out), hipMemcpyDeviceToHost));
                return out;
            };
            const auto full = proposal(false);
            const auto sparse = proposal(true);
            ok &= full.draft_token == sparse.draft_token && full.count == sparse.count &&
                  full.p_draft == sparse.p_draft;
            for (int t = 0; t < full.count; ++t) {
                ok &= full.ids[t] == sparse.ids[t] && full.probs[t] == sparse.probs[t];
            }
        }
        list.blocks = 31;
    }
    graph.reset();
    HIP_CHECK(hipStreamDestroy(stream));
    for (auto* p : buffers) HIP_CHECK(hipFree(p));
    std::printf("[MTP_SHORTLIST] scores, EXL3 logits, masked sampling and graph replay %s\n", ok ? "PASS" : "FAIL");
    return ok;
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

bool test_qsa_wmma_indexer_parity_and_speed() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> qdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> kdist(-2.0f, 2.0f);

    QsaConfig cfg;
    const int M = 256;
    const int max_blocks = 8192;  // 32K tokens
    const int max_pages = max_blocks / 4;
    const int sel_stride = cfg.indexer_block_budget + 1;

    // Non-identity shuffled physical page table
    std::vector<int32_t> h_pt(max_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::shuffle(h_pt.begin(), h_pt.end(), rng);

    std::vector<Int8Vec128> h_idx_k(max_blocks);
    for (int g = 0; g < max_blocks; ++g) {
        int pg = (h_pt[g >> 2] << 2) | (g & 3);
        float amax = 0.0f;
        float vals[128];
        for (int d = 0; d < 128; ++d) {
            vals[d] = kdist(rng);
            amax = std::max(amax, std::fabs(vals[d]));
        }
        float scale = (amax > 1e-6f) ? (amax / 127.0f) : 1.0f;
        h_idx_k[pg].scale = __float2half(scale);
        for (int d = 0; d < 128; ++d) {
            int q = std::max(-127, std::min(127, static_cast<int>(std::llround(vals[d] / scale))));
            h_idx_k[pg].q[d] = static_cast<int8_t>(q);
        }
    }

    std::vector<uint16_t> h_idx_q(static_cast<size_t>(M) * 4 * 128);
    for (auto& v : h_idx_q) v = f32_to_fp16_bits(qdist(rng));

    int32_t* d_pt = nullptr;
    Int8Vec128* d_k = nullptr;
    __half* d_q = nullptr;
    float* d_scores = nullptr;
    int32_t* d_sel = nullptr;
    HIP_CHECK(hipMalloc(&d_pt, max_pages * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_k, max_blocks * sizeof(Int8Vec128)));
    HIP_CHECK(hipMalloc(&d_q, h_idx_q.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_scores, static_cast<size_t>(QsaConfig::kIdxScoreBatch) * max_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sel, static_cast<size_t>(M) * sel_stride * sizeof(int32_t)));

    HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_idx_k.data(), h_idx_k.size() * sizeof(Int8Vec128), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_q, h_idx_q.data(), h_idx_q.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    bool all_ok = true;
    // Check both short-context fast path (start_pos=2000) and long-context sparse top-512 (start_pos=32512 -> comp=8192)
    for (int start_pos : {1000, 32512}) {
        HIP_CHECK(hipMemset(d_sel, 0xFF, static_cast<size_t>(M) * sel_stride * sizeof(int32_t)));
        qsa_indexer_score_select_batch_gpu(
            d_q, d_k, d_pt, nullptr, start_pos, M, cfg, max_blocks, d_scores, d_sel);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int32_t> h_sel(static_cast<size_t>(M) * sel_stride);
        HIP_CHECK(hipMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(int32_t), hipMemcpyDeviceToHost));

        // Verify selected blocks vs exact CPU reference on sample tokens (0, 127, 255)
        for (int m : {0, 127, 255}) {
            const int max_seq = start_pos + m + 1;
            const int comp_m = max_seq >> 2;
            const bool has_tail = ((max_seq & 3) != 0);
            const int32_t* got = h_sel.data() + static_cast<size_t>(m) * sel_stride;
            if (comp_m <= cfg.indexer_block_budget) {
                for (int b = 0; b < comp_m + (has_tail ? 1 : 0); ++b) {
                    if (got[b] != b) all_ok = false;
                }
            } else {
                std::vector<std::pair<float, int32_t>> cpu_sc(comp_m);
                constexpr float kInvSqrt128 = 0.08838834764831845f;
                for (int g = 0; g < comp_m; ++g) {
                    int pg = (h_pt[g >> 2] << 2) | (g & 3);
                    float ks = __half2float(h_idx_k[pg].scale);
                    float tot = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        const uint16_t* qp = h_idx_q.data() + (static_cast<size_t>(m) * 4 + h) * 128;
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) {
                            dot += fp16_bits_to_f32(qp[d]) * (static_cast<float>(h_idx_k[pg].q[d]) * ks);
                        }
                        tot += std::max(0.0f, dot * kInvSqrt128);
                    }
                    cpu_sc[g] = {tot, g};
                }
                std::partial_sort(cpu_sc.begin(), cpu_sc.begin() + cfg.indexer_block_budget, cpu_sc.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                std::vector<int32_t> expected(cfg.indexer_block_budget);
                for (int k = 0; k < cfg.indexer_block_budget; ++k) expected[k] = cpu_sc[k].second;
                std::sort(expected.begin(), expected.end());
                for (int k = 0; k < cfg.indexer_block_budget; ++k) {
                    if (got[k] != expected[k]) {
                        all_ok = false;
                        break;
                    }
                }
                if (has_tail && got[cfg.indexer_block_budget] != comp_m) all_ok = false;
            }
        }
    }

    // Time M=256 batched WMMA indexer at 32K context (comp=8192)
    GpuTimer t;
    t.start();
    for (int it = 0; it < 20; ++it) {
        qsa_indexer_score_select_batch_gpu(
            d_q, d_k, d_pt, nullptr, 32512, M, cfg, max_blocks, d_scores, d_sel);
    }
    double ms = t.stop_ms() / 20.0;
    std::printf("[QSA_WMMA_IDX]  M=256 @ 32K ctx (non-identity pages): %.3f ms/layer %s\n",
                ms, all_ok ? "PASS" : "FAIL");

    // Exercise a zero row, one outlier, a tie at rank 512, and a cutoff
    // bucket too large to compact. Group 8188 is outside the last full float4.
    constexpr int last = 8188;
    std::fill(h_idx_q.begin(), h_idx_q.end(), 0);
    for (int m = 0; m < 4; ++m) h_idx_q[m * 512 + m] = f32_to_fp16_bits(1.0f);
    for (int g = 0; g < max_blocks; ++g) {
        auto& k = h_idx_k[(h_pt[g >> 2] << 2) | (g & 3)];
        k.scale = __float2half(1.0f);
        k.q[0] = 0;
        k.q[1] = g == last;
        k.q[2] = g == last ? 2 : (g < 5600 && g % 8 == 0);
        k.q[3] = 1;
    }
    HIP_CHECK(hipMemcpy(d_k, h_idx_k.data(), h_idx_k.size() * sizeof(Int8Vec128), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_q, h_idx_q.data(), 4 * 512 * sizeof(uint16_t), hipMemcpyHostToDevice));
    qsa_indexer_score_select_batch_gpu(
        d_q, d_k, d_pt, nullptr, (last + 1) * 4, 4, cfg, max_blocks, d_scores, d_sel);
    std::vector<int32_t> ids(4 * sel_stride);
    HIP_CHECK(hipMemcpy(ids.data(), d_sel, ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    bool ties_ok = true;
    for (int m = 0; m < 4; ++m) {
        for (int i = 0; i < 512; ++i) {
            int expected = m == 2 ? i * 8 : i;
            if (i == 511 && (m == 1 || m == 2)) expected = last;
            ties_ok &= ids[m * sel_stride + i] == expected;
        }
        if (m < 3) ties_ok &= ids[m * sel_stride + 512] == last + 1;
    }
    std::printf("[QSA_TOPK]      ties, partial vectors and wide buckets %s\n", ties_ok ? "PASS" : "FAIL");
    all_ok &= ties_ok;

    HIP_CHECK(hipFree(d_pt));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_scores));
    HIP_CHECK(hipFree(d_sel));
    return all_ok;
}

bool test_deltanet_prefill_tile16(int M) {
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_real_distribution<float> sdist(-0.3f, 0.3f);

    DeltaNetConfig cfg;
    const int H = cfg.num_v_heads;  // 32
    const int D = cfg.head_dim;     // 128

    float *d_A_log = nullptr, *d_dt_bias = nullptr;
    __half *d_norm_w = nullptr;
    HIP_CHECK(hipMalloc(&d_A_log, H * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dt_bias, H * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_norm_w, D * sizeof(__half)));

    std::vector<float> h_A_log(H), h_dt_bias(H);
    for (int h = 0; h < H; ++h) {
        h_A_log[h] = -3.5f + 0.12f * h;
        h_dt_bias[h] = -0.5f + 0.04f * h;
    }
    std::vector<uint16_t> h_nw(D);
    for (int d = 0; d < D; ++d) h_nw[d] = f32_to_fp16_bits(0.8f + 0.4f * dist(rng));
    HIP_CHECK(hipMemcpy(d_A_log, h_A_log.data(), H * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dt_bias, h_dt_bias.data(), H * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_norm_w, h_nw.data(), D * sizeof(__half), hipMemcpyHostToDevice));

    std::vector<uint16_t> h_qkv(static_cast<size_t>(M) * 8192);
    std::vector<uint16_t> h_z(static_cast<size_t>(M) * 4096);
    std::vector<uint16_t> h_a(static_cast<size_t>(M) * H);
    std::vector<uint16_t> h_b(static_cast<size_t>(M) * H);
    for (auto& v : h_qkv) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_z) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_a) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_b) v = f32_to_fp16_bits(dist(rng));

    const size_t st_elems = static_cast<size_t>(H) * D * D;
    std::vector<float> h_state0(st_elems);
    for (auto& v : h_state0) v = sdist(rng);

    __half *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
    __half *d_out_ref = nullptr, *d_out_tile16 = nullptr;
    float *d_st_ref = nullptr, *d_st_tile16 = nullptr;
    float *d_qk_sc = nullptr, *d_o_sc = nullptr, *d_ab_sc = nullptr;

    HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * 2));
    HIP_CHECK(hipMalloc(&d_z, h_z.size() * 2));
    HIP_CHECK(hipMalloc(&d_a, h_a.size() * 2));
    HIP_CHECK(hipMalloc(&d_b, h_b.size() * 2));
    HIP_CHECK(hipMalloc(&d_out_ref, static_cast<size_t>(M) * 4096 * 2));
    HIP_CHECK(hipMalloc(&d_out_tile16, static_cast<size_t>(M) * 4096 * 2));
    HIP_CHECK(hipMalloc(&d_st_ref, st_elems * 4));
    HIP_CHECK(hipMalloc(&d_st_tile16, st_elems * 4));
    HIP_CHECK(hipMalloc(&d_qk_sc, static_cast<size_t>(M) * cfg.num_k_heads * 256 * 4));
    HIP_CHECK(hipMalloc(&d_o_sc, static_cast<size_t>(M) * H * D * 4));
    HIP_CHECK(hipMalloc(&d_ab_sc, static_cast<size_t>(M) * H * 2 * 4));

    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_z, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_a, h_a.data(), h_a.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_st_ref, h_state0.data(), st_elems * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_st_tile16, h_state0.data(), st_elems * 4, hipMemcpyHostToDevice));

    for (int m = 0; m < M; ++m) {
        const __half* qkv_m = d_qkv + static_cast<size_t>(m) * 8192;
        deltanet_recurrent_decode_step(
            qkv_m + 0, qkv_m + 2048, qkv_m + 4096,
            d_z + static_cast<size_t>(m) * 4096,
            d_a + static_cast<size_t>(m) * H,
            d_b + static_cast<size_t>(m) * H,
            d_A_log, d_dt_bias, d_norm_w,
            d_st_ref, d_out_ref + static_cast<size_t>(m) * 4096, cfg, nullptr);
    }
    deltanet_recurrent_decode_batch(
        d_qkv, d_z, d_a, d_b, d_A_log, d_dt_bias, d_norm_w,
        d_st_tile16, d_out_tile16, M, cfg, nullptr, d_qk_sc, d_o_sc, d_ab_sc);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> out_r(static_cast<size_t>(M) * 4096), out_t(static_cast<size_t>(M) * 4096);
    std::vector<float> st_r(st_elems), st_t(st_elems);
    HIP_CHECK(hipMemcpy(out_r.data(), d_out_ref, out_r.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_t.data(), d_out_tile16, out_t.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(st_r.data(), d_st_ref, st_r.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(st_t.data(), d_st_tile16, st_t.size() * 4, hipMemcpyDeviceToHost));

    auto check_metrics = [](const auto& a, const auto& b, bool fp16, double& rel_l2, double& cos_sim) {
        double se = 0.0, sr = 0.0, dot = 0.0, sb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double va = fp16 ? fp16_bits_to_f32(static_cast<uint16_t>(a[i])) : static_cast<double>(a[i]);
            double vb = fp16 ? fp16_bits_to_f32(static_cast<uint16_t>(b[i])) : static_cast<double>(b[i]);
            double d = va - vb;
            se += d * d;
            sr += va * va;
            sb += vb * vb;
            dot += va * vb;
        }
        rel_l2 = std::sqrt(se / (sr + 1e-12));
        cos_sim = dot / (std::sqrt(sr * sb) + 1e-12);
    };

    double out_rel = 0.0, out_cos = 0.0, st_rel = 0.0, st_cos = 0.0;
    check_metrics(out_r, out_t, true, out_rel, out_cos);
    check_metrics(st_r, st_t, false, st_rel, st_cos);

    // Warmup + benchmark tile16
    deltanet_recurrent_decode_batch(
        d_qkv, d_z, d_a, d_b, d_A_log, d_dt_bias, d_norm_w,
        d_st_tile16, d_out_tile16, M, cfg, nullptr, d_qk_sc, d_o_sc, d_ab_sc);
    GpuTimer t16;
    t16.start();
    for (int it = 0; it < 20; ++it) {
        deltanet_recurrent_decode_batch(
            d_qkv, d_z, d_a, d_b, d_A_log, d_dt_bias, d_norm_w,
            d_st_tile16, d_out_tile16, M, cfg, nullptr, d_qk_sc, d_o_sc, d_ab_sc);
    }
    const double ms = t16.stop_ms() / 20.0;

    const bool ok = (out_rel < 1e-3) && (out_cos > 0.99999) &&
                    (st_rel < 1e-3) && (st_cos > 0.99999);
    std::printf("[DELTANET_T16]  M=%d out_rel=%.3e cos=%.7f | st_rel=%.3e cos=%.7f (%.3f ms) %s\n",
                M, out_rel, out_cos, st_rel, st_cos, ms, ok ? "PASS" : "FAIL");

    HIP_CHECK(hipFree(d_qkv)); HIP_CHECK(hipFree(d_z));
    HIP_CHECK(hipFree(d_a));   HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_out_ref)); HIP_CHECK(hipFree(d_out_tile16));
    HIP_CHECK(hipFree(d_st_ref));  HIP_CHECK(hipFree(d_st_tile16));
    HIP_CHECK(hipFree(d_qk_sc));   HIP_CHECK(hipFree(d_o_sc));
    HIP_CHECK(hipFree(d_ab_sc));
    HIP_CHECK(hipFree(d_A_log));
    HIP_CHECK(hipFree(d_dt_bias));
    HIP_CHECK(hipFree(d_norm_w));
    return ok;
}

bool test_prefix_cache_cow_idx_and_async_save() {
    constexpr int max_pages = 8;
    constexpr int page_tokens = 16;
    constexpr int idx_blocks_per_page = page_tokens / 4;
    constexpr size_t kv_page_bytes = page_tokens * 2 * (256 / 32) * sizeof(Int4Group32);  // 4608 B
    constexpr size_t slab_bytes = 2ULL << 20;  // 2 MiB recurrent slab

    Int4Group32 *k0 = nullptr, *v0 = nullptr, *k1 = nullptr, *v1 = nullptr;
    Int8Vec128 *idx0 = nullptr, *idx1 = nullptr;
    uint8_t *d_slab = nullptr, *d_backup = nullptr;
    int32_t *d_pt = nullptr;
    HIP_CHECK(hipMalloc(&k0, max_pages * kv_page_bytes));
    HIP_CHECK(hipMalloc(&v0, max_pages * kv_page_bytes));
    HIP_CHECK(hipMalloc(&k1, max_pages * kv_page_bytes));
    HIP_CHECK(hipMalloc(&v1, max_pages * kv_page_bytes));
    HIP_CHECK(hipMalloc(&idx0, max_pages * idx_blocks_per_page * sizeof(Int8Vec128)));
    HIP_CHECK(hipMalloc(&idx1, max_pages * idx_blocks_per_page * sizeof(Int8Vec128)));
    HIP_CHECK(hipMalloc(&d_slab, slab_bytes));
    HIP_CHECK(hipMalloc(&d_backup, slab_bytes));
    HIP_CHECK(hipMalloc(&d_pt, max_pages * sizeof(int32_t)));

    // Populate distinct byte patterns on logical pages 0 and 1
    std::vector<uint8_t> pat_kv(kv_page_bytes);
    for (size_t i = 0; i < pat_kv.size(); ++i) pat_kv[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
    std::vector<uint8_t> pat_idx(idx_blocks_per_page * sizeof(Int8Vec128));
    for (size_t i = 0; i < pat_idx.size(); ++i) pat_idx[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFFu);
    std::vector<uint8_t> h_slab(slab_bytes);
    for (size_t i = 0; i < h_slab.size(); ++i) h_slab[i] = static_cast<uint8_t>((i * 19 + 3) & 0xFFu);

    HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(k0) + kv_page_bytes, pat_kv.data(), pat_kv.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(v1) + kv_page_bytes, pat_kv.data(), pat_kv.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(idx0 + idx_blocks_per_page, pat_idx.data(), pat_idx.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(idx1 + idx_blocks_per_page, pat_idx.data(), pat_idx.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_slab, h_slab.data(), slab_bytes, hipMemcpyHostToDevice));

    hipStream_t comp_s = nullptr, dma_s = nullptr;
    HIP_CHECK(hipStreamCreate(&comp_s));
    HIP_CHECK(hipStreamCreate(&dma_s));

    PrefixCacheConfig cfg;
    cfg.enabled = true;
    cfg.max_snapshots = 4;
    cfg.min_prefix_tokens = 4;

    HybridPrefixCache pc;
    pc.init(cfg, max_pages, page_tokens, slab_bytes, kv_page_bytes, {k0, k1}, {v0, v1}, {idx0, idx1});
    pc.ensure_active_pages(2, d_pt, comp_s);  // active pages = [0, 1]

    std::vector<int32_t> p1(20);
    for (int i = 0; i < 20; ++i) p1[i] = 100 + i;  // non-16-aligned length -> page 1 is partial tail!
    pc.save_snapshot(p1.data(), p1.size(), d_slab, true, false, -1, comp_s, false, d_backup, dma_s);

    // Clear GPU slab, wait DMA, and restore snapshot (forces CoW on shared partial tail page 1 -> new page 2!)
    HIP_CHECK(hipMemsetAsync(d_slab, 0, slab_bytes, comp_s));
    std::vector<int32_t> p2 = p1;
    p2.push_back(999);
    auto match = pc.lookup(p2);
    pc.restore(match, p2.size(), d_slab, d_pt, comp_s);
    HIP_CHECK(hipStreamSynchronize(comp_s));

    std::vector<int32_t> got_pt(2);
    std::vector<uint8_t> got_slab(slab_bytes);
    HIP_CHECK(hipMemcpy(got_pt.data(), d_pt, 2 * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_slab.data(), d_slab, slab_bytes, hipMemcpyDeviceToHost));

    const int new_tail = got_pt[1];
    std::vector<uint8_t> got_kv0(kv_page_bytes), got_kv1(kv_page_bytes);
    std::vector<uint8_t> got_idx0(pat_idx.size()), got_idx1(pat_idx.size());
    HIP_CHECK(hipMemcpy(got_kv0.data(), reinterpret_cast<uint8_t*>(k0) + new_tail * kv_page_bytes, kv_page_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_kv1.data(), reinterpret_cast<uint8_t*>(v1) + new_tail * kv_page_bytes, kv_page_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_idx0.data(), idx0 + new_tail * idx_blocks_per_page, pat_idx.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_idx1.data(), idx1 + new_tail * idx_blocks_per_page, pat_idx.size(), hipMemcpyDeviceToHost));

    bool ok = (match.matched_tokens == 20) &&
              (got_pt[0] == 0) && (new_tail == 2) &&
              (got_slab == h_slab) &&
              (got_kv0 == pat_kv) && (got_kv1 == pat_kv) &&
              (got_idx0 == pat_idx) && (got_idx1 == pat_idx) &&
              (pc.stats().cow_page_copies == 1);

    std::printf("[PREFIX_COW]    async_dma + fused_cow (k/v + idx_k_cache) -> new_page=%d %s\n",
                new_tail, ok ? "PASS" : "FAIL");

    // A greedy request may extend a sampled prefix but cannot borrow its
    // sampled next token. A shorter input must never replay prompt text.
    pc.clear_all();
    pc.ensure_active_pages(max_pages, d_pt, comp_s);
    pc.save_snapshot(p1.data(), p1.size(), d_slab, true, true, 42, comp_s, false);
    pc.set_live_state(p1, true, 42, false, p1.size());
    bool replay_ok = pc.stats().kv_pages_used == 2 &&
                     pc.lookup(p1, true, true).matched_tokens == 0;
    auto extend = pc.lookup(p2);
    pc.restore(extend, p2.size(), d_slab, d_pt, comp_s);
    HIP_CHECK(hipStreamSynchronize(comp_s));
    replay_ok &= extend.matched_tokens == p1.size() && pc.stats().cow_page_copies == 2;
    pc.set_live_state(p2, true, 248046, true, p1.size());
    auto shorter = p1;
    shorter.pop_back();
    replay_ok &= pc.lookup(shorter, true, true).replay_tokens.empty();
    replay_ok &= pc.lookup(p1, true, true).replay_tokens == std::vector<int32_t>{999};
    pc.invalidate_live_state();
    replay_ok &= pc.lookup(p1, true, true).matched_tokens == 0;

    pc.clear_all();
    pc.ensure_active_pages(max_pages, d_pt, comp_s);
    std::vector<int32_t> full(max_pages * page_tokens - 6, 7);
    pc.save_snapshot(full.data(), full.size(), d_slab, true, false, -1, comp_s);
    pc.set_live_state(full, false, -1, false, full.size());
    full.push_back(8);
    pc.restore(pc.lookup(full), full.size(), d_slab, d_pt, comp_s);
    replay_ok &= pc.stats().kv_pages_used == max_pages && pc.stats().active_snapshots == 0;
    std::printf("[PREFIX_REPLAY] sampled, trimmed tail and shorter-prompt checks %s\n",
                replay_ok ? "PASS" : "FAIL");
    ok &= replay_ok;

    // A page-aligned Tier1 restore must still CoW the page containing the
    // final prefix token: the MTP layer writes K/V and indexer cache at
    // tokens-1 when the next token arrives, and that page may be shared with
    // a longer snapshot.
    pc.clear_all();
    pc.ensure_active_pages(2, d_pt, comp_s);
    HIP_CHECK(hipStreamSynchronize(comp_s));
    std::vector<int32_t> aligned_pt(2);
    HIP_CHECK(hipMemcpy(aligned_pt.data(), d_pt, 2 * sizeof(int32_t), hipMemcpyDeviceToHost));
    std::vector<int32_t> aligned_short(16);
    std::vector<int32_t> aligned_long(32);
    for (int i = 0; i < 16; ++i) aligned_short[static_cast<size_t>(i)] = 1000 + i;
    for (int i = 0; i < 32; ++i) aligned_long[static_cast<size_t>(i)] = 1000 + i;
    pc.save_snapshot(aligned_long.data(), aligned_long.size(), d_slab, true, false, -1,
                     comp_s, false, d_backup, dma_s);
    pc.save_snapshot(aligned_short.data(), aligned_short.size(), d_slab, true, false, -1,
                     comp_s, false, d_backup, dma_s);
    std::vector<int32_t> aligned_prompt = aligned_short;
    aligned_prompt.push_back(9999);
    const uint64_t cow_before = pc.stats().cow_page_copies;
    auto aligned_match = pc.lookup(aligned_prompt);
    pc.restore(aligned_match, aligned_prompt.size(), d_slab, d_pt, comp_s);
    HIP_CHECK(hipStreamSynchronize(comp_s));
    std::vector<int32_t> aligned_after(2);
    HIP_CHECK(hipMemcpy(aligned_after.data(), d_pt, 2 * sizeof(int32_t), hipMemcpyDeviceToHost));
    const bool aligned_ok = (aligned_match.matched_tokens == 16) &&
                            (aligned_after[0] != aligned_pt[0]) &&
                            (pc.stats().cow_page_copies == cow_before + 1);
    std::printf("[PREFIX_COW]    page-aligned Tier1 tail CoW %s\n",
                aligned_ok ? "PASS" : "FAIL");
    ok &= aligned_ok;

    pc.reset();
    (void)hipStreamDestroy(comp_s);
    (void)hipStreamDestroy(dma_s);
    (void)hipFree(k0); (void)hipFree(v0); (void)hipFree(k1); (void)hipFree(v1);
    (void)hipFree(idx0); (void)hipFree(idx1);
    (void)hipFree(d_slab); (void)hipFree(d_backup); (void)hipFree(d_pt);
    return ok;
}

bool test_devmeta_and_spec_verify() {
    // Previously the second draft after a rejection at step 2 reused the
    // first draft's random draw from the failed round.
    static_assert(draft_rng_salt(2, 1) != draft_rng_salt(3, 2));
    static_assert(draft_rng_salt(2, 3) < draft_rng_salt(3, 0));
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    constexpr int V = 248320;

    __half* d_logits = nullptr;
    float* d_bvals = nullptr;
    int32_t* d_bids = nullptr;
    float* d_svals = nullptr;
    int32_t* d_sids = nullptr;
    uint8_t* d_seen = nullptr;
    SamplingStepMeta* d_meta = nullptr;
    SpecDraftDist* d_drafts = nullptr;
    SpecVerifyResult* d_res = nullptr;
    int32_t* d_out = nullptr;

    HIP_CHECK(hipMalloc(&d_logits, static_cast<size_t>(4) * V * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_bvals, 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_bids, 256 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_svals, static_cast<size_t>(4) * kSampleStageBlocks * kSampleStageMaxK * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sids, static_cast<size_t>(4) * kSampleStageBlocks * kSampleStageMaxK * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_seen, V));
    HIP_CHECK(hipMalloc(&d_meta, sizeof(SamplingStepMeta)));
    HIP_CHECK(hipMalloc(&d_drafts, 3 * sizeof(SpecDraftDist)));
    HIP_CHECK(hipMalloc(&d_res, sizeof(SpecVerifyResult)));
    HIP_CHECK(hipMalloc(&d_out, sizeof(int32_t)));

    // 1. Parity between sample_logits_fp16 and sample_logits_devmeta_fp16
    std::vector<uint16_t> h_logits(static_cast<size_t>(4) * V);
    for (auto& x : h_logits) x = f32_to_fp16_bits(dist(rng));
    // Plant strong candidates so softmax/min_p/top_p exercise multiple bins
    h_logits[1234]  = f32_to_fp16_bits(9.5f);
    h_logits[5678]  = f32_to_fp16_bits(9.1f);
    h_logits[9999]  = f32_to_fp16_bits(8.8f);
    h_logits[42000] = f32_to_fp16_bits(8.4f);

    std::vector<uint8_t> h_seen(V, 0);
    h_seen[1234] = 1;  // penalized!
    HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_seen, h_seen.data(), V, hipMemcpyHostToDevice));

    SamplingParams configs[3];
    configs[0] = SamplingParams{0.0f, 1.0f, 0, 0.0f, 1.5f, 1.0f, 777ULL};
    configs[1] = SamplingParams{1.0f, 0.95f, 20, 0.0f, 0.0f, 1.0f, 777ULL};
    configs[2] = SamplingParams{0.7f, 0.80f, 20, 0.0f, 1.5f, 1.0f, 777ULL};

    bool parity_ok = true;
    for (int ci = 0; ci < 3; ++ci) {
        const auto& p = configs[ci];
        for (uint64_t salt = 0; salt < 12; ++salt) {
            int32_t tok_ref = -1, tok_dev = -2;
            sample_logits_fp16(d_logits, d_seen, V, p, salt, d_out, d_bvals, d_bids);
            HIP_CHECK(hipMemcpy(&tok_ref, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));

            SamplingStepMeta meta;
            meta.temperature = p.temperature;
            meta.top_p = p.top_p;
            meta.top_k = p.top_k;
            meta.min_p = p.min_p;
            meta.presence_penalty = p.presence_penalty;
            meta.repetition_penalty = p.repetition_penalty;
            meta.seed = p.seed;
            meta.rng_salt = salt;
            meta.suppress_token = -1;
            HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));

            sample_logits_devmeta_fp16(d_logits, d_seen, V, d_meta, d_out);
            HIP_CHECK(hipMemcpy(&tok_dev, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
            if (tok_ref != tok_dev) parity_ok = false;

            int32_t tok_2s = -3;
            sample_logits_devmeta_fp16(d_logits, d_seen, V, d_meta, d_out, nullptr, d_svals, d_sids);
            HIP_CHECK(hipMemcpy(&tok_2s, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
            if (tok_ref != tok_2s) parity_ok = false;
        }
    }

    // Check suppress_token in devmeta (both 1-stage and 2-stage)
    {
        SamplingStepMeta meta;
        meta.temperature = 0.0f;
        meta.presence_penalty = 1.5f;
        meta.suppress_token = 5678;  // suppress top non-penalized token -> should pick 9999!
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));
        int32_t tok_sup = -1;
        sample_logits_devmeta_fp16(d_logits, d_seen, V, d_meta, d_out);
        HIP_CHECK(hipMemcpy(&tok_sup, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
        if (tok_sup != 9999) parity_ok = false;

        int32_t tok_sup_2s = -1;
        sample_logits_devmeta_fp16(d_logits, d_seen, V, d_meta, d_out, nullptr, d_svals, d_sids);
        HIP_CHECK(hipMemcpy(&tok_sup_2s, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
        if (tok_sup_2s != 9999) parity_ok = false;
    }

    // Small-vocab sparse-block edge check for 2-stage sampling (V_small < kSampleStageBlocks)
    {
        constexpr int V_small = 100;
        SamplingStepMeta meta;
        meta.temperature = 0.0f;
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));
        int32_t tok_small_ref = -1, tok_small_2s = -2;
        sample_logits_devmeta_fp16(d_logits, d_seen, V_small, d_meta, d_out);
        HIP_CHECK(hipMemcpy(&tok_small_ref, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
        sample_logits_devmeta_fp16(d_logits, d_seen, V_small, d_meta, d_out, nullptr, d_svals, d_sids);
        HIP_CHECK(hipMemcpy(&tok_small_2s, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
        if (tok_small_ref != tok_small_2s) parity_ok = false;

        meta.temperature = 0.8f;
        meta.top_k = 20;
        meta.top_p = 0.9f;
        meta.seed = 42ULL;
        meta.rng_salt = 3ULL;
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));
        sample_logits_devmeta_fp16(d_logits, d_seen, V_small, d_meta, d_out);
        HIP_CHECK(hipMemcpy(&tok_small_ref, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
        sample_logits_devmeta_fp16(d_logits, d_seen, V_small, d_meta, d_out, nullptr, d_svals, d_sids);
        HIP_CHECK(hipMemcpy(&tok_small_2s, d_out, sizeof(int32_t), hipMemcpyDeviceToHost));
        if (tok_small_ref != tok_small_2s) parity_ok = false;
    }

    // A large tie at the cutoff must resolve to the lowest token IDs even
    // when its members arrive in a different order from other waves/blocks.
    {
        SamplingStepMeta meta;
        meta.temperature = 0.8f;
        meta.top_k = 20;
        meta.seed = 101;
        meta.greedy_only = 0;
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));
        std::vector<uint16_t> tied(V, f32_to_fp16_bits(-1.0f));
        std::vector<int> expected{95001, 80002};
        tied[95001] = f32_to_fp16_bits(2.0f);
        tied[80002] = f32_to_fp16_bits(1.0f);
        for (int i = 5; i < V; i += 37) {
            if (i == 95001 || i == 80002) continue;
            tied[i] = f32_to_fp16_bits(0.5f);
            if (expected.size() < 20) expected.push_back(i);
        }
        HIP_CHECK(hipMemcpy(d_logits, tied.data(), V * 2, hipMemcpyHostToDevice));
        bool ties_ok = true;
        for (int r = 0; r < 6; ++r) {
            SpecDraftDist got;
            sample_and_export_draft_dist_fp16(d_logits, nullptr, V, d_meta, 0, d_drafts, d_out,
                                               nullptr, r % 2 ? d_svals : nullptr, r % 2 ? d_sids : nullptr);
            HIP_CHECK(hipMemcpy(&got, d_drafts, sizeof(got), hipMemcpyDeviceToHost));
            ties_ok &= got.count == meta.top_k && std::equal(expected.begin(), expected.end(), got.ids);
        }
        std::printf("[SAMPLING_TIES] exact top-k for both samplers %s\n", ties_ok ? "PASS" : "FAIL");
        parity_ok &= ties_ok;
        HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), V * 2, hipMemcpyHostToDevice));
    }

    // 2. Transient penalty + spec_verify_batch_fp16 greedy parity (K=3)
    for (int m = 1; m < 4; ++m) {
        h_logits[static_cast<size_t>(m) * V + 100 + m] = f32_to_fp16_bits(10.0f);
        h_logits[static_cast<size_t>(m) * V + 5678]    = f32_to_fp16_bits(9.5f);
    }
    HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * 2, hipMemcpyHostToDevice));
    {
        SamplingStepMeta meta;
        meta.temperature = 0.0f;
        meta.presence_penalty = 2.0f;
        meta.num_cand_tokens = 4;
        meta.cand_tokens[0] = 5678;  // t0=5678 becomes penalized on rows 0..3 -> picks 9999 on row 0!
        meta.cand_tokens[1] = 9999;  // d0=9999 -> row 1 sees {5678, 9999} -> picks 101 (10.0)!
        meta.cand_tokens[2] = 101;   // d1=101 -> row 2 sees {5678, 9999, 101} -> picks 102 (10.0)!
        meta.cand_tokens[3] = 777;

        std::vector<SpecDraftDist> h_d(3);
        h_d[0].draft_token = 9999; h_d[0].count = 1; h_d[0].p_draft = 1.0f; h_d[0].ids[0] = 9999; h_d[0].probs[0] = 1.0f;
        h_d[1].draft_token = 101;  h_d[1].count = 1; h_d[1].p_draft = 1.0f; h_d[1].ids[0] = 101;  h_d[1].probs[0] = 1.0f;
        h_d[2].draft_token = 777;  h_d[2].count = 1; h_d[2].p_draft = 1.0f; h_d[2].ids[0] = 777;  h_d[2].probs[0] = 1.0f;
        HIP_CHECK(hipMemcpy(d_drafts, h_d.data(), 3 * sizeof(SpecDraftDist), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));

        spec_verify_batch_fp16(d_logits, 3, d_seen, V, d_meta, d_drafts, d_res);
        SpecVerifyResult hr;
        HIP_CHECK(hipMemcpy(&hr, d_res, sizeof(hr), hipMemcpyDeviceToHost));
        // Draft 0 (9999) matches row 0 (9999), Draft 1 (101) matches row 1 (101), Draft 2 (777) rejects against row 2 (102)
        if (hr.accepted != 2 || hr.next_token != 102) parity_ok = false;

        spec_verify_batch_fp16(d_logits, 3, d_seen, V, d_meta, d_drafts, d_res, nullptr, d_svals, d_sids);
        HIP_CHECK(hipMemcpy(&hr, d_res, sizeof(hr), hipMemcpyDeviceToHost));
        if (hr.accepted != 2 || hr.next_token != 102) parity_ok = false;
    }

    // 3. Lossless stochastic distribution equivalence check (exact TVD over biased draft q vs target p)
    bool stoch_ok = true;
    {
        std::vector<uint16_t> h_row2(static_cast<size_t>(2) * V, f32_to_fp16_bits(-20.0f));
        // Target row 0 logits over 4 active tokens: IDs 10, 20, 30, 40
        h_row2[10] = f32_to_fp16_bits(2.0f);
        h_row2[20] = f32_to_fp16_bits(1.5f);
        h_row2[30] = f32_to_fp16_bits(0.7f);
        h_row2[40] = f32_to_fp16_bits(0.1f);
        // Draft logits (deliberately different from target!) to exercise export + rejection residual
        h_row2[V + 10] = f32_to_fp16_bits(0.5f);
        h_row2[V + 20] = f32_to_fp16_bits(2.2f);
        h_row2[V + 30] = f32_to_fp16_bits(1.3f);
        h_row2[V + 40] = f32_to_fp16_bits(0.2f);
        HIP_CHECK(hipMemcpy(d_logits, h_row2.data(), h_row2.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_seen, 0, V));

        const int ids4[4] = {10, 20, 30, 40};
        const float l4[4] = {2.0f, 1.5f, 0.7f, 0.1f};
        double p_true[4] = {}, sum_e = 0.0;
        for (int i = 0; i < 4; ++i) {
            p_true[i] = std::exp((l4[i] - 2.0) / 0.8);
            sum_e += p_true[i];
        }
        for (int i = 0; i < 4; ++i) p_true[i] /= sum_e;

        int counts[4] = {0, 0, 0, 0};
        constexpr int N = 4000;
        for (int s = 0; s < N; ++s) {
            SamplingStepMeta dm;
            dm.temperature = 0.8f;
            dm.top_k = 4;
            dm.top_p = 1.0f;
            dm.seed = 123456ULL;
            dm.rng_salt = static_cast<uint64_t>(s) * 7ULL;
            HIP_CHECK(hipMemcpy(d_meta, &dm, sizeof(dm), hipMemcpyHostToDevice));
            sample_and_export_draft_dist_fp16(d_logits + V, d_seen, V, d_meta, 0, d_drafts, d_out,
                                              nullptr, d_svals, d_sids);

            spec_verify_batch_fp16(d_logits, 1, d_seen, V, d_meta, d_drafts, d_res,
                                   nullptr, d_svals, d_sids);
            SpecVerifyResult hr;
            HIP_CHECK(hipMemcpy(&hr, d_res, sizeof(hr), hipMemcpyDeviceToHost));
            // Sampled token at step 0 is draft_token if accepted==1, else next_token if accepted==0
            int32_t emitted = (hr.accepted == 1) ? hr.row_token[0] : hr.next_token;
            for (int k = 0; k < 4; ++k) {
                if (emitted == ids4[k]) ++counts[k];
            }
        }
        double max_diff = 0.0;
        for (int k = 0; k < 4; ++k) {
            double emp = static_cast<double>(counts[k]) / N;
            max_diff = std::max(max_diff, std::abs(emp - p_true[k]));
        }
        stoch_ok = (max_diff < 0.025);
        std::printf("[DEVMETA_SPEC]  parity=%s | stoch_max_tv=%.4f %s\n",
                    parity_ok ? "OK" : "FAIL", max_diff, (parity_ok && stoch_ok) ? "PASS" : "FAIL");
    }

    HIP_CHECK(hipFree(d_logits)); HIP_CHECK(hipFree(d_bvals)); HIP_CHECK(hipFree(d_bids));
    HIP_CHECK(hipFree(d_svals));  HIP_CHECK(hipFree(d_sids));
    HIP_CHECK(hipFree(d_seen));   HIP_CHECK(hipFree(d_meta));  HIP_CHECK(hipFree(d_drafts));
    HIP_CHECK(hipFree(d_res));    HIP_CHECK(hipFree(d_out));
    return parity_ok && stoch_ok;
}

bool test_dense_gemm_wmma_and_mtp_bcast() {
    std::mt19937 rng(1010);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    constexpr int K = 2048, N = 2048, maxM = 2048;

    std::vector<uint16_t> h_x(static_cast<size_t>(maxM) * K);
    std::vector<uint16_t> h_w(static_cast<size_t>(N) * K);
    for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_w) v = f32_to_fp16_bits(dist(rng));

    __half *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_w, h_w.size() * 2));
    HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(maxM) * N * 2));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size() * 2, hipMemcpyHostToDevice));

    bool all_ok = true;
    double ms_2048 = 0.0;
    for (int M : {64, 512, 2048}) {
        dense_gemv_fp16(d_x, d_w, d_y, M, K, N);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint16_t> h_y(static_cast<size_t>(M) * N);
        HIP_CHECK(hipMemcpy(h_y.data(), d_y, h_y.size() * 2, hipMemcpyDeviceToHost));

        // Sample 128 output coordinates vs exact FP32 dot product
        double se = 0.0, sr = 0.0;
        for (int s = 0; s < 128; ++s) {
            const int rm = (s * 37) % M;
            const int rn = (s * 113) % N;
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(fp16_bits_to_f32(h_x[static_cast<size_t>(rm) * K + k])) *
                       static_cast<double>(fp16_bits_to_f32(h_w[static_cast<size_t>(rn) * K + k]));
            }
            const double got = fp16_bits_to_f32(h_y[static_cast<size_t>(rm) * N + rn]);
            const double d = ref - got;
            se += d * d;
            sr += ref * ref;
        }
        const double rel_l2 = std::sqrt(se / (sr + 1e-12));
        bool ok = (rel_l2 < 1.5e-3);
        all_ok &= ok;

        if (M == 2048) {
            GpuTimer t;
            t.start();
            for (int it = 0; it < 20; ++it) dense_gemv_fp16(d_x, d_w, d_y, M, K, N);
            ms_2048 = t.stop_ms() / 20.0;
        }
    }

    // Also test mtp_add_broadcast_streams_fp16 (M=64, 4 streams, D=2048)
    constexpr int BM = 64, S = 4, D = 2048;
    std::vector<uint16_t> h_st(static_cast<size_t>(BM) * S * D);
    std::vector<uint16_t> h_eb(static_cast<size_t>(BM) * D);
    for (auto& v : h_st) v = f32_to_fp16_bits(dist(rng));
    for (auto& v : h_eb) v = f32_to_fp16_bits(dist(rng));

    __half *d_st = nullptr, *d_eb = nullptr;
    HIP_CHECK(hipMalloc(&d_st, h_st.size() * 2));
    HIP_CHECK(hipMalloc(&d_eb, h_eb.size() * 2));
    HIP_CHECK(hipMemcpy(d_st, h_st.data(), h_st.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_eb, h_eb.data(), h_eb.size() * 2, hipMemcpyHostToDevice));
    mtp_add_broadcast_streams_fp16(d_st, d_eb, BM, S, D);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_out(h_st.size());
    HIP_CHECK(hipMemcpy(h_out.data(), d_st, h_out.size() * 2, hipMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int m = 0; m < BM; ++m) {
        for (int s = 0; s < S; ++s) {
            for (int d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(m) * S + s) * D + d;
                const float ref = fp16_bits_to_f32(h_st[idx]) +
                                  fp16_bits_to_f32(h_eb[static_cast<size_t>(m) * D + d]);
                const float got = fp16_bits_to_f32(h_out[idx]);
                max_err = std::max(max_err, static_cast<double>(std::abs(ref - got)));
            }
        }
    }
    all_ok &= (max_err < 1e-3);
    std::printf("[DENSE_WMMA_MTP] [2048x2048x2048]: %.3f ms | mtp_bcast_err=%.2e %s\n",
                ms_2048, max_err, all_ok ? "PASS" : "FAIL");

    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_w)); HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_st)); HIP_CHECK(hipFree(d_eb));
    return all_ok;
}

bool test_qsa_decode_m4_per_token_parity() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::uniform_real_distribution<float> wdist(-0.2f, 0.2f);

    QsaConfig cfg;
    constexpr int kPrefixLen = 2200;  // > 2048 so compressed blocks (550+) > block_budget (512)
    constexpr int M = 4;
    constexpr int kTotalLen = kPrefixLen + M;
    const int num_pages = (kTotalLen + cfg.page_tokens - 1) / cfg.page_tokens;
    const int max_blocks = num_pages * (cfg.page_tokens / cfg.indexer_compress_ratio);
    const int sel_stride = cfg.indexer_block_budget + 1;
    const size_t groups_per_page = static_cast<size_t>(cfg.page_tokens) * cfg.num_kv_heads * (cfg.head_dim / 32);
    const size_t kv_groups = static_cast<size_t>(num_pages) * groups_per_page;

    std::vector<int32_t> h_pt(num_pages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::shuffle(h_pt.begin(), h_pt.end(), rng);

    std::vector<uint16_t> h_qn(cfg.head_dim), h_kn(cfg.head_dim), h_iqn(128), h_ikn(128);
    for (auto& x : h_qn) x = f32_to_fp16_bits(wdist(rng));
    for (auto& x : h_kn) x = f32_to_fp16_bits(wdist(rng));
    for (auto& x : h_iqn) x = f32_to_fp16_bits(wdist(rng));
    for (auto& x : h_ikn) x = f32_to_fp16_bits(wdist(rng));

    // Pre-populate 2200 prefix tokens into KV cache + INT8 indexer cache (with distinct directional blocks)
    constexpr int kChunk = 200;
    std::vector<uint16_t> h_q_raw(static_cast<size_t>(kChunk) * cfg.num_q_heads * 2 * cfg.head_dim);
    std::vector<uint16_t> h_k(static_cast<size_t>(kChunk) * cfg.num_kv_heads * cfg.head_dim);
    std::vector<uint16_t> h_v(static_cast<size_t>(kChunk) * cfg.num_kv_heads * cfg.head_dim);
    std::vector<uint16_t> h_iqk(static_cast<size_t>(kChunk) * 640);
    std::vector<int32_t> h_pos(static_cast<size_t>(kChunk) * 3);

    int32_t* d_pt = nullptr;
    __half *d_qn = nullptr, *d_kn = nullptr, *d_iqn = nullptr, *d_ikn = nullptr;
    __half *d_q_raw = nullptr, *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_gate = nullptr, *d_iqk = nullptr;
    __half *d_iq_sc = nullptr, *d_out_ref = nullptr, *d_out_m4 = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr, *d_scores = nullptr;
    int32_t *d_pos = nullptr, *d_sel_ref = nullptr, *d_sel_m4 = nullptr;
    QsaStepMeta* d_meta = nullptr;
    Int4Group32 *d_kp_m4 = nullptr, *d_vp_m4 = nullptr, *d_kp_ref = nullptr, *d_vp_ref = nullptr;
    Int8Vec128 *d_idxk_m4 = nullptr, *d_idxk_ref = nullptr;
    QsaIndexerTailState *d_tail_m4 = nullptr, *d_tail_ref = nullptr;

    HIP_CHECK(hipMalloc(&d_pt, num_pages * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_qn, cfg.head_dim * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_kn, cfg.head_dim * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_iqn, 128 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_ikn, 128 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_q_raw, h_q_raw.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_k, h_k.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_v, h_v.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_q, static_cast<size_t>(kChunk) * cfg.num_q_heads * cfg.head_dim * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gate, static_cast<size_t>(kChunk) * cfg.num_q_heads * cfg.head_dim * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_iqk, h_iqk.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_iq_sc, static_cast<size_t>(M) * 4 * 128 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_out_ref, static_cast<size_t>(M) * cfg.num_q_heads * cfg.head_dim * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_out_m4, static_cast<size_t>(M) * cfg.num_q_heads * cfg.head_dim * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_split_o, static_cast<size_t>(M) * cfg.num_q_heads * 32 * 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_split_ml, static_cast<size_t>(M) * cfg.num_q_heads * 32 * 2 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_scores, static_cast<size_t>(QsaConfig::kIdxScoreBatch) * max_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pos, static_cast<size_t>(kChunk) * 3 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_sel_ref, static_cast<size_t>(sel_stride) * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_sel_m4, static_cast<size_t>(M) * sel_stride * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_meta, sizeof(QsaStepMeta)));
    HIP_CHECK(hipMalloc(&d_kp_m4, kv_groups * sizeof(Int4Group32)));
    HIP_CHECK(hipMalloc(&d_vp_m4, kv_groups * sizeof(Int4Group32)));
    HIP_CHECK(hipMalloc(&d_kp_ref, kv_groups * sizeof(Int4Group32)));
    HIP_CHECK(hipMalloc(&d_vp_ref, kv_groups * sizeof(Int4Group32)));
    HIP_CHECK(hipMalloc(&d_idxk_m4, max_blocks * sizeof(Int8Vec128)));
    HIP_CHECK(hipMalloc(&d_idxk_ref, max_blocks * sizeof(Int8Vec128)));
    HIP_CHECK(hipMalloc(&d_tail_m4, sizeof(QsaIndexerTailState)));
    HIP_CHECK(hipMalloc(&d_tail_ref, sizeof(QsaIndexerTailState)));

    HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), num_pages * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), cfg.head_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), cfg.head_dim * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iqn, h_iqn.data(), 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ikn, h_ikn.data(), 128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_tail_ref, 0, sizeof(QsaIndexerTailState)));
    HIP_CHECK(hipMemset(d_idxk_ref, 0, max_blocks * sizeof(Int8Vec128)));

    for (int off = 0; off < kPrefixLen; off += kChunk) {
        for (size_t i = 0; i < h_q_raw.size(); ++i) h_q_raw[i] = f32_to_fp16_bits(dist(rng));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = f32_to_fp16_bits(dist(rng));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = f32_to_fp16_bits(dist(rng));
        for (int t = 0; t < kChunk; ++t) {
            const int gpos = off + t;
            h_pos[t * 3 + 0] = gpos;
            h_pos[t * 3 + 1] = gpos;
            h_pos[t * 3 + 2] = gpos;
            for (int c = 0; c < 640; ++c) h_iqk[static_cast<size_t>(t) * 640 + c] = f32_to_fp16_bits(dist(rng));
            // Embed strong token-region signature in un-rotated indexer K dims (64..127 -> 512+64..639) across 4 quadrants
            const int grp = (gpos >> 2) & 3;
            for (int d = 0; d < 16; ++d) {
                h_iqk[static_cast<size_t>(t) * 640 + 512 + 64 + grp * 16 + d] = f32_to_fp16_bits(2.5f);
            }
        }
        HIP_CHECK(hipMemcpy(d_q_raw, h_q_raw.data(), h_q_raw.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, hipMemcpyHostToDevice));
        qsa_prep_qkv_append_fused_fp16(
            d_q_raw, d_k, d_v, d_qn, d_kn, d_pos, d_pt,
            nullptr, off, kChunk, d_q, d_gate, d_kp_ref, d_vp_ref, cfg);
        qsa_indexer_update_k_only(
            d_iqk, d_ikn, d_pos, d_pt, nullptr, off, kChunk, d_tail_ref, d_idxk_ref, cfg);
    }
    HIP_CHECK(hipMemcpy(d_kp_m4, d_kp_ref, kv_groups * sizeof(Int4Group32), hipMemcpyDeviceToDevice));
    HIP_CHECK(hipMemcpy(d_vp_m4, d_vp_ref, kv_groups * sizeof(Int4Group32), hipMemcpyDeviceToDevice));
    HIP_CHECK(hipMemcpy(d_idxk_m4, d_idxk_ref, max_blocks * sizeof(Int8Vec128), hipMemcpyDeviceToDevice));
    HIP_CHECK(hipMemcpy(d_tail_m4, d_tail_ref, sizeof(QsaIndexerTailState), hipMemcpyDeviceToDevice));

    // Construct M=4 decode tokens where token m=0..3 attends strongly to quadrant m of prefix blocks!
    std::vector<uint16_t> h_q4(static_cast<size_t>(M) * cfg.num_q_heads * 2 * cfg.head_dim);
    std::vector<uint16_t> h_k4(static_cast<size_t>(M) * cfg.num_kv_heads * cfg.head_dim);
    std::vector<uint16_t> h_v4(static_cast<size_t>(M) * cfg.num_kv_heads * cfg.head_dim);
    std::vector<uint16_t> h_iqk4(static_cast<size_t>(M) * 640);
    std::vector<int32_t> h_pos4(static_cast<size_t>(M) * 3);
    for (auto& x : h_q4) x = f32_to_fp16_bits(dist(rng));
    for (auto& x : h_k4) x = f32_to_fp16_bits(dist(rng));
    for (auto& x : h_v4) x = f32_to_fp16_bits(dist(rng));
    for (auto& x : h_iqk4) x = f32_to_fp16_bits(0.05f * dist(rng));
    for (int m = 0; m < M; ++m) {
        h_pos4[m * 3 + 0] = kPrefixLen + m;
        h_pos4[m * 3 + 1] = kPrefixLen + m;
        h_pos4[m * 3 + 2] = kPrefixLen + m;
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 16; ++d) {
                h_iqk4[static_cast<size_t>(m) * 640 + h * 128 + 64 + m * 16 + d] = f32_to_fp16_bits(3.0f);
            }
        }
    }
    HIP_CHECK(hipMemcpy(d_q_raw, h_q4.data(), h_q4.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k4.data(), h_k4.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v4.data(), h_v4.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iqk, h_iqk4.data(), h_iqk4.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos, h_pos4.data(), h_pos4.size() * 4, hipMemcpyHostToDevice));

    // Path A: 4 sequential M=1 reference steps
    const size_t q_row = static_cast<size_t>(cfg.num_q_heads) * cfg.head_dim;
    std::vector<int32_t> sel_row0(sel_stride), sel_row3(sel_stride);
    for (int m = 0; m < M; ++m) {
        const int pos_m = kPrefixLen + m;
        QsaStepMeta meta;
        meta.start_pos = pos_m;
        meta.start_seq_len = pos_m + 1;
        meta.complete_groups = meta.start_seq_len / cfg.indexer_compress_ratio;
        const bool has_tail = (meta.start_seq_len % cfg.indexer_compress_ratio) != 0;
        meta.num_selected = std::min(meta.complete_groups, cfg.indexer_block_budget) + (has_tail ? 1 : 0);
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));

        qsa_prep_qkv_append_fused_fp16(
            d_q_raw + static_cast<size_t>(m) * 2 * q_row,
            d_k + static_cast<size_t>(m) * cfg.num_kv_heads * cfg.head_dim,
            d_v + static_cast<size_t>(m) * cfg.num_kv_heads * cfg.head_dim,
            d_qn, d_kn, d_pos + m * 3, d_pt, d_meta, 0, 1,
            d_q, d_gate, d_kp_ref, d_vp_ref, cfg);
        qsa_indexer_step_devpos(
            d_iqk + static_cast<size_t>(m) * 640, d_iqn, d_ikn,
            d_pos + m * 3, d_pt, d_meta, 0, 1,
            d_tail_ref, d_idxk_ref, d_iq_sc, d_scores, d_sel_ref, cfg);
        if (m == 0) HIP_CHECK(hipMemcpy(sel_row0.data(), d_sel_ref, sel_stride * 4, hipMemcpyDeviceToHost));
        if (m == 3) HIP_CHECK(hipMemcpy(sel_row3.data(), d_sel_ref, sel_stride * 4, hipMemcpyDeviceToHost));
        qsa_sparse_flash_decode_int4_batch_devpos(
            d_q, d_pt, d_kp_ref, d_vp_ref, d_sel_ref, d_meta, 1,
            d_split_o, d_split_ml, d_out_ref + static_cast<size_t>(m) * q_row,
            cfg, 32, nullptr, d_gate);
    }

    // Path B: Single M=4 batched step with per-token selection (`score_stride = max_blocks`, `sel_stride = 513`)
    {
        QsaStepMeta meta;
        meta.start_pos = kPrefixLen;
        meta.start_seq_len = kPrefixLen + 1;
        meta.complete_groups = (kPrefixLen + M) / cfg.indexer_compress_ratio;
        const bool has_tail = ((kPrefixLen + M) % cfg.indexer_compress_ratio) != 0;
        meta.num_selected = std::min(meta.complete_groups, cfg.indexer_block_budget) + (has_tail ? 1 : 0);
        HIP_CHECK(hipMemcpy(d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));

        qsa_prep_qkv_append_fused_fp16(
            d_q_raw, d_k, d_v, d_qn, d_kn, d_pos, d_pt, d_meta, 0, M,
            d_q, d_gate, d_kp_m4, d_vp_m4, cfg);
        qsa_indexer_step_devpos(
            d_iqk, d_iqn, d_ikn, d_pos, d_pt, d_meta, 0, M,
            d_tail_m4, d_idxk_m4, d_iq_sc, d_scores, d_sel_m4, cfg,
            1e-6f, 10000000.0f, nullptr, max_blocks);
        qsa_sparse_flash_decode_int4_batch_devpos(
            d_q, d_pt, d_kp_m4, d_vp_m4, d_sel_m4, d_meta, M,
            d_split_o, d_split_ml, d_out_m4, cfg, 32, nullptr, d_gate, sel_stride);
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_ref(M * q_row), h_m4(M * q_row);
    HIP_CHECK(hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_m4.data(), d_out_m4, h_m4.size() * 2, hipMemcpyDeviceToHost));

    int diff_sel_cnt = 0;
    for (int k = 0; k < cfg.indexer_block_budget; ++k) {
        if (sel_row0[k] != sel_row3[k]) ++diff_sel_cnt;
    }

    double max_rel = 0.0, min_cos = 1.0;
    for (int m = 0; m < M; ++m) {
        double se = 0.0, sr = 0.0, dot = 0.0, sb = 0.0;
        for (size_t i = 0; i < q_row; ++i) {
            double va = fp16_bits_to_f32(h_ref[static_cast<size_t>(m) * q_row + i]);
            double vb = fp16_bits_to_f32(h_m4[static_cast<size_t>(m) * q_row + i]);
            double d = va - vb;
            se += d * d;
            sr += va * va;
            sb += vb * vb;
            dot += va * vb;
        }
        double rel = std::sqrt(se / (sr + 1e-12));
        double cos_s = dot / (std::sqrt(sr * sb) + 1e-12);
        max_rel = std::max(max_rel, rel);
        min_cos = std::min(min_cos, cos_s);
    }
    bool ok = (diff_sel_cnt > 0) && (max_rel < 5e-3) && (min_cos > 0.9999);
    std::printf("[QSA_M4_PER_TOK] seq=2200 (>2048) distinct_blk=%d max_rel_l2=%.3e min_cos=%.7f %s\n",
                diff_sel_cnt, max_rel, min_cos, ok ? "PASS" : "FAIL");

    // The sparse prefill pipeline translates shuffled pages in parallel.
    // Compare its four tail lengths (1, 2, 3, 0) to sequential decode.
    HIP_CHECK(hipMemset(d_out_m4, 0, h_m4.size() * 2));
    qsa_prefill_causal_int4_batch(
        d_q, d_gate, d_pt, d_kp_m4, d_vp_m4, true, d_iqk, d_iqn, d_ikn, d_pos,
        d_tail_m4, d_idxk_m4, d_iq_sc, d_scores, d_sel_m4, kPrefixLen, M, d_out_m4,
        cfg, 1e-6f, 10000000.0f, nullptr, nullptr, max_blocks);
    HIP_CHECK(hipMemcpy(h_m4.data(), d_out_m4, h_m4.size() * 2, hipMemcpyDeviceToHost));
    double err = 0, norm = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double ref = fp16_bits_to_f32(h_ref[i]);
        const double diff = fp16_bits_to_f32(h_m4[i]) - ref;
        err += diff * diff;
        norm += ref * ref;
    }
    const double rel = std::sqrt(err / (norm + 1e-12));
    std::printf("[QSA_PREFILL]    seq=2200 shuffled pages rel_l2=%.3e %s\n", rel, rel < 5e-3 ? "PASS" : "FAIL");
    ok &= rel < 5e-3;

    HIP_CHECK(hipFree(d_pt)); HIP_CHECK(hipFree(d_qn)); HIP_CHECK(hipFree(d_kn));
    HIP_CHECK(hipFree(d_iqn)); HIP_CHECK(hipFree(d_ikn));
    HIP_CHECK(hipFree(d_q_raw)); HIP_CHECK(hipFree(d_k)); HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_gate)); HIP_CHECK(hipFree(d_iqk));
    HIP_CHECK(hipFree(d_iq_sc)); HIP_CHECK(hipFree(d_out_ref)); HIP_CHECK(hipFree(d_out_m4));
    HIP_CHECK(hipFree(d_split_o)); HIP_CHECK(hipFree(d_split_ml)); HIP_CHECK(hipFree(d_scores));
    HIP_CHECK(hipFree(d_pos)); HIP_CHECK(hipFree(d_sel_ref)); HIP_CHECK(hipFree(d_sel_m4));
    HIP_CHECK(hipFree(d_meta));
    HIP_CHECK(hipFree(d_kp_m4)); HIP_CHECK(hipFree(d_vp_m4)); HIP_CHECK(hipFree(d_kp_ref)); HIP_CHECK(hipFree(d_vp_ref));
    HIP_CHECK(hipFree(d_idxk_m4)); HIP_CHECK(hipFree(d_idxk_ref));
    HIP_CHECK(hipFree(d_tail_m4)); HIP_CHECK(hipFree(d_tail_ref));
    return ok;
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("--------------------------------------------------------------------------------\n");
    bool ok = true;
    ok &= test_wmma_parity_and_tflops();
    ok &= test_wmma_splitk_determinism();
    ok &= test_mtp_controller();
    ok &= test_mtp_shortlist();
    ok &= test_vision_pcie5_streamer();
    ok &= test_qsa_wmma_indexer_parity_and_speed();
    ok &= test_qsa_decode_m4_per_token_parity();
    ok &= test_deltanet_prefill_tile16(512);
    ok &= test_deltanet_prefill_tile16(kPrefillRows);
    ok &= test_prefix_cache_cow_idx_and_async_save();
    ok &= test_devmeta_and_spec_verify();
    ok &= test_dense_gemm_wmma_and_mtp_bcast();
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("PHASE 4 SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
