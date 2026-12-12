#include "core/hip_utils.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_gemv.hpp"
#include "loader/safetensors.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace qwen4;

namespace {

void wht_128_cpu(std::vector<float>& vec) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const size_t n = vec.size();
    for (size_t base = 0; base < n; base += 128) {
        for (size_t len = 1; len < 128; len <<= 1) {
            for (size_t i = base; i < base + 128; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    float a = vec[i + j];
                    float b = vec[i + j + len];
                    vec[i + j]       = a + b;
                    vec[i + j + len] = a - b;
                }
            }
        }
        for (size_t i = base; i < base + 128; ++i) {
            vec[i] *= kInvSqrt128;
        }
    }
}

bool test_reconstruct_bit_exact(int K, int N, int bpw) {
    std::mt19937 rng(42 + bpw * 100 + K + N);
    const size_t num_u16 = static_cast<size_t>(K / 16) * (N / 16) * 16 * bpw;
    std::vector<uint16_t> h_trellis(num_u16);
    for (auto& v : h_trellis) v = static_cast<uint16_t>(rng());

    // CPU reference
    std::vector<uint16_t> h_ref(static_cast<size_t>(K) * N);
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;
    for (int kb = 0; kb < tiles_k; ++kb) {
        for (int nb = 0; nb < tiles_n; ++nb) {
            uint16_t tile[16][16];
            const uint16_t* tptr =
                h_trellis.data() + (static_cast<size_t>(kb) * tiles_n + nb) * 16 * bpw;
            reconstruct_tile_mcg_host(tptr, bpw, tile);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    h_ref[static_cast<size_t>(kb * 16 + r) * N + (nb * 16 + c)] = tile[r][c];
                }
            }
        }
    }

    // GPU reconstruct
    uint16_t* d_trellis = nullptr;
    __half* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_trellis, num_u16 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out, static_cast<size_t>(K) * N * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_trellis, h_trellis.data(), num_u16 * sizeof(uint16_t), hipMemcpyHostToDevice));

    exl3_reconstruct_mcg(d_trellis, d_out, K, N, bpw);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_gpu(static_cast<size_t>(K) * N);
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_out, h_gpu.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_trellis));
    HIP_CHECK(hipFree(d_out));

    size_t mismatches = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_ref[i] != h_gpu[i]) {
            if (mismatches < 5) {
                std::printf("  MISMATCH @ %zu: cpu=0x%04x (%.6f) gpu=0x%04x (%.6f)\n",
                            i, h_ref[i], fp16_bits_to_f32(h_ref[i]),
                            h_gpu[i], fp16_bits_to_f32(h_gpu[i]));
            }
            ++mismatches;
        }
    }
    std::printf("[RECONSTRUCT] bpw=%d [%d x %d]: mismatches=%zu %s\n",
                bpw, K, N, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0;
}

bool test_gemv_parity(int M, int K, int N, int bpw, bool force_splitk) {
    std::mt19937 rng(1337 + M * 10 + bpw * 100 + N);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    const size_t num_u16 = static_cast<size_t>(K / 16) * (N / 16) * 16 * bpw;
    std::vector<uint16_t> h_trellis(num_u16);
    for (auto& v : h_trellis) v = static_cast<uint16_t>(rng());

    std::vector<uint16_t> h_suh(K), h_svh(N), h_x(static_cast<size_t>(M) * K);
    for (int i = 0; i < K; ++i) h_suh[i] = f32_to_fp16_bits((rng() & 1) ? 1.0f : -1.0f);
    for (int i = 0; i < N; ++i) h_svh[i] = f32_to_fp16_bits(dist(rng) * 2.0f);
    for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));

    // Reconstruct W on CPU
    std::vector<float> W(static_cast<size_t>(K) * N);
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;
    for (int kb = 0; kb < tiles_k; ++kb) {
        for (int nb = 0; nb < tiles_n; ++nb) {
            uint16_t tile[16][16];
            reconstruct_tile_mcg_host(
                h_trellis.data() + (static_cast<size_t>(kb) * tiles_n + nb) * 16 * bpw,
                bpw, tile);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    W[static_cast<size_t>(kb * 16 + r) * N + (nb * 16 + c)] =
                        fp16_bits_to_f32(tile[r][c]);
        }
    }

    // CPU reference forward
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<float> xr(K);
        for (int k = 0; k < K; ++k) {
            xr[k] = fp16_bits_to_f32(h_x[m * K + k]) * fp16_bits_to_f32(h_suh[k]);
        }
        wht_128_cpu(xr);
        // Round rotated x to fp16 to match GPU intermediate precision
        for (int k = 0; k < K; ++k) xr[k] = fp16_bits_to_f32(f32_to_fp16_bits(xr[k]));

        std::vector<float> yr(N, 0.0f);
        for (int k = 0; k < K; ++k) {
            float xk = xr[k];
            const float* Wrow = W.data() + static_cast<size_t>(k) * N;
            for (int n = 0; n < N; ++n) yr[n] += xk * Wrow[n];
        }
        wht_128_cpu(yr);
        for (int n = 0; n < N; ++n) {
            y_ref[m * N + n] = yr[n] * fp16_bits_to_f32(h_svh[n]);
        }
    }

    // GPU forward
    uint16_t* d_trellis = nullptr;
    __half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_x_rot = nullptr, *d_y = nullptr;
    float* d_partial = nullptr;

    HIP_CHECK(hipMalloc(&d_trellis, num_u16 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_suh, K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_svh, N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(__half)));
    if (force_splitk) {
        HIP_CHECK(hipMalloc(&d_partial, static_cast<size_t>(M) * 16 * N * sizeof(float)));
    }

    HIP_CHECK(hipMemcpy(d_trellis, h_trellis.data(), num_u16 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_suh, h_suh.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_svh, h_svh.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    Exl3LinearGpu layer{d_trellis, d_suh, d_svh, K, N, bpw};
    exl3_gemv_forward(layer, d_x, d_y, d_x_rot, d_partial, M);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_y(static_cast<size_t>(M) * N);
    HIP_CHECK(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_trellis));
    HIP_CHECK(hipFree(d_suh));
    HIP_CHECK(hipFree(d_svh));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_x_rot));
    HIP_CHECK(hipFree(d_y));
    if (d_partial) HIP_CHECK(hipFree(d_partial));

    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        double r = y_ref[i];
        double g = fp16_bits_to_f32(h_y[i]);
        double diff = std::abs(r - g);
        if (diff > max_abs) max_abs = diff;
        sum_sq_err += diff * diff;
        sum_sq_ref += r * r;
    }
    double rel_l2 = std::sqrt(sum_sq_err / (sum_sq_ref + 1e-12));
    bool ok = (rel_l2 < 2e-3);
    std::printf("[GEMV] M=%d bpw=%d [%d x %d] (%s): max_abs=%.6f rel_l2=%.6e %s\n",
                M, bpw, K, N, force_splitk ? "splitK" : "single",
                max_abs, rel_l2, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_real_checkpoint(const std::string& model_dir) {
    SafetensorsRepo repo;
    repo.open(model_dir);
    auto prefixes = repo.list_exl3_prefixes();
    std::printf("\n[CHECKPOINT] Opened %zu shards, %zu tensors, %zu EXL3 linear layers\n",
                repo.num_shards(), repo.num_tensors(), prefixes.size());
    if (prefixes.empty()) return false;

    // Verify a few real layers (first, middle, lm_head if present)
    std::vector<std::string> targets;
    targets.push_back(prefixes.front());
    if (prefixes.size() > 10) targets.push_back(prefixes[prefixes.size() / 2]);
    Exl3TensorGroup g;
    if (repo.get_exl3_group("lm_head", g)) targets.push_back("lm_head");

    bool all_ok = true;
    for (const auto& pfx : targets) {
        if (!repo.get_exl3_group(pfx, g)) continue;
        std::printf("  Checking real layer: %s | K=%d N=%d bpw=%d mcg=%d\n",
                    pfx.c_str(), g.K, g.N, g.bpw, g.has_mcg ? 1 : 0);
        // Spot-check first 16x16 tile bit-exactness on real weights
        uint16_t cpu_tile[16][16];
        const uint16_t* tdata = static_cast<const uint16_t*>(repo.data_ptr(*g.trellis));
        reconstruct_tile_mcg_host(tdata, g.bpw, cpu_tile);

        uint16_t* d_t = nullptr;
        __half* d_out = nullptr;
        size_t tile_bytes = static_cast<size_t>(16 * g.bpw) * sizeof(uint16_t);
        HIP_CHECK(hipMalloc(&d_t, tile_bytes));
        HIP_CHECK(hipMalloc(&d_out, 16 * 16 * sizeof(__half)));
        HIP_CHECK(hipMemcpy(d_t, tdata, tile_bytes, hipMemcpyHostToDevice));
        exl3_reconstruct_mcg(d_t, d_out, 16, 16, g.bpw);
        HIP_CHECK(hipDeviceSynchronize());

        uint16_t gpu_tile[16][16];
        HIP_CHECK(hipMemcpy(gpu_tile, d_out, 16 * 16 * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_t));
        HIP_CHECK(hipFree(d_out));

        int mism = 0;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                if (cpu_tile[r][c] != gpu_tile[r][c]) ++mism;
        std::printf("    tile[0,0] parity: mismatches=%d %s\n", mism, mism == 0 ? "PASS" : "FAIL");
        if (mism != 0) all_ok = false;
    }
    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    print_device_summary(0);
    bool all_ok = true;

    const int bpws[] = {2, 3, 4, 6, 8};
    for (int bpw : bpws) {
        all_ok &= test_reconstruct_bit_exact(128, 128, bpw);
    }

    for (int bpw : bpws) {
        all_ok &= test_gemv_parity(1, 512, 512, bpw, true);
        all_ok &= test_gemv_parity(1, 512, 512, bpw, false);
        all_ok &= test_gemv_parity(4, 512, 512, bpw, true);
    }
    // Split-K reductions for the DeltaNet output and HC down projections.
    for (int m : {3, 4}) {
        all_ok &= test_gemv_parity(m, 4096, 2048, 6, true);
        all_ok &= test_gemv_parity(m, 8192, 256, 8, true);
    }
    // Exact Qwen4 MoE shapes
    all_ok &= test_gemv_parity(1, 2048, 512, 2, true);
    all_ok &= test_gemv_parity(1, 512, 2048, 4, true);
    all_ok &= test_gemv_parity(4, 2048, 512, 2, true);
    all_ok &= test_gemv_parity(1, 2048, 2048, 6, false);

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--model-dir") {
            all_ok &= test_real_checkpoint(argv[i + 1]);
        }
    }

    std::printf("\nOVERALL PARITY: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
