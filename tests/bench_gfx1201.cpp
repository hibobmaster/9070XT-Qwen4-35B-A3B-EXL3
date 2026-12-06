#include "core/hip_utils.hpp"
#include "kernels/exl3_gemv.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace qwen4;

namespace {

struct BenchCase {
    const char* name;
    int K;
    int N;
    int bpw;
    int M;
};

void run_bench(const BenchCase& bc, int warmup = 20, int iters = 100) {
    const size_t trellis_bytes =
        static_cast<size_t>(bc.K / 16) * (bc.N / 16) * 16 * bc.bpw * sizeof(uint16_t);
    const size_t x_bytes = static_cast<size_t>(bc.M) * bc.K * sizeof(__half);
    const size_t y_bytes = static_cast<size_t>(bc.M) * bc.N * sizeof(__half);
    const size_t partial_bytes = static_cast<size_t>(bc.M) * 16 * bc.N * sizeof(float);

    uint16_t* d_trellis = nullptr;
    __half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_x_rot = nullptr, *d_y = nullptr;
    float* d_partial = nullptr;

    HIP_CHECK(hipMalloc(&d_trellis, trellis_bytes));
    HIP_CHECK(hipMalloc(&d_suh, bc.K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_svh, bc.N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_x, x_bytes));
    HIP_CHECK(hipMalloc(&d_x_rot, x_bytes));
    HIP_CHECK(hipMalloc(&d_y, y_bytes));
    if (bc.N < 16384) {
        HIP_CHECK(hipMalloc(&d_partial, partial_bytes));
    }

    HIP_CHECK(hipMemset(d_trellis, 0x5A, trellis_bytes));
    HIP_CHECK(hipMemset(d_suh, 0x3C, bc.K * sizeof(__half)));
    HIP_CHECK(hipMemset(d_svh, 0x3C, bc.N * sizeof(__half)));
    HIP_CHECK(hipMemset(d_x, 0x38, x_bytes));

    Exl3LinearGpu layer{d_trellis, d_suh, d_svh, bc.K, bc.N, bc.bpw};

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        exl3_gemv_forward(layer, d_x, d_y, d_x_rot, d_partial, bc.M);
    }
    HIP_CHECK(hipDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    for (int i = 0; i < iters; ++i) {
        exl3_gemv_forward(layer, d_x, d_y, d_x_rot, d_partial, bc.M);
    }
    float total_ms = timer.stop_ms();
    double us = (total_ms * 1000.0) / iters;

    // Total weight + scale + IO bytes
    double bytes = static_cast<double>(trellis_bytes) +
                   (bc.K + bc.N) * sizeof(__half) + x_bytes + y_bytes;
    double gbps = (bytes / 1e9) / (us / 1e6);
    double pct_peak = (gbps / 640.0) * 100.0;

    std::printf("%-26s M=%d  %4d x %-6d @ %dbpw | %7.2f MB | %7.1f us | %6.1f GB/s (%5.1f%%)\n",
                bc.name, bc.M, bc.K, bc.N, bc.bpw,
                static_cast<double>(trellis_bytes) / (1024.0 * 1024.0),
                us, gbps, pct_peak);

    HIP_CHECK(hipFree(d_trellis));
    HIP_CHECK(hipFree(d_suh));
    HIP_CHECK(hipFree(d_svh));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_x_rot));
    HIP_CHECK(hipFree(d_y));
    if (d_partial) HIP_CHECK(hipFree(d_partial));
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("------------------------------------------------------------------------------------------\n");
    std::printf("%-26s %-4s %-13s %-5s | %-10s | %-10s | %-18s\n",
                "Layer / Shape", "M", "K x N", "BPW", "Weight", "Latency", "Eff. BW (% 640GB/s)");
    std::printf("------------------------------------------------------------------------------------------\n");

    const BenchCase cases[] = {
        {"MoE gate/up (routed)",   2048,    512, 2, 1},
        {"MoE down (routed)",       512,   2048, 4, 1},
        {"MTP down (routed)",       512,   2048, 3, 1},
        {"Dense attn q_proj",      2048,   4096, 6, 1},
        {"Dense linear_attn qkv",  2048,   8192, 6, 1},
        {"Hyper-Conn mix",         2048,    256, 8, 1},
        {"lm_head (248K vocab)",   2048, 248320, 6, 1},
        {"--- MTP Verify (M=4) ---", 2048,  512, 2, 4},
        {"MoE down (M=4)",          512,   2048, 4, 4},
        {"Dense attn (M=4)",       2048,   4096, 6, 4},
        {"lm_head (M=4)",          2048, 248320, 6, 4},
    };

    for (const auto& c : cases) {
        run_bench(c);
    }
    return 0;
}
