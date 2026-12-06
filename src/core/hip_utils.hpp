#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            char _buf[512];                                                             \
            std::snprintf(_buf, sizeof(_buf), "HIP error %d (%s) at %s:%d in %s",       \
                          static_cast<int>(_err), hipGetErrorString(_err),              \
                          __FILE__, __LINE__, #expr);                                   \
            throw std::runtime_error(_buf);                                             \
        }                                                                               \
    } while (0)

namespace qwen4 {

struct GpuTimer {
    hipEvent_t start_ev{};
    hipEvent_t stop_ev{};

    GpuTimer() {
        HIP_CHECK(hipEventCreate(&start_ev));
        HIP_CHECK(hipEventCreate(&stop_ev));
    }
    ~GpuTimer() {
        if (start_ev) (void)hipEventDestroy(start_ev);
        if (stop_ev) (void)hipEventDestroy(stop_ev);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(hipStream_t stream = nullptr) {
        HIP_CHECK(hipEventRecord(start_ev, stream));
    }

    float stop_ms(hipStream_t stream = nullptr) {
        HIP_CHECK(hipEventRecord(stop_ev, stream));
        HIP_CHECK(hipEventSynchronize(stop_ev));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, start_ev, stop_ev));
        return ms;
    }
};

// Static bump-allocated VRAM arena aligned to RDNA 4 256-byte cachelines.
class VramArena {
public:
    explicit VramArena(size_t capacity_bytes) : capacity_(capacity_bytes) {
        HIP_CHECK(hipMalloc(&base_, capacity_));
    }
    ~VramArena() {
        if (base_) (void)hipFree(base_);
    }
    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    void* alloc(size_t bytes, size_t alignment = 256) {
        size_t aligned = (offset_ + alignment - 1) & ~(alignment - 1);
        if (aligned + bytes > capacity_) {
            throw std::runtime_error("VramArena out of memory");
        }
        void* ptr = static_cast<uint8_t*>(base_) + aligned;
        offset_ = aligned + bytes;
        return ptr;
    }

    void reset() { offset_ = 0; }
    size_t used() const { return offset_; }
    size_t capacity() const { return capacity_; }

private:
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

inline void print_device_summary(int device = 0) {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("GPU[%d]: %s (%s) | %d CUs | Wave%d | VRAM: %.2f / %.2f GiB free\n",
                device, prop.name, prop.gcnArchName, prop.multiProcessorCount,
                prop.warpSize,
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0));
}

}  // namespace qwen4
