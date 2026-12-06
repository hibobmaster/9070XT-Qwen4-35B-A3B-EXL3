#pragma once

#include "core/hip_utils.hpp"
#include <functional>

namespace qwen4 {

// RAII HIP Graph wrapper: captures an entire multi-layer decode step into a single
// executable graph, collapsing ~1,500-2,000 kernel launches/token down to 1 launch (<50 us).
class HipGraphRunner {
public:
    HipGraphRunner() = default;
    ~HipGraphRunner() { reset(); }

    HipGraphRunner(const HipGraphRunner&) = delete;
    HipGraphRunner& operator=(const HipGraphRunner&) = delete;

    void capture(hipStream_t stream, const std::function<void(hipStream_t)>& fn) {
        reset();
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        fn(stream);
        HIP_CHECK(hipStreamEndCapture(stream, &graph_));
        HIP_CHECK(hipGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0));
        captured_ = true;
    }

    void launch(hipStream_t stream) const {
        if (!captured_) {
            throw std::runtime_error("HipGraphRunner::launch called before capture");
        }
        HIP_CHECK(hipGraphLaunch(exec_, stream));
    }

    bool is_captured() const { return captured_; }

    void reset() {
        if (exec_) { (void)hipGraphExecDestroy(exec_); exec_ = nullptr; }
        if (graph_) { (void)hipGraphDestroy(graph_); graph_ = nullptr; }
        captured_ = false;
    }

private:
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
    bool captured_ = false;
};

}  // namespace qwen4
