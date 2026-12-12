#include "kernels/speculative_state.hpp"
#include "kernels/qsa_attention.hpp"
#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {
namespace {

// Reapply S = decay * S + delta * key with exactly the same FP32 operations
// as the verifier. All heads and layers are independent once delta is known.
template <int KEEP>
__global__ void commit_delta_kernel(
    uint8_t* __restrict__ live, const uint8_t* __restrict__ backup,
    const VerifyLayer* __restrict__ layers)
{
    const auto& layer = layers[blockIdx.z];
    if (!layer.conv_offset) return;
    const int head = blockIdx.y;
    const int vec = blockIdx.x * 256 + threadIdx.x;
    const int row = vec >> 5;
    const int col = vec & 31;
    const int index = head * 4096 + vec;
    float4 state = reinterpret_cast<const float4*>(backup + layer.state_offset)[index];
    #pragma unroll
    for (int m = 0; m < KEEP; ++m) {
        const auto& step = layer.updates[m * 32 + head];
        const float4 k = reinterpret_cast<const float4*>(step.key)[col];
        const float d = step.delta[row];
        state.x = fmaf(step.decay, state.x, d * k.x);
        state.y = fmaf(step.decay, state.y, d * k.y);
        state.z = fmaf(step.decay, state.z, d * k.z);
        state.w = fmaf(step.decay, state.w, d * k.w);
    }
    reinterpret_cast<float4*>(live + layer.state_offset)[index] = state;
}

// Each channel holds a shifted history. Read backwards so all retained
// samples are consumed before their slots are overwritten.
template <int WIDTH>
__device__ void commit_history(__half* dst, const __half* prev, int M, int keep, const __half* first) {
    #pragma unroll
    for (int j = WIDTH - 1; j >= 0; --j) {
        const int src = j + keep;
        if (src < WIDTH) dst[j] = prev[src];
        else if (src >= M) dst[j] = dst[src - M];
        else if constexpr (WIDTH == 3) dst[j] = *first;
    }
}

__global__ void commit_histories_kernel(
    uint8_t* live, const uint8_t* backup, const VerifyLayer* layers,
    int ple_channels, int start_pos, int M, int keep)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (blockIdx.y == 0) {
        if (c < ple_channels) {
            commit_history<9>(reinterpret_cast<__half*>(live) + c * 9,
                              reinterpret_cast<const __half*>(backup) + c * 9, M, keep, nullptr);
        }
        return;
    }
    const auto& layer = layers[blockIdx.y - 1];
    if (layer.conv_offset) {
        commit_history<3>(reinterpret_cast<__half*>(live + layer.conv_offset) + c * 3,
                          reinterpret_cast<const __half*>(backup + layer.conv_offset) + c * 3,
                          M, keep, &layer.first_qkv[c]);
    } else if (c < 128) {
        // Four consecutive tokens touch each compression slot at most once.
        // Restore rejected slots, including the group position on wraparound.
        auto* tail = reinterpret_cast<QsaIndexerTailState*>(live + layer.index_offset);
        const auto* old = reinterpret_cast<const QsaIndexerTailState*>(backup + layer.index_offset);
        for (int j = keep; j < M; ++j) {
            const int slot = (start_pos + j) & 3;
            tail->raw_k[slot * 128 + c] = old->raw_k[slot * 128 + c];
            if (slot == 0 && c < 3) tail->group_start_pos[c] = old->group_start_pos[c];
        }
    }
}

}  // namespace

void commit_verified_prefix(
    uint8_t* live, const uint8_t* backup, const VerifyLayer* layers,
    int num_layers, int ple_channels, int start_pos, int M, int keep, hipStream_t stream)
{
    if (keep < 1 || keep >= M || M > 4 || ple_channels < 0 || ple_channels > 8192) {
        throw std::invalid_argument("Invalid speculative prefix or PLE width");
    }
    const dim3 grid(16, 32, num_layers);
    switch (keep) {
        case 1: commit_delta_kernel<1><<<grid, 256, 0, stream>>>(live, backup, layers); break;
        case 2: commit_delta_kernel<2><<<grid, 256, 0, stream>>>(live, backup, layers); break;
        case 3: commit_delta_kernel<3><<<grid, 256, 0, stream>>>(live, backup, layers); break;
    }
    commit_histories_kernel<<<dim3(32, num_layers + 1), 256, 0, stream>>>(
        live, backup, layers, ple_channels, start_pos, M, keep);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
