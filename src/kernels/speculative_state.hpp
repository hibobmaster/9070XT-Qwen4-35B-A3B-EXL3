#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace qwen4 {

// A verification batch has at most four rows. On rejection at least one row
// is discarded, so only the first three rank-one updates can ever be needed.
struct alignas(16) DeltaNetUpdate {
    float key[128];
    float delta[128];
    float decay;
};

struct VerifyLayer {
    // Byte offsets in both the live and backup recurrent slabs.
    size_t state_offset;
    size_t conv_offset;
    size_t index_offset;
    DeltaNetUpdate updates[3 * 32];  // [row, value head]
    __half first_qkv[8192];  // evicted from the three-tap history only at M=4
};

// Restore exactly the first keep rows of a just-verified batch (1 <= keep < M <= 4).
// The MTP layer's tail and last hidden row are managed separately by the caller.
void commit_verified_prefix(
    uint8_t* live, const uint8_t* backup, const VerifyLayer* layers,
    int num_layers, int ple_channels, int start_pos, int M, int keep, hipStream_t stream);

}  // namespace qwen4
