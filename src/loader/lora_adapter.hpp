#pragma once

#include "loader/safetensors.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qwen4 {

// The values of an F32, F16 or BF16 tensor. Throws for another type, a wrong size or a value that is not finite.
std::vector<float> read_floats(const SafetensorsRepo& repo, const TensorMeta& meta);

// A PEFT adapter of the output layer (lm_head), ready to upload.
struct HeadLora {
    int rank = 0;
    std::vector<float> a;     // [rank, K]
    std::vector<uint16_t> b;  // [rank, N] FP16, times scale * alpha / rank
};

// dir holds adapter_config.json and adapter_model.safetensors. Throws when the adapter changes another layer,
// uses a PEFT option that is not supported, or was made for a different head size.
HeadLora load_head_lora(const std::string& dir, float scale, int K, int N);

// Edit of what a layer writes to the residual stream: y += (y C^T) V, both [rank, N].
struct OutputEdit {
    int rank = 0;  // 0 = none
    std::vector<float> c;
    std::vector<float> v;
};

struct LayerEdits {
    OutputEdit attn;
    OutputEdit moe;
};

enum class LayerWriter { LinearAttn, FullAttn, SharedExpert, Expert };

// V W, [rank, K], for the weight W [N, K] of a layer that writes to the residual stream and V [rank, N]. expert is 0
// for the other writers. Throws when the model has no such weight.
using WriterProjection =
    std::function<std::vector<float>(int layer, LayerWriter writer, int expert, const std::vector<float>& v, int rank)>;

// path is a llama.cpp LoRA (GGUF) that only rescales directions of the layer outputs, W' = W + V^T C W, as
// abliteration does. All experts of a layer share V and C, so one edit of the MoE output replaces 257 LoRAs.
// C is fitted to the model's own weights. The adapter is refused when a layer does not fit, or when the experts leave
// V or use another C. V is checked for all experts, and C for 16 per layer.
std::vector<LayerEdits> load_output_edits(const std::string& path, float scale, int num_layers, int num_experts, int N,
                                          const WriterProjection& project);

}  // namespace qwen4
