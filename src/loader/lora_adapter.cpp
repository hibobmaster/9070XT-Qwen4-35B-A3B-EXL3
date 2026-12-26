#include "loader/lora_adapter.hpp"

#include "server/json_utils.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>

namespace qwen4 {

std::vector<float> read_floats(const SafetensorsRepo& repo, const TensorMeta& meta) {
    size_t count = 1;
    for (int64_t d : meta.shape) count *= static_cast<size_t>(d);
    if (meta.dtype != DType::F32 && meta.dtype != DType::F16 && meta.dtype != DType::BF16) {
        throw std::runtime_error("LoRA: unsupported type " + std::string(dtype_name(meta.dtype)) + " of " + meta.name);
    }
    if (meta.nbytes != count * dtype_size(meta.dtype)) throw std::runtime_error("LoRA: wrong size of " + meta.name);
    std::vector<float> out(count);
    const void* src = repo.data_ptr(meta);
    for (size_t i = 0; i < out.size(); ++i) {
        switch (meta.dtype) {
            case DType::F32: out[i] = static_cast<const float*>(src)[i]; break;
            case DType::F16: out[i] = _cvtsh_ss(static_cast<const uint16_t*>(src)[i]); break;
            default: out[i] = std::bit_cast<float>(uint32_t{static_cast<const uint16_t*>(src)[i]} << 16);
        }
        if (!std::isfinite(out[i])) throw std::runtime_error("LoRA: " + meta.name + " has a value that is not finite");
    }
    return out;
}

HeadLora load_head_lora(const std::string& dir, float scale, int K, int N) {
    std::ifstream file(dir + "/adapter_config.json");
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    JsonValue cfg;
    if (!file || !parse_json(text, cfg) || !cfg.is_object()) {
        throw std::runtime_error("LoRA: cannot read " + dir + "/adapter_config.json");
    }
    auto option = [&](const char* key) {
        const JsonValue* v = cfg.find(key);
        return v ? *v : JsonValue(nullptr);
    };
    auto unused = [&](const char* key) {
        const JsonValue v = option(key);
        return v.is_null() || (v.is_bool() && !v.as_bool()) || ((v.is_object() || v.is_array()) && v.empty()) ||
               (v.is_string() && v.as_string() == "none");
    };
    const JsonValue type = option("peft_type");
    if (!type.is_null() && (!type.is_string() || type.as_string() != "LORA")) throw std::runtime_error("LoRA: " + dir + " is not a LoRA adapter");
    for (const char* key : {"use_dora", "fan_in_fan_out", "bias", "lora_bias", "alpha_pattern", "modules_to_save",
                            "layer_replication", "alora_invocation_tokens"}) {
        if (!unused(key)) throw std::runtime_error("LoRA: the option " + std::string(key) + " of " + dir + " is not supported");
    }
    // PiSSA, OLoRA and others also change the base weights.
    const std::string init = option("init_lora_weights").as_string_or("gaussian");
    if (init != "gaussian" && init != "eva") throw std::runtime_error("LoRA: init_lora_weights " + init + " of " + dir + " is not supported");

    SafetensorsRepo repo;
    repo.open(dir + "/adapter_model.safetensors");
    const TensorMeta* a = repo.find("base_model.model.lm_head.lora_A.weight");
    const TensorMeta* b = repo.find("base_model.model.lm_head.lora_B.weight");
    if (!a || !b || repo.num_tensors() != 2) {
        throw std::runtime_error("LoRA: only adapters that change nothing but the output layer (lm_head) are supported, and " +
                                 dir + " has " + std::to_string(repo.num_tensors()) + " tensors" +
                                 (a && b ? "" : " and no lm_head pair"));
    }
    HeadLora out;
    out.rank = a->shape.empty() ? 0 : static_cast<int>(a->shape[0]);
    if (out.rank < 1 || a->shape != std::vector<int64_t>{out.rank, K} || b->shape != std::vector<int64_t>{N, out.rank}) {
        throw std::runtime_error("LoRA: " + dir + " was not made for an output layer of " + std::to_string(K) + " x " +
                                 std::to_string(N));
    }
    const JsonValue alpha = option("lora_alpha");
    if (!alpha.is_number()) throw std::runtime_error("LoRA: lora_alpha is missing in " + dir);
    const double divisor = option("use_rslora").as_bool() ? std::sqrt(out.rank) : out.rank;
    const float factor = static_cast<float>(scale * alpha.as_double() / divisor);

    out.a = read_floats(repo, *a);
    const std::vector<float> up = read_floats(repo, *b);
    out.b.resize(up.size());
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < out.rank; ++r) {
            const float v = up[static_cast<size_t>(n) * out.rank + r] * factor;
            if (!(std::fabs(v) <= 65504.0f)) throw std::runtime_error("LoRA: a weight of " + dir + " does not fit in FP16");
            out.b[static_cast<size_t>(r) * N + n] = _cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT);
        }
    }
    return out;
}

namespace {

struct GgufTensor {
    int64_t shape[4] = {1, 1, 1, 1};  // fastest dimension first
    const uint16_t* f16 = nullptr;
};

struct GgufLora {
    std::vector<char> file;
    std::map<std::string, GgufTensor> tensors;
    float alpha = 0.0f;
};

GgufLora read_gguf_lora(const std::string& path) {
    GgufLora out;
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("LoRA: cannot read " + path);
    out.file.assign(std::istreambuf_iterator<char>(in), {});
    size_t pos = 0;
    auto take = [&](size_t n) {
        if (n > out.file.size() - pos) throw std::runtime_error("LoRA: " + path + " is not a complete GGUF file");
        pos += n;
        return out.file.data() + pos - n;
    };
    auto read = [&]<typename T>(T) {
        T v;
        std::memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    };
    auto read_string = [&] {
        const size_t n = read(uint64_t{});
        return std::string(take(n), n);
    };
    constexpr uint32_t kUint32 = 4, kFloat32 = 6, kString = 8, kArray = 9;
    auto value_size = [&](uint32_t type) -> size_t {
        constexpr size_t kSizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type >= std::size(kSizes) || kSizes[type] == 0) throw std::runtime_error("LoRA: unknown GGUF value in " + path);
        return kSizes[type];
    };
    if (std::memcmp(take(4), "GGUF", 4) != 0) throw std::runtime_error("LoRA: " + path + " is not a GGUF file");
    // Version 1 has 32-bit counts.
    if (const uint32_t version = read(uint32_t{}); version != 2 && version != 3) {
        throw std::runtime_error("LoRA: GGUF version " + std::to_string(version) + " of " + path + " is not supported");
    }
    const uint64_t num_tensors = read(uint64_t{}), num_values = read(uint64_t{});
    std::string adapter_type;
    size_t alignment = 32;
    for (uint64_t i = 0; i < num_values; ++i) {
        const std::string key = read_string();
        const uint32_t type = read(uint32_t{});
        if (key == "adapter.lora.alpha") {
            if (type != kFloat32) throw std::runtime_error("LoRA: unknown type of adapter.lora.alpha in " + path);
            out.alpha = read(float{});
        } else if (key == "general.alignment" && type == kUint32) {
            alignment = read(uint32_t{});
        } else if (key.starts_with("adapter.alora.")) {
            throw std::runtime_error("LoRA: activated LoRA is not supported: " + path);
        } else if (type == kString) {
            const std::string value = read_string();
            if (key == "adapter.type") adapter_type = value;
        } else if (type == kArray) {
            const uint32_t item = read(uint32_t{});
            const uint64_t count = read(uint64_t{});
            for (uint64_t k = 0; k < count; ++k) (void)(item == kString ? (read_string(), nullptr) : take(value_size(item)));
        } else {
            (void)take(value_size(type));
        }
    }
    if (adapter_type != "lora" || !std::isfinite(out.alpha) || alignment == 0) throw std::runtime_error("LoRA: " + path + " is not a LoRA adapter");

    std::vector<std::pair<GgufTensor*, uint64_t>> offsets;
    for (uint64_t i = 0; i < num_tensors; ++i) {
        const std::string name = read_string();
        GgufTensor& t = out.tensors[name];
        const uint32_t dims = read(uint32_t{});
        if (dims > 4) throw std::runtime_error("LoRA: bad tensor shape in " + path);
        for (uint32_t d = 0; d < dims; ++d) t.shape[d] = read(int64_t{});
        if (read(uint32_t{}) != 1) throw std::runtime_error("LoRA: " + name + " is not FP16");
        offsets.emplace_back(&t, read(uint64_t{}));
    }
    const size_t base = (pos + alignment - 1) / alignment * alignment;
    for (auto [t, offset] : offsets) {
        size_t bytes = 2;
        for (int64_t d : t->shape) {
            if (d < 1 || d > (1 << 20)) throw std::runtime_error("LoRA: bad tensor shape in " + path);
            if (static_cast<size_t>(d) > out.file.size() / bytes) throw std::runtime_error("LoRA: " + path + " is not a complete GGUF file");
            bytes *= static_cast<size_t>(d);
        }
        pos = 0;
        (void)take(base);
        (void)take(offset);
        t->f16 = reinterpret_cast<const uint16_t*>(take(bytes));
        for (size_t i = 0; i < bytes / 2; ++i) {
            if ((t->f16[i] & 0x7C00) == 0x7C00) throw std::runtime_error("LoRA: " + path + " has a value that is not finite");
        }
    }
    return out;
}

// Orthonormal rows that span the columns of b [N, rank].
std::vector<double> output_directions(const uint16_t* b, int rank, int N) {
    std::vector<double> v(static_cast<size_t>(rank) * N);
    for (int r = 0; r < rank; ++r) {
        double* row = &v[static_cast<size_t>(r) * N];
        double before = 0.0, norm = 0.0;
        for (int n = 0; n < N; ++n) {
            row[n] = _cvtsh_ss(b[static_cast<size_t>(n) * rank + r]);
            before += row[n] * row[n];
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int q = 0; q < r; ++q) {
                const double* prev = &v[static_cast<size_t>(q) * N];
                double dot = 0.0;
                for (int n = 0; n < N; ++n) dot += row[n] * prev[n];
                for (int n = 0; n < N; ++n) row[n] -= dot * prev[n];
            }
        }
        for (int n = 0; n < N; ++n) norm += row[n] * row[n];
        if (!(norm > 1e-6 * before)) throw std::runtime_error("LoRA: the rank of a layer is lower than declared");
        for (int n = 0; n < N; ++n) row[n] /= std::sqrt(norm);
    }
    return v;
}

// Coordinates [rank, rank] of the columns of b in the directions v. Throws when b leaves them.
std::vector<double> coordinates(const uint16_t* b, const std::vector<double>& v, int rank, int N, const std::string& name) {
    std::vector<double> out(static_cast<size_t>(rank) * rank, 0.0);
    double total = 0.0, inside = 0.0;
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < rank; ++r) {
            const double value = _cvtsh_ss(b[static_cast<size_t>(n) * rank + r]);
            total += value * value;
            for (int q = 0; q < rank; ++q) out[q * rank + r] += v[static_cast<size_t>(q) * N + n] * value;
        }
    }
    for (double x : out) inside += x * x;
    if (!(total - inside <= 1e-4 * total)) {
        throw std::runtime_error("LoRA: the experts of " + name + " do not share their output directions. Only adapters that "
                                 "rescale directions of the layer outputs are supported");
    }
    return out;
}

// Solves m * z = d for symmetric positive definite z, both [rank, rank].
std::vector<double> solve(std::vector<double> z, std::vector<double> d, int rank) {
    for (int p = 0; p < rank; ++p) {
        const double pivot = z[p * rank + p];
        for (int col = 0; col < rank; ++col) {
            if (col == p) continue;
            const double f = z[p * rank + col] / pivot;
            for (int row = 0; row < rank; ++row) {
                z[row * rank + col] -= f * z[row * rank + p];
                d[row * rank + col] -= f * d[row * rank + p];
            }
        }
    }
    for (int row = 0; row < rank; ++row) {
        for (int col = 0; col < rank; ++col) d[row * rank + col] /= z[col * rank + col];
    }
    return d;
}

// Whether the symmetric a [rank, rank] is positive definite.
bool positive_definite(std::vector<double> a, int rank) {
    for (int p = 0; p < rank; ++p) {
        if (!(a[p * rank + p] > 0.0)) return false;
        for (int row = p + 1; row < rank; ++row) {
            const double f = a[row * rank + p] / a[p * rank + p];
            for (int col = p; col < rank; ++col) a[row * rank + col] -= f * a[p * rank + col];
        }
    }
    return true;
}

}  // namespace

std::vector<LayerEdits> load_output_edits(const std::string& path, float scale, int num_layers, int num_experts, int N,
                                          const WriterProjection& project) {
    constexpr int kExpertChecks = 16;
    // Quantization noise is about 0.02 for 6-bit weights and 0.08 for 4-bit ones. An unrelated adapter gives about 1.
    constexpr double kMaxError = 0.25;
    constexpr double kMaxExpertError = 0.5;  // experts have fewer bits, with a noise of up to 0.24 at 3.25 bpw
    const GgufLora lora = read_gguf_lora(path);
    std::vector<LayerEdits> edits(num_layers);
    size_t used = 0;

    auto pair = [&](const std::string& name, int64_t count) {
        const auto a = lora.tensors.find(name + ".weight.lora_a"), b = lora.tensors.find(name + ".weight.lora_b");
        if (a == lora.tensors.end() || b == lora.tensors.end()) return std::pair<const GgufTensor*, const GgufTensor*>{};
        const int64_t *sa = a->second.shape, *sb = b->second.shape;
        if (sa[1] != sb[0] || sb[1] != N || sa[2] != count || sb[2] != count || sa[3] != 1 || sb[3] != 1) {
            throw std::runtime_error("LoRA: unexpected shape of " + name + " in " + path);
        }
        if (sa[1] > 4) {
            throw std::runtime_error("LoRA: " + name + " in " + path + " has rank " + std::to_string(sa[1]) + ", and edits of the " +
                                     "layer outputs support at most 4");
        }
        used += 2;
        return std::pair{&a->second, &b->second};
    };

    // Least squares fit of C in the directions v: the LoRA is V^T (D), and the edit V^T C (V W).
    struct Fit {
        std::vector<double> c;  // [rank, rank]
        bool good;              // every direction of D is explained
    };
    auto fit = [&](int layer, LayerWriter writer, int expert, const std::string& name, const uint16_t* a, const uint16_t* b,
                   int K, const std::vector<double>& v, double max_error) {
        const int rank = static_cast<int>(v.size() / N);
        // The reorder below is for 32 heads of 128.
        if (writer == LayerWriter::LinearAttn && K != 4096) throw std::runtime_error("LoRA: unexpected shape of " + name + " in " + path);
        const std::vector<double> in_v = coordinates(b, v, rank, N, name);
        const std::vector<float> q = project(layer, writer, expert, {v.begin(), v.end()}, rank);
        if (q.size() != static_cast<size_t>(rank) * K) throw std::runtime_error("LoRA: unexpected shape of " + name + " in " + path);
        std::vector<double> dd(rank * rank, 0.0), dq(rank * rank, 0.0), qq(rank * rank, 0.0);
        for (int k = 0; k < K; ++k) {
            // GGUF stores the 32 value heads of the linear attention as [2, 16], the checkpoint as [16, 2].
            const int head = k / 128;
            const int col = writer == LayerWriter::LinearAttn ? ((head % 2) * 16 + head / 2) * 128 + k % 128 : k;
            double d[4] = {};
            for (int r = 0; r < rank; ++r) {
                for (int s = 0; s < rank; ++s) d[r] += in_v[r * rank + s] * _cvtsh_ss(a[static_cast<size_t>(s) * K + col]);
            }
            for (int r = 0; r < rank; ++r) {
                for (int s = 0; s < rank; ++s) {
                    dd[r * rank + s] += d[r] * d[s];
                    dq[r * rank + s] += d[r] * q[static_cast<size_t>(s) * K + k];
                    qq[r * rank + s] += double{q[static_cast<size_t>(r) * K + k]} * q[static_cast<size_t>(s) * K + k];
                }
            }
        }
        Fit out{solve(qq, dq, rank), true};
        // The residual D D^T - C (V W) D^T must be small in every direction. Directions below 1% of the size do not matter.
        double trace = 0.0;
        for (int r = 0; r < rank; ++r) trace += dd[r * rank + r];
        const double limit = max_error * max_error;
        std::vector<double> margin(rank * rank);
        for (int r = 0; r < rank; ++r) {
            for (int s = 0; s < rank; ++s) {
                double explained = 0.0;
                for (int i = 0; i < rank; ++i) explained += out.c[r * rank + i] * dq[s * rank + i];
                margin[r * rank + s] = explained - (1.0 - limit) * dd[r * rank + s] + (r == s ? 1e-4 * trace : 0.0);
            }
        }
        out.good = trace == 0.0 || positive_definite(margin, rank);
        return out;
    };
    auto refuse = [&](const std::string& name) {
        throw std::runtime_error("LoRA: " + name + " is not a rescaling of the layer output, or " + path + " was made for another model");
    };
    auto edit = [&](int layer, LayerWriter writer, const std::string& name, const GgufTensor& a, const GgufTensor& b, Fit* fitted = nullptr) {
        const int rank = static_cast<int>(a.shape[1]);
        const std::vector<double> v = output_directions(b.f16, rank, N);
        const Fit f = fit(layer, writer, 0, name, a.f16, b.f16, static_cast<int>(a.shape[0]), v, kMaxError);
        if (!f.good) refuse(name);
        if (fitted) *fitted = f;
        OutputEdit out{rank, std::vector<float>(v.size()), {v.begin(), v.end()}};
        const double factor = lora.alpha != 0.0f ? scale * lora.alpha / rank : scale;  // as in llama.cpp
        for (int r = 0; r < rank; ++r) {
            for (int n = 0; n < N; ++n) {
                double c = 0.0;
                for (int s = 0; s < rank; ++s) c += f.c[r * rank + s] * v[static_cast<size_t>(s) * N + n];
                out.c[static_cast<size_t>(r) * N + n] = static_cast<float>(factor * c);
                if (!std::isfinite(out.c[static_cast<size_t>(r) * N + n])) refuse(name);
            }
        }
        return out;
    };

    for (int l = 0; l < num_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        if (auto [a, b] = pair(blk + "ssm_out", 1); a) edits[l].attn = edit(l, LayerWriter::LinearAttn, blk + "ssm_out", *a, *b);
        if (auto [a, b] = pair(blk + "attn_output", 1); a) edits[l].attn = edit(l, LayerWriter::FullAttn, blk + "attn_output", *a, *b);
        const auto shared = pair(blk + "ffn_down_shexp", 1), experts = pair(blk + "ffn_down_exps", num_experts);
        if (!shared.first != !experts.first) {
            throw std::runtime_error("LoRA: layer " + std::to_string(l) + " of " + path + " must change all experts or none");
        }
        if (!shared.first) continue;
        Fit whole;
        edits[l].moe = edit(l, LayerWriter::SharedExpert, blk + "ffn_down_shexp", *shared.first, *shared.second, &whole);

        const std::string name = blk + "ffn_down_exps";
        const int rank = edits[l].moe.rank, K = static_cast<int>(experts.first->shape[0]);
        if (experts.first->shape[1] != rank) throw std::runtime_error("LoRA: unexpected shape of " + name + " in " + path);
        const std::vector<double> v(edits[l].moe.v.begin(), edits[l].moe.v.end());
        const int step = std::max(1, num_experts / kExpertChecks);
        for (int e = 0; e < num_experts; ++e) {
            const uint16_t* a = experts.first->f16 + static_cast<size_t>(e) * K * rank;
            const uint16_t* b = experts.second->f16 + static_cast<size_t>(e) * N * rank;
            if (e % step != l % step) {
                (void)coordinates(b, v, rank, N, name);
                continue;
            }
            const Fit f = fit(l, LayerWriter::Expert, e, name, a, b, K, v, kMaxExpertError);
            double difference = 0.0, size = 0.0;
            for (int i = 0; i < rank * rank; ++i) {
                difference += (f.c[i] - whole.c[i]) * (f.c[i] - whole.c[i]);
                size += whole.c[i] * whole.c[i];
            }
            if (!f.good || !(difference <= kMaxError * kMaxError * size)) {
                throw std::runtime_error("LoRA: expert " + std::to_string(e) + " of " + name + " is not changed like the shared expert. " +
                                         "Only adapters that rescale directions of the layer outputs are supported");
            }
        }
    }
    if (used == 0 || used != lora.tensors.size()) {
        throw std::runtime_error("LoRA: " + path + " changes layers that are not supported (" + std::to_string(used) + " of " +
                                 std::to_string(lora.tensors.size()) + " tensors are)");
    }
    return edits;
}

}  // namespace qwen4
