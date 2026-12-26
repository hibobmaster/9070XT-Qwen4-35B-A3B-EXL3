// LoRA adapters: loaders, kernels vs CPU, and the decode paths of the engine. The synthetic engine has no MTP layer.
#include "core/hip_utils.hpp"
#include "kernels/hyper_conn.hpp"
#include "kernels/lora.hpp"
#include "loader/lora_adapter.hpp"
#include "model/qwen4_model.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>

using namespace qwen4;

namespace {

const std::string kDir = "build/test_lora_adapter";
const std::string kPrefix = "base_model.model.";

struct Tensor {
    std::string name, dtype;
    std::vector<int> shape;
    std::vector<float> values;
};

void write_adapter(const std::string& config, const std::vector<Tensor>& tensors) {
    std::filesystem::create_directories(kDir);
    std::ofstream(kDir + "/adapter_config.json") << config;
    std::string header = "{", data;
    for (const Tensor& t : tensors) {
        const size_t begin = data.size();
        for (float v : t.values) {
            const uint32_t bits = std::bit_cast<uint32_t>(v);
            const uint16_t half = t.dtype == "BF16" ? static_cast<uint16_t>(bits >> 16) : _cvtss_sh(v, 0);
            if (t.dtype == "F32") data.append(reinterpret_cast<const char*>(&bits), 4);
            else data.append(reinterpret_cast<const char*>(&half), 2);
        }
        header += (header.size() > 1 ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" +
                  std::to_string(t.shape[0]) + "," + std::to_string(t.shape[1]) + "],\"data_offsets\":[" +
                  std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    const uint64_t size = header.size();
    std::ofstream out(kDir + "/adapter_model.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), 8);
    out << header << data;
}

std::string config(const std::string& extra = "") {
    return R"({"peft_type":"LORA","r":2,"lora_alpha":6,"bias":"none","fan_in_fan_out":false,"modules_to_save":null)" + extra + "}";
}

std::vector<Tensor> head_pair(const std::string& dtype, int rank, int K, int N, const std::string& layer = "lm_head") {
    Tensor a{kPrefix + layer + ".lora_A.weight", dtype, {rank, K}, {}}, b{kPrefix + layer + ".lora_B.weight", dtype, {N, rank}, {}};
    // Multiples of 1/8 are exact in every type.
    for (int i = 0; i < rank * K; ++i) a.values.push_back((i * 7 % 33 - 16) / 8.0f);
    for (int i = 0; i < rank * N; ++i) b.values.push_back((i * 5 % 29 - 14) / 8.0f);
    return {a, b};
}

bool test_loader() {
    constexpr int K = 128, N = 256;
    bool ok = true;
    for (const char* dtype : {"F32", "BF16", "F16"}) {
        const auto tensors = head_pair(dtype, 2, K, N);
        for (bool rslora : {false, true}) {
            write_adapter(config(rslora ? ",\"use_rslora\":true" : ""), tensors);
            const HeadLora lora = load_head_lora(kDir, 0.5f, K, N);
            const float factor = 0.5f * 6.0f / (rslora ? std::sqrt(2.0f) : 2.0f);
            bool same = lora.rank == 2 && lora.a == tensors[0].values && lora.b.size() == size_t{2} * N;
            for (int n = 0; same && n < N; ++n) {
                for (int r = 0; r < 2; ++r) {
                    same &= std::fabs(_cvtsh_ss(lora.b[r * N + n]) - tensors[1].values[n * 2 + r] * factor) < 1e-2f;
                }
            }
            ok &= same;
        }
    }
    auto refused = [&](const std::string& cfg, const std::vector<Tensor>& tensors, const char* reason) {
        write_adapter(cfg, tensors);
        try {
            (void)load_head_lora(kDir, 1.0f, K, N);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find(reason) != std::string::npos) return true;
            std::printf("[LORA_LOADER] unexpected message: %s\n", e.what());
        }
        std::printf("[LORA_LOADER] should refuse: %s\n", reason);
        return false;
    };
    const auto head = head_pair("F32", 2, K, N);
    auto more = head;
    for (const Tensor& t : head_pair("F32", 2, K, N, "model.layers.0.self_attn.o_proj")) more.push_back(t);
    ok &= refused(config(), more, "nothing but the output layer");
    ok &= refused(config(), {head[0]}, "no lm_head pair");
    ok &= refused(config(), head_pair("F32", 2, K, 2 * N), "was not made for");
    ok &= refused(config(",\"use_dora\":true"), head, "use_dora");
    ok &= refused(config(",\"alpha_pattern\":{\"lm_head\":3}"), head, "alpha_pattern");
    ok &= refused("{\"peft_type\":\"LORA\"}", head, "lora_alpha");
    ok &= refused("not json", head, "cannot read");
    ok &= refused(R"({"peft_type":123,"lora_alpha":6})", head, "not a LoRA adapter");
    ok &= refused(config(",\"init_lora_weights\":\"pissa\""), head, "pissa");
    ok &= refused(config(",\"alora_invocation_tokens\":[1,2]"), head, "alora_invocation_tokens");
    auto broken = head;
    broken[1].dtype = "F64";
    ok &= refused(config(), broken, "unsupported type");
    broken = head;
    broken[1].values.resize(N);
    ok &= refused(config(), broken, "wrong size");
    broken[1].values.assign(size_t{2} * N, std::numeric_limits<float>::quiet_NaN());
    ok &= refused(config(), broken, "not finite");
    write_adapter(config(), head);
    std::filesystem::resize_file(kDir + "/adapter_model.safetensors", std::filesystem::file_size(kDir + "/adapter_model.safetensors") - 4);
    try {
        (void)load_head_lora(kDir, 1.0f, K, N);
        ok = false;
    } catch (const std::runtime_error& e) {
        ok &= std::string(e.what()).find("ends after the file") != std::string::npos;
    }
    // Negative offsets would point into the header.
    {
        std::string text = R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[-8,-4]}})";
        const uint64_t size = text.size();
        std::ofstream out(kDir + "/negative.safetensors", std::ios::binary);
        out.write(reinterpret_cast<const char*>(&size), 8);
        out << text << std::string(16, '\0');
    }
    try {
        SafetensorsRepo repo;
        repo.open(kDir + "/negative.safetensors");
        std::printf("[LORA_LOADER] should refuse negative offsets\n");
        ok = false;
    } catch (const std::runtime_error& e) {
        ok &= std::string(e.what()).find("Invalid data_offsets") != std::string::npos;
    }
    std::printf("[LORA_LOADER] types, scale and refused adapters %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_kernels() {
    constexpr int K = 2048, N = 1000, R = 37;
    std::mt19937 rng(5);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> a(R * K);
    std::vector<uint16_t> b(R * N), x(4 * K), y(4 * N);
    for (auto& v : a) v = dist(rng);
    for (auto* values : {&b, &x, &y}) {
        for (auto& v : *values) v = _cvtss_sh(20.0f * dist(rng), 0);
    }
    for (size_t i = 0; i < y.size(); i += 7) y[i] = _cvtss_sh(-std::numeric_limits<float>::infinity(), 0);

    float *d_a, *d_proj;
    __half *d_b, *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_a, a.size() * 4));
    HIP_CHECK(hipMalloc(&d_proj, 4 * R * 4));
    HIP_CHECK(hipMalloc(&d_b, b.size() * 2));
    HIP_CHECK(hipMalloc(&d_x, x.size() * 2));
    HIP_CHECK(hipMalloc(&d_y, y.size() * 2));
    HIP_CHECK(hipMemcpy(d_a, a.data(), a.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, b.data(), b.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice));

    bool ok = true;
    for (int M = 1; M <= 4; ++M) {
        HIP_CHECK(hipMemcpy(d_y, y.data(), y.size() * 2, hipMemcpyHostToDevice));
        lora_add({d_a, d_b, R, K, N}, d_x, d_proj, d_y, M);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> got(y.size());
        HIP_CHECK(hipMemcpy(got.data(), d_y, got.size() * 2, hipMemcpyDeviceToHost));
        double worst = 0.0;
        bool rest = true;
        for (int m = 0; m < 4; ++m) {
            std::vector<double> proj(R, 0.0);
            for (int r = 0; r < R; ++r) {
                for (int k = 0; k < K; ++k) proj[r] += double{a[r * K + k]} * _cvtsh_ss(x[m * K + k]);
            }
            for (int n = 0; n < N; ++n) {
                const int i = m * N + n;
                const double before = _cvtsh_ss(y[i]);
                if (m >= M || std::isinf(before)) {
                    rest &= got[i] == y[i];
                    continue;
                }
                double want = before;
                for (int r = 0; r < R; ++r) want += double{_cvtsh_ss(b[r * N + n])} * proj[r];
                worst = std::max(worst, std::fabs(_cvtsh_ss(got[i]) - want) / std::max(1.0, std::fabs(want)));
            }
        }
        const bool pass = rest && worst < 1e-3;
        std::printf("[LORA_KERNEL] M=%d largest relative error vs CPU %.1e, other entries kept %s\n", M, worst, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_proj));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    return ok;
}

struct GgufTensorData {
    std::string name;
    std::vector<int64_t> shape;  // fastest dimension first
    std::vector<float> values;
};

std::string write_gguf(const std::vector<GgufTensorData>& tensors, const std::string& type = "lora", float alpha = 4.0f,
                       uint32_t alignment = 32, uint32_t version = 3) {
    std::string out = "GGUF";
    auto put = [&](auto v) { out.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto put_string = [&](const std::string& s) {
        put(uint64_t{s.size()});
        out += s;
    };
    put(version);
    put(uint64_t{tensors.size()});
    put(uint64_t{4});
    put_string("general.alignment");
    put(uint32_t{4});
    put(alignment);
    put_string("adapter.type");
    put(uint32_t{8});
    put_string(type);
    put_string("some.list");
    put(uint32_t{9});
    put(uint32_t{8});
    put(uint64_t{2});
    put_string("a");
    put_string("bc");
    put_string("adapter.lora.alpha");
    put(uint32_t{6});
    put(alpha);
    std::string data;
    for (const GgufTensorData& t : tensors) {
        put_string(t.name);
        put(static_cast<uint32_t>(t.shape.size()));
        for (int64_t d : t.shape) put(d);
        put(uint32_t{1});
        put(uint64_t{data.size()});
        for (float v : t.values) {
            const uint16_t half = _cvtss_sh(v, 0);
            data.append(reinterpret_cast<const char*>(&half), 2);
        }
        data.resize((data.size() + alignment - 1) / alignment * alignment);
    }
    out.resize((out.size() + alignment - 1) / alignment * alignment);
    std::filesystem::create_directories(kDir);
    std::ofstream(kDir + "/edit.gguf", std::ios::binary) << out << data;
    return kDir + "/edit.gguf";
}

// A model of 2 layers with random weights, and an adapter that rescales and mixes two directions of the outputs.
bool test_output_edits() {
    constexpr int N = 256, I = 128, H = 4096, E = 3, R = 2;
    std::mt19937 rng(9);
    std::normal_distribution<float> normal;
    auto random = [&](int rows, int cols) {
        std::vector<float> out(static_cast<size_t>(rows) * cols);
        for (float& v : out) v = normal(rng);
        return out;
    };
    // Two orthonormal directions V. The adapter adds V^T kC V W.
    auto directions = [&] {
        std::vector<float> v = random(R, N);
        double norm = 0.0, dot = 0.0;
        for (int n = 0; n < N; ++n) norm += v[n] * v[n];
        for (int n = 0; n < N; ++n) v[n] /= std::sqrt(norm);
        for (int n = 0; n < N; ++n) dot += v[n] * v[N + n];
        for (int n = 0; n < N; ++n) v[N + n] -= dot * v[n];
        norm = 0.0;
        for (int n = 0; n < N; ++n) norm += v[N + n] * v[N + n];
        for (int n = 0; n < N; ++n) v[N + n] /= std::sqrt(norm);
        return v;
    };
    const float kC[R][R] = {{-1.5f, 0.4f}, {0.1f, -0.5f}};
    // LoRA pair of a weight w [N, K] in the GGUF layout. Every weight gets another mix of the same directions.
    auto lora = [&](const std::vector<float>& w, int K, const std::vector<float>& v, bool linear, std::vector<float>& a, std::vector<float>& b) {
        const float t = normal(rng), mix[R][R] = {{std::cos(t), std::sin(t)}, {-std::sin(t), std::cos(t)}};
        const size_t at = a.size();
        a.resize(at + R * K);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < K; ++k) {
                float sum = 0.0f;
                for (int q = 0; q < R; ++q) {
                    for (int s = 0; s < R; ++s) {
                        for (int n = 0; n < N; ++n) sum += mix[r][q] * kC[q][s] * v[s * N + n] * w[static_cast<size_t>(n) * K + k];
                    }
                }
                const int col = linear ? ((k / 128 % 2) * 16 + k / 128 / 2) * 128 + k % 128 : k;
                a[at + static_cast<size_t>(r) * K + col] = sum / 2.0f;  // alpha / rank
            }
        }
        for (int n = 0; n < N; ++n) {
            for (int r = 0; r < R; ++r) b.push_back(mix[r][0] * v[n] + mix[r][1] * v[N + n]);
        }
    };
    const std::vector<float> w_linear = random(N, H), w_full = random(N, H), w_shared = random(N, I);
    const std::vector<float> v_linear = directions(), v_full = directions(), v_moe = directions();
    std::vector<float> la, lb, fa, fb, sa, sb, ea, eb;
    lora(w_linear, H, v_linear, true, la, lb);
    lora(w_full, H, v_full, false, fa, fb);
    lora(w_shared, I, v_moe, false, sa, sb);
    std::vector<std::vector<float>> w_expert;
    for (int e = 0; e < E; ++e) {
        w_expert.push_back(random(N, I));
        lora(w_expert[e], I, v_moe, false, ea, eb);
    }
    const std::vector<GgufTensorData> good = {
        {"blk.0.ssm_out.weight.lora_a", {H, R}, la},          {"blk.0.ssm_out.weight.lora_b", {R, N}, lb},
        {"blk.1.attn_output.weight.lora_a", {H, R}, fa},      {"blk.1.attn_output.weight.lora_b", {R, N}, fb},
        {"blk.1.ffn_down_shexp.weight.lora_a", {I, R}, sa},   {"blk.1.ffn_down_shexp.weight.lora_b", {R, N}, sb},
        {"blk.1.ffn_down_exps.weight.lora_a", {I, R, E}, ea}, {"blk.1.ffn_down_exps.weight.lora_b", {R, N, E}, eb}};
    const WriterProjection project = [&](int, LayerWriter writer, int expert, const std::vector<float>& v, int rank) {
        const std::vector<float>& w = writer == LayerWriter::LinearAttn     ? w_linear
                                      : writer == LayerWriter::FullAttn     ? w_full
                                      : writer == LayerWriter::SharedExpert ? w_shared
                                                                            : w_expert[expert];
        const int K = static_cast<int>(w.size() / N);
        std::vector<float> out(static_cast<size_t>(rank) * K);
        for (int r = 0; r < rank; ++r) {
            for (int n = 0; n < N; ++n) {
                for (int k = 0; k < K; ++k) out[static_cast<size_t>(r) * K + k] += v[r * N + n] * w[static_cast<size_t>(n) * K + k];
            }
        }
        return out;
    };

    bool ok = true;
    const std::vector<LayerEdits> edits = load_output_edits(write_gguf(good, "lora", 4.0f, 128), 0.5f, 2, E, N, project);
    auto check = [&](const OutputEdit& e, const std::vector<float>& v, const char* name) {
        double worst = e.rank == R ? 0.0 : 1.0;
        for (int i = 0; i < N && e.rank == R; ++i) {
            for (int j = 0; j < N; ++j) {
                double got = 0.0, want = 0.0;
                for (int r = 0; r < R; ++r) {
                    got += e.v[r * N + i] * e.c[r * N + j];
                    for (int s = 0; s < R; ++s) want += 0.5 * kC[r][s] * v[r * N + i] * v[s * N + j];
                }
                worst = std::max(worst, std::fabs(got - want));
            }
        }
        std::printf("[LORA_EDIT] %s: largest error %.1e %s\n", name, worst, worst < 1e-3 ? "PASS" : "FAIL");
        ok &= worst < 1e-3;
    };
    check(edits[0].attn, v_linear, "linear attention");
    check(edits[1].attn, v_full, "full attention");
    check(edits[1].moe, v_moe, "experts");
    ok &= edits[0].moe.rank == 0;

    // Rank 1 as ggml saves it, without the last dimension of lora_a. Alpha 0 means no alpha.
    std::vector<float> v1(v_full.begin(), v_full.begin() + N), a1(H);
    for (int k = 0; k < H; ++k) {
        for (int n = 0; n < N; ++n) a1[k] -= v1[n] * w_full[static_cast<size_t>(n) * H + k];
    }
    const std::vector<LayerEdits> single = load_output_edits(
        write_gguf({{"blk.1.attn_output.weight.lora_a", {H}, a1}, {"blk.1.attn_output.weight.lora_b", {1, N}, v1}}, "lora", 0.0f),
        1.0f, 2, E, N, project);
    double worst = single[1].attn.rank == 1 ? 0.0 : 1.0;
    for (int i = 0; i < N && worst < 1.0; ++i) {
        for (int j = 0; j < N; ++j) worst = std::max(worst, std::fabs(double{single[1].attn.v[i]} * single[1].attn.c[j] + v1[i] * v1[j]));
    }
    std::printf("[LORA_EDIT] rank 1: largest error %.1e %s\n", worst, worst < 1e-3 ? "PASS" : "FAIL");
    ok &= worst < 1e-3;

    auto refused = [&](std::vector<GgufTensorData> tensors, const char* reason, const std::string& type = "lora") {
        try {
            (void)load_output_edits(write_gguf(tensors, type), 1.0f, 2, E, N, project);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find(reason) != std::string::npos) return true;
            std::printf("[LORA_EDIT] unexpected message: %s\n", e.what());
        }
        std::printf("[LORA_EDIT] should refuse: %s\n", reason);
        return false;
    };
    auto changed = [&](size_t i, auto change) {
        std::vector<GgufTensorData> t = good;
        change(t[i]);
        return t;
    };
    bool refusals = refused(changed(2, [&](auto& t) { t.values = random(R, H); }), "is not a rescaling");
    refusals &= refused(changed(6, [&](auto& t) {
        for (int i = 0; i < R * I; ++i) t.values[2 * R * I + i] *= 0.5f;
    }), "not changed like the shared expert");
    const std::vector<float> unrelated = random(R, I);
    refusals &= refused(changed(6, [&](auto& t) {
        for (int i = 0; i < R * I; ++i) t.values[2 * R * I + i] += unrelated[i];
    }), "not changed like the shared expert");
    refusals &= refused(changed(6, [&](auto& t) { t.values[5] = std::numeric_limits<float>::infinity(); }), "not finite");
    // The first direction fits, and the second, 5 times smaller, has nothing to do with the weights.
    std::vector<float> half_a(R * H), noise = random(1, H);
    for (int k = 0; k < H; ++k) {
        for (int n = 0; n < N; ++n) half_a[k] -= v_full[n] * w_full[static_cast<size_t>(n) * H + k];
        half_a[H + k] = 0.2f * noise[k];
    }
    std::vector<float> half_b;
    for (int n = 0; n < N; ++n) half_b.insert(half_b.end(), {v_full[n], v_full[N + n]});
    refusals &= refused({{"blk.1.attn_output.weight.lora_a", {H, R}, half_a}, {"blk.1.attn_output.weight.lora_b", {R, N}, half_b}}, "is not a rescaling");
    refusals &= refused(changed(7, [&](auto& t) { std::copy_n(random(R, N).begin(), R * N, t.values.begin() + 2 * R * N); }), "do not share");
    refusals &= refused(changed(0, [](auto& t) { t.name = "blk.0.ffn_up_exps.weight.lora_a"; }), "not supported");
    refusals &= refused({good.begin(), good.begin() + 6}, "all experts or none");
    refusals &= refused(changed(1, [](auto& t) { t.shape = {R, N / 2}; }), "unexpected shape");
    refusals &= refused(good, "not a LoRA adapter", "control");
    refusals &= refused({{"blk.1.attn_output.weight.lora_a", {H, 8}, random(8, H)}, {"blk.1.attn_output.weight.lora_b", {8, N}, random(8, N)}}, "has rank 8");
    refusals &= refused({{"blk.0.ssm_out.weight.lora_a", {I, R}, random(R, I)}, {"blk.0.ssm_out.weight.lora_b", {R, N}, lb}}, "unexpected shape");
    // 2^71 bytes, which is 0 in 64 bits.
    refusals &= refused({{"blk.0.ssm_out.weight.lora_a", {1 << 20, 1 << 20, 1 << 20, 1 << 10}, {}}}, "not a complete");
    auto refused_file = [&](const std::string& file, const char* reason) {
        try {
            (void)load_output_edits(file, 1.0f, 2, E, N, project);
        } catch (const std::runtime_error& e) {
            return std::string(e.what()).find(reason) != std::string::npos;
        }
        return false;
    };
    refusals &= refused_file(write_gguf(good, "lora", 4.0f, 32, 1), "GGUF version 1");
    refusals &= refused_file(kDir + "/missing.gguf", "cannot read");
    const std::string path = write_gguf(good);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 100);
    try {
        (void)load_output_edits(path, 1.0f, 2, E, N, project);
        refusals = false;
    } catch (const std::runtime_error& e) {
        refusals &= std::string(e.what()).find("not a complete") != std::string::npos;
    }
    std::printf("[LORA_EDIT] refused adapters %s\n", refusals ? "PASS" : "FAIL");
    return ok && refusals;
}

bool test_edit_kernel() {
    constexpr int N = 2048, R = 3, M = 70;
    std::mt19937 rng(6);
    std::normal_distribution<float> dist;
    std::vector<float> cv(2 * R * N);
    std::vector<uint16_t> y(M * N), got(M * N);
    for (float& v : cv) v = 0.02f * dist(rng);
    for (uint16_t& v : y) v = _cvtss_sh(dist(rng), 0);
    float* d_cv;
    __half* d_y;
    HIP_CHECK(hipMalloc(&d_cv, cv.size() * 4));
    HIP_CHECK(hipMalloc(&d_y, y.size() * 2));
    HIP_CHECK(hipMemcpy(d_cv, cv.data(), cv.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, y.data(), y.size() * 2, hipMemcpyHostToDevice));
    output_edit({d_cv, d_cv + R * N, R, N}, d_y, M - 1);
    output_edit({}, d_y, M);
    output_edit({d_cv, d_cv + R * N, R, N}, d_y, 0);
    lora_add({}, d_y, d_cv, d_y, 1);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(got.data(), d_y, got.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_cv));
    HIP_CHECK(hipFree(d_y));
    double worst = 0.0;
    const bool last_kept = std::equal(got.end() - N, got.end(), y.end() - N);
    for (int m = 0; m < M - 1; ++m) {
        double sum[R] = {};
        for (int r = 0; r < R; ++r) {
            for (int n = 0; n < N; ++n) sum[r] += double{cv[r * N + n]} * _cvtsh_ss(y[m * N + n]);
        }
        for (int n = 0; n < N; ++n) {
            double want = _cvtsh_ss(y[m * N + n]);
            for (int r = 0; r < R; ++r) want += cv[(R + r) * N + n] * sum[r];
            worst = std::max(worst, std::fabs(_cvtsh_ss(got[m * N + n]) - want) / std::max(1.0, std::fabs(want)));
        }
    }
    const bool pass = worst < 1e-3 && last_kept;
    std::printf("[LORA_KERNEL] output edit, largest relative error vs CPU %.1e, next row kept %s\n", worst, pass ? "PASS" : "FAIL");
    return pass;
}

// The residual kernel applies the edit on the fly. It must match the separate kernel.
bool test_fused_edit() {
    constexpr int D = 2048, R = 2, kMaxM = 70;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist;
    auto upload = [&]<typename T>(T, size_t count, float scale) {
        std::vector<T> host(count);
        for (T& v : host) {
            if constexpr (sizeof(T) == 4) v = scale * dist(rng);
            else v = _cvtss_sh(scale * dist(rng), 0);
        }
        T* d;
        HIP_CHECK(hipMalloc(&d, count * sizeof(T)));
        HIP_CHECK(hipMemcpy(d, host.data(), count * sizeof(T), hipMemcpyHostToDevice));
        return d;
    };
    auto half = [](uint16_t* p) { return reinterpret_cast<__half*>(p); };
    constexpr size_t kStreams = size_t{kMaxM} * 4 * D;
    uint16_t* streams = upload(uint16_t{}, kStreams, 1.0f);
    uint16_t* sub = upload(uint16_t{}, kMaxM * D, 1.0f);
    uint16_t* norm = upload(uint16_t{}, 4 * D, 0.1f);
    uint16_t* projection = upload(uint16_t{}, 4 * 4 * D, 0.01f);
    float* inject = upload(float{}, kMaxM * 4, 1.0f);
    float* cv = upload(float{}, 2 * R * D, 0.03f);
    uint16_t *work, *work_sub, *out;
    float* work_inject;
    HIP_CHECK(hipMalloc(&work, kStreams * 2));
    HIP_CHECK(hipMalloc(&work_sub, kMaxM * D * 2));
    HIP_CHECK(hipMalloc(&out, kStreams * 2));
    HIP_CHECK(hipMalloc(&work_inject, kMaxM * 4 * 4));
    const OutputEditGpu edit{cv, cv + R * D, R, D};
    bool ok = true;
    for (int M : {1, 4, kMaxM}) {
        std::vector<float> result[3];  // fused, separate, no edit
        for (int kind = 0; kind < 3; ++kind) {
            HIP_CHECK(hipMemcpy(work, streams, kStreams * 2, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(work_sub, sub, kMaxM * D * 2, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(work_inject, inject, kMaxM * 4 * 4, hipMemcpyDeviceToDevice));
            if (kind == 1) output_edit(edit, half(work_sub), M);
            hc_inject_add_norm_proj_fp16(half(work), half(work_sub), half(norm), half(projection), half(out), work_inject, M, D,
                                         1e-6f, nullptr, kind == 0 ? edit : OutputEditGpu{});
            HIP_CHECK(hipDeviceSynchronize());
            const size_t count = size_t(M) * 4 * D;
            std::vector<uint16_t> host(2 * count);
            HIP_CHECK(hipMemcpy(host.data(), work, count * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(host.data() + count, out, count * 2, hipMemcpyDeviceToHost));
            for (uint16_t v : host) result[kind].push_back(_cvtsh_ss(v));
            std::vector<float> weights(M * 4);
            HIP_CHECK(hipMemcpy(weights.data(), work_inject, weights.size() * 4, hipMemcpyDeviceToHost));
            result[kind].insert(result[kind].end(), weights.begin(), weights.end());
        }
        double worst = 0.0, effect = 0.0;
        for (size_t i = 0; i < result[0].size(); ++i) {
            const double size = std::max(1.0, double{std::fabs(result[1][i])});
            worst = std::max(worst, std::fabs(result[0][i] - result[1][i]) / size);
            effect = std::max(effect, std::fabs(result[2][i] - result[1][i]) / size);
        }
        const bool pass = worst < 4e-3 && effect > 0.1;
        std::printf("[LORA_KERNEL] M=%d edit inside the residual kernel vs separate %.1e (effect %.1e) %s\n", M, worst, effect, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    for (void* p : {(void*)streams, (void*)sub, (void*)norm, (void*)projection, (void*)inject, (void*)cv, (void*)work, (void*)work_sub,
                    (void*)out, (void*)work_inject}) {
        HIP_CHECK(hipFree(p));
    }
    return ok;
}

// The adapter raises one of two tokens far above all others, depending on the sign of the projection. Any path
// that skipped it would generate something else, as the engine without the adapter does.
bool test_engine() {
    constexpr int K = 2048, N = 248320, kUp = 1234, kDown = 200001;
    auto tensors = head_pair("F32", 1, K, N);
    std::fill(tensors[1].values.begin(), tensors[1].values.end(), 0.0f);
    tensors[1].values[kUp] = 10000.0f;
    tensors[1].values[kDown] = -10000.0f;
    write_adapter(R"({"peft_type":"LORA","lora_alpha":1})", tensors);

    Qwen4ModelConfig cfg;
    cfg.max_seq_len = 2048;
    cfg.num_layers = 8;  // the activations of the synthetic weights overflow FP16 with 40
    cfg.max_decode_batch = 4;

    bool ok = true;
    auto check = [&](const std::vector<int32_t>& tokens, const std::string& path, bool adapted = true) {
        auto raised = [](int32_t t) { return t == kUp || t == kDown; };
        const bool pass = tokens.size() == 12 && (adapted ? std::all_of(tokens.begin(), tokens.end(), raised)
                                                          : std::none_of(tokens.begin(), tokens.end(), raised));
        std::printf("[LORA_ENGINE] %s %s\n", path.c_str(), pass ? "PASS" : "FAIL");
        ok &= pass;
    };
    std::vector<int32_t> prompt;
    for (int i = 0; i < 90; ++i) prompt.push_back(100 + 13 * i);
    std::vector<std::string> prints;
    {
        GenerateOptions opts;
        opts.max_new_tokens = 12;
        opts.eos_id = opts.im_end_id = -1;
        Qwen4DecodeEngine plain;
        plain.init_synthetic_40layer(cfg, nullptr);
        check(plain.generate_with_stats(prompt, opts).tokens, "without the adapter", false);
        prints.push_back(plain.config().prefix_cache.model_fingerprint);
    }
    cfg.lora_path = kDir;
    Qwen4DecodeEngine engine;
    // A checkpoint saved on disk must not be used with another adapter or scale.
    for (float scale : {0.5f, 1.0f, 1.0f}) {
        cfg.lora_scale = scale;
        engine.init_synthetic_40layer(cfg, nullptr);
        prints.push_back(engine.config().prefix_cache.model_fingerprint);
    }
    const bool keyed = std::set<std::string>(prints.begin(), prints.end()).size() == 3 && prints[2] == prints[3];
    std::printf("[LORA_ENGINE] cache key depends on the adapter and the scale %s\n", keyed ? "PASS" : "FAIL");
    ok &= keyed;
    std::vector<GenerateOptions> options;
    for (float temperature : {0.0f, 0.7f}) {
        for (bool graph : {true, false}) {
            GenerateOptions opts;
            opts.max_new_tokens = 12;
            opts.use_prefix_cache = false;
            opts.use_hip_graph = graph;
            opts.sampling.temperature = temperature;
            opts.sampling.seed = 3;
            check(engine.generate_with_stats(prompt, opts).tokens,
                  std::string(temperature > 0 ? "sampled" : "greedy") + (graph ? ", HIP graph" : ", eager"));
            if (graph) options.push_back(opts);
        }
    }
    std::vector<std::shared_ptr<GenerationJob>> jobs;
    std::vector<std::vector<int32_t>> batched(4);
    for (int i = 0; i < 4; ++i) {
        options[i % 2].use_speculative_decode = false;
        jobs.push_back(std::make_shared<GenerationJob>(prompt, options[i % 2], [&batched, i](int32_t t) { batched[i].push_back(t); }));
    }
    size_t next = 0;
    engine.generate_continuous([&](size_t) { return next < jobs.size() ? jobs[next++] : std::shared_ptr<GenerationJob>{}; });
    for (int i = 0; i < 4; ++i) check(batched[i], "continuous batch, request " + std::to_string(i));
    return ok;
}

// The output layer of the synthetic engine is the same for every direction, so tokens only show an edit that overflows:
// it turns the logits into NaN, and every token into 0. A path that skipped the edit would generate other tokens.
bool test_engine_layer_edits() {
    constexpr int D = 2048, kLayers = 8;
    Qwen4ModelConfig cfg;
    cfg.max_seq_len = 2048;
    cfg.num_layers = kLayers;
    cfg.max_decode_batch = 4;
    std::mt19937 rng(8);
    std::normal_distribution<float> dist;
    OutputEdit edit{1, std::vector<float>(D), std::vector<float>(D)};
    for (float& c : edit.c) c = 1e6f * dist(rng);
    for (float& v : edit.v) v = dist(rng);

    // Counts the paths where every token is 0, and those where none is.
    auto run = [&](const std::vector<LayerEdits>& edits) {
        Qwen4DecodeEngine engine;
        engine.init_synthetic_40layer(cfg, nullptr);
        (void)engine.set_layer_edits(edits);
        int all = 0, none = 0;
        auto count = [&](const std::vector<int32_t>& tokens) {
            const auto zeros = std::count(tokens.begin(), tokens.end(), 0);
            all += !tokens.empty() && zeros == static_cast<std::ptrdiff_t>(tokens.size());
            none += !tokens.empty() && zeros == 0;
        };
        // They reach the prefill of 1 row, of 4 rows and with WMMA. One token shows the prefill alone.
        const int lengths[3] = {1, 4, 256};
        std::vector<std::vector<int32_t>> prompts, streamed(3);
        GenerateOptions opts;
        opts.use_prefix_cache = false;
        opts.eos_id = opts.im_end_id = -1;
        for (int length : lengths) {
            std::vector<int32_t>& prompt = prompts.emplace_back();
            for (int i = 0; i < length; ++i) prompt.push_back(100 + 13 * i);
            for (bool graph : {true, false}) {
                for (int tokens : {1, 12}) {
                    opts.use_hip_graph = graph;
                    opts.max_new_tokens = tokens;
                    count(engine.generate_with_stats(prompt, opts).tokens);
                }
            }
        }
        opts.use_hip_graph = true;
        opts.use_speculative_decode = false;
        std::vector<std::shared_ptr<GenerationJob>> jobs;
        for (int i = 0; i < 3; ++i) {
            jobs.push_back(std::make_shared<GenerationJob>(prompts[i], opts, [&streamed, i](int32_t t) { streamed[i].push_back(t); }));
        }
        size_t next = 0;
        engine.generate_continuous([&](size_t) { return next < jobs.size() ? jobs[next++] : std::shared_ptr<GenerationJob>{}; });
        for (const auto& tokens : streamed) count(tokens);
        return std::pair{all, none};
    };
    constexpr int kPaths = 15;
    bool ok = run(std::vector<LayerEdits>(kLayers)).second == kPaths;
    std::printf("[LORA_ENGINE] no layer edit in %d paths %s\n", kPaths, ok ? "PASS" : "FAIL");
    // The last layer adds its own MoE output, and the others leave it to the next layer. The n-gram layer takes none from
    // the layer before it, so an edit of its own output would be lost if the next layer read the wrong one.
    for (int layer : {cfg.ple_layer_id, kLayers - 2, kLayers - 1}) {
        for (bool moe : {false, true}) {
            std::vector<LayerEdits> edits(kLayers);
            (moe ? edits[layer].moe : edits[layer].attn) = edit;
            const int all = run(edits).first;
            std::printf("[LORA_ENGINE] edit of the %s output of layer %d in %d of %d paths %s\n", moe ? "MoE" : "attention", layer, all, kPaths,
                        all == kPaths ? "PASS" : "FAIL");
            ok &= all == kPaths;
        }
    }
    return ok;
}

// A wrong --lora must fail before the engine opens the Tier-2 cache, which wipes the checkpoints of other adapters.
bool test_bad_adapter_keeps_disk_cache() {
    const std::string dir = "build/test_lora_disk_cache";
    std::filesystem::remove_all(dir);
    Qwen4ModelConfig cfg;
    cfg.max_seq_len = 2048;
    cfg.num_layers = 8;
    cfg.prefix_cache.enabled = true;
    cfg.prefix_cache.max_snapshots = 4;
    cfg.prefix_cache.disk_cache_dir = dir;
    cfg.prefix_cache.min_disk_prefix_tokens = 256;
    cfg.prefix_cache.disk_tier_hysteresis_tokens = 128;
    {
        std::vector<int32_t> prompt;
        for (int i = 0; i < 600; ++i) prompt.push_back(100 + 13 * i);
        GenerateOptions opts;
        opts.max_new_tokens = 4;
        opts.eos_id = opts.im_end_id = -1;
        Qwen4DecodeEngine engine;
        engine.init_synthetic_40layer(cfg, nullptr);
        (void)engine.generate_with_stats(prompt, opts);
        engine.wait_prefix_disk_idle();
    }
    bool refused = true;
    for (const char* path : {"build/no_such_adapter", "build/no_such_adapter.gguf"}) {
        Qwen4ModelConfig bad = cfg;
        bad.lora_path = path;
        Qwen4DecodeEngine engine;
        try {
            engine.init_synthetic_40layer(bad, nullptr);
            refused = false;
        } catch (const std::runtime_error&) {
        }
    }
    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(cfg, nullptr);
    const bool ok = refused && engine.prefix_cache_stats().disk_snapshots_active >= 1;
    std::printf("[LORA_ENGINE] a wrong adapter keeps the Tier-2 cache %s\n", ok ? "PASS" : "FAIL");

    // Edits of a wrong size are refused before anything is uploaded.
    bool checked = true;
    const std::vector<float> row(cfg.hidden_size);
    for (const OutputEdit& edit : {OutputEdit{-1, row, row}, OutputEdit{5, row, row}, OutputEdit{1, row, {}}, OutputEdit{2, row, row}}) {
        std::vector<LayerEdits> edits(cfg.num_layers);
        edits[3].moe = edit;
        try {
            (void)engine.set_layer_edits(edits);
            checked = false;
        } catch (const std::invalid_argument&) {
        }
    }
    std::printf("[LORA_ENGINE] set_layer_edits refuses wrong sizes %s\n", checked ? "PASS" : "FAIL");
    std::filesystem::remove_all(dir);
    return ok && checked;
}

}  // namespace

int main() {
    bool ok = test_loader();
    ok &= test_output_edits();
    ok &= test_kernels();
    ok &= test_edit_kernel();
    ok &= test_fused_edit();
    ok &= test_engine();
    ok &= test_engine_layer_edits();
    ok &= test_bad_adapter_keeps_disk_cache();
    std::filesystem::remove_all(kDir);
    std::printf("LORA SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
