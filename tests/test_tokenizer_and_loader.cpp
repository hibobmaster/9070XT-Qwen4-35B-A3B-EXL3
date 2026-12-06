#include "core/hip_utils.hpp"
#include "model/qwen4_model.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace qwen4;

int main(int argc, char** argv) {
    std::string tok_path = "build/tokenizer.json";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--tokenizer") tok_path = argv[i + 1];
    }

    auto t0 = std::chrono::steady_clock::now();
    BpeTokenizer tok;
    tok.load(tok_path);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[TOKENIZER] Loaded %zu vocab tokens in %.1f ms (eos=%d, im_end=%d)\n",
                tok.vocab_size(), load_ms, tok.eos_token_id(), tok.im_end_token_id());

    // Round-trip tests: English, code, CJK, emojis, and ChatML special tokens
    const std::vector<std::string> tests = {
        "Hello, AMD Radeon RX 9070 XT (gfx1201)!",
        "int main() { return 0; }\n// Qwen4-35B-A3B EXL3 2.67 bpw",
        "你好，世界！这是一个测试。🚀",
        tok.format_chat("You are a helpful assistant.", "Explain RDNA 4 Wave32 in one sentence.")
    };

    bool all_ok = true;
    for (size_t i = 0; i < tests.size(); ++i) {
        auto ids = tok.encode(tests[i]);
        std::string decoded = tok.decode(ids, /*skip_special_tokens=*/false);
        bool ok = (decoded == tests[i]);
        std::printf("[BPE_ROUNDTRIP %zu] %zu bytes -> %zu tokens -> exact=%s\n",
                    i, tests[i].size(), ids.size(), ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("  expected: [%s]\n  decoded:  [%s]\n", tests[i].c_str(), decoded.c_str());
            all_ok = false;
        }
    }

    // End-to-end generate() pipeline test with real Qwen4 ChatML prompt IDs
    auto prompt_ids = tok.encode(tests.back());
    Qwen4ModelConfig cfg;
    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(cfg, nullptr);

    auto gen_ids = engine.generate(prompt_ids, 8, tok.eos_token_id(), tok.im_end_token_id(), false);
    std::printf("[GENERATE_E2E] prompt=%zu tok -> generated=%zu tok %s\n",
                prompt_ids.size(), gen_ids.size(),
                gen_ids.size() == 8 ? "PASS" : "FAIL");
    all_ok &= (gen_ids.size() == 8);

    std::printf("TOKENIZER + LOADER SUITE: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
