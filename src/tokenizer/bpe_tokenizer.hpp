#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// Native C++20 Byte-Level BPE Tokenizer for Qwen4 (parses Hugging Face tokenizer.json).
// Supports:
//   - Special / added tokens (<|im_start|>, <|im_end|>, <|endoftext|>, etc.)
//   - Lossless GPT-2 / Qwen byte-to-unicode mapping (UTF-8, CJK, code, emojis)
//   - Both string ("a b") and 2-element array (["a", "b"]) merge formats
//   - ChatML formatting for Qwen4 /v1/chat/completions
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    // Load from Hugging Face tokenizer.json
    void load(const std::string& tokenizer_json_path);

    // Encode UTF-8 text (including special tokens) into token IDs
    std::vector<int32_t> encode(const std::string& text) const;

    // Decode token IDs back into UTF-8 text
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id) const;

    // Format a standard Qwen ChatML prompt
    std::string format_chat(const std::string& system_prompt,
                            const std::string& user_message) const;

    int32_t eos_token_id() const { return eos_id_; }
    int32_t im_end_token_id() const { return im_end_id_; }
    size_t vocab_size() const { return id_to_token_.size(); }
    bool is_loaded() const { return !id_to_token_.empty(); }

private:
    void init_byte_tables();
    void encode_bpe_piece(const std::string& piece, std::vector<int32_t>& out) const;

    // Vocab & merges
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;  // key = "tokA\x1f tokB"

    // Special / added tokens (longest-first matching)
    struct SpecialTok {
        std::string content;
        int32_t id = -1;
        bool is_special = false;
    };
    std::vector<SpecialTok> special_tokens_;
    std::vector<uint8_t> is_special_id_;

    // GPT-2 / Qwen byte <-> unicode UTF-8 string tables
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t eos_id_ = 248044;
    int32_t im_end_id_ = 248046;
};

}  // namespace qwen4
