#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ToolCallRecord {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ContentPart {
    enum class Type { Text, Image };
    Type type = Type::Text;
    std::string text;
    size_t image_index = 0;
    size_t num_visual_tokens = 0;
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json;
    std::string raw_openai_json;
};

struct ImageSpan {
    size_t image_index = 0;
    size_t start_token_pos = 0;
    size_t num_tokens = 0;
};

struct EncodedPrompt {
    std::vector<int32_t> token_ids;
    std::vector<size_t> boundaries;
    std::vector<ImageSpan> image_spans;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;  // Optional reasoning_content / reasoning for Qwen4 <think>...</think>
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCallRecord> tool_calls;
    std::vector<ContentPart> parts;

    ChatMessage() = default;
    ChatMessage(std::string r, std::string c, std::string reas = {})
        : role(std::move(r)), content(std::move(c)), reasoning(std::move(reas)) {}
};

// Normalize thinking level / reasoning_effort / enable_thinking to one of:
//   "" (unspecified legacy ChatML), "off", "low", "high", "xhigh".
std::string normalize_thinking_effort(const std::string& raw_effort,
                                      int enable_thinking_tri = -1);

struct TokenizerCacheStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    size_t entries = 0;

    double hit_rate() const {
        return lookups ? (100.0 * static_cast<double>(hits) / static_cast<double>(lookups)) : 0.0;
    }
};

// Native C++20 Byte-Level BPE Tokenizer for Qwen4 (parses Hugging Face tokenizer.json).
// Supports:
//   - Special / added tokens (<|im_start|>, <|im_end|>, <|endoftext|>, etc.)
//   - Lossless GPT-2 / Qwen byte-to-unicode mapping (UTF-8, CJK, code, emojis)
//   - Both string ("a b") and 2-element array (["a", "b"]) merge formats
//   - Bounded thread-safe BPE piece cache (5x-15x faster tokenization on external API prompts)
//   - Multi-turn ChatML formatting with exact semantic message boundary tracking for prefix caching
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    // Load from Hugging Face tokenizer.json
    void load(const std::string& tokenizer_json_path);

    // Encode UTF-8 text (including special tokens) into token IDs
    std::vector<int32_t> encode(const std::string& text) const;

    // Encode UTF-8 text treating special token strings literally (anti-injection, allow_special=false)
    std::vector<int32_t> encode_plain(std::string_view text) const;

    // Decode token IDs back into UTF-8 text
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id) const;

    // Format a standard Qwen ChatML prompt
    std::string format_chat(const std::string& system_prompt,
                            const std::string& user_message) const;

    // Format multi-turn OpenAI ChatML messages
    std::string format_messages(const std::vector<ChatMessage>& messages,
                                bool add_generation_prompt = true) const;

    // Encode multi-turn ChatML messages and optionally emit exact token boundary positions
    // (after system prompt and after each message) for optimal prefix-cache checkpointing.
    std::vector<int32_t> encode_chat_messages(
        const std::vector<ChatMessage>& messages,
        std::vector<size_t>* out_boundary_positions = nullptr,
        bool add_generation_prompt = true) const;

    // Prefix-cache-preserving Qwen4 multi-turn formatter & encoder:
    //   - Keeps the root system prompt and all prior turns 100% invariant to thinking-level changes!
    //   - Places the active turn's reasoning-effort directive & <think> / <think></think> prefix
    //     solely at the active turn tail so changing thinking level mid-conversation never invalidates
    //     any prior KV pages or Gated DeltaNet recurrent states.
    std::string format_qwen4_messages(
        const std::vector<ChatMessage>& messages,
        const std::string& thinking_effort,
        bool add_generation_prompt = true) const;

    std::vector<int32_t> encode_qwen4_messages(
        const std::vector<ChatMessage>& messages,
        const std::string& thinking_effort,
        std::vector<size_t>* out_boundary_positions = nullptr,
        bool add_generation_prompt = true) const;

    // Full Qwen4 chat-template prompt formatter & encoder supporting tools, developer role,
    // mid-conversation system/user messages, XML tool calls, tool-result reordering, multimodal
    // image pad spans, preserve_thinking, and effort-invariant prefix caching.
    std::string format_qwen4_prompt(
        const std::vector<ChatMessage>& messages,
        const std::vector<ToolDefinition>& tools = {},
        const std::string& thinking_effort = "high",
        bool add_generation_prompt = true,
        bool preserve_thinking = true) const;

    EncodedPrompt encode_qwen4_prompt(
        const std::vector<ChatMessage>& messages,
        const std::vector<ToolDefinition>& tools = {},
        const std::string& thinking_effort = "high",
        bool add_generation_prompt = true,
        bool preserve_thinking = true) const;

    TokenizerCacheStats cache_stats() const;
    void clear_cache() const;

    int32_t eos_token_id() const { return eos_id_; }
    int32_t im_start_token_id() const { return im_start_id_; }
    int32_t im_end_token_id() const { return im_end_id_; }
    int32_t think_start_token_id() const { return think_start_id_; }
    int32_t think_end_token_id() const { return think_end_id_; }
    int32_t vision_start_token_id() const { return vision_start_id_; }
    int32_t vision_end_token_id() const { return vision_end_id_; }
    int32_t image_pad_token_id() const { return image_pad_id_; }
    int32_t video_pad_token_id() const { return video_pad_id_; }
    int32_t tool_call_start_token_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_token_id() const { return tool_call_end_id_; }
    int32_t newline_token_id() const { return newline_id_; }
    size_t vocab_size() const { return id_to_token_.size(); }
    bool is_loaded() const { return !id_to_token_.empty(); }

private:
    static constexpr size_t kPieceCacheMaxEntries = 65536;
    static constexpr size_t kChunkCacheMaxEntries = 4096;

    void init_byte_tables();
    void encode_bpe_piece(const std::string& piece, std::vector<int32_t>& out) const;
    std::vector<int32_t> encode_cached_chunk(const std::string& chunk) const;
    std::vector<int32_t> encode_cached_plain(std::string_view chunk) const;

    // Vocab & merges
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;  // key = "tokA\x1f tokB"

    // Bounded thread-safe BPE piece & message-chunk caches
    mutable std::mutex cache_mu_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> piece_cache_;
    mutable std::deque<std::string> piece_cache_fifo_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> chunk_cache_;
    mutable std::deque<std::string> chunk_cache_fifo_;
    mutable std::atomic<uint64_t> cache_lookups_{0};
    mutable std::atomic<uint64_t> cache_hits_{0};

    // Special / added tokens (longest-first matching)
    struct SpecialTok {
        std::string content;
        int32_t id = -1;
        bool is_special = false;
    };
    std::vector<SpecialTok> special_tokens_;
    std::vector<uint8_t> is_special_id_;
    std::vector<uint8_t> is_control_skip_id_;

    // GPT-2 / Qwen byte <-> unicode UTF-8 string tables
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t eos_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    int32_t vision_start_id_ = 248053;
    int32_t vision_end_id_ = 248054;
    int32_t image_pad_id_ = 248056;
    int32_t video_pad_id_ = 248057;
    int32_t tool_call_start_id_ = 248058;
    int32_t tool_call_end_id_ = 248059;
    int32_t think_start_id_ = 248068;
    int32_t think_end_id_ = 248069;
    int32_t newline_id_ = 198;
};

}  // namespace qwen4
