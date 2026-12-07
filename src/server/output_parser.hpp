#pragma once

#include "server/json_utils.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
    JsonValue arguments_obj;
};

struct ParserConfig {
    bool expect_thinking_prefix = false;
    std::vector<std::string> stop_seqs;
    std::vector<ToolDefinition> tools;
    std::string call_id_prefix = "call_qwen4_";
};

struct OutputCallbacks {
    std::function<void(std::string_view)> on_reasoning_delta;
    std::function<void(std::string_view)> on_text_delta;
    std::function<void(const ParsedToolCall&)> on_tool_call;
};

struct ParsedOutput {
    std::string reasoning;
    std::string text;
    std::vector<ParsedToolCall> tool_calls;
    bool stopped = false;
    std::string matched_stop_sequence;
};

// Streaming & batch parser for Qwen4 assistant output.
// Handles:
//   - <think>...</think> reasoning blocks (including prefilled <think> prefix mode)
//   - Stripping up to 2 leading '\n' characters immediately following </think>
//   - Qwen4 XML tool calls (<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>)
//   - JSON fallback inside <tool_call>...</tool_call>
//   - Schema-guided parameter type coercion (boolean / integer / number / object / array / null / string)
//   - Multiple tool calls per response
//   - Exact holdback buffering so partial <think>, </think>, <tool_call>, </tool_call>, or stop_seqs
//     prefixes never leak across arbitrary token / byte boundaries.
class Qwen4OutputParser {
public:
    explicit Qwen4OutputParser(ParserConfig cfg = {});

    // Feed a streaming text chunk.
    // Returns false if a configured stop sequence matched (truncating cleanly before it and
    // recording matched_stop_sequence()); returns true otherwise.
    bool feed(std::string_view chunk, OutputCallbacks& callbacks);

    // Flush any remaining buffered output at end-of-stream.
    void finish(OutputCallbacks& callbacks);

    // Convenience batch parser.
    static ParsedOutput parse_batch(std::string_view full_text, const ParserConfig& cfg = {});

    void reset();

    bool stopped() const noexcept { return stopped_; }
    const std::string& matched_stop_sequence() const noexcept { return matched_stop_sequence_; }
    const std::string& accumulated_reasoning() const noexcept { return acc_reasoning_; }
    const std::string& accumulated_text() const noexcept { return acc_text_; }
    const std::vector<ParsedToolCall>& tool_calls() const noexcept { return acc_tool_calls_; }

private:
    enum class State {
        InContent,
        InThinking,
        PostThinkSkipNewlines,
        InToolCall,
    };

    struct ParamSchema {
        std::vector<std::string> allowed_types;
    };

    void index_tool_schemas();
    void drain(bool finishing, OutputCallbacks& callbacks);
    void emit_reasoning(std::string_view sv, OutputCallbacks& callbacks);
    void emit_text(std::string_view sv, OutputCallbacks& callbacks);
    void emit_parsed_tool_call(ParsedToolCall tc, OutputCallbacks& callbacks);
    bool try_parse_and_emit_tool_call(std::string_view body, OutputCallbacks& callbacks);
    JsonValue coerce_parameter(std::string_view tool_name,
                               std::string_view param_name,
                               std::string_view raw_value) const;
    size_t compute_stop_holdback() const noexcept;

    ParserConfig cfg_;
    State state_ = State::InContent;
    bool finished_ = false;
    bool stopped_ = false;
    int newlines_to_skip_ = 0;
    size_t call_counter_ = 0;

    std::string buf_;
    std::string tool_call_buf_;
    std::string matched_stop_sequence_;

    std::string acc_reasoning_;
    std::string acc_text_;
    std::vector<ParsedToolCall> acc_tool_calls_;

    // tool_name -> (param_name -> ParamSchema)
    std::unordered_map<std::string, std::unordered_map<std::string, ParamSchema>> tool_schemas_;
};

}  // namespace qwen4
