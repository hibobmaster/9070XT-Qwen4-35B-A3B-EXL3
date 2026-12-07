#include "server/output_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace qwen4 {

namespace {

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string_view strip_one_leading_nl(std::string_view sv) noexcept {
    if (sv.size() >= 2 && sv[0] == '\r' && sv[1] == '\n') {
        sv.remove_prefix(2);
    } else if (!sv.empty() && sv[0] == '\n') {
        sv.remove_prefix(1);
    }
    return sv;
}

std::string_view strip_one_trailing_nl(std::string_view sv) noexcept {
    if (sv.size() >= 2 && sv[sv.size() - 2] == '\r' && sv[sv.size() - 1] == '\n') {
        sv.remove_suffix(2);
    } else if (!sv.empty() && sv.back() == '\n') {
        sv.remove_suffix(1);
    }
    return sv;
}

size_t suffix_prefix_overlap(std::string_view text, std::string_view pat) noexcept {
    if (text.empty() || pat.size() <= 1) return 0;
    const size_t max_k = std::min(text.size(), pat.size() - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (text.compare(text.size() - k, k, pat.data(), k) == 0) {
            return k;
        }
    }
    return 0;
}

void add_unique_type(std::vector<std::string>& out, std::string_view t) {
    for (const auto& existing : out) {
        if (existing == t) return;
    }
    out.emplace_back(t);
}

void collect_schema_types(const JsonValue& schema, std::vector<std::string>& out) {
    if (!schema.is_object()) return;
    if (const JsonValue* tp = schema.find("type")) {
        if (tp->is_string()) {
            add_unique_type(out, tp->as_string());
        } else if (tp->is_array()) {
            for (const auto& elem : tp->as_array()) {
                if (elem.is_string()) add_unique_type(out, elem.as_string());
            }
        }
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        if (const JsonValue* arr = schema.find(union_key); arr && arr->is_array()) {
            for (const auto& sub : arr->as_array()) {
                collect_schema_types(sub, out);
            }
        }
    }
}

bool equals_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

}  // namespace

Qwen4OutputParser::Qwen4OutputParser(ParserConfig cfg) : cfg_(std::move(cfg)) {
    std::vector<std::string> clean_stops;
    clean_stops.reserve(cfg_.stop_seqs.size());
    for (auto& s : cfg_.stop_seqs) {
        if (!s.empty()) clean_stops.push_back(std::move(s));
    }
    cfg_.stop_seqs = std::move(clean_stops);
    if (cfg_.call_id_prefix.empty()) {
        cfg_.call_id_prefix = "call_qwen4_";
    }
    index_tool_schemas();
    reset();
}

void Qwen4OutputParser::reset() {
    state_ = cfg_.expect_thinking_prefix ? State::InThinking : State::InContent;
    finished_ = false;
    stopped_ = false;
    newlines_to_skip_ = 0;
    call_counter_ = 0;
    buf_.clear();
    tool_call_buf_.clear();
    matched_stop_sequence_.clear();
    acc_reasoning_.clear();
    acc_text_.clear();
    acc_tool_calls_.clear();
}

void Qwen4OutputParser::index_tool_schemas() {
    tool_schemas_.clear();
    for (const auto& tool : cfg_.tools) {
        std::string tname = tool.name;
        JsonValue params_obj;
        bool has_params = false;

        if (!tool.parameters_json.empty()) {
            JsonValue parsed;
            if (parse_json(tool.parameters_json, parsed) && parsed.is_object()) {
                params_obj = std::move(parsed);
                has_params = true;
            }
        }
        if ((!has_params || tname.empty()) && !tool.raw_openai_json.empty()) {
            JsonValue raw;
            if (parse_json(tool.raw_openai_json, raw) && raw.is_object()) {
                const JsonValue* fn = raw.find("function");
                const JsonValue& fn_obj = (fn && fn->is_object()) ? *fn : raw;
                if (tname.empty()) {
                    tname = get_string(fn_obj, "name");
                }
                if (!has_params) {
                    if (const JsonValue* p = fn_obj.find("parameters"); p && p->is_object()) {
                        params_obj = *p;
                        has_params = true;
                    }
                }
            }
        }
        if (tname.empty() || !has_params) continue;

        const JsonValue* props = params_obj.find("properties");
        if (!props || !props->is_object()) continue;

        auto& param_map = tool_schemas_[tname];
        for (const auto& [pname, pschema] : props->as_object()) {
            ParamSchema ps;
            collect_schema_types(pschema, ps.allowed_types);
            if (!ps.allowed_types.empty()) {
                param_map[pname] = std::move(ps);
            }
        }
    }
}

size_t Qwen4OutputParser::compute_stop_holdback() const noexcept {
    size_t hold = 0;
    for (const auto& st : cfg_.stop_seqs) {
        hold = std::max(hold, suffix_prefix_overlap(buf_, st));
    }
    return hold;
}

void Qwen4OutputParser::emit_reasoning(std::string_view sv, OutputCallbacks& callbacks) {
    if (sv.empty()) return;
    acc_reasoning_.append(sv);
    if (callbacks.on_reasoning_delta) {
        callbacks.on_reasoning_delta(sv);
    }
}

void Qwen4OutputParser::emit_text(std::string_view sv, OutputCallbacks& callbacks) {
    if (sv.empty()) return;
    acc_text_.append(sv);
    if (callbacks.on_text_delta) {
        callbacks.on_text_delta(sv);
    }
}

void Qwen4OutputParser::emit_parsed_tool_call(ParsedToolCall tc, OutputCallbacks& callbacks) {
    if (tc.id.empty()) {
        tc.id = cfg_.call_id_prefix + std::to_string(++call_counter_);
    }
    if (!tc.arguments_obj.is_object()) {
        tc.arguments_obj = JsonValue::make_object();
    }
    if (tc.arguments_json.empty()) {
        tc.arguments_json = dump_json(tc.arguments_obj);
    }
    acc_tool_calls_.push_back(std::move(tc));
    if (callbacks.on_tool_call) {
        callbacks.on_tool_call(acc_tool_calls_.back());
    }
}

JsonValue Qwen4OutputParser::coerce_parameter(std::string_view tool_name,
                                              std::string_view param_name,
                                              std::string_view raw_value) const {
    auto tit = tool_schemas_.find(std::string(tool_name));
    if (tit == tool_schemas_.end()) {
        return JsonValue(raw_value);
    }
    auto pit = tit->second.find(std::string(param_name));
    if (pit == tit->second.end() || pit->second.allowed_types.empty()) {
        return JsonValue(raw_value);
    }

    const auto& types = pit->second.allowed_types;
    auto has_type = [&](std::string_view t) {
        return std::find(types.begin(), types.end(), t) != types.end();
    };

    const std::string_view trimmed = trim_sv(raw_value);

    if (has_type("null") && trimmed == "null") {
        return JsonValue(nullptr);
    }

    // Pure string schema: preserve raw_value verbatim without whitespace trimming or coercion
    bool has_non_string = false;
    for (const auto& t : types) {
        if (t != "string" && t != "null") {
            has_non_string = true;
            break;
        }
    }
    if (!has_non_string && has_type("string")) {
        return JsonValue(raw_value);
    }

    if (has_type("boolean")) {
        if (equals_ci(trimmed, "true")) return JsonValue(true);
        if (equals_ci(trimmed, "false")) return JsonValue(false);
    }

    if (has_type("integer")) {
        JsonValue parsed;
        if (parse_json(trimmed, parsed)) {
            if (parsed.is_int()) return parsed;
            if (parsed.is_double()) {
                double d = parsed.as_double();
                if (std::isfinite(d) && std::trunc(d) == d &&
                    d >= -9007199254740992.0 && d <= 9007199254740992.0) {
                    return JsonValue(static_cast<int64_t>(d));
                }
            }
        }
    }

    if (has_type("number")) {
        JsonValue parsed;
        if (parse_json(trimmed, parsed) && parsed.is_number()) {
            return parsed;
        }
    }

    if (has_type("object")) {
        JsonValue parsed;
        if (parse_json(trimmed, parsed) && parsed.is_object()) {
            return parsed;
        }
    }

    if (has_type("array")) {
        JsonValue parsed;
        if (parse_json(trimmed, parsed) && parsed.is_array()) {
            return parsed;
        }
    }

    if (has_type("string") && trimmed.size() >= 2 &&
        trimmed.front() == '"' && trimmed.back() == '"') {
        JsonValue parsed;
        if (parse_json(trimmed, parsed) && parsed.is_string()) {
            return parsed;
        }
    }

    return JsonValue(raw_value);
}

bool Qwen4OutputParser::try_parse_and_emit_tool_call(std::string_view body,
                                                     OutputCallbacks& callbacks) {
    // 1. Check Qwen4 XML format: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
    const size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string_view::npos) {
        const size_t name_start = fn_pos + 10;
        const size_t name_end = body.find('>', name_start);
        if (name_end == std::string_view::npos) {
            return false;
        }
        const std::string_view fn_name = trim_sv(body.substr(name_start, name_end - name_start));
        if (fn_name.empty()) return false;

        size_t fn_close = body.find("</function>", name_end + 1);
        const size_t search_end = (fn_close == std::string_view::npos) ? body.size() : fn_close;
        std::string_view fn_body = body.substr(name_end + 1, search_end - (name_end + 1));

        JsonValue args_obj = JsonValue::make_object();
        size_t cursor = 0;
        while (cursor < fn_body.size()) {
            const size_t p_pos = fn_body.find("<parameter=", cursor);
            if (p_pos == std::string_view::npos) break;
            const size_t p_name_start = p_pos + 11;
            const size_t p_name_end = fn_body.find('>', p_name_start);
            if (p_name_end == std::string_view::npos) break;

            const std::string_view p_name = trim_sv(fn_body.substr(p_name_start, p_name_end - p_name_start));
            size_t val_start = p_name_end + 1;
            const size_t p_close = fn_body.find("</parameter>", val_start);
            if (p_close == std::string_view::npos) {
                // Unterminated parameter tag (e.g. truncated stream) -> do not fabricate broken call
                return false;
            }
            std::string_view raw_val = fn_body.substr(val_start, p_close - val_start);
            raw_val = strip_one_leading_nl(raw_val);
            raw_val = strip_one_trailing_nl(raw_val);

            args_obj.set(std::string(p_name), coerce_parameter(fn_name, p_name, raw_val));
            cursor = p_close + 12;
        }

        // If stream ended without </function> and had zero complete parameters, verify it's closed
        if (fn_close == std::string_view::npos && args_obj.empty()) {
            return false;
        }

        ParsedToolCall tc;
        tc.id = cfg_.call_id_prefix + std::to_string(++call_counter_);
        tc.name = std::string(fn_name);
        tc.arguments_json = dump_json(args_obj);
        tc.arguments_obj = std::move(args_obj);
        emit_parsed_tool_call(std::move(tc), callbacks);
        return true;
    }

    // 2. JSON fallback inside <tool_call>...</tool_call>:
    //    {"name": "...", "arguments": {...}} or {"function": {"name": "...", "arguments": ...}}
    std::string_view trimmed = trim_sv(body);
    if (trimmed.empty()) return false;

    JsonValue parsed;
    if (!parse_json(trimmed, parsed)) {
        return false;
    }

    auto emit_from_json_obj = [&](const JsonValue& item) -> bool {
        if (!item.is_object()) return false;
        const JsonValue* fn_ptr = item.find("function");
        const JsonValue& target = (fn_ptr && fn_ptr->is_object()) ? *fn_ptr : item;
        std::string name = get_string(target, "name");
        if (name.empty()) return false;

        std::string explicit_id = get_string(item, "id");
        JsonValue args_obj = JsonValue::make_object();

        if (const JsonValue* args_val = target.find("arguments")) {
            if (args_val->is_object()) {
                for (const auto& [k, v] : args_val->as_object()) {
                    if (v.is_string()) {
                        args_obj.set(k, coerce_parameter(name, k, v.as_string()));
                    } else {
                        args_obj.set(k, v);
                    }
                }
            } else if (args_val->is_string()) {
                JsonValue parsed_args;
                if (parse_json(args_val->as_string(), parsed_args) && parsed_args.is_object()) {
                    for (const auto& [k, v] : parsed_args.as_object()) {
                        if (v.is_string()) {
                            args_obj.set(k, coerce_parameter(name, k, v.as_string()));
                        } else {
                            args_obj.set(k, v);
                        }
                    }
                }
            }
        }

        ParsedToolCall tc;
        tc.id = explicit_id;
        tc.name = std::move(name);
        tc.arguments_json = dump_json(args_obj);
        tc.arguments_obj = std::move(args_obj);
        emit_parsed_tool_call(std::move(tc), callbacks);
        return true;
    };

    if (parsed.is_object()) {
        return emit_from_json_obj(parsed);
    }
    if (parsed.is_array()) {
        bool any = false;
        for (const auto& elem : parsed.as_array()) {
            any |= emit_from_json_obj(elem);
        }
        return any;
    }
    return false;
}

void Qwen4OutputParser::drain(bool finishing, OutputCallbacks& callbacks) {
    const size_t hold_stop = finishing ? 0 : compute_stop_holdback();
    const size_t safe_end = (buf_.size() > hold_stop) ? (buf_.size() - hold_stop) : 0;

    size_t pos = 0;
    while (pos < safe_end || (finishing && state_ == State::InToolCall && !tool_call_buf_.empty())) {
        if (state_ == State::InThinking) {
            std::string_view sv(buf_.data() + pos, safe_end - pos);
            size_t close_rel = sv.find("</think>");
            if (close_rel != std::string_view::npos) {
                if (close_rel > 0) {
                    emit_reasoning(sv.substr(0, close_rel), callbacks);
                }
                pos += close_rel + 8;
                state_ = State::PostThinkSkipNewlines;
                newlines_to_skip_ = 2;
                continue;
            }
            const size_t tag_hold = finishing ? 0 : suffix_prefix_overlap(sv, "</think>");
            const size_t emit_len = sv.size() - tag_hold;
            if (emit_len > 0) {
                emit_reasoning(sv.substr(0, emit_len), callbacks);
                pos += emit_len;
            }
            break;
        }

        if (state_ == State::PostThinkSkipNewlines) {
            while (pos < safe_end && newlines_to_skip_ > 0 && buf_[pos] == '\n') {
                ++pos;
                --newlines_to_skip_;
            }
            if (newlines_to_skip_ == 0 || (pos < safe_end && buf_[pos] != '\n') || finishing) {
                state_ = State::InContent;
                newlines_to_skip_ = 0;
                continue;
            }
            break;
        }

        if (state_ == State::InContent) {
            std::string_view sv(buf_.data() + pos, safe_end - pos);
            size_t think_rel = sv.find("<think>");
            size_t tc_rel = sv.find("<tool_call>");

            if (think_rel != std::string_view::npos &&
                (tc_rel == std::string_view::npos || think_rel < tc_rel)) {
                if (think_rel > 0) {
                    emit_text(sv.substr(0, think_rel), callbacks);
                }
                pos += think_rel + 7;
                state_ = State::InThinking;
                continue;
            }
            if (tc_rel != std::string_view::npos) {
                if (tc_rel > 0) {
                    emit_text(sv.substr(0, tc_rel), callbacks);
                }
                pos += tc_rel + 11;
                tool_call_buf_.clear();
                state_ = State::InToolCall;
                continue;
            }

            size_t tag_hold = 0;
            if (!finishing) {
                tag_hold = std::max(suffix_prefix_overlap(sv, "<think>"),
                                    suffix_prefix_overlap(sv, "<tool_call>"));
            }
            const size_t emit_len = sv.size() - tag_hold;
            if (emit_len > 0) {
                emit_text(sv.substr(0, emit_len), callbacks);
                pos += emit_len;
            }
            break;
        }

        if (state_ == State::InToolCall) {
            std::string_view sv(buf_.data() + pos, safe_end - pos);
            size_t close_rel = sv.find("</tool_call>");
            if (close_rel != std::string_view::npos) {
                tool_call_buf_.append(sv.substr(0, close_rel));
                pos += close_rel + 12;
                if (!try_parse_and_emit_tool_call(tool_call_buf_, callbacks)) {
                    emit_text("<tool_call>" + tool_call_buf_ + "</tool_call>", callbacks);
                }
                tool_call_buf_.clear();
                state_ = State::InContent;
                continue;
            }

            const size_t tag_hold = finishing ? 0 : suffix_prefix_overlap(sv, "</tool_call>");
            const size_t take_len = sv.size() - tag_hold;
            if (take_len > 0) {
                tool_call_buf_.append(sv.substr(0, take_len));
                pos += take_len;
            }
            if (finishing && !tool_call_buf_.empty()) {
                if (!try_parse_and_emit_tool_call(tool_call_buf_, callbacks)) {
                    emit_text("<tool_call>" + tool_call_buf_, callbacks);
                }
                tool_call_buf_.clear();
                state_ = State::InContent;
            }
            break;
        }
    }

    if (pos > 0) {
        buf_.erase(0, pos);
    }
}

bool Qwen4OutputParser::feed(std::string_view chunk, OutputCallbacks& callbacks) {
    if (stopped_ || finished_) return false;
    if (chunk.empty()) return true;

    buf_.append(chunk);

    // Check for earliest matching stop sequence in buf_
    if (!cfg_.stop_seqs.empty()) {
        size_t earliest_pos = std::string::npos;
        const std::string* matched = nullptr;
        for (const auto& st : cfg_.stop_seqs) {
            size_t p = buf_.find(st);
            if (p != std::string::npos) {
                if (earliest_pos == std::string::npos || p < earliest_pos ||
                    (p == earliest_pos && st.size() > matched->size())) {
                    earliest_pos = p;
                    matched = &st;
                }
            }
        }
        if (earliest_pos != std::string::npos && matched != nullptr) {
            stopped_ = true;
            finished_ = true;
            matched_stop_sequence_ = *matched;
            buf_.resize(earliest_pos);
            drain(/*finishing=*/true, callbacks);
            return false;
        }
    }

    drain(/*finishing=*/false, callbacks);
    return true;
}

void Qwen4OutputParser::finish(OutputCallbacks& callbacks) {
    if (finished_) return;
    finished_ = true;
    drain(/*finishing=*/true, callbacks);
}

ParsedOutput Qwen4OutputParser::parse_batch(std::string_view full_text, const ParserConfig& cfg) {
    Qwen4OutputParser parser(cfg);
    OutputCallbacks cbs;
    if (parser.feed(full_text, cbs)) {
        parser.finish(cbs);
    }
    ParsedOutput out;
    out.reasoning = parser.accumulated_reasoning();
    out.text = parser.accumulated_text();
    out.tool_calls = parser.tool_calls();
    out.stopped = parser.stopped();
    out.matched_stop_sequence = parser.matched_stop_sequence();
    return out;
}

}  // namespace qwen4
