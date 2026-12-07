#include "server/json_utils.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace qwen4 {

namespace {

const std::string& empty_string_singleton() {
    static const std::string s;
    return s;
}

const JsonValue::Array& empty_array_singleton() {
    static const JsonValue::Array a;
    return a;
}

const JsonValue::Object& empty_object_singleton() {
    static const JsonValue::Object o;
    return o;
}

void append_cp_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

class StrictJsonParser {
public:
    static constexpr int kMaxDepth = 512;

    explicit StrictJsonParser(std::string_view input)
        : s_(input.data()), n_(input.size()) {}

    bool parse(JsonValue& out, std::string* err) {
        skip_ws();
        if (p_ >= n_) {
            return fail("empty JSON input", err);
        }
        if (!parse_value(out, 0, err)) {
            return false;
        }
        skip_ws();
        if (p_ < n_) {
            return fail("unexpected trailing characters after JSON value", err);
        }
        return true;
    }

private:
    bool fail(const char* msg, std::string* err) {
        if (err) {
            *err = std::string(msg) + " at byte offset " + std::to_string(p_);
        }
        return false;
    }

    static bool is_json_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    void skip_ws() noexcept {
        while (p_ < n_ && is_json_ws(s_[p_])) ++p_;
    }

    bool parse_hex4(uint32_t& code, std::string* err) {
        if (p_ + 4 > n_) {
            return fail("truncated \\u escape sequence", err);
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hex_digit(s_[p_++]);
            if (d < 0) return fail("invalid hex digit in \\u escape", err);
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        code = v;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (p_ >= n_ || s_[p_] != '"') {
            return fail("expected '\"'", err);
        }
        ++p_;
        out.clear();

        while (p_ < n_) {
            const size_t chunk_start = p_;
            while (p_ < n_) {
                unsigned char uc = static_cast<unsigned char>(s_[p_]);
                if (uc == '"' || uc == '\\') break;
                if (uc < 0x20) {
                    return fail("unescaped control character in JSON string", err);
                }
                ++p_;
            }
            if (p_ > chunk_start) {
                out.append(s_ + chunk_start, p_ - chunk_start);
            }
            if (p_ >= n_) break;

            char c = s_[p_++];
            if (c == '"') {
                return true;
            }
            // Must be '\\'
            if (p_ >= n_) {
                return fail("unterminated escape sequence in string", err);
            }
            char esc = s_[p_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp, err)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p_ + 2 <= n_ && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            size_t saved = p_;
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo, err)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                p_ = saved;
                                cp = 0xFFFDu;
                            }
                        } else {
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFDu;
                    }
                    append_cp_utf8(cp, out);
                    break;
                }
                default:
                    return fail("invalid escape sequence in JSON string", err);
            }
        }
        return fail("unterminated JSON string", err);
    }

    bool parse_number(JsonValue& out, std::string* err) {
        const size_t start = p_;
        if (s_[p_] == '-') {
            ++p_;
            if (p_ >= n_) return fail("expected digit after '-'", err);
        }

        if (s_[p_] == '0') {
            ++p_;
            if (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') {
                return fail("leading zero in JSON number", err);
            }
        } else if (s_[p_] >= '1' && s_[p_] <= '9') {
            ++p_;
            while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        } else {
            return fail("invalid JSON number", err);
        }

        bool is_float = false;
        if (p_ < n_ && s_[p_] == '.') {
            is_float = true;
            ++p_;
            if (p_ >= n_ || s_[p_] < '0' || s_[p_] > '9') {
                return fail("expected digit after decimal point", err);
            }
            while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }

        if (p_ < n_ && (s_[p_] == 'e' || s_[p_] == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < n_ && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= n_ || s_[p_] < '0' || s_[p_] > '9') {
                return fail("expected digit in number exponent", err);
            }
            while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }

        if (!is_float) {
            int64_t iv = 0;
            auto [ptr, ec] = std::from_chars(s_ + start, s_ + p_, iv);
            if (ec == std::errc{} && ptr == s_ + p_) {
                out = JsonValue(iv);
                return true;
            }
        }

        double dv = 0.0;
        auto [ptr, ec] = std::from_chars(s_ + start, s_ + p_, dv);
        if (ec == std::errc::result_out_of_range || ptr != s_ + p_ || !std::isfinite(dv)) {
            return fail("JSON number out of double range", err);
        }
        out = JsonValue(dv);
        return true;
    }

    bool parse_value(JsonValue& out, int depth, std::string* err) {
        if (depth > kMaxDepth) {
            return fail("maximum JSON nesting depth exceeded", err);
        }
        skip_ws();
        if (p_ >= n_) {
            return fail("unexpected end of JSON input", err);
        }

        const char c = s_[p_];
        if (c == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out = JsonValue(std::move(str));
            return true;
        }
        if (c == '{') {
            return parse_object(out, depth + 1, err);
        }
        if (c == '[') {
            return parse_array(out, depth + 1, err);
        }
        if (c == 't') {
            if (p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) {
                p_ += 4;
                out = JsonValue(true);
                return true;
            }
            return fail("invalid literal (expected 'true')", err);
        }
        if (c == 'f') {
            if (p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) {
                p_ += 5;
                out = JsonValue(false);
                return true;
            }
            return fail("invalid literal (expected 'false')", err);
        }
        if (c == 'n') {
            if (p_ + 4 <= n_ && std::memcmp(s_ + p_, "null", 4) == 0) {
                p_ += 4;
                out = JsonValue(nullptr);
                return true;
            }
            return fail("invalid literal (expected 'null')", err);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        return fail("unexpected token in JSON", err);
    }

    bool parse_array(JsonValue& out, int depth, std::string* err) {
        ++p_;  // consume '['
        skip_ws();
        JsonValue::Array arr;
        if (p_ < n_ && s_[p_] == ']') {
            ++p_;
            out = JsonValue(std::move(arr));
            return true;
        }

        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth, err)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (p_ >= n_) return fail("unterminated JSON array", err);
            if (s_[p_] == ',') {
                ++p_;
                skip_ws();
                if (p_ < n_ && s_[p_] == ']') {
                    return fail("trailing comma in JSON array", err);
                }
                continue;
            }
            if (s_[p_] == ']') {
                ++p_;
                out = JsonValue(std::move(arr));
                return true;
            }
            return fail("expected ',' or ']' in JSON array", err);
        }
    }

    bool parse_object(JsonValue& out, int depth, std::string* err) {
        ++p_;  // consume '{'
        skip_ws();
        JsonValue::Object obj;
        if (p_ < n_ && s_[p_] == '}') {
            ++p_;
            out = JsonValue(std::move(obj));
            return true;
        }

        std::unordered_map<std::string, size_t> large_index;
        bool using_index = false;

        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (p_ >= n_ || s_[p_] != ':') {
                return fail("expected ':' after object key", err);
            }
            ++p_;
            JsonValue val;
            if (!parse_value(val, depth, err)) return false;

            if (!using_index && obj.size() > 32) {
                using_index = true;
                large_index.reserve(obj.size() * 2);
                for (size_t idx = 0; idx < obj.size(); ++idx) {
                    large_index[obj[idx].first] = idx;
                }
            }

            if (using_index) {
                auto it = large_index.find(key);
                if (it != large_index.end()) {
                    obj[it->second].second = std::move(val);
                } else {
                    size_t idx = obj.size();
                    large_index.emplace(key, idx);
                    obj.emplace_back(std::move(key), std::move(val));
                }
            } else {
                bool updated = false;
                for (auto& kv : obj) {
                    if (kv.first == key) {
                        kv.second = std::move(val);
                        updated = true;
                        break;
                    }
                }
                if (!updated) {
                    obj.emplace_back(std::move(key), std::move(val));
                }
            }

            skip_ws();
            if (p_ >= n_) return fail("unterminated JSON object", err);
            if (s_[p_] == ',') {
                ++p_;
                skip_ws();
                if (p_ < n_ && s_[p_] == '}') {
                    return fail("trailing comma in JSON object", err);
                }
                continue;
            }
            if (s_[p_] == '}') {
                ++p_;
                out = JsonValue(std::move(obj));
                return true;
            }
            return fail("expected ',' or '}' in JSON object", err);
        }
    }

    const char* s_;
    size_t n_;
    size_t p_ = 0;
};

void append_escaped(std::string_view s, std::string& out) {
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
}

void dump_impl(const JsonValue& v, int indent, int depth, std::string& out) {
    switch (v.type()) {
        case JsonValue::Type::Null:
            out += "null";
            return;
        case JsonValue::Type::Bool:
            out += v.as_bool() ? "true" : "false";
            return;
        case JsonValue::Type::Int: {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.as_int());
            (void)ec;
            out.append(buf, static_cast<size_t>(ptr - buf));
            return;
        }
        case JsonValue::Type::Double: {
            double d = v.as_double();
            if (!std::isfinite(d)) {
                out += "null";
                return;
            }
            char buf[64];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), d);
            (void)ec;
            std::string_view sv(buf, static_cast<size_t>(ptr - buf));
            out.append(sv);
            if (sv.find('.') == std::string_view::npos &&
                sv.find('e') == std::string_view::npos &&
                sv.find('E') == std::string_view::npos) {
                out += ".0";
            }
            return;
        }
        case JsonValue::Type::String:
            out.push_back('"');
            append_escaped(v.as_string(), out);
            out.push_back('"');
            return;
        case JsonValue::Type::Array: {
            const auto& arr = v.as_array();
            if (arr.empty()) {
                out += "[]";
                return;
            }
            out.push_back('[');
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                if (indent >= 0) {
                    out.push_back('\n');
                    out.append(static_cast<size_t>((depth + 1) * indent), ' ');
                }
                dump_impl(arr[i], indent, depth + 1, out);
            }
            if (indent >= 0) {
                out.push_back('\n');
                out.append(static_cast<size_t>(depth * indent), ' ');
            }
            out.push_back(']');
            return;
        }
        case JsonValue::Type::Object: {
            const auto& obj = v.as_object();
            if (obj.empty()) {
                out += "{}";
                return;
            }
            out.push_back('{');
            for (size_t i = 0; i < obj.size(); ++i) {
                if (i > 0) out.push_back(',');
                if (indent >= 0) {
                    out.push_back('\n');
                    out.append(static_cast<size_t>((depth + 1) * indent), ' ');
                }
                out.push_back('"');
                append_escaped(obj[i].first, out);
                out += (indent >= 0) ? "\": " : "\":";
                dump_impl(obj[i].second, indent, depth + 1, out);
            }
            if (indent >= 0) {
                out.push_back('\n');
                out.append(static_cast<size_t>(depth * indent), ' ');
            }
            out.push_back('}');
            return;
        }
    }
}

}  // namespace

const std::string& JsonValue::as_string() const noexcept {
    if (const auto* p = std::get_if<std::string>(&data_)) return *p;
    return empty_string_singleton();
}

std::string JsonValue::as_string_or(std::string_view def) const {
    if (const auto* p = std::get_if<std::string>(&data_)) return *p;
    return std::string(def);
}

const JsonValue::Array& JsonValue::as_array() const noexcept {
    if (const auto* p = std::get_if<Array>(&data_)) return *p;
    return empty_array_singleton();
}

JsonValue::Array& JsonValue::as_array_mut() {
    auto* p = std::get_if<Array>(&data_);
    if (!p) throw std::logic_error("JsonValue is not an array");
    return *p;
}

const JsonValue::Object& JsonValue::as_object() const noexcept {
    if (const auto* p = std::get_if<Object>(&data_)) return *p;
    return empty_object_singleton();
}

JsonValue::Object& JsonValue::as_object_mut() {
    auto* p = std::get_if<Object>(&data_);
    if (!p) throw std::logic_error("JsonValue is not an object");
    return *p;
}

size_t JsonValue::size() const noexcept {
    if (const auto* p = std::get_if<Array>(&data_)) return p->size();
    if (const auto* p = std::get_if<Object>(&data_)) return p->size();
    if (const auto* p = std::get_if<std::string>(&data_)) return p->size();
    return 0;
}

bool JsonValue::empty() const noexcept {
    if (is_null()) return true;
    if (const auto* p = std::get_if<Array>(&data_)) return p->empty();
    if (const auto* p = std::get_if<Object>(&data_)) return p->empty();
    if (const auto* p = std::get_if<std::string>(&data_)) return p->empty();
    return false;
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    const auto* obj = std::get_if<Object>(&data_);
    if (!obj) return nullptr;
    for (const auto& kv : *obj) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

JsonValue* JsonValue::find(std::string_view key) noexcept {
    auto* obj = std::get_if<Object>(&data_);
    if (!obj) return nullptr;
    for (auto& kv : *obj) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

bool JsonValue::contains(std::string_view key) const noexcept {
    return find(key) != nullptr;
}

const JsonValue& JsonValue::at(std::string_view key) const {
    const auto* obj = std::get_if<Object>(&data_);
    if (!obj) throw std::out_of_range("JsonValue::at(key): not an object");
    for (const auto& kv : *obj) {
        if (kv.first == key) return kv.second;
    }
    throw std::out_of_range("JsonValue::at(key): key not found: " + std::string(key));
}

JsonValue& JsonValue::at(std::string_view key) {
    auto* obj = std::get_if<Object>(&data_);
    if (!obj) throw std::out_of_range("JsonValue::at(key): not an object");
    for (auto& kv : *obj) {
        if (kv.first == key) return kv.second;
    }
    throw std::out_of_range("JsonValue::at(key): key not found: " + std::string(key));
}

const JsonValue& JsonValue::at(size_t idx) const {
    const auto* arr = std::get_if<Array>(&data_);
    if (!arr) throw std::out_of_range("JsonValue::at(idx): not an array");
    if (idx >= arr->size()) throw std::out_of_range("JsonValue::at(idx): index out of range");
    return (*arr)[idx];
}

JsonValue& JsonValue::at(size_t idx) {
    auto* arr = std::get_if<Array>(&data_);
    if (!arr) throw std::out_of_range("JsonValue::at(idx): not an array");
    if (idx >= arr->size()) throw std::out_of_range("JsonValue::at(idx): index out of range");
    return (*arr)[idx];
}

JsonValue& JsonValue::operator[](std::string_view key) {
    if (is_null()) {
        data_ = Object{};
    }
    auto* obj = std::get_if<Object>(&data_);
    if (!obj) {
        throw std::logic_error("JsonValue::operator[]: value is not an object");
    }
    for (auto& kv : *obj) {
        if (kv.first == key) return kv.second;
    }
    obj->emplace_back(std::string(key), JsonValue{});
    return obj->back().second;
}

void JsonValue::set(std::string key, JsonValue val) {
    if (is_null()) {
        data_ = Object{};
    }
    auto* obj = std::get_if<Object>(&data_);
    if (!obj) {
        throw std::logic_error("JsonValue::set: value is not an object");
    }
    for (auto& kv : *obj) {
        if (kv.first == key) {
            kv.second = std::move(val);
            return;
        }
    }
    obj->emplace_back(std::move(key), std::move(val));
}

bool JsonValue::erase(std::string_view key) {
    auto* obj = std::get_if<Object>(&data_);
    if (!obj) return false;
    for (auto it = obj->begin(); it != obj->end(); ++it) {
        if (it->first == key) {
            obj->erase(it);
            return true;
        }
    }
    return false;
}

void JsonValue::push_back(JsonValue val) {
    if (is_null()) {
        data_ = Array{};
    }
    auto* arr = std::get_if<Array>(&data_);
    if (!arr) {
        throw std::logic_error("JsonValue::push_back: value is not an array");
    }
    arr->push_back(std::move(val));
}

bool JsonValue::operator==(const JsonValue& other) const {
    return data_ == other.data_;
}

bool parse_json(std::string_view input, JsonValue& out, std::string* err) {
    JsonValue parsed;
    StrictJsonParser parser(input);
    if (!parser.parse(parsed, err)) {
        return false;
    }
    out = std::move(parsed);
    return true;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    append_escaped(s, out);
    return out;
}

std::string dump_json(const JsonValue& v, int indent) {
    std::string out;
    dump_impl(v, indent, 0, out);
    return out;
}

}  // namespace qwen4
