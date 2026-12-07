#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace qwen4 {

class JsonValue {
public:
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;
    using Storage = std::variant<std::monostate, bool, int64_t, double, std::string, Array, Object>;

    JsonValue() = default;
    JsonValue(std::nullptr_t) noexcept : data_(std::monostate{}) {}
    JsonValue(bool b) noexcept : data_(b) {}

    template <std::integral T>
        requires (!std::same_as<std::remove_cvref_t<T>, bool>)
    JsonValue(T v) noexcept : data_(static_cast<int64_t>(v)) {}

    template <std::floating_point T>
    JsonValue(T v) noexcept : data_(static_cast<double>(v)) {}

    JsonValue(const char* s)
        : data_(s ? Storage(std::in_place_type<std::string>, s)
                  : Storage(std::monostate{})) {}
    JsonValue(std::string_view sv) : data_(std::in_place_type<std::string>, sv) {}
    JsonValue(std::string s) noexcept : data_(std::move(s)) {}
    JsonValue(Array arr) noexcept : data_(std::move(arr)) {}
    JsonValue(Object obj) noexcept : data_(std::move(obj)) {}

    static JsonValue make_array(Array arr = {}) noexcept { return JsonValue(std::move(arr)); }
    static JsonValue make_object(Object obj = {}) noexcept { return JsonValue(std::move(obj)); }

    Type type() const noexcept {
        switch (data_.index()) {
            case 0: return Type::Null;
            case 1: return Type::Bool;
            case 2: return Type::Int;
            case 3: return Type::Double;
            case 4: return Type::String;
            case 5: return Type::Array;
            case 6: return Type::Object;
            default: return Type::Null;
        }
    }

    bool is_null() const noexcept { return std::holds_alternative<std::monostate>(data_); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(data_); }
    bool is_int() const noexcept { return std::holds_alternative<int64_t>(data_); }
    bool is_double() const noexcept { return std::holds_alternative<double>(data_); }
    bool is_number() const noexcept { return is_int() || is_double(); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data_); }

    bool as_bool(bool def = false) const noexcept {
        if (const auto* p = std::get_if<bool>(&data_)) return *p;
        return def;
    }

    int64_t as_int(int64_t def = 0) const noexcept {
        if (const auto* p = std::get_if<int64_t>(&data_)) return *p;
        return def;
    }

    double as_double(double def = 0.0) const noexcept {
        if (const auto* p = std::get_if<double>(&data_)) return *p;
        if (const auto* p = std::get_if<int64_t>(&data_)) return static_cast<double>(*p);
        return def;
    }

    const std::string& as_string() const noexcept;
    std::string as_string_or(std::string_view def) const;

    const Array& as_array() const noexcept;
    Array& as_array_mut();

    const Object& as_object() const noexcept;
    Object& as_object_mut();

    size_t size() const noexcept;
    bool empty() const noexcept;

    bool contains(std::string_view key) const noexcept;
    const JsonValue* find(std::string_view key) const noexcept;
    JsonValue* find(std::string_view key) noexcept;

    const JsonValue& at(std::string_view key) const;
    JsonValue& at(std::string_view key);
    const JsonValue& at(size_t idx) const;
    JsonValue& at(size_t idx);

    JsonValue& operator[](std::string_view key);
    void set(std::string key, JsonValue val);
    bool erase(std::string_view key);
    void push_back(JsonValue val);

    bool operator==(const JsonValue& other) const;
    bool operator!=(const JsonValue& other) const { return !(*this == other); }

private:
    Storage data_;
};

// Strict RFC 8259 JSON parser (rejects trailing junk, comments, trailing commas,
// leading zeros, unescaped control chars, and invalid escapes).
bool parse_json(std::string_view input, JsonValue& out, std::string* err = nullptr);

// Escapes UTF-8 string content for JSON string literals (without surrounding quotes).
std::string json_escape(std::string_view s);

// Serializes JsonValue preserving Object key insertion order.
// indent < 0 emits compact JSON; indent >= 0 formats with `indent` spaces per level.
std::string dump_json(const JsonValue& v, int indent = -1);

// Convenience DOM helpers
inline bool is_null(const JsonValue& v) noexcept { return v.is_null(); }
inline bool is_bool(const JsonValue& v) noexcept { return v.is_bool(); }
inline bool is_int(const JsonValue& v) noexcept { return v.is_int(); }
inline bool is_double(const JsonValue& v) noexcept { return v.is_double(); }
inline bool is_number(const JsonValue& v) noexcept { return v.is_number(); }
inline bool is_string(const JsonValue& v) noexcept { return v.is_string(); }
inline bool is_array(const JsonValue& v) noexcept { return v.is_array(); }
inline bool is_object(const JsonValue& v) noexcept { return v.is_object(); }

inline bool contains(const JsonValue& v, std::string_view key) noexcept { return v.contains(key); }
inline const JsonValue& at(const JsonValue& v, std::string_view key) { return v.at(key); }
inline const JsonValue& at(const JsonValue& v, size_t idx) { return v.at(idx); }

inline std::string get_string(const JsonValue& v) {
    return v.is_string() ? v.as_string() : std::string{};
}

inline std::string get_string(const JsonValue& obj,
                              std::string_view key,
                              std::string_view default_val = "") {
    if (const JsonValue* p = obj.find(key); p && p->is_string()) {
        return p->as_string();
    }
    return std::string(default_val);
}

inline int64_t get_int(const JsonValue& v) noexcept {
    return v.as_int(0);
}

inline int64_t get_int(const JsonValue& obj,
                       std::string_view key,
                       int64_t default_val = 0) noexcept {
    if (const JsonValue* p = obj.find(key); p && p->is_int()) {
        return p->as_int(default_val);
    }
    return default_val;
}

inline double get_double(const JsonValue& v) noexcept {
    return v.as_double(0.0);
}

inline double get_double(const JsonValue& obj,
                         std::string_view key,
                         double default_val = 0.0) noexcept {
    if (const JsonValue* p = obj.find(key); p && p->is_number()) {
        return p->as_double(default_val);
    }
    return default_val;
}

inline bool get_bool(const JsonValue& v) noexcept {
    return v.as_bool(false);
}

inline bool get_bool(const JsonValue& obj,
                     std::string_view key,
                     bool default_val = false) noexcept {
    if (const JsonValue* p = obj.find(key); p && p->is_bool()) {
        return p->as_bool(default_val);
    }
    return default_val;
}

}  // namespace qwen4
