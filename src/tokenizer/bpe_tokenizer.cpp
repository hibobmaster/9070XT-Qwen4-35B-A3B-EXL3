#include "tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace qwen4 {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Fast streaming JSON scanner for Hugging Face tokenizer.json (handles 13+ MB files in ~50 ms).
class FastJson {
public:
    FastJson(const char* data, size_t len) : s_(data), len_(len) {}

    void skip_ws() {
        while (pos_ < len_ && static_cast<unsigned char>(s_[pos_]) <= 32) ++pos_;
    }

    char peek() {
        skip_ws();
        return pos_ < len_ ? s_[pos_] : '\0';
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= len_ || s_[pos_] != c) {
            throw std::runtime_error(std::string("tokenizer.json: expected '") + c + "'");
        }
        ++pos_;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\' && pos_ < len_) {
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) throw std::runtime_error("tokenizer.json: bad \\u");
                        uint32_t cp = (hex_val(s_[pos_]) << 12) | (hex_val(s_[pos_ + 1]) << 8) |
                                      (hex_val(s_[pos_ + 2]) << 4) | hex_val(s_[pos_ + 3]);
                        pos_ += 4;
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= len_ &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t lo = (hex_val(s_[pos_ + 2]) << 12) | (hex_val(s_[pos_ + 3]) << 8) |
                                          (hex_val(s_[pos_ + 4]) << 4) | hex_val(s_[pos_ + 5]);
                            pos_ += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        out += cp_to_utf8(cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (pos_ < len_ && s_[pos_] == '-') { neg = true; ++pos_; }
        int64_t v = 0;
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            v = v * 10 + (s_[pos_++] - '0');
        }
        return neg ? -v : v;
    }

    bool parse_bool() {
        skip_ws();
        if (pos_ + 4 <= len_ && std::memcmp(s_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            return true;
        }
        if (pos_ + 5 <= len_ && std::memcmp(s_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            return false;
        }
        skip_value();
        return false;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') { ++pos_; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { ++pos_; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') { ++pos_; return; }
            while (true) {
                skip_value();
                if (peek() == ',') { ++pos_; continue; }
                expect(']');
                break;
            }
        } else {
            while (pos_ < len_ && s_[pos_] != ',' && s_[pos_] != '}' && s_[pos_] != ']' &&
                   static_cast<unsigned char>(s_[pos_]) > 32) {
                ++pos_;
            }
        }
    }

private:
    const char* s_;
    size_t len_;
    size_t pos_ = 0;
};

// Lightweight pre-tokenizer splitting roughly like Qwen/GPT-4 regex:
// groups contractions/words, numbers (1-3 digits), whitespace, and punctuation.
void pretokenize_qwen(const std::string& s, std::vector<std::string>& pieces) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        // Whitespace + optional following letters
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (c == '\n' || c == '\r') {
                size_t start = i++;
                while (i < n && (s[i] == '\n' || s[i] == '\r')) ++i;
                pieces.emplace_back(s.data() + start, i - start);
            } else {
                size_t start = i++;
                // Attach single leading space to following word (GPT-2/Qwen BPE style)
                if (i < n && std::isalpha(static_cast<unsigned char>(s[i]))) {
                    while (i < n && std::isalpha(static_cast<unsigned char>(s[i]))) ++i;
                    pieces.emplace_back(s.data() + start, i - start);
                } else {
                    while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
                    pieces.emplace_back(s.data() + start, i - start);
                }
            }
        } else if (std::isalpha(c)) {
            size_t start = i++;
            while (i < n && std::isalpha(static_cast<unsigned char>(s[i]))) ++i;
            pieces.emplace_back(s.data() + start, i - start);
        } else if (std::isdigit(c)) {
            // Qwen splits individual digits
            pieces.emplace_back(s.data() + i, 1);
            ++i;
        } else if (c >= 0x80) {
            // Non-ASCII UTF-8 codepoint
            size_t start = i++;
            while (i < n && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) ++i;
            pieces.emplace_back(s.data() + start, i - start);
        } else {
            pieces.emplace_back(s.data() + i, 1);
            ++i;
        }
    }
}

}  // namespace

void BpeTokenizer::init_byte_tables() {
    bool printable[256] = {};
    for (int b = 33; b <= 126; ++b) printable[b] = true;
    for (int b = 161; b <= 172; ++b) printable[b] = true;
    for (int b = 174; b <= 255; ++b) printable[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = printable[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        byte_to_utf8_[b] = cp_to_utf8(cp);
        utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }
}

void BpeTokenizer::load(const std::string& tokenizer_json_path) {
    init_byte_tables();
    token_to_id_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();
    clear_cache();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("BpeTokenizer: cannot open " + tokenizer_json_path);
    }
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string buf(sz, '\0');
    ifs.read(buf.data(), static_cast<std::streamsize>(sz));

    FastJson js(buf.data(), buf.size());
    js.expect('{');
    int32_t max_id = -1;

    if (js.peek() != '}') {
        while (true) {
            std::string key = js.parse_string();
            js.expect(':');
            if (key == "added_tokens") {
                js.expect('[');
                if (js.peek() != ']') {
                    while (true) {
                        js.expect('{');
                        SpecialTok st;
                        if (js.peek() != '}') {
                            while (true) {
                                std::string fk = js.parse_string();
                                js.expect(':');
                                if (fk == "id") st.id = static_cast<int32_t>(js.parse_int());
                                else if (fk == "content") st.content = js.parse_string();
                                else if (fk == "special") st.is_special = js.parse_bool();
                                else js.skip_value();
                                if (js.peek() == ',') { js.expect(','); continue; }
                                break;
                            }
                        }
                        js.expect('}');
                        if (st.id >= 0 && !st.content.empty()) {
                            if (st.id > max_id) max_id = st.id;
                            token_to_id_[st.content] = st.id;
                            special_tokens_.push_back(st);
                        }
                        if (js.peek() == ',') { js.expect(','); continue; }
                        break;
                    }
                }
                js.expect(']');
            } else if (key == "model") {
                js.expect('{');
                if (js.peek() != '}') {
                    while (true) {
                        std::string mk = js.parse_string();
                        js.expect(':');
                        if (mk == "vocab") {
                            js.expect('{');
                            if (js.peek() != '}') {
                                while (true) {
                                    std::string tok = js.parse_string();
                                    js.expect(':');
                                    int32_t id = static_cast<int32_t>(js.parse_int());
                                    if (id > max_id) max_id = id;
                                    token_to_id_.emplace(std::move(tok), id);
                                    if (js.peek() == ',') { js.expect(','); continue; }
                                    break;
                                }
                            }
                            js.expect('}');
                        } else if (mk == "merges") {
                            js.expect('[');
                            uint32_t rank = 0;
                            if (js.peek() != ']') {
                                while (true) {
                                    std::string a, b;
                                    if (js.peek() == '[') {
                                        js.expect('[');
                                        a = js.parse_string();
                                        js.expect(',');
                                        b = js.parse_string();
                                        js.expect(']');
                                    } else {
                                        std::string line = js.parse_string();
                                        size_t sp = line.find(' ');
                                        if (sp != std::string::npos) {
                                            a = line.substr(0, sp);
                                            b = line.substr(sp + 1);
                                        }
                                    }
                                    if (!a.empty() && !b.empty()) {
                                        std::string pair_key;
                                        pair_key.reserve(a.size() + 1 + b.size());
                                        pair_key.append(a);
                                        pair_key.push_back('\x1f');
                                        pair_key.append(b);
                                        merge_ranks_.emplace(std::move(pair_key), rank++);
                                    }
                                    if (js.peek() == ',') { js.expect(','); continue; }
                                    break;
                                }
                            }
                            js.expect(']');
                        } else {
                            js.skip_value();
                        }
                        if (js.peek() == ',') { js.expect(','); continue; }
                        break;
                    }
                }
                js.expect('}');
            } else {
                js.skip_value();
            }
            if (js.peek() == ',') { js.expect(','); continue; }
            break;
        }
    }
    js.expect('}');

    id_to_token_.resize(static_cast<size_t>(max_id + 1));
    is_special_id_.assign(static_cast<size_t>(max_id + 1), 0);
    is_control_skip_id_.assign(static_cast<size_t>(max_id + 1), 0);
    for (const auto& [tok, id] : token_to_id_) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_token_.size()) {
            id_to_token_[static_cast<size_t>(id)] = tok;
        }
    }
    auto nl_it = token_to_id_.find(byte_to_utf8_[static_cast<unsigned char>('\n')]);
    if (nl_it != token_to_id_.end()) newline_id_ = nl_it->second;

    for (const auto& st : special_tokens_) {
        if (st.id >= 0 && static_cast<size_t>(st.id) < is_special_id_.size()) {
            is_special_id_[static_cast<size_t>(st.id)] = st.is_special ? 1 : 0;
            // Preserve <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>
            // during skip_special_tokens decode so multi-turn assistant messages round-trip losslessly!
            const bool is_semantic_xml =
                (st.content == "<think>" || st.content == "</think>" ||
                 st.content == "<tool_call>" || st.content == "</tool_call>" ||
                 st.content == "<tool_response>" || st.content == "</tool_response>");
            is_control_skip_id_[static_cast<size_t>(st.id)] = (st.is_special && !is_semantic_xml) ? 1 : 0;
        }
        if (st.content == "<|endoftext|>") eos_id_ = st.id;
        if (st.content == "<|im_start|>")  im_start_id_ = st.id;
        if (st.content == "<|im_end|>")    im_end_id_ = st.id;
        if (st.content == "<think>")       think_start_id_ = st.id;
        if (st.content == "</think>")      think_end_id_ = st.id;
    }

    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialTok& a, const SpecialTok& b) {
                  return a.content.size() > b.content.size();
              });
}

void BpeTokenizer::encode_bpe_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    // Fast path: bounded BPE piece cache (typical 95-99% hit rate on API JSON/code/chat)
    if (piece.size() <= 128) {
        cache_lookups_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto cit = piece_cache_.find(piece);
        if (cit != piece_cache_.end()) {
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
            out.insert(out.end(), cit->second.begin(), cit->second.end());
            return;
        }
    }

    // Convert raw UTF-8 bytes into byte-level unicode symbols
    std::vector<std::string> syms;
    syms.reserve(piece.size());
    for (unsigned char b : piece) {
        syms.push_back(byte_to_utf8_[b]);
    }

    // Iterative lowest-rank BPE merge
    std::string key;
    while (syms.size() > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_idx = SIZE_MAX;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            key.clear();
            key.append(syms[i]);
            key.push_back('\x1f');
            key.append(syms[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == SIZE_MAX) break;

        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> piece_ids;
    piece_ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            piece_ids.push_back(it->second);
        }
    }
    out.insert(out.end(), piece_ids.begin(), piece_ids.end());

    if (piece.size() <= 128) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (piece_cache_.find(piece) == piece_cache_.end()) {
            if (piece_cache_.size() >= kPieceCacheMaxEntries && !piece_cache_fifo_.empty()) {
                piece_cache_.erase(piece_cache_fifo_.front());
                piece_cache_fifo_.pop_front();
            }
            piece_cache_fifo_.push_back(piece);
            piece_cache_.emplace(piece, std::move(piece_ids));
        }
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        // Check for special token at current position
        bool matched_special = false;
        if (text[pos] == '<') {
            for (const auto& st : special_tokens_) {
                if (pos + st.content.size() <= n &&
                    text.compare(pos, st.content.size(), st.content) == 0) {
                    ids.push_back(st.id);
                    pos += st.content.size();
                    matched_special = true;
                    break;
                }
            }
        }
        if (matched_special) continue;

        // Scan up to next '<' (potential special token)
        size_t next_lt = text.find('<', pos + 1);
        size_t chunk_end = (next_lt == std::string::npos) ? n : next_lt;
        std::vector<std::string> pieces;
        pretokenize_qwen(text.substr(pos, chunk_end - pos), pieces);
        for (const auto& p : pieces) {
            encode_bpe_piece(p, ids);
        }
        pos = chunk_end;
    }
    return ids;
}

std::string BpeTokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    const std::string& tok = id_to_token_[static_cast<size_t>(id)];
    if (is_special_id_[static_cast<size_t>(id)]) return tok;

    std::string raw;
    size_t i = 0;
    while (i < tok.size()) {
        unsigned char c = static_cast<unsigned char>(tok[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        std::string ch = tok.substr(i, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            raw.push_back(static_cast<char>(it->second));
        } else {
            raw += ch;
        }
        i += len;
    }
    return raw;
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special_tokens && id >= 0 &&
            static_cast<size_t>(id) < is_control_skip_id_.size() &&
            is_control_skip_id_[static_cast<size_t>(id)]) {
            continue;
        }
        out += decode_token(id);
    }
    return out;
}

std::string BpeTokenizer::format_chat(
    const std::string& system_prompt,
    const std::string& user_message) const
{
    std::string p;
    if (!system_prompt.empty()) {
        p += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    }
    p += "<|im_start|>user\n" + user_message + "<|im_end|>\n<|im_start|>assistant\n";
    return p;
}

std::string BpeTokenizer::format_messages(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt) const
{
    std::string p;
    for (const auto& m : messages) {
        p += "<|im_start|>";
        p += m.role;
        p += "\n";
        p += m.content;
        p += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        p += "<|im_start|>assistant\n";
    }
    return p;
}

std::string normalize_thinking_effort(const std::string& raw_effort, int enable_thinking_tri) {
    std::string s;
    s.reserve(raw_effort.size());
    for (char c : raw_effort) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (enable_thinking_tri == 0) {
        return "off";
    }
    if (s == "off" || s == "none" || s == "disabled" || s == "disable" || s == "false" || s == "0") {
        return "off";
    }
    if (s == "low" || s == "minimal" || s == "light" || s == "1") {
        return "low";
    }
    if (s == "medium" || s == "med" || s == "normal" || s == "default" || s == "2") {
        return "high";
    }
    if (s == "high" || s == "enabled" || s == "enable" || s == "true" || s == "3") {
        return "high";
    }
    if (s == "xhigh" || s == "very_high" || s == "max" || s == "maximum" || s == "4") {
        return "xhigh";
    }
    if (enable_thinking_tri == 1) {
        return "high";
    }
    return "";
}

namespace {

// Strip mutable "Reasoning effort is set to <level>." header from a system message so root
// system prompts remain 100% token-invariant when thinking level changes mid-conversation.
std::string strip_leading_effort_directive(const std::string& sys_content) {
    const std::string pfx = "Reasoning effort is set to ";
    if (sys_content.compare(0, pfx.size(), pfx) != 0) return sys_content;
    size_t dot = sys_content.find('.', pfx.size());
    if (dot == std::string::npos || dot > pfx.size() + 12) return sys_content;
    size_t rest = dot + 1;
    while (rest < sys_content.size() &&
           (sys_content[rest] == ' ' || sys_content[rest] == '\t' ||
            sys_content[rest] == '\r' || sys_content[rest] == '\n')) {
        ++rest;
    }
    return sys_content.substr(rest);
}

std::string format_qwen4_assistant_turn(const ChatMessage& m) {
    std::string body;
    size_t first_non_ws = 0;
    while (first_non_ws < m.content.size() &&
           std::isspace(static_cast<unsigned char>(m.content[first_non_ws]))) {
        ++first_non_ws;
    }
    if (m.reasoning.empty() && m.content.compare(first_non_ws, 7, "<think>") == 0) {
        body = m.content.substr(first_non_ws);
    } else {
        body = "<think>" + m.reasoning + "</think>" + m.content;
    }
    return "<|im_start|>assistant\n" + body + "<|im_end|>\n";
}

}  // namespace

std::vector<int32_t> BpeTokenizer::encode_cached_chunk(const std::string& chunk) const {
    if (chunk.empty()) return {};
    if (chunk.size() <= 65536) {
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            auto it = chunk_cache_.find(chunk);
            if (it != chunk_cache_.end()) {
                const uint64_t weight = std::max<uint64_t>(1, it->second.size());
                cache_lookups_.fetch_add(weight, std::memory_order_relaxed);
                cache_hits_.fetch_add(weight, std::memory_order_relaxed);
                return it->second;
            }
        }
        auto ids = encode(chunk);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            if (chunk_cache_.find(chunk) == chunk_cache_.end()) {
                if (chunk_cache_.size() >= kChunkCacheMaxEntries && !chunk_cache_fifo_.empty()) {
                    chunk_cache_.erase(chunk_cache_fifo_.front());
                    chunk_cache_fifo_.pop_front();
                }
                chunk_cache_fifo_.push_back(chunk);
                chunk_cache_.emplace(chunk, ids);
            }
        }
        return ids;
    }
    return encode(chunk);
}

std::vector<int32_t> BpeTokenizer::encode_chat_messages(
    const std::vector<ChatMessage>& messages,
    std::vector<size_t>* out_boundary_positions,
    bool add_generation_prompt) const
{
    std::vector<int32_t> ids;
    if (out_boundary_positions) out_boundary_positions->clear();

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string chunk;
        chunk.reserve(m.role.size() + m.content.size() + 28);
        chunk += "<|im_start|>";
        chunk += m.role;
        chunk += "\n";
        chunk += m.content;
        chunk += "<|im_end|>\n";
        auto msg_ids = encode_cached_chunk(chunk);
        ids.insert(ids.end(), msg_ids.begin(), msg_ids.end());

        // Record exact semantic boundary (system prompt end & each prior turn end)
        // for automatic hybrid prefix-cache checkpointing.
        if (out_boundary_positions && !ids.empty()) {
            out_boundary_positions->push_back(ids.size());
        }
    }

    if (add_generation_prompt) {
        auto gen_ids = encode_cached_chunk("<|im_start|>assistant\n");
        ids.insert(ids.end(), gen_ids.begin(), gen_ids.end());
    }
    return ids;
}

std::string BpeTokenizer::format_qwen4_messages(
    const std::vector<ChatMessage>& messages,
    const std::string& thinking_effort,
    bool add_generation_prompt) const
{
    const std::string eff = normalize_thinking_effort(thinking_effort);
    const std::string active_eff = eff.empty() ? "high" : eff;

    // Locate final user/tool turn so active effort directive attaches ONLY to the live tail turn!
    ssize_t last_user_idx = -1;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == "user" || messages[i].role == "tool") {
            last_user_idx = static_cast<ssize_t>(i);
        }
    }

    std::string out;
    bool injected_effort = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (static_cast<ssize_t>(i) == last_user_idx && active_eff != "off" && !injected_effort) {
            out += "<|im_start|>system\nReasoning effort is set to " + active_eff + ".<|im_end|>\n";
            injected_effort = true;
        }
        const auto& m = messages[i];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system") {
            std::string clean_sys = strip_leading_effort_directive(m.content);
            if (!clean_sys.empty()) {
                out += "<|im_start|>system\n" + clean_sys + "<|im_end|>\n";
            }
        } else if (role == "assistant") {
            out += format_qwen4_assistant_turn(m);
        } else if (role == "tool") {
            out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else {
            out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    if (!injected_effort && active_eff != "off") {
        out += "<|im_start|>system\nReasoning effort is set to " + active_eff + ".<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (active_eff == "off") {
            out += "</think>";
        }
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode_qwen4_messages(
    const std::vector<ChatMessage>& messages,
    const std::string& thinking_effort,
    std::vector<size_t>* out_boundary_positions,
    bool add_generation_prompt) const
{
    const std::string eff = normalize_thinking_effort(thinking_effort);
    if (eff.empty()) {
        return encode_chat_messages(messages, out_boundary_positions, add_generation_prompt);
    }

    std::vector<int32_t> ids;
    if (out_boundary_positions) out_boundary_positions->clear();

    ssize_t last_user_idx = -1;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == "user" || messages[i].role == "tool") {
            last_user_idx = static_cast<ssize_t>(i);
        }
    }

    bool injected_effort = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (static_cast<ssize_t>(i) == last_user_idx && eff != "off" && !injected_effort) {
            std::string eff_chunk = "<|im_start|>system\nReasoning effort is set to " + eff + ".<|im_end|>\n";
            auto e_ids = encode_cached_chunk(eff_chunk);
            ids.insert(ids.end(), e_ids.begin(), e_ids.end());
            injected_effort = true;
        }
        const auto& m = messages[i];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        std::string chunk;
        if (role == "system") {
            std::string clean_sys = strip_leading_effort_directive(m.content);
            if (!clean_sys.empty()) {
                chunk = "<|im_start|>system\n" + clean_sys + "<|im_end|>\n";
            }
        } else if (role == "assistant") {
            chunk = format_qwen4_assistant_turn(m);
        } else if (role == "tool") {
            chunk = "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else {
            chunk = "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
        if (!chunk.empty()) {
            auto msg_ids = encode_cached_chunk(chunk);
            ids.insert(ids.end(), msg_ids.begin(), msg_ids.end());
            if (out_boundary_positions && !ids.empty()) {
                out_boundary_positions->push_back(ids.size());
            }
        }
    }

    if (!injected_effort && eff != "off") {
        std::string eff_chunk = "<|im_start|>system\nReasoning effort is set to " + eff + ".<|im_end|>\n";
        auto e_ids = encode_cached_chunk(eff_chunk);
        ids.insert(ids.end(), e_ids.begin(), e_ids.end());
    }

    if (add_generation_prompt) {
        const char* gen_pfx = (eff == "off")
            ? "<|im_start|>assistant\n<think></think>"
            : "<|im_start|>assistant\n<think>";
        auto gen_ids = encode_cached_chunk(gen_pfx);
        ids.insert(ids.end(), gen_ids.begin(), gen_ids.end());
    }
    return ids;
}

TokenizerCacheStats BpeTokenizer::cache_stats() const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    TokenizerCacheStats s;
    s.lookups = cache_lookups_.load(std::memory_order_relaxed);
    s.hits = cache_hits_.load(std::memory_order_relaxed);
    s.entries = piece_cache_.size() + chunk_cache_.size();
    return s;
}

void BpeTokenizer::clear_cache() const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    piece_cache_.clear();
    piece_cache_fifo_.clear();
    chunk_cache_.clear();
    chunk_cache_fifo_.clear();
    cache_lookups_.store(0, std::memory_order_relaxed);
    cache_hits_.store(0, std::memory_order_relaxed);
}

}  // namespace qwen4
