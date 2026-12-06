#include "loader/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace qwen4 {

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32:  return 4;
        case DType::F16:  return 2;
        case DType::BF16: return 2;
        case DType::I16:  return 2;
        case DType::U16:  return 2;
        case DType::I32:  return 4;
        case DType::I64:  return 8;
        case DType::U8:   return 1;
        case DType::I8:   return 1;
        default:          return 0;
    }
}

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:  return "F32";
        case DType::F16:  return "F16";
        case DType::BF16: return "BF16";
        case DType::I16:  return "I16";
        case DType::U16:  return "U16";
        case DType::I32:  return "I32";
        case DType::I64:  return "I64";
        case DType::U8:   return "U8";
        case DType::I8:   return "I8";
        default:          return "Unknown";
    }
}

namespace {

DType parse_dtype(const std::string& s) {
    if (s == "F32")  return DType::F32;
    if (s == "F16")  return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "I16")  return DType::I16;
    if (s == "U16")  return DType::U16;
    if (s == "I32")  return DType::I32;
    if (s == "I64")  return DType::I64;
    if (s == "U8")   return DType::U8;
    if (s == "I8")   return DType::I8;
    return DType::Unknown;
}

// Minimal fast JSON reader tailored for safetensors headers.
class HeaderJsonParser {
public:
    HeaderJsonParser(const char* data, size_t len) : s_(data), len_(len) {}

    void skip_ws() {
        while (pos_ < len_ && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() {
        skip_ws();
        return pos_ < len_ ? s_[pos_] : '\0';
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= len_ || s_[pos_] != c) {
            throw std::runtime_error(std::string("Safetensors JSON: expected '") + c + "'");
        }
        ++pos_;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\' && pos_ < len_) {
                char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Safetensors JSON: unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (pos_ < len_ && s_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        int64_t v = 0;
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            v = v * 10 + (s_[pos_++] - '0');
        }
        return neg ? -v : v;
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
                   !std::isspace(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
    }

    std::vector<int64_t> parse_int_array() {
        std::vector<int64_t> arr;
        expect('[');
        if (peek() == ']') { ++pos_; return arr; }
        while (true) {
            arr.push_back(parse_int());
            if (peek() == ',') { ++pos_; continue; }
            expect(']');
            break;
        }
        return arr;
    }

private:
    const char* s_;
    size_t len_;
    size_t pos_ = 0;
};

}  // namespace

SafetensorsRepo::~SafetensorsRepo() {
    for (auto& sh : shards_) {
        if (sh.addr && sh.addr != MAP_FAILED) {
            munmap(sh.addr, sh.file_size);
        }
        if (sh.fd >= 0) {
            close(sh.fd);
        }
    }
}

void SafetensorsRepo::open(const std::string& path) {
    fs::path p(path);
    if (!fs::exists(p)) {
        throw std::runtime_error("Safetensors path does not exist: " + path);
    }

    if (fs::is_regular_file(p)) {
        map_shard(p.string());
        return;
    }

    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(p)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .safetensors files found in: " + path);
    }
    for (const auto& f : files) {
        map_shard(f);
    }
}

void SafetensorsRepo::map_shard(const std::string& file_path) {
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open safetensors file: " + file_path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("Invalid safetensors file size: " + file_path);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for: " + file_path);
    }

    int shard_idx = static_cast<int>(shards_.size());
    shards_.push_back({file_path, fd, addr, file_size});

    uint64_t header_len = 0;
    std::memcpy(&header_len, addr, sizeof(uint64_t));
    if (8 + header_len > file_size) {
        throw std::runtime_error("Corrupt safetensors header length in: " + file_path);
    }
    const size_t data_base = 8 + static_cast<size_t>(header_len);
    const char* json_ptr = static_cast<const char*>(addr) + 8;

    HeaderJsonParser parser(json_ptr, static_cast<size_t>(header_len));
    parser.expect('{');
    if (parser.peek() == '}') return;

    while (true) {
        std::string key = parser.parse_string();
        parser.expect(':');
        if (key == "__metadata__") {
            parser.skip_value();
        } else {
            TensorMeta meta;
            meta.name = key;
            meta.shard_idx = shard_idx;
            parser.expect('{');
            if (parser.peek() != '}') {
                while (true) {
                    std::string field = parser.parse_string();
                    parser.expect(':');
                    if (field == "dtype") {
                        meta.dtype = parse_dtype(parser.parse_string());
                    } else if (field == "shape") {
                        meta.shape = parser.parse_int_array();
                    } else if (field == "data_offsets") {
                        auto offs = parser.parse_int_array();
                        if (offs.size() != 2 || offs[1] < offs[0]) {
                            throw std::runtime_error("Invalid data_offsets for tensor: " + key);
                        }
                        meta.data_offset = data_base + static_cast<size_t>(offs[0]);
                        meta.nbytes = static_cast<size_t>(offs[1] - offs[0]);
                    } else {
                        parser.skip_value();
                    }
                    if (parser.peek() == ',') { parser.expect(','); continue; }
                    break;
                }
            }
            parser.expect('}');
            tensors_.emplace(std::move(key), std::move(meta));
        }

        if (parser.peek() == ',') {
            parser.expect(',');
            continue;
        }
        parser.expect('}');
        break;
    }
}

const TensorMeta* SafetensorsRepo::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const void* SafetensorsRepo::data_ptr(const TensorMeta& meta) const {
    const auto& sh = shards_.at(static_cast<size_t>(meta.shard_idx));
    return static_cast<const uint8_t*>(sh.addr) + meta.data_offset;
}

bool SafetensorsRepo::get_exl3_group(const std::string& prefix, Exl3TensorGroup& out) const {
    const TensorMeta* trellis = find(prefix + ".trellis");
    const TensorMeta* suh = find(prefix + ".suh");
    const TensorMeta* svh = find(prefix + ".svh");
    if (!trellis || !suh || !svh || trellis->shape.size() != 3) {
        return false;
    }
    out.prefix = prefix;
    out.K = static_cast<int>(trellis->shape[0] * 16);
    out.N = static_cast<int>(trellis->shape[1] * 16);
    out.bpw = static_cast<int>(trellis->shape[2] / 16);
    out.has_mcg = (find(prefix + ".mcg") != nullptr);
    out.trellis = trellis;
    out.suh = suh;
    out.svh = svh;
    return true;
}

std::vector<std::string> SafetensorsRepo::list_exl3_prefixes() const {
    static const std::string suffix = ".trellis";
    std::vector<std::string> res;
    for (const auto& [k, _] : tensors_) {
        if (k.size() > suffix.size() &&
            k.compare(k.size() - suffix.size(), suffix.size(), suffix) == 0) {
            res.push_back(k.substr(0, k.size() - suffix.size()));
        }
    }
    std::sort(res.begin(), res.end());
    return res;
}

}  // namespace qwen4
