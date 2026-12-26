#include "cache/disk_prefix_store.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <tuple>
#include <unordered_set>

namespace fs = std::filesystem;

namespace qwen4 {

namespace {

inline size_t align_up_4k(size_t n) {
    return (n + 4095u) & ~size_t(4095u);
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

#if !defined(__SSE4_2__)
constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

uint32_t crc32c_sw_update(uint32_t crc, const uint8_t* data, size_t len) {
    static const auto table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) {
                c = (c & 1u) ? ((c >> 1) ^ kCrc32cPoly) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}
#endif

constexpr char kSuperblockMagic[8] = {'Q', '4', 'B', 'L', 'K', '0', '0', '1'};
constexpr char kCheckpointMagic[8] = {'Q', '4', 'C', 'K', 'P', 'T', '0', '1'};
constexpr uint32_t kJournalMagic = 0x51344A52u;  // "Q4JR"

enum JournalRecType : uint16_t {
    kRecPutCkpt    = 1,
    kRecUpdateCont = 2,
    kRecDelCkpt    = 3,
    kRecTouchCkpt  = 4,
};

struct alignas(8) SuperblockHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_pages;
    uint32_t num_layers;
    uint32_t idx_blocks_per_page;
    uint64_t kv_page_bytes;
    uint64_t payload_bytes;
    uint64_t payload_aligned_bytes;
    uint64_t hash_hi;
    uint64_t hash_lo;
    uint32_t payload_crc32c;
    uint32_t header_crc32c;
};

struct alignas(8) CheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_tail_pages;
    uint32_t num_layers;
    uint32_t idx_blocks_per_page;
    uint64_t ckpt_id;
    uint64_t token_len;
    uint64_t token_hash_hi;
    uint64_t token_hash_lo;
    uint64_t recurrent_bytes;
    uint64_t recurrent_aligned_bytes;
    uint64_t tail_payload_bytes;
    uint64_t tail_aligned_bytes;
    uint32_t recurrent_crc32c;
    uint32_t tail_crc32c;
    uint32_t header_crc32c;
    uint32_t pad;
};

struct JournalRecHeader {
    uint32_t magic;
    uint16_t type;
    uint16_t version;
    uint32_t body_bytes;
    uint32_t body_crc32c;
};

static_assert(sizeof(SuperblockHeader) <= DiskPrefixStore::kHeaderBytes);
static_assert(sizeof(CheckpointHeader) <= DiskPrefixStore::kHeaderBytes);

bool write_all_fd(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pwrite_all_fd(int fd, const void* data, size_t len, off_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pwrite(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, void* data, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::read(fd, p + done, len - done);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

void fadvise_dontneed(int fd) {
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
}

void append_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

bool consume_bytes(const uint8_t* buf, size_t len, size_t& off, void* dst, size_t n) {
    if (off + n > len) return false;
    std::memcpy(dst, buf + off, n);
    off += n;
    return true;
}

uint32_t superblock_hdr_crc(const SuperblockHeader& h) {
    return crc32c_compute(&h, offsetof(SuperblockHeader, header_crc32c));
}

uint32_t checkpoint_hdr_crc(const CheckpointHeader& h) {
    return crc32c_compute(&h, offsetof(CheckpointHeader, header_crc32c));
}

std::string json_escape_simple(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string ckpt_id_hex(uint64_t id) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(id));
    return std::string(buf);
}

uint64_t get_file_size(const std::string& p) {
    std::error_code ec;
    auto sz = fs::file_size(p, ec);
    return ec ? 0u : static_cast<uint64_t>(sz);
}

}  // namespace

std::string Hash128::to_hex() const {
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(hi),
                  static_cast<unsigned long long>(lo));
    return std::string(buf);
}

Hash128 hash_tokens_128(const int32_t* tokens, size_t len) {
    uint64_t h1 = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(len);
    uint64_t h2 = 0x84222325cbf29ce4ULL + static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < len; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h1 ^= v + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
        h1 *= 0x100000001b3ULL;
        h2 ^= splitmix64(v ^ (static_cast<uint64_t>(i) * 0xbf58476d1ce4e5b9ULL));
        h2 = ((h2 << 13) | (h2 >> 51)) * 0x94d049bb133111ebULL;
    }
    h1 ^= splitmix64(h2 ^ len);
    h2 ^= splitmix64(h1 + 0x517cc1b727220a95ULL);
    return Hash128{h1, h2};
}

uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
#if defined(__SSE4_2__)
    uint64_t c = crc;
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = _mm_crc32_u8(static_cast<uint32_t>(c), *p++);
        --len;
    }
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        c = _mm_crc32_u64(c, v);
        p += 8;
        len -= 8;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (len > 0) {
        c32 = _mm_crc32_u8(c32, *p++);
        --len;
    }
    return c32;
#else
    return crc32c_sw_update(crc, p, len);
#endif
}

DiskPrefixStore::~DiskPrefixStore() {
    reset();
}

bool DiskPrefixStore::alloc_stage_slot(StageSlot& s) {
    const size_t total = kStageBytes + kPageListBytes;
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096, total) != 0 || !ptr) {
        return false;
    }
    std::memset(ptr, 0, total);
    s.host = static_cast<uint8_t*>(ptr);
    s.alloc_bytes = total;
    s.registered = false;

    hipError_t reg_err = hipHostRegister(s.host, total, hipHostRegisterMapped);
    if (reg_err == hipSuccess) {
        void* dev_ptr = nullptr;
        if (hipHostGetDevicePointer(&dev_ptr, s.host, 0) == hipSuccess && dev_ptr != nullptr) {
            s.dev = static_cast<uint8_t*>(dev_ptr);
            s.registered = true;
        } else {
            (void)hipHostUnregister(s.host);
        }
    }
    if (!s.registered) {
        std::free(s.host);
        s.host = nullptr;
        s.dev = nullptr;
        s.alloc_bytes = 0;
        return false;
    }
    s.phys_list_host = reinterpret_cast<int32_t*>(s.host + kStageBytes);
    s.phys_list_dev = reinterpret_cast<int32_t*>(s.dev + kStageBytes);
    HIP_CHECK(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming));
    return true;
}

void DiskPrefixStore::free_stage_slot(StageSlot& s) {
    if (s.ev) {
        (void)hipEventDestroy(s.ev);
        s.ev = nullptr;
    }
    if (s.host) {
        if (s.registered) {
            (void)hipHostUnregister(s.host);
            s.registered = false;
        }
        std::free(s.host);
        s.host = nullptr;
        s.dev = nullptr;
        s.phys_list_host = nullptr;
        s.phys_list_dev = nullptr;
        s.alloc_bytes = 0;
    }
}

std::string DiskPrefixStore::block_path(const Hash128& h) const {
    return (fs::path(cfg_.dir) / "blocks" / (h.to_hex() + ".blk")).string();
}

std::string DiskPrefixStore::ckpt_path(uint64_t ckpt_id) const {
    return (fs::path(cfg_.dir) / "ckpts" / (ckpt_id_hex(ckpt_id) + ".ckpt")).string();
}

std::string DiskPrefixStore::journal_path() const {
    return (fs::path(cfg_.dir) / "index.journal").string();
}

std::string DiskPrefixStore::meta_path() const {
    return (fs::path(cfg_.dir) / "meta_header.json").string();
}

size_t DiskPrefixStore::num_finalized_blocks(size_t token_len) const {
    if (superblock_tokens_ == 0 || token_len <= superblock_tokens_) return 0;
    // Invariant 2 (e05aa88): superblock b covering [256*b .. 256*(b+1)-1] is finalized
    // ONLY when token 256*(b+1) has been processed (so L >= 256*(b+1) + 1).
    return (token_len - 1) / superblock_tokens_;
}

std::vector<DiskCheckpointRecord> DiskPrefixStore::init(const DiskStoreConfig& cfg) {
    reset();
    std::vector<DiskCheckpointRecord> recovered;
    if (cfg.dir.empty() || cfg.num_kv_layers <= 0 || cfg.page_tokens <= 0) {
        return recovered;
    }

    cfg_ = cfg;
    idx_bytes_per_page_ = (cfg_.d_idx_layer_ptrs != nullptr && cfg_.idx_blocks_per_page > 0)
        ? (static_cast<size_t>(cfg_.idx_blocks_per_page) * sizeof(Int8Vec128))
        : 0u;
    layer_page_stride_ = 2u * cfg_.kv_page_bytes_per_layer + idx_bytes_per_page_;
    page_bytes_all_layers_ = static_cast<size_t>(cfg_.num_kv_layers) * layer_page_stride_;
    sb_payload_bytes_ = static_cast<size_t>(kSuperblockPages) * page_bytes_all_layers_;
    sb_aligned_bytes_ = align_up_4k(sb_payload_bytes_);
    sb_file_bytes_ = kHeaderBytes + sb_aligned_bytes_;
    superblock_tokens_ = static_cast<size_t>(kSuperblockPages) * static_cast<size_t>(cfg_.page_tokens);
    recurrent_aligned_bytes_ = align_up_4k(cfg_.recurrent_slab_bytes);

    if (sb_file_bytes_ > kStageBytes) {
        std::fprintf(stderr,
                     "[DISK-CACHE] Superblock size (%zu B) exceeds staging buffer (%zu B); disabling Tier-2\n",
                     sb_file_bytes_, kStageBytes);
        return recovered;
    }
    max_sb_per_slot_ = std::max(1, static_cast<int>(std::min<size_t>(4u, kStageBytes / sb_file_bytes_)));

    std::error_code ec;
    fs::create_directories(fs::path(cfg_.dir) / "blocks", ec);
    fs::create_directories(fs::path(cfg_.dir) / "ckpts", ec);
    if (ec) {
        std::fprintf(stderr, "[DISK-CACHE] Failed to create directory '%s': %s\n",
                     cfg_.dir.c_str(), ec.message().c_str());
        return recovered;
    }

    if (!alloc_stage_slot(stage_[0]) || !alloc_stage_slot(stage_[1]) || !alloc_stage_slot(io_write_slot_)) {
        std::fprintf(stderr, "[DISK-CACHE] Failed to allocate 4K-aligned HIP-mapped staging buffers\n");
        free_stage_slot(stage_[0]);
        free_stage_slot(stage_[1]);
        free_stage_slot(io_write_slot_);
        return recovered;
    }
    HIP_CHECK(hipEventCreateWithFlags(&gather_ev_, hipEventDisableTiming));

    use_o_direct_ = true;
    cleanup_tmp_files();
    (void)check_or_write_meta_header();
    load_and_recover_journal(recovered);

    stats_.bytes_used = bytes_used_;
    stats_.bytes_max = cfg_.max_bytes;
    stats_.active_snapshots = ckpts_.size();
    stats_.active_superblocks = blocks_.size();

    writer_stop_ = false;
    writer_busy_ = false;
    writer_thread_ = std::thread(&DiskPrefixStore::writer_loop, this);
    open_ = true;
    return recovered;
}

void DiskPrefixStore::reset() {
    if (writer_thread_.joinable()) {
        wait_write_idle();
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            writer_stop_ = true;
            queue_cv_.notify_all();
        }
        writer_thread_.join();
    }
    if (gather_ev_) {
        (void)hipEventDestroy(gather_ev_);
        gather_ev_ = nullptr;
    }
    free_stage_slot(stage_[0]);
    free_stage_slot(stage_[1]);
    free_stage_slot(io_write_slot_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        ckpts_.clear();
        blocks_.clear();
        bytes_used_ = 0;
        next_ckpt_id_ = 1;
        pending_save_ckpt_id_ = 0;
        protected_ckpt_id_.store(0, std::memory_order_release);
        journal_ops_since_compact_ = 0;
        journal_dirty_ = false;
    }
    open_ = false;
}

void DiskPrefixStore::clear_all() {
    if (!open_) return;
    wait_write_idle();
    std::lock_guard<std::mutex> lk(mu_);
    ckpts_.clear();
    blocks_.clear();
    bytes_used_ = 0;
    pending_save_ckpt_id_ = 0;
    journal_ops_since_compact_ = 0;
    journal_dirty_ = false;
    std::error_code ec;
    for (const char* sub : {"blocks", "ckpts"}) {
        fs::path sp = fs::path(cfg_.dir) / sub;
        if (fs::exists(sp, ec)) {
            for (const auto& entry : fs::directory_iterator(sp, ec)) {
                fs::remove(entry.path(), ec);
            }
        }
    }
    fs::remove(journal_path(), ec);
    stats_.active_snapshots = 0;
    stats_.active_superblocks = 0;
    stats_.bytes_used = 0;
}

void DiskPrefixStore::wait_write_idle() {
    if (!writer_thread_.joinable()) return;
    std::unique_lock<std::mutex> lk(queue_mu_);
    idle_cv_.wait(lk, [&] { return queue_.empty() && !writer_busy_; });
}

void DiskPrefixStore::cleanup_tmp_files() {
    std::error_code ec;
    for (const fs::path& dir : {fs::path(cfg_.dir), fs::path(cfg_.dir) / "blocks", fs::path(cfg_.dir) / "ckpts"}) {
        if (!fs::is_directory(dir, ec)) continue;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string name = entry.path().filename().string();
            if (name.find(".tmp.") != std::string::npos) {
                fs::remove(entry.path(), ec);
            }
        }
    }
}

bool DiskPrefixStore::check_or_write_meta_header() {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"format_version\": " << kFormatVersion << ",\n"
        << "  \"model_fingerprint\": \"" << json_escape_simple(cfg_.model_fingerprint) << "\",\n"
        << "  \"num_kv_layers\": " << cfg_.num_kv_layers << ",\n"
        << "  \"page_tokens\": " << cfg_.page_tokens << ",\n"
        << "  \"recurrent_slab_bytes\": " << cfg_.recurrent_slab_bytes << ",\n"
        << "  \"kv_page_bytes_per_layer\": " << cfg_.kv_page_bytes_per_layer << ",\n"
        << "  \"idx_blocks_per_page\": " << cfg_.idx_blocks_per_page << "\n"
        << "}\n";
    const std::string expected = oss.str();

    std::error_code ec;
    const std::string mp = meta_path();
    if (fs::is_regular_file(mp, ec)) {
        std::ifstream ifs(mp, std::ios::binary);
        std::ostringstream existing;
        existing << ifs.rdbuf();
        if (existing.str() == expected) {
            return true;
        }
        // Incompatible header: wipe stale blocks/ckpts/journal cleanly
        std::printf("[DISK-CACHE] Compatibility header changed in '%s'; wiping stale cache\n",
                    cfg_.dir.c_str());
        for (const char* sub : {"blocks", "ckpts"}) {
            fs::path sp = fs::path(cfg_.dir) / sub;
            if (fs::is_directory(sp, ec)) {
                for (const auto& entry : fs::directory_iterator(sp, ec)) {
                    fs::remove(entry.path(), ec);
                }
            }
        }
        fs::remove(journal_path(), ec);
    }

    const std::string tmp = mp + ".tmp." + std::to_string(::getpid()) + "." +
                            std::to_string(tmp_seq_.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = write_all_fd(fd, expected.data(), expected.size());
    ::close(fd);
    if (ok && ::rename(tmp.c_str(), mp.c_str()) == 0) {
        return true;
    }
    ::unlink(tmp.c_str());
    return false;
}

void DiskPrefixStore::load_and_recover_journal(std::vector<DiskCheckpointRecord>& out) {
    out.clear();
    std::lock_guard<std::mutex> lk(mu_);
    ckpts_.clear();
    blocks_.clear();
    bytes_used_ = 0;
    next_ckpt_id_ = 1;

    bool need_compact = false;
    const std::string jp = journal_path();
    int fd = ::open(jp.c_str(), O_RDONLY);
    if (fd >= 0) {
        std::vector<uint8_t> body;
        for (;;) {
            JournalRecHeader rh{};
            ssize_t hn = ::read(fd, &rh, sizeof(rh));
            if (hn == 0) break;
            if (hn != static_cast<ssize_t>(sizeof(rh)) || rh.magic != kJournalMagic ||
                rh.version != 1 || rh.body_bytes > (256ULL << 20)) {
                need_compact = true;
                break;
            }
            body.resize(rh.body_bytes);
            if (rh.body_bytes > 0 && !read_all_fd(fd, body.data(), rh.body_bytes)) {
                need_compact = true;
                break;
            }
            if (crc32c_compute(body.data(), rh.body_bytes) != rh.body_crc32c) {
                need_compact = true;
                break;
            }

            size_t off = 0;
            if (rh.type == kRecPutCkpt) {
                DiskCheckpointRecord rec;
                uint8_t has_next = 0, is_det = 0, is_prio = 0, hit_stop = 0;
                uint32_t num_blocks = 0, num_tail = 0, cont_len = 0, pad = 0;
                uint64_t tok_len = 0;
                if (!consume_bytes(body.data(), body.size(), off, &rec.ckpt_id, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &tok_len, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &rec.token_hash.hi, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &rec.token_hash.lo, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &has_next, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &is_det, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &is_prio, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &hit_stop, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &rec.next_tok, 4) ||
                    !consume_bytes(body.data(), body.size(), off, &rec.last_used_tick, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &rec.hit_count, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &num_blocks, 4) ||
                    !consume_bytes(body.data(), body.size(), off, &num_tail, 4) ||
                    !consume_bytes(body.data(), body.size(), off, &cont_len, 4) ||
                    !consume_bytes(body.data(), body.size(), off, &pad, 4)) {
                    need_compact = true;
                    break;
                }
                rec.has_next_tok = (has_next != 0);
                rec.is_deterministic = (is_det != 0);
                rec.is_priority_boundary = (is_prio != 0);
                rec.det_hit_stop = (hit_stop != 0);
                rec.num_tail_pages = num_tail;
                rec.tokens.resize(static_cast<size_t>(tok_len));
                if (tok_len > 0 && !consume_bytes(body.data(), body.size(), off,
                                                  rec.tokens.data(), tok_len * sizeof(int32_t))) {
                    need_compact = true;
                    break;
                }
                rec.block_hashes.resize(num_blocks);
                for (uint32_t b = 0; b < num_blocks; ++b) {
                    if (!consume_bytes(body.data(), body.size(), off, &rec.block_hashes[b].hi, 8) ||
                        !consume_bytes(body.data(), body.size(), off, &rec.block_hashes[b].lo, 8)) {
                        need_compact = true;
                        break;
                    }
                }
                if (need_compact) break;
                rec.det_continuation.resize(cont_len);
                if (cont_len > 0 && !consume_bytes(body.data(), body.size(), off,
                                                   rec.det_continuation.data(), cont_len * sizeof(int32_t))) {
                    need_compact = true;
                    break;
                }
                if (rec.ckpt_id >= next_ckpt_id_) next_ckpt_id_ = rec.ckpt_id + 1;
                ckpts_[rec.ckpt_id] = std::move(rec);
            } else if (rh.type == kRecUpdateCont) {
                uint64_t cid = 0;
                uint8_t hit_stop = 0, pad[3]{};
                uint32_t cont_len = 0;
                if (!consume_bytes(body.data(), body.size(), off, &cid, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &hit_stop, 1) ||
                    !consume_bytes(body.data(), body.size(), off, pad, 3) ||
                    !consume_bytes(body.data(), body.size(), off, &cont_len, 4)) {
                    need_compact = true;
                    break;
                }
                std::vector<int32_t> cont(cont_len);
                if (cont_len > 0 && !consume_bytes(body.data(), body.size(), off,
                                                   cont.data(), cont_len * sizeof(int32_t))) {
                    need_compact = true;
                    break;
                }
                auto it = ckpts_.find(cid);
                if (it != ckpts_.end()) {
                    it->second.is_deterministic = true;
                    it->second.det_continuation = std::move(cont);
                    it->second.det_hit_stop = (hit_stop != 0);
                }
            } else if (rh.type == kRecDelCkpt) {
                uint64_t cid = 0;
                if (!consume_bytes(body.data(), body.size(), off, &cid, 8)) {
                    need_compact = true;
                    break;
                }
                ckpts_.erase(cid);
                need_compact = true;
            } else if (rh.type == kRecTouchCkpt) {
                uint64_t cid = 0, tick = 0, hits = 0;
                uint8_t prio = 0, has_next = 0, is_det = 0, pad = 0;
                int32_t next_tok = -1;
                if (!consume_bytes(body.data(), body.size(), off, &cid, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &tick, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &hits, 8) ||
                    !consume_bytes(body.data(), body.size(), off, &prio, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &has_next, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &is_det, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &pad, 1) ||
                    !consume_bytes(body.data(), body.size(), off, &next_tok, 4)) {
                    need_compact = true;
                    break;
                }
                auto it = ckpts_.find(cid);
                if (it != ckpts_.end()) {
                    it->second.last_used_tick = tick;
                    it->second.hit_count = hits;
                    if (prio) it->second.is_priority_boundary = true;
                    if (has_next && is_det) {
                        it->second.has_next_tok = true;
                        it->second.is_deterministic = true;
                        it->second.next_tok = next_tok;
                    }
                }
            }
        }
        ::close(fd);
    }

    // Verify all referenced .ckpt and .blk files exist on disk; drop incomplete entries.
    std::vector<uint64_t> bad_ids;
    std::unordered_set<std::string> live_ckpt_files;
    std::unordered_set<std::string> live_blk_files;
    std::error_code ec;

    for (auto& [cid, rec] : ckpts_) {
        const std::string cp = ckpt_path(cid);
        const uint64_t csz = get_file_size(cp);
        bool ok = (csz >= kHeaderBytes);
        if (ok) {
            for (const Hash128& bh : rec.block_hashes) {
                if (get_file_size(block_path(bh)) < kHeaderBytes) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            bad_ids.push_back(cid);
            continue;
        }
        rec.ckpt_file_bytes = csz;
        bytes_used_ += csz;
        live_ckpt_files.insert(ckpt_id_hex(cid) + ".ckpt");
        for (const Hash128& bh : rec.block_hashes) {
            auto& be = blocks_[bh];
            if (be.refcount == 0) {
                be.file_bytes = get_file_size(block_path(bh));
                bytes_used_ += be.file_bytes;
                live_blk_files.insert(bh.to_hex() + ".blk");
            }
            ++be.refcount;
        }
    }
    for (uint64_t cid : bad_ids) {
        ckpts_.erase(cid);
        need_compact = true;
    }

    // Remove orphan .ckpt and .blk files
    fs::path ckpt_dir = fs::path(cfg_.dir) / "ckpts";
    if (fs::is_directory(ckpt_dir, ec)) {
        for (const auto& entry : fs::directory_iterator(ckpt_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (live_ckpt_files.find(entry.path().filename().string()) == live_ckpt_files.end()) {
                fs::remove(entry.path(), ec);
            }
        }
    }
    fs::path blk_dir = fs::path(cfg_.dir) / "blocks";
    if (fs::is_directory(blk_dir, ec)) {
        for (const auto& entry : fs::directory_iterator(blk_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (live_blk_files.find(entry.path().filename().string()) == live_blk_files.end()) {
                fs::remove(entry.path(), ec);
            }
        }
    }

    if (need_compact) {
        compact_journal_locked();
    }

    out.reserve(ckpts_.size());
    for (const auto& [cid, rec] : ckpts_) {
        out.push_back(rec);
    }
}

static void encode_put_body(const DiskCheckpointRecord& rec, std::vector<uint8_t>& body) {
    body.clear();
    const uint64_t tok_len = rec.tokens.size();
    const uint8_t has_next = rec.has_next_tok ? 1 : 0;
    const uint8_t is_det = rec.is_deterministic ? 1 : 0;
    const uint8_t is_prio = rec.is_priority_boundary ? 1 : 0;
    const uint8_t hit_stop = rec.det_hit_stop ? 1 : 0;
    const uint32_t num_blocks = static_cast<uint32_t>(rec.block_hashes.size());
    const uint32_t num_tail = rec.num_tail_pages;
    const uint32_t cont_len = static_cast<uint32_t>(rec.det_continuation.size());
    const uint32_t pad = 0;

    append_bytes(body, &rec.ckpt_id, 8);
    append_bytes(body, &tok_len, 8);
    append_bytes(body, &rec.token_hash.hi, 8);
    append_bytes(body, &rec.token_hash.lo, 8);
    append_bytes(body, &has_next, 1);
    append_bytes(body, &is_det, 1);
    append_bytes(body, &is_prio, 1);
    append_bytes(body, &hit_stop, 1);
    append_bytes(body, &rec.next_tok, 4);
    append_bytes(body, &rec.last_used_tick, 8);
    append_bytes(body, &rec.hit_count, 8);
    append_bytes(body, &num_blocks, 4);
    append_bytes(body, &num_tail, 4);
    append_bytes(body, &cont_len, 4);
    append_bytes(body, &pad, 4);
    if (tok_len > 0) append_bytes(body, rec.tokens.data(), tok_len * sizeof(int32_t));
    for (const Hash128& bh : rec.block_hashes) {
        append_bytes(body, &bh.hi, 8);
        append_bytes(body, &bh.lo, 8);
    }
    if (cont_len > 0) append_bytes(body, rec.det_continuation.data(), cont_len * sizeof(int32_t));
}

static void write_journal_record(int fd, uint16_t type, const std::vector<uint8_t>& body) {
    JournalRecHeader rh{};
    rh.magic = kJournalMagic;
    rh.type = type;
    rh.version = 1;
    rh.body_bytes = static_cast<uint32_t>(body.size());
    rh.body_crc32c = crc32c_compute(body.data(), body.size());
    (void)write_all_fd(fd, &rh, sizeof(rh));
    if (!body.empty()) (void)write_all_fd(fd, body.data(), body.size());
}

void DiskPrefixStore::append_journal_put(const DiskCheckpointRecord& rec) {
    int fd = ::open(journal_path().c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    std::vector<uint8_t> body;
    encode_put_body(rec, body);
    write_journal_record(fd, kRecPutCkpt, body);
    ::close(fd);
}

void DiskPrefixStore::append_journal_touch(uint64_t ckpt_id, uint64_t tick, uint64_t hit_count,
                                           bool priority, bool has_next, bool is_det, int32_t next_tok) {
    int fd = ::open(journal_path().c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    std::vector<uint8_t> body;
    uint8_t prio = priority ? 1 : 0;
    uint8_t hn = has_next ? 1 : 0;
    uint8_t id = is_det ? 1 : 0;
    uint8_t pad = 0;
    append_bytes(body, &ckpt_id, 8);
    append_bytes(body, &tick, 8);
    append_bytes(body, &hit_count, 8);
    append_bytes(body, &prio, 1);
    append_bytes(body, &hn, 1);
    append_bytes(body, &id, 1);
    append_bytes(body, &pad, 1);
    append_bytes(body, &next_tok, 4);
    write_journal_record(fd, kRecTouchCkpt, body);
    ::close(fd);
}

void DiskPrefixStore::append_journal_cont(uint64_t ckpt_id, const std::vector<int32_t>& cont, bool hit_stop) {
    int fd = ::open(journal_path().c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    std::vector<uint8_t> body;
    uint8_t hs = hit_stop ? 1 : 0;
    uint8_t pad[3]{};
    uint32_t cl = static_cast<uint32_t>(cont.size());
    append_bytes(body, &ckpt_id, 8);
    append_bytes(body, &hs, 1);
    append_bytes(body, pad, 3);
    append_bytes(body, &cl, 4);
    if (cl > 0) append_bytes(body, cont.data(), cl * sizeof(int32_t));
    write_journal_record(fd, kRecUpdateCont, body);
    ::close(fd);
}

void DiskPrefixStore::append_journal_del(uint64_t ckpt_id) {
    int fd = ::open(journal_path().c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    std::vector<uint8_t> body;
    append_bytes(body, &ckpt_id, 8);
    write_journal_record(fd, kRecDelCkpt, body);
    ::close(fd);
}

void DiskPrefixStore::compact_journal_locked() {
    const std::string jp = journal_path();
    const std::string tmp = jp + ".tmp." + std::to_string(::getpid()) + "." +
                            std::to_string(tmp_seq_.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    std::vector<uint8_t> body;
    for (const auto& [cid, rec] : ckpts_) {
        encode_put_body(rec, body);
        write_journal_record(fd, kRecPutCkpt, body);
    }
    ::close(fd);
    if (::rename(tmp.c_str(), jp.c_str()) != 0) {
        ::unlink(tmp.c_str());
    }
    journal_ops_since_compact_ = 0;
    journal_dirty_ = false;
}

bool DiskPrefixStore::write_file_atomic_direct(const std::string& final_path,
                                               const void* data,
                                               size_t aligned_bytes) {
    const std::string tmp = final_path + ".tmp." + std::to_string(::getpid()) + "." +
                            std::to_string(tmp_seq_.fetch_add(1, std::memory_order_relaxed));
    bool direct = use_o_direct_;
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | (direct ? O_DIRECT : 0), 0644);
    if (fd < 0 && direct) {
        direct = false;
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) use_o_direct_ = false;
    }
    if (fd < 0) return false;

    bool ok = pwrite_all_fd(fd, data, aligned_bytes, 0);
    if (!ok && direct && (errno == EINVAL || errno == EFAULT)) {
        // Filesystem rejected O_DIRECT on write; fall back to buffered + DONTNEED
        ::close(fd);
        direct = false;
        use_o_direct_ = false;
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            ::unlink(tmp.c_str());
            return false;
        }
        ok = pwrite_all_fd(fd, data, aligned_bytes, 0);
    }
    if (!direct) fadvise_dontneed(fd);
    ::close(fd);
    if (ok && ::rename(tmp.c_str(), final_path.c_str()) == 0) {
        return true;
    }
    ::unlink(tmp.c_str());
    return false;
}

bool DiskPrefixStore::write_ckpt_atomic_streaming(
    const std::string& final_path,
    const void* hdr_and_tail, size_t hdr_and_tail_bytes,
    const void* recurrent_src, size_t recurrent_bytes,
    size_t recurrent_aligned_bytes,
    uint32_t& out_recurrent_crc)
{
    const std::string tmp = final_path + ".tmp." + std::to_string(::getpid()) + "." +
                            std::to_string(tmp_seq_.fetch_add(1, std::memory_order_relaxed));
    bool direct = use_o_direct_;
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | (direct ? O_DIRECT : 0), 0644);
    if (fd < 0 && direct) {
        direct = false;
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) use_o_direct_ = false;
    }
    if (fd < 0) return false;

    int last_err = 0;
    auto stream_body = [&](bool use_dir) -> bool {
        if (!pwrite_all_fd(fd, hdr_and_tail, hdr_and_tail_bytes, 0)) {
            last_err = errno;
            return false;
        }
        uint32_t crc = 0xFFFFFFFFu;
        const uint8_t* src = static_cast<const uint8_t*>(recurrent_src);
        size_t off = 0;
        const size_t chunk_cap = kStageBytes;
        (void)use_dir;
        const size_t buf_sz = std::min(chunk_cap, std::max<size_t>(4096, recurrent_aligned_bytes));
        void* aligned_chunk = nullptr;
        if (recurrent_aligned_bytes > 0) {
            if (::posix_memalign(&aligned_chunk, 4096, buf_sz) != 0 || !aligned_chunk) {
                last_err = ENOMEM;
                return false;
            }
        }
        bool ok = true;
        while (off < recurrent_aligned_bytes) {
            const size_t aligned_n = std::min(buf_sz, recurrent_aligned_bytes - off);
            const size_t valid_n = (off < recurrent_bytes) ? std::min(aligned_n, recurrent_bytes - off) : 0;
            if (valid_n > 0) {
                std::memcpy(aligned_chunk, src + off, valid_n);
                crc = crc32c_update(crc, aligned_chunk, valid_n);
            }
            if (valid_n < aligned_n) {
                std::memset(static_cast<uint8_t*>(aligned_chunk) + valid_n, 0, aligned_n - valid_n);
            }
            if (!pwrite_all_fd(fd, aligned_chunk, aligned_n,
                               static_cast<off_t>(hdr_and_tail_bytes + off))) {
                last_err = errno;
                ok = false;
                break;
            }
            off += aligned_n;
        }
        if (aligned_chunk) std::free(aligned_chunk);
        out_recurrent_crc = crc32c_final(crc);
        return ok;
    };

    bool ok = stream_body(direct);
    if (!ok && direct && (last_err == EINVAL || last_err == EFAULT)) {
        ::close(fd);
        direct = false;
        use_o_direct_ = false;
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            ::unlink(tmp.c_str());
            return false;
        }
        ok = stream_body(false);
    }
    if (ok) {
        // Seek back & finalize CheckpointHeader at offset 0 with exact recurrent_crc32c
        CheckpointHeader hdr{};
        std::memcpy(&hdr, hdr_and_tail, sizeof(hdr));
        hdr.recurrent_crc32c = out_recurrent_crc;
        hdr.header_crc32c = checkpoint_hdr_crc(hdr);
        void* hdr_page = nullptr;
        if (::posix_memalign(&hdr_page, 4096, kHeaderBytes) == 0 && hdr_page) {
            std::memset(hdr_page, 0, kHeaderBytes);
            std::memcpy(hdr_page, &hdr, sizeof(hdr));
            ok = pwrite_all_fd(fd, hdr_page, kHeaderBytes, 0);
            std::free(hdr_page);
        } else {
            ok = false;
        }
    }
    if (!direct) fadvise_dontneed(fd);
    ::close(fd);
    if (ok && ::rename(tmp.c_str(), final_path.c_str()) == 0) {
        return true;
    }
    ::unlink(tmp.c_str());
    return false;
}

bool DiskPrefixStore::pread_exact_direct(int fd, bool& is_direct, const std::string& path,
                                         void* buf, size_t bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = ::pread(fd, p + done, bytes - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (is_direct && (errno == EINVAL || errno == EFAULT)) {
                is_direct = false;
                use_o_direct_ = false;
                int nfd = ::open(path.c_str(), O_RDONLY);
                if (nfd < 0) return false;
                // Re-read from nfd into buf using dup2 so caller's fd stays valid
                ::dup2(nfd, fd);
                ::close(nfd);
                continue;
            }
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool DiskPrefixStore::write_superblock_file(const Hash128& h, uint8_t* slot_base, uint64_t& out_file_bytes) {
    SuperblockHeader hdr{};
    std::memcpy(hdr.magic, kSuperblockMagic, 8);
    hdr.version = kFormatVersion;
    hdr.num_pages = kSuperblockPages;
    hdr.num_layers = static_cast<uint32_t>(cfg_.num_kv_layers);
    hdr.idx_blocks_per_page = static_cast<uint32_t>(cfg_.idx_blocks_per_page);
    hdr.kv_page_bytes = cfg_.kv_page_bytes_per_layer;
    hdr.payload_bytes = sb_payload_bytes_;
    hdr.payload_aligned_bytes = sb_aligned_bytes_;
    hdr.hash_hi = h.hi;
    hdr.hash_lo = h.lo;
    if (sb_aligned_bytes_ > sb_payload_bytes_) {
        std::memset(slot_base + kHeaderBytes + sb_payload_bytes_, 0, sb_aligned_bytes_ - sb_payload_bytes_);
    }
    hdr.payload_crc32c = crc32c_compute(slot_base + kHeaderBytes, sb_payload_bytes_);
    hdr.header_crc32c = superblock_hdr_crc(hdr);

    std::memset(slot_base, 0, kHeaderBytes);
    std::memcpy(slot_base, &hdr, sizeof(hdr));

    const std::string bp = block_path(h);
    if (!write_file_atomic_direct(bp, slot_base, sb_file_bytes_)) {
        return false;
    }
    out_file_bytes = sb_file_bytes_;
    return true;
}

bool DiskPrefixStore::write_ckpt_file(
    const DiskCheckpointRecord& rec,
    uint8_t* tail_slot_base,
    size_t tail_payload_bytes,
    size_t tail_aligned_bytes,
    const void* pinned_recurrent,
    uint64_t& out_file_bytes)
{
    CheckpointHeader hdr{};
    std::memcpy(hdr.magic, kCheckpointMagic, 8);
    hdr.version = kFormatVersion;
    hdr.num_tail_pages = rec.num_tail_pages;
    hdr.num_layers = static_cast<uint32_t>(cfg_.num_kv_layers);
    hdr.idx_blocks_per_page = static_cast<uint32_t>(cfg_.idx_blocks_per_page);
    hdr.ckpt_id = rec.ckpt_id;
    hdr.token_len = rec.tokens.size();
    hdr.token_hash_hi = rec.token_hash.hi;
    hdr.token_hash_lo = rec.token_hash.lo;
    hdr.recurrent_bytes = cfg_.recurrent_slab_bytes;
    hdr.recurrent_aligned_bytes = recurrent_aligned_bytes_;
    hdr.tail_payload_bytes = tail_payload_bytes;
    hdr.tail_aligned_bytes = tail_aligned_bytes;

    if (tail_aligned_bytes > tail_payload_bytes) {
        std::memset(tail_slot_base + kHeaderBytes + tail_payload_bytes, 0,
                    tail_aligned_bytes - tail_payload_bytes);
    }
    hdr.tail_crc32c = crc32c_compute(tail_slot_base + kHeaderBytes, tail_payload_bytes);
    hdr.recurrent_crc32c = 0;
    hdr.header_crc32c = checkpoint_hdr_crc(hdr);

    std::memset(tail_slot_base, 0, kHeaderBytes);
    std::memcpy(tail_slot_base, &hdr, sizeof(hdr));

    uint32_t rec_crc = 0;
    const std::string cp = ckpt_path(rec.ckpt_id);
    if (!write_ckpt_atomic_streaming(cp, tail_slot_base, kHeaderBytes + tail_aligned_bytes,
                                     pinned_recurrent, cfg_.recurrent_slab_bytes,
                                     recurrent_aligned_bytes_, rec_crc)) {
        return false;
    }
    out_file_bytes = kHeaderBytes + tail_aligned_bytes + recurrent_aligned_bytes_;
    return true;
}

bool DiskPrefixStore::read_superblock_file(const Hash128& h, uint8_t* slot_base, size_t max_bytes) {
    if (max_bytes < sb_file_bytes_) return false;
    const std::string bp = block_path(h);
    bool direct = use_o_direct_;
    int fd = ::open(bp.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd < 0 && direct) {
        direct = false;
        fd = ::open(bp.c_str(), O_RDONLY);
        if (fd >= 0) use_o_direct_ = false;
    }
    if (fd < 0) return false;

    const bool io_ok = pread_exact_direct(fd, direct, bp, slot_base, sb_file_bytes_, 0);
    if (!direct) fadvise_dontneed(fd);
    ::close(fd);
    if (!io_ok) return false;

    SuperblockHeader hdr{};
    std::memcpy(&hdr, slot_base, sizeof(hdr));
    if (std::memcmp(hdr.magic, kSuperblockMagic, 8) != 0 ||
        hdr.version != kFormatVersion ||
        hdr.num_pages != kSuperblockPages ||
        hdr.num_layers != static_cast<uint32_t>(cfg_.num_kv_layers) ||
        hdr.idx_blocks_per_page != static_cast<uint32_t>(cfg_.idx_blocks_per_page) ||
        hdr.kv_page_bytes != cfg_.kv_page_bytes_per_layer ||
        hdr.payload_bytes != sb_payload_bytes_ ||
        hdr.payload_aligned_bytes != sb_aligned_bytes_ ||
        hdr.hash_hi != h.hi || hdr.hash_lo != h.lo ||
        superblock_hdr_crc(hdr) != hdr.header_crc32c) {
        return false;
    }
    if (crc32c_compute(slot_base + kHeaderBytes, sb_payload_bytes_) != hdr.payload_crc32c) {
        return false;
    }
    return true;
}

uint64_t DiskPrefixStore::save_checkpoint(
    const int32_t* tokens,
    size_t len,
    const std::vector<int32_t>& phys_pages,
    const void* pinned_recurrent,
    uint64_t last_used_tick,
    uint64_t hit_count,
    bool is_priority_boundary,
    bool has_next_tok,
    int32_t next_tok,
    bool is_deterministic,
    const std::vector<int32_t>& det_continuation,
    bool det_hit_stop,
    hipStream_t stream,
    bool sync_writer)
{
    if (!open_ || !tokens || len == 0 || !pinned_recurrent) return 0;
    const size_t total_pages = (len + static_cast<size_t>(cfg_.page_tokens) - 1) /
                               static_cast<size_t>(cfg_.page_tokens);
    if (phys_pages.size() < total_pages) return 0;

    auto t0 = std::chrono::steady_clock::now();

    // Wait for any previous background write using io_write_slot_ before touching it.
    wait_write_idle();

    const size_t n_blocks = num_finalized_blocks(len);
    const size_t tail_start_page = n_blocks * kSuperblockPages;
    const size_t n_tail_pages = total_pages - tail_start_page;
    const size_t tail_payload_bytes = n_tail_pages * page_bytes_all_layers_;
    const size_t tail_aligned_bytes = align_up_4k(tail_payload_bytes);
    const size_t tail_file_bytes = kHeaderBytes + tail_aligned_bytes;

    std::vector<Hash128> block_hashes(n_blocks);
    std::vector<size_t> missing_indices;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t key_len = superblock_tokens_ * (b + 1) + 1;
            block_hashes[b] = hash_tokens_128(tokens, key_len);
            if (blocks_.find(block_hashes[b]) == blocks_.end()) {
                missing_indices.push_back(b);
            }
        }
    }
    // Deduplicate missing superblock hashes within the same checkpoint (e.g. identical repeated chunks)
    std::vector<size_t> unique_missing;
    {
        std::unordered_set<Hash128, Hash128Hasher> seen;
        for (size_t b : missing_indices) {
            if (seen.insert(block_hashes[b]).second) {
                unique_missing.push_back(b);
            }
        }
    }

    uint64_t ckpt_id = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ckpt_id = next_ckpt_id_++;
    }

    DiskCheckpointRecord rec;
    rec.ckpt_id = ckpt_id;
    rec.tokens.assign(tokens, tokens + len);
    rec.token_hash = hash_tokens_128(tokens, len);
    rec.last_used_tick = last_used_tick;
    rec.hit_count = hit_count;
    rec.is_priority_boundary = is_priority_boundary;
    rec.has_next_tok = has_next_tok;
    rec.next_tok = next_tok;
    rec.is_deterministic = is_deterministic;
    rec.det_continuation = det_continuation;
    rec.det_hit_stop = det_hit_stop;
    rec.block_hashes = std::move(block_hashes);
    rec.num_tail_pages = static_cast<uint32_t>(n_tail_pages);

    const bool small_delta_fits_async =
        (unique_missing.size() * sb_file_bytes_ + tail_file_bytes <= kStageBytes) &&
        (unique_missing.size() * kSuperblockPages + n_tail_pages <= (kPageListBytes / sizeof(int32_t)));

    WriteTask task;
    task.is_save = true;
    task.rec = std::move(rec);
    task.pinned_recurrent = pinned_recurrent;
    task.has_tail_in_buf = true;
    task.tail_payload_bytes = tail_payload_bytes;
    task.tail_aligned_bytes = tail_aligned_bytes;

    if (small_delta_fits_async) {
        // Fast async path: gather missing superblocks + inline tail into io_write_slot_ in 1 burst!
        int page_cursor = 0;
        size_t buf_cursor = 0;
        for (size_t b : unique_missing) {
            const size_t src_p = b * kSuperblockPages;
            std::memcpy(io_write_slot_.phys_list_host + page_cursor,
                        phys_pages.data() + static_cast<std::ptrdiff_t>(src_p),
                        kSuperblockPages * sizeof(int32_t));
            kv_gather_pages_all_layers_gpu(
                cfg_.d_k_layer_ptrs, cfg_.d_v_layer_ptrs, cfg_.d_idx_layer_ptrs,
                io_write_slot_.phys_list_dev + page_cursor,
                kSuperblockPages, cfg_.num_kv_layers,
                cfg_.kv_page_bytes_per_layer, cfg_.idx_blocks_per_page,
                io_write_slot_.dev + buf_cursor + kHeaderBytes, stream);
            task.pending_blocks.push_back(PendingBlockWrite{task.rec.block_hashes[b], buf_cursor});
            page_cursor += kSuperblockPages;
            buf_cursor += sb_file_bytes_;
        }
        task.tail_buf_offset = buf_cursor;
        std::memcpy(io_write_slot_.phys_list_host + page_cursor,
                    phys_pages.data() + static_cast<std::ptrdiff_t>(tail_start_page),
                    n_tail_pages * sizeof(int32_t));
        kv_gather_pages_all_layers_gpu(
            cfg_.d_k_layer_ptrs, cfg_.d_v_layer_ptrs, cfg_.d_idx_layer_ptrs,
            io_write_slot_.phys_list_dev + page_cursor,
            static_cast<int>(n_tail_pages), cfg_.num_kv_layers,
            cfg_.kv_page_bytes_per_layer, cfg_.idx_blocks_per_page,
            io_write_slot_.dev + buf_cursor + kHeaderBytes, stream);
        HIP_CHECK(hipEventRecord(gather_ev_, stream));
        HIP_CHECK(hipEventSynchronize(gather_ev_));

        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_save_ckpt_id_ = ckpt_id;
        }
        enqueue_task(std::move(task));
        if (sync_writer) {
            wait_write_idle();
        }
    } else {
        // Large delta path: double-buffered streaming of missing superblocks across stage_[0..1]
        // overlapping GPU gather of batch c+1 with CPU CRC32C + O_DIRECT pwrite of batch c.
        std::vector<std::pair<Hash128, uint64_t>> written_blocks;
        written_blocks.reserve(unique_missing.size());
        const size_t step = static_cast<size_t>(max_sb_per_slot_);
        const size_t total_batches = (unique_missing.size() + step - 1) / step;

        auto launch_batch = [&](size_t batch_idx, int slot_idx) {
            const size_t start = batch_idx * step;
            const size_t end = std::min(unique_missing.size(), start + step);
            StageSlot& s = stage_[slot_idx];
            int p_off = 0;
            size_t b_off = 0;
            for (size_t idx = start; idx < end; ++idx) {
                const size_t b = unique_missing[idx];
                std::memcpy(s.phys_list_host + p_off,
                            phys_pages.data() + static_cast<std::ptrdiff_t>(b * kSuperblockPages),
                            kSuperblockPages * sizeof(int32_t));
                kv_gather_pages_all_layers_gpu(
                    cfg_.d_k_layer_ptrs, cfg_.d_v_layer_ptrs, cfg_.d_idx_layer_ptrs,
                    s.phys_list_dev + p_off,
                    kSuperblockPages, cfg_.num_kv_layers,
                    cfg_.kv_page_bytes_per_layer, cfg_.idx_blocks_per_page,
                    s.dev + b_off + kHeaderBytes, stream);
                p_off += kSuperblockPages;
                b_off += sb_file_bytes_;
            }
            HIP_CHECK(hipEventRecord(s.ev, stream));
        };

        if (total_batches > 0) {
            launch_batch(0, 0);
        }
        bool blocks_ok = true;
        for (size_t bi = 0; bi < total_batches; ++bi) {
            const int cur = static_cast<int>(bi & 1u);
            if (bi + 1 < total_batches) {
                launch_batch(bi + 1, cur ^ 1);
            }
            HIP_CHECK(hipEventSynchronize(stage_[cur].ev));
            const size_t start = bi * step;
            const size_t end = std::min(unique_missing.size(), start + step);
            size_t b_off = 0;
            for (size_t idx = start; idx < end; ++idx) {
                const size_t b = unique_missing[idx];
                uint64_t fbytes = 0;
                if (!write_superblock_file(task.rec.block_hashes[b],
                                           stage_[cur].host + b_off, fbytes)) {
                    blocks_ok = false;
                } else {
                    written_blocks.emplace_back(task.rec.block_hashes[b], fbytes);
                }
                b_off += sb_file_bytes_;
            }
        }
        if (!blocks_ok) {
            return 0;
        }
        // Register freshly written blocks in table before writing .ckpt (so GC tracks them properly)
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& [h, fb] : written_blocks) {
                auto& be = blocks_[h];
                if (be.refcount == 0) {
                    be.file_bytes = fb;
                    bytes_used_ += fb;
                }
            }
        }

        // Gather inline tail into io_write_slot_ and hand .ckpt + journal write to writer thread
        task.tail_buf_offset = 0;
        std::memcpy(io_write_slot_.phys_list_host,
                    phys_pages.data() + static_cast<std::ptrdiff_t>(tail_start_page),
                    n_tail_pages * sizeof(int32_t));
        kv_gather_pages_all_layers_gpu(
            cfg_.d_k_layer_ptrs, cfg_.d_v_layer_ptrs, cfg_.d_idx_layer_ptrs,
            io_write_slot_.phys_list_dev,
            static_cast<int>(n_tail_pages), cfg_.num_kv_layers,
            cfg_.kv_page_bytes_per_layer, cfg_.idx_blocks_per_page,
            io_write_slot_.dev + kHeaderBytes, stream);
        HIP_CHECK(hipEventRecord(gather_ev_, stream));
        HIP_CHECK(hipEventSynchronize(gather_ev_));

        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_save_ckpt_id_ = ckpt_id;
        }
        enqueue_task(std::move(task));
        if (sync_writer) {
            wait_write_idle();
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.total_save_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return ckpt_id;
}

bool DiskPrefixStore::restore_checkpoint(
    uint64_t ckpt_id,
    const std::vector<int32_t>& new_phys_pages,
    void* d_recurrent_slab,
    hipStream_t stream)
{
    if (!open_ || !d_recurrent_slab) return false;
    wait_write_idle();

    DiskCheckpointRecord rec;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ckpts_.find(ckpt_id);
        if (it == ckpts_.end()) return false;
        rec = it->second;
    }

    const size_t n_blocks = rec.block_hashes.size();
    const size_t tail_start_page = n_blocks * kSuperblockPages;
    const size_t n_tail_pages = rec.num_tail_pages;
    const size_t total_pages = tail_start_page + n_tail_pages;
    if (new_phys_pages.size() < total_pages) return false;

    const size_t tail_payload_bytes = n_tail_pages * page_bytes_all_layers_;
    const size_t tail_aligned_bytes = align_up_4k(tail_payload_bytes);
    const size_t tail_file_bytes = kHeaderBytes + tail_aligned_bytes;
    if (tail_file_bytes > kStageBytes) return false;

    auto t0 = std::chrono::steady_clock::now();
    auto handle_corrupt = [&](int fd_to_close, const char* reason) -> bool {
        if (fd_to_close >= 0) ::close(fd_to_close);
        (void)hipStreamSynchronize(stream);
        std::fprintf(stderr, "[DISK-CACHE] Corrupt checkpoint %s (%s); evicting & falling back to cold prefill\n",
                     ckpt_id_hex(ckpt_id).c_str(), reason);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.corruption_fallbacks;
        }
        (void)delete_checkpoint(ckpt_id, /*write_journal=*/true);
        return false;
    };

    // 1. Open .ckpt and read header + inline tail pages into stage_[0]
    const std::string cp = ckpt_path(ckpt_id);
    bool direct = use_o_direct_;
    int fd = ::open(cp.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd < 0 && direct) {
        direct = false;
        fd = ::open(cp.c_str(), O_RDONLY);
        if (fd >= 0) use_o_direct_ = false;
    }
    if (fd < 0) return handle_corrupt(-1, "open failed");

    if (!pread_exact_direct(fd, direct, cp, stage_[0].host, tail_file_bytes, 0)) {
        return handle_corrupt(fd, "tail pread failed");
    }

    CheckpointHeader hdr{};
    std::memcpy(&hdr, stage_[0].host, sizeof(hdr));
    if (std::memcmp(hdr.magic, kCheckpointMagic, 8) != 0 ||
        hdr.version != kFormatVersion ||
        hdr.ckpt_id != ckpt_id ||
        hdr.num_tail_pages != n_tail_pages ||
        hdr.num_layers != static_cast<uint32_t>(cfg_.num_kv_layers) ||
        hdr.idx_blocks_per_page != static_cast<uint32_t>(cfg_.idx_blocks_per_page) ||
        hdr.recurrent_bytes != cfg_.recurrent_slab_bytes ||
        hdr.recurrent_aligned_bytes != recurrent_aligned_bytes_ ||
        hdr.tail_payload_bytes != tail_payload_bytes ||
        hdr.tail_aligned_bytes != tail_aligned_bytes ||
        hdr.token_len != rec.tokens.size() ||
        hdr.token_hash_hi != rec.token_hash.hi ||
        hdr.token_hash_lo != rec.token_hash.lo ||
        checkpoint_hdr_crc(hdr) != hdr.header_crc32c) {
        return handle_corrupt(fd, "checkpoint header mismatch/CRC");
    }

    if (crc32c_compute(stage_[0].host + kHeaderBytes, tail_payload_bytes) != hdr.tail_crc32c) {
        return handle_corrupt(fd, "tail CRC32C mismatch");
    }

    // Scatter inline tail pages on GPU while we prepare recurrent slab streaming
    if (n_tail_pages > 0) {
        std::memcpy(stage_[0].phys_list_host,
                    new_phys_pages.data() + static_cast<std::ptrdiff_t>(tail_start_page),
                    n_tail_pages * sizeof(int32_t));
        kv_scatter_pages_all_layers_gpu(
            cfg_.d_k_layer_ptrs, cfg_.d_v_layer_ptrs, cfg_.d_idx_layer_ptrs,
            stage_[0].phys_list_dev,
            static_cast<int>(n_tail_pages), cfg_.num_kv_layers,
            cfg_.kv_page_bytes_per_layer, cfg_.idx_blocks_per_page,
            stage_[0].dev + kHeaderBytes, stream);
        HIP_CHECK(hipEventRecord(stage_[0].ev, stream));
    }

    // 2. Stream recurrent slab in 8 MiB double-buffered chunks overlapping pread + CRC32C + H2D DMA
    if (recurrent_aligned_bytes_ > 0) {
        if (n_tail_pages > 0) {
            // Ensure slot 0 tail scatter is finished before overwriting stage_[0] with chunk 0
            HIP_CHECK(hipEventSynchronize(stage_[0].ev));
        }
        uint32_t run_crc = 0xFFFFFFFFu;
        const size_t num_chunks = (recurrent_aligned_bytes_ + kStageBytes - 1) / kStageBytes;
        bool slot_in_flight[2] = {false, false};
        for (size_t ci = 0; ci < num_chunks; ++ci) {
            const int cur = static_cast<int>(ci & 1u);
            if (slot_in_flight[cur]) {
                HIP_CHECK(hipEventSynchronize(stage_[cur].ev));
                slot_in_flight[cur] = false;
            }
            const size_t off = ci * kStageBytes;
            const size_t aligned_n = std::min(kStageBytes, recurrent_aligned_bytes_ - off);
            const size_t valid_n = (off < cfg_.recurrent_slab_bytes)
                ? std::min(aligned_n, cfg_.recurrent_slab_bytes - off)
                : 0u;
            if (!pread_exact_direct(fd, direct, cp, stage_[cur].host, aligned_n,
                                    static_cast<off_t>(tail_file_bytes + off))) {
                return handle_corrupt(fd, "recurrent pread failed");
            }
            if (valid_n > 0) {
                run_crc = crc32c_update(run_crc, stage_[cur].host, valid_n);
                HIP_CHECK(hipMemcpyAsync(static_cast<uint8_t*>(d_recurrent_slab) + off,
                                         stage_[cur].dev, valid_n, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipEventRecord(stage_[cur].ev, stream));
                slot_in_flight[cur] = true;
            }
        }
        for (int s = 0; s < 2; ++s) {
            if (slot_in_flight[s]) {
                HIP_CHECK(hipEventSynchronize(stage_[s].ev));
            }
        }
        if (crc32c_final(run_crc) != hdr.recurrent_crc32c) {
            return handle_corrupt(fd, "recurrent CRC32C mismatch");
        }
    } else if (n_tail_pages > 0) {
        HIP_CHECK(hipEventSynchronize(stage_[0].ev));
    }

    if (!direct) fadvise_dontneed(fd);
    ::close(fd);

    // 3. Stream finalized 16-page superblocks double-buffered across stage_[0..1]
    const size_t step = static_cast<size_t>(max_sb_per_slot_);
    const size_t total_batches = (n_blocks + step - 1) / step;
    bool slot_in_flight[2] = {false, false};
    for (size_t bi = 0; bi < total_batches; ++bi) {
        const int cur = static_cast<int>(bi & 1u);
        if (slot_in_flight[cur]) {
            HIP_CHECK(hipEventSynchronize(stage_[cur].ev));
            slot_in_flight[cur] = false;
        }
        const size_t start = bi * step;
        const size_t end = std::min(n_blocks, start + step);
        StageSlot& s = stage_[cur];
        int p_off = 0;
        size_t b_off = 0;
        for (size_t b = start; b < end; ++b) {
            if (!read_superblock_file(rec.block_hashes[b], s.host + b_off, kStageBytes - b_off)) {
                return handle_corrupt(-1, "superblock missing/CRC32C mismatch");
            }
            std::memcpy(s.phys_list_host + p_off,
                        new_phys_pages.data() + static_cast<std::ptrdiff_t>(b * kSuperblockPages),
                        kSuperblockPages * sizeof(int32_t));
            kv_scatter_pages_all_layers_gpu(
                cfg_.d_k_layer_ptrs, cfg_.d_v_layer_ptrs, cfg_.d_idx_layer_ptrs,
                s.phys_list_dev + p_off,
                kSuperblockPages, cfg_.num_kv_layers,
                cfg_.kv_page_bytes_per_layer, cfg_.idx_blocks_per_page,
                s.dev + b_off + kHeaderBytes, stream);
            p_off += kSuperblockPages;
            b_off += sb_file_bytes_;
        }
        HIP_CHECK(hipEventRecord(s.ev, stream));
        slot_in_flight[cur] = true;
    }
    for (int s = 0; s < 2; ++s) {
        if (slot_in_flight[s]) {
            HIP_CHECK(hipEventSynchronize(stage_[s].ev));
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.total_restore_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return true;
}

void DiskPrefixStore::touch_checkpoint(uint64_t ckpt_id,
                                       uint64_t last_used_tick,
                                       uint64_t hit_count,
                                       bool is_priority_boundary,
                                       bool has_next_tok,
                                       int32_t next_tok,
                                       bool is_deterministic) {
    if (!open_ || ckpt_id == 0) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ckpts_.find(ckpt_id);
        if (it != ckpts_.end()) {
            it->second.last_used_tick = last_used_tick;
            it->second.hit_count = hit_count;
            if (is_priority_boundary) it->second.is_priority_boundary = true;
            if (has_next_tok && is_deterministic) {
                it->second.has_next_tok = true;
                it->second.is_deterministic = true;
                it->second.next_tok = next_tok;
            }
        }
    }
    // Always enqueue onto the single FIFO writer thread so metadata updates racing
    // an in-flight async save_checkpoint are applied right after the save commits.
    WriteTask task;
    task.is_touch = true;
    task.rec.ckpt_id = ckpt_id;
    task.rec.last_used_tick = last_used_tick;
    task.rec.hit_count = hit_count;
    task.rec.is_priority_boundary = is_priority_boundary;
    task.rec.has_next_tok = has_next_tok;
    task.rec.next_tok = next_tok;
    task.rec.is_deterministic = is_deterministic;
    enqueue_task(std::move(task));
}

void DiskPrefixStore::update_continuation(uint64_t ckpt_id,
                                          const std::vector<int32_t>& generated_tokens,
                                          bool hit_stop_token) {
    if (!open_ || ckpt_id == 0 || generated_tokens.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ckpts_.find(ckpt_id);
        if (it != ckpts_.end()) {
            it->second.is_deterministic = true;
            it->second.det_continuation = generated_tokens;
            it->second.det_hit_stop = hit_stop_token;
        }
    }
    WriteTask task;
    task.is_cont = true;
    task.rec.ckpt_id = ckpt_id;
    task.rec.det_continuation = generated_tokens;
    task.rec.det_hit_stop = hit_stop_token;
    enqueue_task(std::move(task));
}

bool DiskPrefixStore::delete_checkpoint(uint64_t ckpt_id, bool write_journal) {
    if (!open_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ckpts_.find(ckpt_id);
    if (it == ckpts_.end()) return false;

    const std::string cp = ckpt_path(ckpt_id);
    ::unlink(cp.c_str());
    if (bytes_used_ >= it->second.ckpt_file_bytes) {
        bytes_used_ -= it->second.ckpt_file_bytes;
    } else {
        bytes_used_ = 0;
    }

    for (const Hash128& bh : it->second.block_hashes) {
        auto bit = blocks_.find(bh);
        if (bit == blocks_.end()) continue;
        if (bit->second.refcount > 0 && --bit->second.refcount == 0) {
            const std::string bp = block_path(bh);
            ::unlink(bp.c_str());
            if (bytes_used_ >= bit->second.file_bytes) {
                bytes_used_ -= bit->second.file_bytes;
            } else {
                bytes_used_ = 0;
            }
            blocks_.erase(bit);
        }
    }
    ckpts_.erase(it);
    ++stats_.snapshots_evicted;
    stats_.active_snapshots = ckpts_.size();
    stats_.active_superblocks = blocks_.size();
    stats_.bytes_used = bytes_used_;
    journal_dirty_ = true;
    ++journal_ops_since_compact_;

    if (write_journal) {
        append_journal_del(ckpt_id);
        if (journal_ops_since_compact_ >= 32) {
            compact_journal_locked();
        }
    }
    return true;
}

bool DiskPrefixStore::evict_one_locked(uint64_t protected_ckpt_id) {
    if (ckpts_.empty()) return false;
    uint64_t best_id = 0;
    std::tuple<int, uint64_t, uint64_t, uint64_t> best_key{};
    bool found = false;
    for (const auto& [cid, rec] : ckpts_) {
        if (cid == protected_ckpt_id) continue;
        const bool reusable = !rec.det_continuation.empty() || rec.hit_count > 0;
        const int tier = rec.is_priority_boundary ? 2 : (reusable ? 1 : 0);
        const auto key = std::make_tuple(tier, rec.hit_count, rec.last_used_tick, cid);
        if (!found || key < best_key) {
            found = true;
            best_key = key;
            best_id = cid;
        }
    }
    if (!found) return false;

    auto it = ckpts_.find(best_id);
    ::unlink(ckpt_path(best_id).c_str());
    if (bytes_used_ >= it->second.ckpt_file_bytes) bytes_used_ -= it->second.ckpt_file_bytes;
    else bytes_used_ = 0;

    for (const Hash128& bh : it->second.block_hashes) {
        auto bit = blocks_.find(bh);
        if (bit == blocks_.end()) continue;
        if (bit->second.refcount > 0 && --bit->second.refcount == 0) {
            ::unlink(block_path(bh).c_str());
            if (bytes_used_ >= bit->second.file_bytes) bytes_used_ -= bit->second.file_bytes;
            else bytes_used_ = 0;
            blocks_.erase(bit);
        }
    }
    ckpts_.erase(it);
    append_journal_del(best_id);
    ++stats_.snapshots_evicted;
    journal_dirty_ = true;
    ++journal_ops_since_compact_;
    return true;
}

void DiskPrefixStore::enforce_quota_locked(uint64_t protected_ckpt_id) {
    if (cfg_.max_bytes == 0) return;
    bool evicted_any = false;
    while (bytes_used_ > cfg_.max_bytes) {
        if (!evict_one_locked(protected_ckpt_id)) break;
        evicted_any = true;
    }
    if (evicted_any && journal_ops_since_compact_ >= 16) {
        compact_journal_locked();
    }
    stats_.active_snapshots = ckpts_.size();
    stats_.active_superblocks = blocks_.size();
    stats_.bytes_used = bytes_used_;
}

void DiskPrefixStore::enqueue_task(WriteTask task) {
    std::lock_guard<std::mutex> lk(queue_mu_);
    queue_.push_back(std::move(task));
    queue_cv_.notify_one();
}

void DiskPrefixStore::writer_loop() {
    for (;;) {
        WriteTask task;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [&] { return writer_stop_ || !queue_.empty(); });
            if (queue_.empty() && writer_stop_) return;
            task = std::move(queue_.front());
            queue_.pop_front();
            writer_busy_ = true;
        }
        execute_write_task(task);
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            writer_busy_ = false;
            if (queue_.empty()) idle_cv_.notify_all();
        }
    }
}

void DiskPrefixStore::execute_write_task(const WriteTask& task) {
    if (task.is_touch) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ckpts_.find(task.rec.ckpt_id);
        if (it == ckpts_.end()) return;
        it->second.last_used_tick = std::max(it->second.last_used_tick, task.rec.last_used_tick);
        it->second.hit_count = std::max(it->second.hit_count, task.rec.hit_count);
        if (task.rec.is_priority_boundary) it->second.is_priority_boundary = true;
        if (task.rec.has_next_tok && task.rec.is_deterministic) {
            it->second.has_next_tok = true;
            it->second.is_deterministic = true;
            it->second.next_tok = task.rec.next_tok;
        }
        append_journal_touch(it->second.ckpt_id, it->second.last_used_tick, it->second.hit_count,
                             it->second.is_priority_boundary, it->second.has_next_tok,
                             it->second.is_deterministic, it->second.next_tok);
        return;
    }
    if (task.is_cont) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ckpts_.find(task.rec.ckpt_id);
        if (it == ckpts_.end()) return;
        it->second.is_deterministic = true;
        it->second.det_continuation = task.rec.det_continuation;
        it->second.det_hit_stop = task.rec.det_hit_stop;
        append_journal_cont(task.rec.ckpt_id, task.rec.det_continuation, task.rec.det_hit_stop);
        return;
    }
    if (!task.is_save) return;

    auto clear_pending = [&] {
        std::lock_guard<std::mutex> lk(mu_);
        if (pending_save_ckpt_id_ == task.rec.ckpt_id) {
            pending_save_ckpt_id_ = 0;
        }
    };

    // 1. Write any pending superblocks gathered into io_write_slot_
    std::vector<std::pair<Hash128, uint64_t>> new_blocks;
    new_blocks.reserve(task.pending_blocks.size());
    for (const auto& pb : task.pending_blocks) {
        uint64_t fb = 0;
        if (!write_superblock_file(pb.hash, io_write_slot_.host + pb.buf_offset, fb)) {
            clear_pending();
            return;
        }
        new_blocks.emplace_back(pb.hash, fb);
    }

    // 2. Write .ckpt file (header + tail from io_write_slot_ + streamed recurrent slab)
    uint64_t ckpt_bytes = 0;
    if (!write_ckpt_file(task.rec,
                         io_write_slot_.host + task.tail_buf_offset,
                         task.tail_payload_bytes,
                         task.tail_aligned_bytes,
                         task.pinned_recurrent,
                         ckpt_bytes)) {
        clear_pending();
        return;
    }

    // 3. Commit to in-memory tables, append journal, enforce quota
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_save_ckpt_id_ == task.rec.ckpt_id) {
        pending_save_ckpt_id_ = 0;
    }
    for (const auto& [h, fb] : new_blocks) {
        auto& be = blocks_[h];
        if (be.refcount == 0) {
            be.file_bytes = fb;
            bytes_used_ += fb;
        }
    }

    DiskCheckpointRecord committed = task.rec;
    committed.ckpt_file_bytes = ckpt_bytes;
    for (const Hash128& bh : committed.block_hashes) {
        auto& be = blocks_[bh];
        ++be.refcount;
    }
    bytes_used_ += ckpt_bytes;
    ckpts_[committed.ckpt_id] = committed;
    append_journal_put(committed);
    ++stats_.snapshots_saved;

    enforce_quota_locked(protected_ckpt_id_.load(std::memory_order_acquire));
}

bool DiskPrefixStore::has_checkpoint(uint64_t ckpt_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_save_ckpt_id_ == ckpt_id || ckpts_.find(ckpt_id) != ckpts_.end();
}

DiskStoreStats DiskPrefixStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    DiskStoreStats s = stats_;
    s.active_snapshots = ckpts_.size();
    s.active_superblocks = blocks_.size();
    s.bytes_used = bytes_used_;
    s.bytes_max = cfg_.max_bytes;
    return s;
}

void DiskPrefixStore::reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    stats_.snapshots_saved = 0;
    stats_.snapshots_evicted = 0;
    stats_.corruption_fallbacks = 0;
    stats_.total_save_ms = 0.0;
    stats_.total_restore_ms = 0.0;
    stats_.active_snapshots = ckpts_.size();
    stats_.active_superblocks = blocks_.size();
    stats_.bytes_used = bytes_used_;
    stats_.bytes_max = cfg_.max_bytes;
}

}  // namespace qwen4
