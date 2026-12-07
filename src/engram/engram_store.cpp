#include "engram/engram_store.hpp"
#include "core/hip_utils.hpp"
#include "kernels/exl3_codebook.cuh"

#include <fcntl.h>
#include <immintrin.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace qwen4 {

namespace {

inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
    return static_cast<int>(syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
    return static_cast<int>(syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}

// Fast 64-bit splitmix hash matching deterministic multi-head n-gram hashing
inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Convert 8 BF16 values (uint16_t) to 8 FP32 values using AVX2 bit shift (<< 16).
inline __m256 bf16x8_to_f32x8(const uint16_t* ptr) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    __m256i i32 = _mm256_cvtepu16_epi32(h);
    __m256i shifted = _mm256_slli_epi32(i32, 16);
    return _mm256_castsi256_ps(shifted);
}

}  // namespace

// ============================================================================
// FlatKeyMap (open addressing with backward-shift deletion, zero mallocs)
// ============================================================================
void FlatKeyMap::init(size_t max_entries) {
    size_t cap = 64;
    const size_t min_cap = std::max<size_t>(64, max_entries * 2);
    while (cap < min_cap) cap <<= 1;
    keys_.assign(cap, kEmptyKey);
    vals_.assign(cap, kNotFound);
    mask_ = cap - 1;
    size_ = 0;
}

void FlatKeyMap::clear() {
    std::fill(keys_.begin(), keys_.end(), kEmptyKey);
    size_ = 0;
}

uint32_t FlatKeyMap::find(uint64_t key) const {
    size_t idx = hash_key(key) & mask_;
    while (true) {
        uint64_t k = keys_[idx];
        if (k == key) return vals_[idx];
        if (k == kEmptyKey) return kNotFound;
        idx = (idx + 1) & mask_;
    }
}

void FlatKeyMap::insert(uint64_t key, uint32_t value) {
    size_t idx = hash_key(key) & mask_;
    while (true) {
        uint64_t k = keys_[idx];
        if (k == kEmptyKey) {
            keys_[idx] = key;
            vals_[idx] = value;
            ++size_;
            return;
        }
        if (k == key) {
            vals_[idx] = value;
            return;
        }
        idx = (idx + 1) & mask_;
    }
}

bool FlatKeyMap::erase(uint64_t key) {
    size_t idx = hash_key(key) & mask_;
    while (true) {
        uint64_t k = keys_[idx];
        if (k == kEmptyKey) return false;
        if (k == key) break;
        idx = (idx + 1) & mask_;
    }

    size_t hole = idx;
    size_t cur = (hole + 1) & mask_;
    while (keys_[cur] != kEmptyKey) {
        size_t home = hash_key(keys_[cur]) & mask_;
        if (((hole - home) & mask_) < ((cur - home) & mask_)) {
            keys_[hole] = keys_[cur];
            vals_[hole] = vals_[cur];
            hole = cur;
        }
        cur = (cur + 1) & mask_;
    }
    keys_[hole] = kEmptyKey;
    --size_;
    return true;
}

// ============================================================================
// UringBatchReader
// ============================================================================
UringBatchReader::~UringBatchReader() {
    close();
}

void UringBatchReader::open(const std::string& file_path, int queue_depth, bool use_o_direct) {
    close();
    int flags = O_RDONLY | (use_o_direct ? O_DIRECT : 0);
    file_fd_ = ::open(file_path.c_str(), flags);
    if (file_fd_ < 0 && use_o_direct) {
        // Fallback if filesystem/tmpfs does not support O_DIRECT
        file_fd_ = ::open(file_path.c_str(), O_RDONLY);
    }
    if (file_fd_ < 0) {
        throw std::runtime_error("UringBatchReader: failed to open " + file_path);
    }

    qdepth_ = queue_depth;
    struct io_uring_params params{};
    ring_fd_ = sys_io_uring_setup(static_cast<uint32_t>(queue_depth), &params);
    if (ring_fd_ < 0) {
        // Graceful fallback to pread if io_uring is disabled by seccomp/kernel
        ring_fd_ = -1;
        return;
    }

    sq_ring_sz_ = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    cq_ring_sz_ = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
        cq_ring_sz_ = sq_ring_sz_;
    }

    sq_ring_ = mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ring_ == MAP_FAILED) {
        sq_ring_ = nullptr;
        ::close(ring_fd_);
        ring_fd_ = -1;
        return;
    }

    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        cq_ring_ = sq_ring_;
    } else {
        cq_ring_ = mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
        if (cq_ring_ == MAP_FAILED) {
            cq_ring_ = nullptr;
            close();
            throw std::runtime_error("UringBatchReader: cq mmap failed");
        }
    }

    sqes_sz_ = params.sq_entries * sizeof(struct io_uring_sqe);
    sqes_ = mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
    if (sqes_ == MAP_FAILED) {
        sqes_ = nullptr;
        close();
        throw std::runtime_error("UringBatchReader: sqes mmap failed");
    }

    auto* sq_base = static_cast<uint8_t*>(sq_ring_);
    auto* cq_base = static_cast<uint8_t*>(cq_ring_);
    sq_head_  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    sq_tail_  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    sq_mask_  = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    cq_head_  = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    cq_tail_  = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    cq_mask_  = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    cqes_     = cq_base + params.cq_off.cqes;
}

void UringBatchReader::close() {
    if (sqes_) { munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
    if (cq_ring_ && cq_ring_ != sq_ring_) { munmap(cq_ring_, cq_ring_sz_); }
    if (sq_ring_) { munmap(sq_ring_, sq_ring_sz_); }
    sq_ring_ = cq_ring_ = nullptr;
    if (ring_fd_ >= 0) { ::close(ring_fd_); ring_fd_ = -1; }
    if (file_fd_ >= 0) { ::close(file_fd_); file_fd_ = -1; }
}

void UringBatchReader::read_batch(const ReadReq* reqs, int count) {
    if (count <= 0) return;

    if (ring_fd_ < 0) {
        for (int i = 0; i < count; ++i) {
            ssize_t n = ::pread(file_fd_, reqs[i].dst_aligned_buf, reqs[i].length,
                                static_cast<off_t>(reqs[i].file_offset));
            if (n != static_cast<ssize_t>(reqs[i].length)) {
                throw std::runtime_error("UringBatchReader: pread short read");
            }
        }
        return;
    }

    auto* sqes = static_cast<struct io_uring_sqe*>(sqes_);
    auto* cqes = static_cast<struct io_uring_cqe*>(cqes_);
    const uint32_t sq_mask = *sq_mask_;
    const uint32_t cq_mask = *cq_mask_;

    int offset = 0;
    while (offset < count) {
        int batch = (count - offset < qdepth_) ? (count - offset) : qdepth_;
        uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);

        for (int i = 0; i < batch; ++i) {
            uint32_t idx = tail & sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = file_fd_;
            sqe.off = reqs[offset + i].file_offset;
            sqe.addr = reinterpret_cast<uintptr_t>(reqs[offset + i].dst_aligned_buf);
            sqe.len = reqs[offset + i].length;
            sqe.user_data = static_cast<uint64_t>(offset + i);
            sq_array_[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

        int ret = sys_io_uring_enter(ring_fd_, static_cast<uint32_t>(batch),
                                     static_cast<uint32_t>(batch), IORING_ENTER_GETEVENTS);
        if (ret < 0) {
            throw std::runtime_error("UringBatchReader: io_uring_enter failed");
        }

        uint32_t c_head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
        for (int i = 0; i < batch; ++i) {
            while (c_head == __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE)) {}
            struct io_uring_cqe& cqe = cqes[c_head & cq_mask];
            if (cqe.res < 0) {
                throw std::runtime_error("UringBatchReader: CQE read error");
            }
            ++c_head;
        }
        __atomic_store_n(cq_head_, c_head, __ATOMIC_RELEASE);
        offset += batch;
    }
}

// ============================================================================
// TieredEngramStore (S3-FIFO + FlatKeyMap + AVX2/F16C + Batched io_uring)
// ============================================================================
TieredEngramStore::~TieredEngramStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_req_.notify_one();
    if (worker_.joinable()) worker_.join();

    if (pinned_out_) (void)hipHostFree(pinned_out_);
    if (cache_slab_) std::free(cache_slab_);
}

void TieredEngramStore::init(
    const std::string& packed_engram_path,
    uint64_t total_rows,
    const EngramConfig& cfg)
{
    cfg_ = cfg;
    total_rows_ = total_rows;
    out_vec_bytes_ = static_cast<size_t>(cfg_.embed_dim) * sizeof(uint16_t);  // 4096 B
    row_bytes_ = cfg_.qwen4_concat_mode ? 4096u : out_vec_bytes_;             // Always 4 KiB NVMe page!

    reader_.open(packed_engram_path, cfg_.uring_queue_depth, cfg_.use_o_direct);

    cache_capacity_rows_ = cfg_.lru_cache_bytes / row_bytes_;
    if (cache_capacity_rows_ < 128) cache_capacity_rows_ = 128;

    // S3-FIFO partition: 10% Small queue (filters one-hit prompt scans), 90% Main queue, Ghost = Main
    small_cap_ = std::max<size_t>(16, cache_capacity_rows_ / 10);
    main_cap_  = cache_capacity_rows_ - small_cap_;
    ghost_cap_ = main_cap_;

    if (posix_memalign(reinterpret_cast<void**>(&cache_slab_), 4096,
                       cache_capacity_rows_ * row_bytes_) != 0) {
        throw std::runtime_error("TieredEngramStore: posix_memalign failed for S3-FIFO slab");
    }

    slot_key_.assign(cache_capacity_rows_, FlatKeyMap::kEmptyKey);
    slot_freq_.assign(cache_capacity_rows_, 0);
    slot_epoch_.assign(cache_capacity_rows_, 0);
    cur_epoch_ = 1;

    key_to_slot_.init(cache_capacity_rows_);
    ghost_map_.init(ghost_cap_);
    small_q_.init(cache_capacity_rows_);  // generous bound; logically capped at small_cap_
    main_q_.init(cache_capacity_rows_);   // generous bound; logically capped at main_cap_
    ghost_q_.init(ghost_cap_ + 1);

    free_slots_.resize(cache_capacity_rows_);
    for (size_t i = 0; i < cache_capacity_rows_; ++i) {
        free_slots_[i] = static_cast<uint32_t>(cache_capacity_rows_ - 1 - i);
    }

    HIP_CHECK(hipHostMalloc(&pinned_out_, static_cast<size_t>(kMaxBatchM) * out_vec_bytes_,
                            hipHostMallocDefault));

    stop_ = false;
    job_done_ = true;
    worker_ = std::thread(&TieredEngramStore::worker_loop, this);
}

void TieredEngramStore::push_ghost(uint64_t key) {
    if (key == FlatKeyMap::kEmptyKey) return;
    if (ghost_map_.find(key) != FlatKeyMap::kNotFound) return;
    while (ghost_q_.size() >= ghost_cap_) {
        uint64_t old = ghost_q_.pop_front();
        ghost_map_.erase(old);
    }
    ghost_q_.push_back(key);
    ghost_map_.insert(key, 1u);
}

void TieredEngramStore::evict_main() {
    size_t visited = 0;
    const size_t max_steps = main_q_.size() * 4 + 4;
    while (!main_q_.empty() && visited < max_steps) {
        ++visited;
        uint32_t v = main_q_.pop_front();
        if (slot_epoch_[v] == cur_epoch_) {
            main_q_.push_back(v);
            continue;
        }
        if (slot_freq_[v] > 0) {
            slot_freq_[v] -= 1;
            main_q_.push_back(v);
        } else {
            key_to_slot_.erase(slot_key_[v]);
            slot_key_[v] = FlatKeyMap::kEmptyKey;
            free_slots_.push_back(v);
            return;
        }
    }
}

void TieredEngramStore::evict_small() {
    size_t visited = 0;
    const size_t limit = small_q_.size() + 1;
    while (!small_q_.empty() && visited < limit) {
        ++visited;
        uint32_t v = small_q_.pop_front();
        if (slot_epoch_[v] == cur_epoch_) {
            small_q_.push_back(v);
            continue;
        }
        if (slot_freq_[v] > 0) {
            // Hit at least once in Small -> promote to scan-protected Main queue!
            slot_freq_[v] = 0;
            ++stats_.small_promotions;
            if (main_q_.size() >= main_cap_) {
                evict_main();
            }
            main_q_.push_back(v);
            if (!free_slots_.empty()) {
                return;
            }
        } else {
            // One-hit wonder -> evict to Ghost (never pollutes Main!).
            uint64_t old_key = slot_key_[v];
            key_to_slot_.erase(old_key);
            push_ghost(old_key);
            slot_key_[v] = FlatKeyMap::kEmptyKey;
            free_slots_.push_back(v);
            return;
        }
    }
}

uint32_t TieredEngramStore::allocate_slot_s3fifo(uint64_t key) {
    const bool in_ghost = ghost_map_.erase(key);
    if (in_ghost) {
        ++stats_.ghost_hits;
        if (free_slots_.empty()) {
            if (main_q_.size() >= main_cap_) {
                evict_main();
            }
            if (free_slots_.empty()) {
                evict_small();
            }
            if (free_slots_.empty()) {
                evict_main();
            }
        }
        uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        slot_key_[slot] = key;
        slot_freq_[slot] = 0;
        slot_epoch_[slot] = cur_epoch_;
        key_to_slot_.insert(key, slot);
        main_q_.push_back(slot);
        return slot;
    }

    // Never evict while the cache still has unused slots!
    if (free_slots_.empty()) {
        if (small_q_.size() >= small_cap_) {
            evict_small();
        }
        if (free_slots_.empty()) {
            evict_main();
        }
        if (free_slots_.empty()) {
            evict_small();
        }
    }
    uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    slot_key_[slot] = key;
    slot_freq_[slot] = 0;
    slot_epoch_[slot] = cur_epoch_;
    key_to_slot_.insert(key, slot);
    small_q_.push_back(slot);
    return slot;
}

void TieredEngramStore::hash_ngrams(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
    uint64_t* out_rows, int& out_count) const
{
    const int H = cfg_.heads_per_ngram;
    out_count = 0;

    if (cfg_.qwen4_concat_mode) {
        // Exact Qwen4MoeTextNGramEmbedding (modeling_qwen4_moe.py:830-902):
        // Respect EOS segment boundaries: if tok_m1 == eos, both shift-1 and shift-2 pad to eos;
        // if tok_m2 == eos, shift-2 pads to eos.
        const int64_t eos = static_cast<int64_t>(cfg_.eos_token_id);
        const int64_t s0 = static_cast<int64_t>(tok_cur);
        const int64_t s1 = (tok_m1 == cfg_.eos_token_id || tok_m1 < 0) ? eos : static_cast<int64_t>(tok_m1);
        const int64_t s2 = (s1 == eos || tok_m2 == cfg_.eos_token_id || tok_m2 < 0)
                               ? eos
                               : static_cast<int64_t>(tok_m2);

        const int64_t m0 = s0 * cfg_.layer_multipliers[0];
        const int64_t m1 = s1 * cfg_.layer_multipliers[1];
        const int64_t m2 = s2 * cfg_.layer_multipliers[2];

        const uint64_t mixed_bi  = static_cast<uint64_t>(m0 ^ m1);
        const uint64_t mixed_tri = static_cast<uint64_t>(m0 ^ m1 ^ m2);

        for (int h = 0; h < H; ++h) {
            const uint64_t vs = static_cast<uint64_t>(cfg_.head_vocab_sizes[h]);
            const uint64_t off = static_cast<uint64_t>(cfg_.head_offsets[h]);
            out_rows[out_count++] = (mixed_bi % vs) + off;
        }
        for (int h = 0; h < H; ++h) {
            const uint64_t vs = static_cast<uint64_t>(cfg_.head_vocab_sizes[H + h]);
            const uint64_t off = static_cast<uint64_t>(cfg_.head_offsets[H + h]);
            out_rows[out_count++] = (mixed_tri % vs) + off;
        }
        return;
    }

    // Legacy synthetic/test mode
    uint64_t bi_base = (static_cast<uint64_t>(static_cast<uint32_t>(tok_m1)) << 32) |
                        static_cast<uint32_t>(tok_cur);
    for (int h = 0; h < H; ++h) {
        out_rows[out_count++] = mix64(bi_base ^ (static_cast<uint64_t>(h + 1) * 0x517cc1b727220a95ULL)) % total_rows_;
    }
    uint64_t tri_base = mix64(static_cast<uint64_t>(static_cast<uint32_t>(tok_m2))) ^ bi_base;
    for (int h = 0; h < H; ++h) {
        out_rows[out_count++] = mix64(tri_base ^ (static_cast<uint64_t>(h + 17) * 0x2545f4914f6cdd1dULL)) % total_rows_;
    }
}

void TieredEngramStore::concat_heads_avx2_f16c(
    const uint16_t* const* row_ptrs, int count, __half* dst_fp16) const
{
    const int hd = cfg_.head_dim;  // 128
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(dst_fp16);
    for (int h = 0; h < count; ++h) {
        const uint16_t* src = row_ptrs[h];
        uint16_t* dst = out_u16 + static_cast<size_t>(h) * hd;
        for (int d = 0; d < hd; d += 8) {
            __m256 v = bf16x8_to_f32x8(src + d);
#ifdef __F16C__
            __m128i fp16x8 = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), fp16x8);
#else
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, v);
            for (int j = 0; j < 8; ++j) {
                dst[d + j] = f32_to_fp16_bits(tmp[j]);
            }
#endif
        }
    }
}

void TieredEngramStore::sum_rows_avx2_f16c(
    const uint16_t* const* row_ptrs, int count, __half* dst_fp16) const
{
    const int D = cfg_.embed_dim;
    const float inv_count = 1.0f / static_cast<float>(count);
    const __m256 v_scale = _mm256_set1_ps(inv_count);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(dst_fp16);

    for (int d = 0; d < D; d += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < count; ++i) {
            acc = _mm256_add_ps(acc, bf16x8_to_f32x8(row_ptrs[i] + d));
        }
        acc = _mm256_mul_ps(acc, v_scale);
#ifdef __F16C__
        __m128i fp16x8 = _mm256_cvtps_ph(acc, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_u16 + d), fp16x8);
#else
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc);
        for (int j = 0; j < 8; ++j) {
            out_u16[d + j] = f32_to_fp16_bits(tmp[j]);
        }
#endif
    }
}

void TieredEngramStore::gather_rows_to_host(const uint64_t* row_ids, int count, __half* dst_fp16) {
    const uint16_t* row_ptrs[32];
    UringBatchReader::ReadReq miss_reqs[32];
    int n_miss = 0;

    if (++cur_epoch_ == 0) {
        std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
        cur_epoch_ = 1;
    }

    const size_t entry_bytes = cfg_.qwen4_concat_mode
        ? (static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t))
        : row_bytes_;
    const size_t entries_per_page = row_bytes_ / entry_bytes;  // 16 in concat mode, 1 in legacy mode

    for (int i = 0; i < count; ++i) {
        ++stats_.lookups;
        const uint64_t row_id = row_ids[i];
        const uint64_t page_key = row_id / entries_per_page;
        const size_t byte_off = (row_id % entries_per_page) * entry_bytes;
        uint32_t slot = key_to_slot_.find(page_key);
        if (slot != FlatKeyMap::kNotFound) {
            ++stats_.cache_hits;
            if (slot_freq_[slot] < 3) ++slot_freq_[slot];
            slot_epoch_[slot] = cur_epoch_;
            row_ptrs[i] = reinterpret_cast<const uint16_t*>(
                cache_slab_ + static_cast<size_t>(slot) * row_bytes_ + byte_off);
        } else {
            uint32_t new_slot = allocate_slot_s3fifo(page_key);
            uint8_t* dst_slot = cache_slab_ + static_cast<size_t>(new_slot) * row_bytes_;
            row_ptrs[i] = reinterpret_cast<const uint16_t*>(dst_slot + byte_off);
            miss_reqs[n_miss++] = {page_key * row_bytes_, dst_slot, static_cast<uint32_t>(row_bytes_)};
        }
    }

    if (n_miss > 0) {
        auto t0 = std::chrono::steady_clock::now();
        reader_.read_batch(miss_reqs, n_miss);
        auto t1 = std::chrono::steady_clock::now();
        stats_.nvme_reads += static_cast<uint64_t>(n_miss);
        stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    if (cfg_.qwen4_concat_mode) {
        concat_heads_avx2_f16c(row_ptrs, count, dst_fp16);
    } else {
        sum_rows_avx2_f16c(row_ptrs, count, dst_fp16);
    }
}

void TieredEngramStore::gather_batch_to_host(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, __half* dst_fp16)
{
    if (M <= 0) return;
    if (M > kMaxBatchM) M = kMaxBatchM;

    constexpr int kMaxHeads = 32;
    uint64_t all_rows[kMaxBatchM][kMaxHeads];
    const uint16_t* all_ptrs[kMaxBatchM][kMaxHeads];
    int counts[kMaxBatchM] = {};
    UringBatchReader::ReadReq miss_reqs[kMaxBatchM * kMaxHeads];
    int n_miss = 0;

    if (++cur_epoch_ == 0) {
        std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
        cur_epoch_ = 1;
    }

    const size_t entry_bytes = cfg_.qwen4_concat_mode
        ? (static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t))
        : row_bytes_;
    const size_t entries_per_page = row_bytes_ / entry_bytes;

    for (int m = 0; m < M; ++m) {
        hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], all_rows[m], counts[m]);
        for (int i = 0; i < counts[m]; ++i) {
            ++stats_.lookups;
            const uint64_t row_id = all_rows[m][i];
            const uint64_t page_key = row_id / entries_per_page;
            const size_t byte_off = (row_id % entries_per_page) * entry_bytes;
            uint32_t slot = key_to_slot_.find(page_key);
            if (slot != FlatKeyMap::kNotFound) {
                ++stats_.cache_hits;
                if (slot_freq_[slot] < 3) ++slot_freq_[slot];
                slot_epoch_[slot] = cur_epoch_;
                all_ptrs[m][i] = reinterpret_cast<const uint16_t*>(
                    cache_slab_ + static_cast<size_t>(slot) * row_bytes_ + byte_off);
            } else {
                // Inserting immediately into key_to_slot_ automatically deduplicates
                // identical 4 KiB page misses across all heads and all M tokens!
                uint32_t new_slot = allocate_slot_s3fifo(page_key);
                uint8_t* dst_slot = cache_slab_ + static_cast<size_t>(new_slot) * row_bytes_;
                all_ptrs[m][i] = reinterpret_cast<const uint16_t*>(dst_slot + byte_off);
                miss_reqs[n_miss++] = {page_key * row_bytes_, dst_slot, static_cast<uint32_t>(row_bytes_)};
            }
        }
    }

    if (n_miss > 0) {
        auto t0 = std::chrono::steady_clock::now();
        reader_.read_batch(miss_reqs, n_miss);
        auto t1 = std::chrono::steady_clock::now();
        stats_.nvme_reads += static_cast<uint64_t>(n_miss);
        stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    for (int m = 0; m < M; ++m) {
        if (cfg_.qwen4_concat_mode) {
            concat_heads_avx2_f16c(all_ptrs[m], counts[m],
                                   dst_fp16 + static_cast<size_t>(m) * cfg_.embed_dim);
        } else {
            sum_rows_avx2_f16c(all_ptrs[m], counts[m],
                               dst_fp16 + static_cast<size_t>(m) * cfg_.embed_dim);
        }
    }
}

void TieredEngramStore::prefetch_async(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
    __half* d_gpu_dst, hipStream_t dma_stream, hipEvent_t ready_event)
{
    prefetch_batch_async(&tok_m2, &tok_m1, &tok_cur, 1, d_gpu_dst, dma_stream, ready_event);
}

void TieredEngramStore::prefetch_batch_async(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, __half* d_gpu_dst, hipStream_t dma_stream, hipEvent_t ready_event)
{
    if (M <= 0) return;
    if (M > kMaxBatchM) M = kMaxBatchM;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return job_done_; });
    job_M_ = M;
    for (int m = 0; m < M; ++m) {
        job_t2_[m] = tok_m2[m];
        job_t1_[m] = tok_m1[m];
        job_t0_[m] = tok_cur[m];
    }
    job_gpu_dst_ = d_gpu_dst;
    job_stream_ = dma_stream;
    job_event_ = ready_event;
    has_job_ = true;
    job_done_ = false;
    lk.unlock();
    cv_req_.notify_one();
}

void TieredEngramStore::wait_prefetch_submitted() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return job_done_; });
}

void TieredEngramStore::worker_loop() {
    while (true) {
        int M = 1;
        int32_t t2[kMaxBatchM], t1[kMaxBatchM], t0[kMaxBatchM];
        __half* dst = nullptr;
        hipStream_t stream = nullptr;
        hipEvent_t ev = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [&] { return stop_ || has_job_; });
            if (stop_) return;
            M = job_M_;
            for (int m = 0; m < M; ++m) {
                t2[m] = job_t2_[m];
                t1[m] = job_t1_[m];
                t0[m] = job_t0_[m];
            }
            dst = job_gpu_dst_; stream = job_stream_; ev = job_event_;
            has_job_ = false;
        }

        gather_batch_to_host(t2, t1, t0, M, pinned_out_);

        // Async 4..16 KiB DMA over PCIe 5.0 x16 (<1 us) + signal Layer 1 PLE event
        HIP_CHECK(hipMemcpyAsync(dst, pinned_out_, static_cast<size_t>(M) * out_vec_bytes_,
                                 hipMemcpyHostToDevice, stream));
        if (ev) HIP_CHECK(hipEventRecord(ev, stream));

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_done_ = true;
        }
        cv_done_.notify_one();
    }
}

}  // namespace qwen4
