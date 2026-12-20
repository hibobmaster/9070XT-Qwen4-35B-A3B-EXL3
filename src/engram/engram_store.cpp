#include "engram/engram_store.hpp"
#include "core/hip_utils.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/hyper_conn.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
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

    qdepth_ = std::max(16, queue_depth);
    struct io_uring_params params{};
    ring_fd_ = sys_io_uring_setup(static_cast<uint32_t>(qdepth_), &params);
    if (ring_fd_ < 0 && qdepth_ > 64) {
        qdepth_ = 64;
        std::memset(&params, 0, sizeof(params));
        ring_fd_ = sys_io_uring_setup(static_cast<uint32_t>(qdepth_), &params);
    }
    if (ring_fd_ < 0) {
        // Graceful fallback to pread if io_uring is disabled by seccomp/kernel
        ring_fd_ = -1;
        return;
    }
    if (params.sq_entries > 0) {
        qdepth_ = std::min(qdepth_, static_cast<int>(params.sq_entries));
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
void TieredEngramStore::reset_state() {
    preloader_stop_.store(true, std::memory_order_release);
    for (auto& th : preloaders_) {
        if (th.joinable()) th.join();
    }
    preloaders_.clear();

    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_req_.notify_one();
    if (worker_.joinable()) worker_.join();

    if (pinned_out_) {
        (void)hipHostFree(pinned_out_);
        pinned_out_ = nullptr;
    }
    if (pinned_trellis_) {
        (void)hipHostFree(pinned_trellis_);
        pinned_trellis_ = nullptr;
    }
    if (d_trellis_buf_) {
        (void)hipFree(d_trellis_buf_);
        d_trellis_buf_ = nullptr;
    }
    if (d_head_bias_) {
        (void)hipFree(d_head_bias_);
        d_head_bias_ = nullptr;
    }
    if (cache_slab_) {
        qw_aligned_free(cache_slab_);
        cache_slab_ = nullptr;
    }
    if (trellis_ram_alloc_) {
        qw_aligned_free(trellis_ram_alloc_);
        trellis_ram_alloc_ = nullptr;
    }
    if (cold_page_buf_) {
        qw_aligned_free(cold_page_buf_);
        cold_page_buf_ = nullptr;
    }
    reader_.close();
    trellis_mode_ = false;
    trellis_full_ram_ = false;
    trellis_file_offset_ = 0;
    trellis_ram_ = nullptr;
    trellis_ram_pad_ = 0;
    trellis_ram_alloc_bytes_ = 0;
    num_chunks_ = 0;
    chunk_ready_.reset();
    all_chunks_ready_.store(false, std::memory_order_relaxed);
    preloader_stop_.store(false, std::memory_order_relaxed);
    cold_page_cap_ = 0;
    host_head_bias_.clear();
    scratch_trellis_locs_.clear();
}

TieredEngramStore::~TieredEngramStore() {
    reset_state();
}

void TieredEngramStore::init_s3fifo_and_worker() {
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
    small_q_.init(cache_capacity_rows_);
    main_q_.init(cache_capacity_rows_);
    ghost_q_.init(ghost_cap_ + 1);

    free_slots_.resize(cache_capacity_rows_);
    for (size_t i = 0; i < cache_capacity_rows_; ++i) {
        free_slots_[i] = static_cast<uint32_t>(cache_capacity_rows_ - 1 - i);
    }

    scratch_rows_.resize(static_cast<size_t>(kMaxBatchM) * kMaxHeads);
    scratch_ptrs_.resize(static_cast<size_t>(kMaxBatchM) * kMaxHeads);
    scratch_counts_.resize(static_cast<size_t>(kMaxBatchM));
    scratch_miss_reqs_.resize(static_cast<size_t>(kMaxBatchM) * kMaxHeads * 2);

    job_t2_.resize(static_cast<size_t>(kMaxBatchM));
    job_t1_.resize(static_cast<size_t>(kMaxBatchM));
    job_t0_.resize(static_cast<size_t>(kMaxBatchM));

    stats_ = {};

    // Fast startup pre-warm of Qwen4 ChatML framing & reasoning-effort headers (< 2 ms via io_uring!)
    if (cfg_.qwen4_concat_mode && total_rows_ > 150000000ULL && cache_capacity_rows_ >= 4096) {
        const int32_t chatml_warm[] = {
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 3238, 13, 248046, 198,
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 248046, 198,
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 271,
            248045, 846, 198, 248046, 198,
            248045, 74455, 198, 248068, 248069, 271, 198, 248046, 198
        };
        prewarm_sequence(chatml_warm, sizeof(chatml_warm) / sizeof(chatml_warm[0]),
                         /*count_in_stats=*/false);
    }

    stop_ = false;
    has_job_ = false;
    job_done_ = true;
    worker_ = std::thread(&TieredEngramStore::worker_loop, this);
}

void TieredEngramStore::init(
    const std::string& packed_engram_path,
    uint64_t total_rows,
    const EngramConfig& cfg)
{
    reset_state();

    cfg_ = cfg;
    total_rows_ = total_rows;
    out_vec_bytes_ = static_cast<size_t>(cfg_.embed_dim) * sizeof(uint16_t);  // 4096 B
    row_bytes_ = cfg_.qwen4_concat_mode ? 4096u : out_vec_bytes_;             // Always 4 KiB NVMe page!

    reader_.open(packed_engram_path, cfg_.uring_queue_depth, cfg_.use_o_direct);
    HIP_CHECK(hipHostMalloc(&pinned_out_, static_cast<size_t>(kMaxBatchM) * out_vec_bytes_,
                            hipHostMallocDefault));
    init_s3fifo_and_worker();
}

void TieredEngramStore::init_trellis(
    const std::string& trellis_file_path,
    uint64_t trellis_file_offset,
    const __half* head_bias_fp16,
    uint64_t total_rows,
    const EngramConfig& cfg)
{
    reset_state();
    cfg_ = cfg;
    cfg_.qwen4_concat_mode = true;
    cfg_.head_dim = 128;
    total_rows_ = total_rows;
    out_vec_bytes_ = static_cast<size_t>(cfg_.embed_dim) * sizeof(uint16_t);
    row_bytes_ = 4096u;  // 4 KiB NVMe O_DIRECT pages (~62 packed 66B rows per page!)
    trellis_mode_ = true;
    trellis_file_offset_ = trellis_file_offset;

    const int num_heads = cfg_.heads_per_ngram * 2;
    if (num_heads <= 0 || num_heads > kMaxHeads || num_heads * 128 != cfg_.embed_dim) {
        throw std::invalid_argument("TieredEngramStore::init_trellis: expected num_heads * 128 == embed_dim");
    }

    reader_.open(trellis_file_path, cfg_.uring_queue_depth, cfg_.use_o_direct);

    const size_t bias_elems = static_cast<size_t>(num_heads) * 128u;
    if (head_bias_fp16 != nullptr) {
        host_head_bias_.resize(bias_elems);
        std::memcpy(host_head_bias_.data(), head_bias_fp16, bias_elems * sizeof(uint16_t));
        HIP_CHECK(hipMalloc(&d_head_bias_, bias_elems * sizeof(__half)));
        HIP_CHECK(hipMemcpy(d_head_bias_, head_bias_fp16, bias_elems * sizeof(__half), hipMemcpyHostToDevice));
    }

    const size_t staging_words = static_cast<size_t>(kMaxBatchM) * static_cast<size_t>(num_heads) * kTrellisRowWords;
    HIP_CHECK(hipHostMalloc(&pinned_trellis_, staging_words * sizeof(uint16_t), hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&d_trellis_buf_, staging_words * sizeof(uint16_t)));

    // Choose between 100% RAM-resident direct mode (zero S3-FIFO / zero hash / 100% unified HIP Graph)
    // and bounded 8 GiB S3-FIFO mode based on QWEN4_ENGRAM_RAM and physical host RAM.
    std::string ram_mode = "auto";
    if (const char* env_ram = std::getenv("QWEN4_ENGRAM_RAM")) {
        ram_mode = env_ram;
    }
    const long phys_pages = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGESIZE);
    const uint64_t total_ram_bytes = (phys_pages > 0 && page_sz > 0)
        ? (static_cast<uint64_t>(phys_pages) * static_cast<uint64_t>(page_sz))
        : 0ULL;
    const uint64_t total_trellis_bytes = total_rows_ * static_cast<uint64_t>(kTrellisRowBytes);

    bool want_full_ram = false;
    bool wait_sync = false;
    if (ram_mode == "sync") {
        want_full_ram = true;
        wait_sync = true;
    } else if (ram_mode == "async" || ram_mode == "1" || ram_mode == "true") {
        want_full_ram = true;
    } else if (ram_mode == "auto") {
        want_full_ram = (total_ram_bytes >= (18ULL << 30)) && (total_trellis_bytes <= (12ULL << 30));
    }

    if (want_full_ram) {
        trellis_full_ram_ = true;
        trellis_ram_pad_ = static_cast<size_t>(trellis_file_offset_ & 4095ULL);
        const uint64_t aligned_file_start = trellis_file_offset_ - trellis_ram_pad_;
        trellis_ram_alloc_bytes_ = (trellis_ram_pad_ + static_cast<size_t>(total_trellis_bytes) + 4095ULL) & ~size_t(4095);
        if (posix_memalign(reinterpret_cast<void**>(&trellis_ram_alloc_), 4096, trellis_ram_alloc_bytes_) != 0) {
            throw std::runtime_error("TieredEngramStore: posix_memalign failed for full-RAM trellis table");
        }
        trellis_ram_ = trellis_ram_alloc_ + trellis_ram_pad_;
        num_chunks_ = (trellis_ram_alloc_bytes_ + kPreloadChunkBytes - 1u) / kPreloadChunkBytes;
        chunk_ready_ = std::make_unique<std::atomic<uint8_t>[]>(num_chunks_);
        for (size_t c = 0; c < num_chunks_; ++c) {
            chunk_ready_[c].store(0, std::memory_order_relaxed);
        }
        all_chunks_ready_.store(false, std::memory_order_relaxed);
        preloader_stop_.store(false, std::memory_order_relaxed);

        scratch_rows_.resize(static_cast<size_t>(kMaxBatchM) * kMaxHeads);
        scratch_counts_.resize(static_cast<size_t>(kMaxBatchM));
        scratch_miss_reqs_.resize(static_cast<size_t>(kMaxBatchM) * kMaxHeads * 2);
        job_t2_.resize(static_cast<size_t>(kMaxBatchM));
        job_t1_.resize(static_cast<size_t>(kMaxBatchM));
        job_t0_.resize(static_cast<size_t>(kMaxBatchM));
        stats_ = {};

        stop_ = false;
        has_job_ = false;
        job_done_ = true;
        worker_ = std::thread(&TieredEngramStore::worker_loop, this);

        // Launch 2 sequential O_DIRECT preloader threads (~5-6 GB/s on NVMe -> 9.84 GiB in ~1.6s,
        // zero OS page cache duplication!).
        auto next_chunk = std::make_shared<std::atomic<size_t>>(0);
        auto done_chunks = std::make_shared<std::atomic<size_t>>(0);
        const auto t_start = std::chrono::steady_clock::now();
        constexpr int kPreloadThreads = 2;
        for (int ti = 0; ti < kPreloadThreads; ++ti) {
            preloaders_.emplace_back([this, trellis_file_path, aligned_file_start,
                                      next_chunk, done_chunks, t_start]() {
                int flags = O_RDONLY;
                if (cfg_.use_o_direct) flags |= O_DIRECT;
                int fd = ::open(trellis_file_path.c_str(), flags);
                bool direct = cfg_.use_o_direct;
                if (fd < 0 && cfg_.use_o_direct) {
                    fd = ::open(trellis_file_path.c_str(), O_RDONLY);
                    direct = false;
                }
                if (fd < 0) return;

                while (!preloader_stop_.load(std::memory_order_relaxed)) {
                    const size_t c = next_chunk->fetch_add(1, std::memory_order_relaxed);
                    if (c >= num_chunks_) break;
                    const size_t chunk_off = c * kPreloadChunkBytes;
                    const size_t chunk_len = std::min(kPreloadChunkBytes, trellis_ram_alloc_bytes_ - chunk_off);
                    uint8_t* dst = trellis_ram_alloc_ + chunk_off;
                    size_t got_tot = 0;
                    while (got_tot < chunk_len && !preloader_stop_.load(std::memory_order_relaxed)) {
                        ssize_t n = ::pread(fd, dst + got_tot, chunk_len - got_tot,
                                            static_cast<off_t>(aligned_file_start + chunk_off + got_tot));
                        if (n <= 0) {
                            if (n < 0 && errno == EINTR) continue;
                            break;
                        }
                        got_tot += static_cast<size_t>(n);
                    }
                    if (!direct) {
#ifdef POSIX_FADV_DONTNEED
                        (void)posix_fadvise(fd, static_cast<off_t>(aligned_file_start + chunk_off),
                                            static_cast<off_t>(chunk_len), POSIX_FADV_DONTNEED);
#endif
                    }
                    if (preloader_stop_.load(std::memory_order_relaxed)) break;
                    chunk_ready_[c].store(1, std::memory_order_release);
                    if (done_chunks->fetch_add(1, std::memory_order_acq_rel) + 1 == num_chunks_) {
                        all_chunks_ready_.store(true, std::memory_order_release);
                        const double dt = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_start).count();
                        std::printf("[ENGRAM] Trellis RAM preload complete: %.2f GiB in %.2fs (%.2f GB/s)\n",
                                    static_cast<double>(trellis_ram_alloc_bytes_) / 1073741824.0,
                                    dt,
                                    static_cast<double>(trellis_ram_alloc_bytes_) / (std::max(dt, 1e-6) * 1e9));
                        std::fflush(stdout);
                    }
                }
                ::close(fd);
            });
        }
        if (wait_sync) {
            for (auto& th : preloaders_) {
                if (th.joinable()) th.join();
            }
            preloaders_.clear();
        }
        return;
    }

    scratch_trellis_locs_.resize(static_cast<size_t>(kMaxBatchM) * kMaxHeads);
    init_s3fifo_and_worker();
}

bool TieredEngramStore::trellis_row_ready_in_ram(uint64_t row_id) const {
    if (all_chunks_ready_.load(std::memory_order_acquire)) return true;
    const uint64_t off_in_alloc = trellis_ram_pad_ + (row_id % total_rows_) * kTrellisRowBytes;
    const size_t c0 = static_cast<size_t>(off_in_alloc >> 22);
    const size_t c1 = static_cast<size_t>((off_in_alloc + kTrellisRowBytes - 1u) >> 22);
    if (!chunk_ready_[c0].load(std::memory_order_acquire)) return false;
    if (c1 != c0 && !chunk_ready_[c1].load(std::memory_order_acquire)) return false;
    return true;
}

void TieredEngramStore::gather_trellis_full_ram_cold_to_pinned(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, uint16_t* dst_trellis)
{
    M = std::min(M, kMaxBatchM);
    const int num_heads = cfg_.heads_per_ngram * 2;
    struct PendingRow {
        uint16_t* dst;
        uint32_t page_idx0;
        uint32_t page_idx1;
        uint16_t off0;
        uint16_t len0;
    };
    std::vector<PendingRow> pending;
    pending.reserve(static_cast<size_t>(M) * static_cast<size_t>(num_heads));

    const size_t need_pages = static_cast<size_t>(M) * static_cast<size_t>(num_heads) * 2u;
    // Repeated ngrams and adjacent 66-byte rows frequently share a page.
    // During preload queue each missing page once, including spanning rows.
    FlatKeyMap pages;
    int n_miss = 0;
    auto request_page = [&](uint64_t page) -> uint32_t {
        if (n_miss == 0) pages.init(need_pages);
        uint32_t index = pages.find(page);
        if (index == FlatKeyMap::kNotFound) {
            index = static_cast<uint32_t>(n_miss++);
            pages.insert(page, index);
            scratch_miss_reqs_[index].file_offset = page << 12;
        }
        return index;
    };
    for (int m = 0; m < M; ++m) {
        uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
        int& cnt_m = scratch_counts_[static_cast<size_t>(m)];
        hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows_m, cnt_m);
        uint16_t* dst_m = dst_trellis + static_cast<size_t>(m) * static_cast<size_t>(num_heads) * kTrellisRowWords;
        for (int h = 0; h < cnt_m; ++h) {
            ++stats_.lookups;
            const uint64_t r = rows_m[h] % total_rows_;
            uint16_t* dst_row = dst_m + static_cast<size_t>(h) * kTrellisRowWords;
            if (trellis_row_ready_in_ram(r)) {
                ++stats_.cache_hits;
                std::memcpy(dst_row, trellis_ram_ + r * kTrellisRowBytes, kTrellisRowBytes);
            } else {
                const uint64_t file_off = trellis_file_offset_ + r * kTrellisRowBytes;
                const uint64_t p0 = file_off >> 12;
                const uint16_t off0 = static_cast<uint16_t>(file_off & 4095ULL);
                const uint16_t len0 = static_cast<uint16_t>(std::min<uint32_t>(kTrellisRowBytes, 4096u - off0));
                const uint32_t idx0 = request_page(p0);
                const uint32_t idx1 = len0 < kTrellisRowBytes ? request_page(p0 + 1) : idx0;
                pending.push_back({dst_row, idx0, idx1, off0, len0});
            }
        }
    }

    if (n_miss > 0) {
        if (cold_page_cap_ < pages.size()) {
            void* buffer = nullptr;
            if (posix_memalign(&buffer, 4096, pages.size() * 4096u) != 0) {
                throw std::runtime_error("TieredEngramStore: cold page allocation failed");
            }
            qw_aligned_free(cold_page_buf_);
            cold_page_buf_ = static_cast<uint8_t*>(buffer);
            cold_page_cap_ = pages.size();
        }
        for (size_t i = 0; i < pages.size(); ++i) {
            scratch_miss_reqs_[i].dst_aligned_buf = cold_page_buf_ + i * 4096u;
            scratch_miss_reqs_[i].length = 4096u;
        }
        auto t0 = std::chrono::steady_clock::now();
        reader_.read_batch(scratch_miss_reqs_.data(), n_miss);
        auto t1 = std::chrono::steady_clock::now();
        stats_.nvme_reads += static_cast<uint64_t>(n_miss);
        stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

        for (const auto& pr : pending) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(pr.dst);
            std::memcpy(dst, cold_page_buf_ + static_cast<size_t>(pr.page_idx0) * 4096u + pr.off0, pr.len0);
            if (pr.len0 < kTrellisRowBytes) {
                std::memcpy(dst + pr.len0, cold_page_buf_ + static_cast<size_t>(pr.page_idx1) * 4096u,
                            kTrellisRowBytes - pr.len0);
            }
        }
    }
}

void TieredEngramStore::decode_trellis_row_host(const uint16_t* packed33, int head, __half* dst128) const {
    const float scale = fp16_bits_to_f32(packed33[0]);
    const uint16_t* stream = packed33 + 1;
    uint8_t syms[128];
    for (int i = 0; i < 128; ++i) {
        syms[i] = static_cast<uint8_t>((stream[i >> 2] >> ((i & 3) * 4)) & 0xFu);
    }
    const uint16_t* bias = (!host_head_bias_.empty())
        ? (host_head_bias_.data() + static_cast<size_t>(head) * 128u)
        : nullptr;
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(dst128);
    for (int i = 0; i < 128; ++i) {
        const uint32_t st = static_cast<uint32_t>(syms[i]) |
                            (static_cast<uint32_t>(syms[(i - 1) & 127]) << 4) |
                            (static_cast<uint32_t>(syms[(i - 2) & 127]) << 8) |
                            (static_cast<uint32_t>(syms[(i - 3) & 127]) << 12);
        const float v = fp16_bits_to_f32(decode_mul1_u16_host(st));
        const float b = bias ? fp16_bits_to_f32(bias[i]) : 0.0f;
        out_u16[i] = f32_to_fp16_bits(v * scale + b);
    }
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
    // The last small-queue pass may have promoted its only unpinned entry.
    if (free_slots_.empty()) evict_main();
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
    wait_prefetch_submitted();
    if (trellis_mode_) {
        if (trellis_full_ram_) {
            alignas(4096) uint8_t tmp_pages[kMaxHeads * 2 * 4096];
            UringBatchReader::ReadReq miss_reqs[kMaxHeads * 2];
            int n_miss = 0;
            struct Pending { int h; int p0; int p1; uint16_t off0; uint16_t len0; };
            Pending pend[kMaxHeads];
            int n_pend = 0;
            for (int h = 0; h < count; ++h) {
                ++stats_.lookups;
                const uint64_t r = row_ids[h] % total_rows_;
                if (trellis_row_ready_in_ram(r)) {
                    ++stats_.cache_hits;
                    uint16_t packed33[kTrellisRowWords];
                    std::memcpy(packed33, trellis_ram_ + r * kTrellisRowBytes, kTrellisRowBytes);
                    decode_trellis_row_host(packed33, h, dst_fp16 + static_cast<size_t>(h) * 128u);
                } else {
                    const uint64_t file_off = trellis_file_offset_ + r * kTrellisRowBytes;
                    const uint64_t p0 = file_off >> 12;
                    const uint16_t off0 = static_cast<uint16_t>(file_off & 4095ULL);
                    const uint16_t len0 = static_cast<uint16_t>(std::min<uint32_t>(kTrellisRowBytes, 4096u - off0));
                    int idx0 = n_miss++;
                    miss_reqs[idx0] = {p0 << 12, tmp_pages + static_cast<size_t>(idx0) * 4096u, 4096u};
                    int idx1 = idx0;
                    if (len0 < kTrellisRowBytes) {
                        idx1 = n_miss++;
                        miss_reqs[idx1] = {(p0 + 1u) << 12, tmp_pages + static_cast<size_t>(idx1) * 4096u, 4096u};
                    }
                    pend[n_pend++] = {h, idx0, idx1, off0, len0};
                }
            }
            if (n_miss > 0) {
                reader_.read_batch(miss_reqs, n_miss);
                stats_.nvme_reads += static_cast<uint64_t>(n_miss);
                uint16_t packed33[kTrellisRowWords];
                for (int i = 0; i < n_pend; ++i) {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(packed33);
                    std::memcpy(dst, tmp_pages + static_cast<size_t>(pend[i].p0) * 4096u + pend[i].off0, pend[i].len0);
                    if (pend[i].len0 < kTrellisRowBytes) {
                        std::memcpy(dst + pend[i].len0, tmp_pages + static_cast<size_t>(pend[i].p1) * 4096u,
                                    kTrellisRowBytes - pend[i].len0);
                    }
                    decode_trellis_row_host(packed33, pend[i].h, dst_fp16 + static_cast<size_t>(pend[i].h) * 128u);
                }
            }
            return;
        }
        if (++cur_epoch_ == 0) {
            std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
            cur_epoch_ = 1;
        }
        TrellisRowLoc locs[kMaxHeads];
        UringBatchReader::ReadReq miss_reqs[kMaxHeads * 2];
        int n_miss = 0;
        auto get_page = [&](uint64_t page_key) -> uint32_t {
            uint32_t slot = key_to_slot_.find(page_key);
            if (slot != FlatKeyMap::kNotFound) {
                if (slot_freq_[slot] < 3) ++slot_freq_[slot];
                slot_epoch_[slot] = cur_epoch_;
                return slot;
            }
            uint32_t ns = allocate_slot_s3fifo(page_key);
            miss_reqs[n_miss++] = {page_key << 12, cache_slab_ + static_cast<size_t>(ns) * 4096u, 4096u};
            return ns;
        };
        for (int h = 0; h < count; ++h) {
            ++stats_.lookups;
            const uint64_t file_off = trellis_file_offset_ + (row_ids[h] % total_rows_) * kTrellisRowBytes;
            const uint64_t p0 = file_off >> 12;
            const uint16_t off0 = static_cast<uint16_t>(file_off & 4095ULL);
            const uint16_t len0 = static_cast<uint16_t>(std::min<uint32_t>(kTrellisRowBytes, 4096u - off0));
            const int before = n_miss;
            const uint32_t s0 = get_page(p0);
            const uint32_t s1 = (len0 < kTrellisRowBytes) ? get_page(p0 + 1) : s0;
            if (n_miss == before) ++stats_.cache_hits;
            locs[h] = {s0, s1, off0, len0};
        }
        if (n_miss > 0) {
            auto t0 = std::chrono::steady_clock::now();
            reader_.read_batch(miss_reqs, n_miss);
            auto t1 = std::chrono::steady_clock::now();
            stats_.nvme_reads += static_cast<uint64_t>(n_miss);
            stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        uint16_t packed33[kTrellisRowWords];
        for (int h = 0; h < count; ++h) {
            const auto& loc = locs[h];
            uint8_t* dst = reinterpret_cast<uint8_t*>(packed33);
            std::memcpy(dst, cache_slab_ + static_cast<size_t>(loc.slot0) * 4096u + loc.off0, loc.len0);
            if (loc.len0 < kTrellisRowBytes) {
                std::memcpy(dst + loc.len0, cache_slab_ + static_cast<size_t>(loc.slot1) * 4096u,
                            kTrellisRowBytes - loc.len0);
            }
            decode_trellis_row_host(packed33, h, dst_fp16 + static_cast<size_t>(h) * 128u);
        }
        return;
    }
    const uint16_t* row_ptrs[kMaxHeads];
    UringBatchReader::ReadReq miss_reqs[kMaxHeads];
    int n_miss = 0;

    if (++cur_epoch_ == 0) {
        std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
        cur_epoch_ = 1;
    }

    const size_t entry_bytes = cfg_.qwen4_concat_mode
        ? (static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t))
        : row_bytes_;
    const size_t entries_per_page = row_bytes_ / entry_bytes;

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

void TieredEngramStore::populate_batch_slots(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, bool count_in_stats, bool record_ptrs)
{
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
        uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
        const uint16_t** ptrs_m = scratch_ptrs_.data() + static_cast<size_t>(m) * kMaxHeads;
        int& cnt_m = scratch_counts_[static_cast<size_t>(m)];
        hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows_m, cnt_m);
        for (int i = 0; i < cnt_m; ++i) {
            if (count_in_stats) ++stats_.lookups;
            const uint64_t row_id = rows_m[i];
            const uint64_t page_key = row_id / entries_per_page;
            const size_t byte_off = (row_id % entries_per_page) * entry_bytes;
            uint32_t slot = key_to_slot_.find(page_key);
            if (slot != FlatKeyMap::kNotFound) {
                if (count_in_stats) ++stats_.cache_hits;
                if (slot_freq_[slot] < 3) ++slot_freq_[slot];
                slot_epoch_[slot] = cur_epoch_;
                if (record_ptrs) {
                    ptrs_m[i] = reinterpret_cast<const uint16_t*>(
                        cache_slab_ + static_cast<size_t>(slot) * row_bytes_ + byte_off);
                }
            } else {
                // Inserting immediately into key_to_slot_ automatically deduplicates
                // identical 4 KiB page misses across all heads and all M tokens!
                uint32_t new_slot = allocate_slot_s3fifo(page_key);
                uint8_t* dst_slot = cache_slab_ + static_cast<size_t>(new_slot) * row_bytes_;
                if (record_ptrs) {
                    ptrs_m[i] = reinterpret_cast<const uint16_t*>(dst_slot + byte_off);
                }
                scratch_miss_reqs_[static_cast<size_t>(n_miss++)] = {
                    page_key * row_bytes_, dst_slot, static_cast<uint32_t>(row_bytes_)
                };
            }
        }
    }

    if (n_miss > 0) {
        auto t0 = std::chrono::steady_clock::now();
        reader_.read_batch(scratch_miss_reqs_.data(), n_miss);
        auto t1 = std::chrono::steady_clock::now();
        stats_.nvme_reads += static_cast<uint64_t>(n_miss);
        stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
}

void TieredEngramStore::gather_batch_to_host_impl(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, __half* dst_fp16)
{
    M = std::min(M, kMaxBatchM);
    // A batch pins every referenced page until its reads and gathers finish.
    // Bound each epoch by the worst-case distinct page count even for tiny
    // caches. Keep a single contiguous host output and one DMA for all rows.
    const int limit = static_cast<int>(std::min<size_t>(kMaxBatchM, cache_capacity_rows_ / kMaxHeads));
    for (int start = 0; start < M; start += limit) {
        const int count = std::min(M - start, limit);
        const bool gather = dst_fp16 != nullptr;
        populate_batch_slots(tok_m2 + start, tok_m1 + start, tok_cur + start, count,
                             /*count_in_stats=*/gather, /*record_ptrs=*/gather);
        if (!gather) continue;
        for (int m = 0; m < count; ++m) {
            const uint16_t* const* ptrs = scratch_ptrs_.data() + static_cast<size_t>(m) * kMaxHeads;
            __half* out = dst_fp16 + static_cast<size_t>(start + m) * cfg_.embed_dim;
            if (cfg_.qwen4_concat_mode) {
                concat_heads_avx2_f16c(ptrs, scratch_counts_[m], out);
            } else {
                sum_rows_avx2_f16c(ptrs, scratch_counts_[m], out);
            }
        }
    }
}

void TieredEngramStore::populate_trellis_batch_slots(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, bool count_in_stats, bool record_locs)
{
    int n_miss = 0;
    if (++cur_epoch_ == 0) {
        std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
        cur_epoch_ = 1;
    }

    auto get_page = [&](uint64_t page_key) -> uint32_t {
        uint32_t slot = key_to_slot_.find(page_key);
        if (slot != FlatKeyMap::kNotFound) {
            if (slot_freq_[slot] < 3) ++slot_freq_[slot];
            slot_epoch_[slot] = cur_epoch_;
            return slot;
        }
        uint32_t ns = allocate_slot_s3fifo(page_key);
        scratch_miss_reqs_[static_cast<size_t>(n_miss++)] = {
            page_key << 12, cache_slab_ + static_cast<size_t>(ns) * 4096u, 4096u
        };
        return ns;
    };

    for (int m = 0; m < M; ++m) {
        uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
        TrellisRowLoc* locs_m = scratch_trellis_locs_.data() + static_cast<size_t>(m) * kMaxHeads;
        int& cnt_m = scratch_counts_[static_cast<size_t>(m)];
        hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows_m, cnt_m);
        for (int i = 0; i < cnt_m; ++i) {
            if (count_in_stats) ++stats_.lookups;
            const uint64_t file_off = trellis_file_offset_ + (rows_m[i] % total_rows_) * kTrellisRowBytes;
            const uint64_t p0 = file_off >> 12;
            const uint16_t off0 = static_cast<uint16_t>(file_off & 4095ULL);
            const uint16_t len0 = static_cast<uint16_t>(std::min<uint32_t>(kTrellisRowBytes, 4096u - off0));
            const int before = n_miss;
            const uint32_t s0 = get_page(p0);
            const uint32_t s1 = (len0 < kTrellisRowBytes) ? get_page(p0 + 1) : s0;
            if (count_in_stats && n_miss == before) ++stats_.cache_hits;
            if (record_locs) locs_m[i] = {s0, s1, off0, len0};
        }
    }

    if (n_miss > 0) {
        auto t0 = std::chrono::steady_clock::now();
        reader_.read_batch(scratch_miss_reqs_.data(), n_miss);
        auto t1 = std::chrono::steady_clock::now();
        stats_.nvme_reads += static_cast<uint64_t>(n_miss);
        stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
}

void TieredEngramStore::gather_trellis_batch_to_pinned(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, uint16_t* dst_trellis)
{
    if (trellis_full_ram_) {
        if (dst_trellis != nullptr) {
            gather_trellis_full_ram_cold_to_pinned(tok_m2, tok_m1, tok_cur, M, dst_trellis);
        }
        return;
    }
    M = std::min(M, kMaxBatchM);
    const int num_heads = cfg_.heads_per_ngram * 2;
    const int limit = static_cast<int>(std::min<size_t>(kMaxBatchM, cache_capacity_rows_ / (kMaxHeads * 2)));
    for (int start = 0; start < M; start += std::max(1, limit)) {
        const int count = std::min(M - start, std::max(1, limit));
        const bool gather = (dst_trellis != nullptr);
        populate_trellis_batch_slots(tok_m2 + start, tok_m1 + start, tok_cur + start,
                                     count, /*count_in_stats=*/gather, /*record_locs=*/gather);
        if (!gather) continue;
        for (int m = 0; m < count; ++m) {
            const TrellisRowLoc* locs = scratch_trellis_locs_.data() + static_cast<size_t>(m) * kMaxHeads;
            uint16_t* dst_m = dst_trellis + static_cast<size_t>(start + m) * static_cast<size_t>(num_heads) * kTrellisRowWords;
            const int cnt = scratch_counts_[static_cast<size_t>(m)];
            for (int h = 0; h < cnt; ++h) {
                const auto& loc = locs[h];
                uint8_t* dst = reinterpret_cast<uint8_t*>(dst_m + static_cast<size_t>(h) * kTrellisRowWords);
                const uint8_t* p0 = cache_slab_ + static_cast<size_t>(loc.slot0) * 4096u + loc.off0;
                if (loc.len0 == kTrellisRowBytes) {
                    std::memcpy(dst, p0, kTrellisRowBytes);
                } else {
                    std::memcpy(dst, p0, loc.len0);
                    std::memcpy(dst + loc.len0,
                                cache_slab_ + static_cast<size_t>(loc.slot1) * 4096u,
                                kTrellisRowBytes - loc.len0);
                }
            }
        }
    }
}

void TieredEngramStore::gather_batch_to_host(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, __half* dst_fp16)
{
    wait_prefetch_submitted();
    if (trellis_mode_) {
        M = std::min(M, kMaxBatchM);
        const int num_heads = cfg_.heads_per_ngram * 2;
        gather_trellis_batch_to_pinned(tok_m2, tok_m1, tok_cur, M, pinned_trellis_);
        for (int m = 0; m < M; ++m) {
            const uint16_t* src_m = pinned_trellis_ + static_cast<size_t>(m) * static_cast<size_t>(num_heads) * kTrellisRowWords;
            __half* out_m = dst_fp16 + static_cast<size_t>(m) * cfg_.embed_dim;
            for (int h = 0; h < num_heads; ++h) {
                decode_trellis_row_host(src_m + static_cast<size_t>(h) * kTrellisRowWords,
                                        h, out_m + static_cast<size_t>(h) * 128u);
            }
        }
        return;
    }
    gather_batch_to_host_impl(tok_m2, tok_m1, tok_cur, M, dst_fp16);
}

bool TieredEngramStore::try_stage_cached_batch(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
    int M, __half* d_gpu_dst, hipStream_t compute_stream)
{
    if (M <= 0 || M > kMaxBatchM) return false;
    wait_prefetch_submitted();
    if (trellis_mode_) {
        const int num_heads = cfg_.heads_per_ngram * 2;
        if (trellis_full_ram_) {
            const bool all_ready = all_chunks_ready_.load(std::memory_order_acquire);
            if (all_ready) {
                // The worker has finished its pending gather and will no longer
                // need the temporary NVMe staging buffer.
                if (cold_page_buf_) {
                    qw_aligned_free(cold_page_buf_);
                    cold_page_buf_ = nullptr;
                    cold_page_cap_ = 0;
                }
                uint64_t rows[kMaxHeads];
                for (int m = 0; m < M; ++m) {
                    int cnt = 0;
                    hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows, cnt);
                    uint16_t* dst_m = pinned_trellis_ + static_cast<size_t>(m) * static_cast<size_t>(num_heads) * kTrellisRowWords;
                    for (int h = 0; h < cnt; ++h) {
                        const uint64_t r = rows[h] % total_rows_;
                        std::memcpy(dst_m + static_cast<size_t>(h) * kTrellisRowWords,
                                    trellis_ram_ + r * kTrellisRowBytes,
                                    kTrellisRowBytes);
                    }
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
                    int& cnt_m = scratch_counts_[static_cast<size_t>(m)];
                    hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows_m, cnt_m);
                    for (int h = 0; h < cnt_m; ++h) {
                        if (!trellis_row_ready_in_ram(rows_m[h])) return false;
                    }
                }
                for (int m = 0; m < M; ++m) {
                    const uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
                    const int cnt = scratch_counts_[static_cast<size_t>(m)];
                    uint16_t* dst_m = pinned_trellis_ + static_cast<size_t>(m) * static_cast<size_t>(num_heads) * kTrellisRowWords;
                    for (int h = 0; h < cnt; ++h) {
                        const uint64_t r = rows_m[h] % total_rows_;
                        std::memcpy(dst_m + static_cast<size_t>(h) * kTrellisRowWords,
                                    trellis_ram_ + r * kTrellisRowBytes,
                                    kTrellisRowBytes);
                    }
                }
            }
            const uint64_t total_lookups = static_cast<uint64_t>(M) * static_cast<uint64_t>(num_heads);
            stats_.lookups += total_lookups;
            stats_.cache_hits += total_lookups;
            ++stats_.inline_fast_batches;
            const size_t copy_bytes = static_cast<size_t>(M) * static_cast<size_t>(num_heads) *
                                      kTrellisRowWords * sizeof(uint16_t);
            HIP_CHECK(hipMemcpyAsync(d_trellis_buf_, pinned_trellis_, copy_bytes,
                                     hipMemcpyHostToDevice, compute_stream));
            engram_decode_mul1_k4_fp16(d_trellis_buf_, d_head_bias_, d_gpu_dst, M, num_heads, compute_stream);
            return true;
        }
        uint64_t total_lookups = 0;
        for (int m = 0; m < M; ++m) {
            uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
            TrellisRowLoc* locs_m = scratch_trellis_locs_.data() + static_cast<size_t>(m) * kMaxHeads;
            int& cnt_m = scratch_counts_[static_cast<size_t>(m)];
            hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows_m, cnt_m);
            for (int h = 0; h < cnt_m; ++h) {
                const uint64_t file_off = trellis_file_offset_ + (rows_m[h] % total_rows_) * kTrellisRowBytes;
                const uint64_t p0 = file_off >> 12;
                const uint16_t off0 = static_cast<uint16_t>(file_off & 4095ULL);
                const uint16_t len0 = static_cast<uint16_t>(std::min<uint32_t>(kTrellisRowBytes, 4096u - off0));
                const uint32_t s0 = key_to_slot_.find(p0);
                if (s0 == FlatKeyMap::kNotFound) return false;
                uint32_t s1 = s0;
                if (len0 < kTrellisRowBytes) {
                    s1 = key_to_slot_.find(p0 + 1);
                    if (s1 == FlatKeyMap::kNotFound) return false;
                }
                locs_m[h] = {s0, s1, off0, len0};
                ++total_lookups;
            }
        }
        stats_.lookups += total_lookups;
        stats_.cache_hits += total_lookups;
        ++stats_.inline_fast_batches;

        for (int m = 0; m < M; ++m) {
            const TrellisRowLoc* locs = scratch_trellis_locs_.data() + static_cast<size_t>(m) * kMaxHeads;
            uint16_t* dst_m = pinned_trellis_ + static_cast<size_t>(m) * static_cast<size_t>(num_heads) * kTrellisRowWords;
            const int cnt = scratch_counts_[static_cast<size_t>(m)];
            for (int h = 0; h < cnt; ++h) {
                const auto& loc = locs[h];
                if (slot_freq_[loc.slot0] < 3) ++slot_freq_[loc.slot0];
                uint8_t* dst = reinterpret_cast<uint8_t*>(dst_m + static_cast<size_t>(h) * kTrellisRowWords);
                const uint8_t* p0 = cache_slab_ + static_cast<size_t>(loc.slot0) * 4096u + loc.off0;
                if (loc.len0 == kTrellisRowBytes) {
                    std::memcpy(dst, p0, kTrellisRowBytes);
                } else {
                    if (slot_freq_[loc.slot1] < 3) ++slot_freq_[loc.slot1];
                    std::memcpy(dst, p0, loc.len0);
                    std::memcpy(dst + loc.len0,
                                cache_slab_ + static_cast<size_t>(loc.slot1) * 4096u,
                                kTrellisRowBytes - loc.len0);
                }
            }
        }
        const size_t copy_bytes = static_cast<size_t>(M) * static_cast<size_t>(num_heads) *
                                  kTrellisRowWords * sizeof(uint16_t);
        HIP_CHECK(hipMemcpyAsync(d_trellis_buf_, pinned_trellis_, copy_bytes,
                                 hipMemcpyHostToDevice, compute_stream));
        engram_decode_mul1_k4_fp16(d_trellis_buf_, d_head_bias_, d_gpu_dst, M, num_heads, compute_stream);
        return true;
    }

    const size_t entry_bytes = cfg_.qwen4_concat_mode
        ? (static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t))
        : row_bytes_;
    const size_t entries_per_page = row_bytes_ / entry_bytes;

    // Pass 1: Probe FlatKeyMap for 100% RAM cache residency without mutating stats on partial miss
    uint32_t found_slots[16 * 16];  // fast stack path for M <= 16
    const bool use_stack_slots = (M <= 16 && cfg_.heads_per_ngram * 2 <= 16);
    uint64_t total_lookups = 0;

    for (int m = 0; m < M; ++m) {
        uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
        const uint16_t** ptrs_m = scratch_ptrs_.data() + static_cast<size_t>(m) * kMaxHeads;
        int& cnt_m = scratch_counts_[static_cast<size_t>(m)];
        hash_ngrams(tok_m2[m], tok_m1[m], tok_cur[m], rows_m, cnt_m);
        for (int i = 0; i < cnt_m; ++i) {
            const uint64_t row_id = rows_m[i];
            const uint64_t page_key = row_id / entries_per_page;
            uint32_t slot = key_to_slot_.find(page_key);
            if (slot == FlatKeyMap::kNotFound) {
                return false;  // Fallback to overlapped io_uring worker!
            }
            const size_t byte_off = (row_id % entries_per_page) * entry_bytes;
            ptrs_m[i] = reinterpret_cast<const uint16_t*>(
                cache_slab_ + static_cast<size_t>(slot) * row_bytes_ + byte_off);
            if (use_stack_slots) {
                found_slots[total_lookups] = slot;
            }
            ++total_lookups;
        }
    }

    // Pass 2: All 16*M pages hit in RAM! Update S3-FIFO frequencies & stats, gather AVX2+F16C, H2D DMA
    stats_.lookups += total_lookups;
    stats_.cache_hits += total_lookups;
    ++stats_.inline_fast_batches;

    if (use_stack_slots) {
        for (uint64_t k = 0; k < total_lookups; ++k) {
            uint32_t s = found_slots[k];
            if (slot_freq_[s] < 3) ++slot_freq_[s];
        }
    } else {
        for (int m = 0; m < M; ++m) {
            const uint64_t* rows_m = scratch_rows_.data() + static_cast<size_t>(m) * kMaxHeads;
            const int cnt_m = scratch_counts_[static_cast<size_t>(m)];
            for (int i = 0; i < cnt_m; ++i) {
                uint32_t s = key_to_slot_.find(rows_m[i] / entries_per_page);
                if (s != FlatKeyMap::kNotFound && slot_freq_[s] < 3) ++slot_freq_[s];
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        const uint16_t* const* ptrs_m = scratch_ptrs_.data() + static_cast<size_t>(m) * kMaxHeads;
        const int cnt_m = scratch_counts_[static_cast<size_t>(m)];
        if (cfg_.qwen4_concat_mode) {
            concat_heads_avx2_f16c(ptrs_m, cnt_m,
                                   pinned_out_ + static_cast<size_t>(m) * cfg_.embed_dim);
        } else {
            sum_rows_avx2_f16c(ptrs_m, cnt_m,
                               pinned_out_ + static_cast<size_t>(m) * cfg_.embed_dim);
        }
    }

    HIP_CHECK(hipMemcpyAsync(d_gpu_dst, pinned_out_, static_cast<size_t>(M) * out_vec_bytes_,
                             hipMemcpyHostToDevice, compute_stream));
    return true;
}

void TieredEngramStore::prewarm_sequence(const int32_t* tokens, size_t len, bool count_in_stats) {
    if (!tokens || len == 0 || trellis_full_ram_) return;
    wait_prefetch_submitted();

    if (trellis_mode_) {
        std::vector<UringBatchReader::ReadReq> reqs;
        reqs.reserve(std::min<size_t>(len * 16, 4096));
        if (++cur_epoch_ == 0) {
            std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
            cur_epoch_ = 1;
        }
        auto touch_page = [&](uint64_t page_key) -> bool {
            uint32_t slot = key_to_slot_.find(page_key);
            if (slot != FlatKeyMap::kNotFound) {
                if (slot_freq_[slot] < 3) ++slot_freq_[slot];
                slot_epoch_[slot] = cur_epoch_;
                return true;
            }
            uint32_t ns = allocate_slot_s3fifo(page_key);
            reqs.push_back({page_key << 12, cache_slab_ + static_cast<size_t>(ns) * 4096u, 4096u});
            return false;
        };
        uint64_t rows[kMaxHeads];
        size_t epoch_start = 0;
        for (size_t idx = 0; idx < len; ++idx) {
            int32_t t2 = (idx >= 2) ? tokens[idx - 2] : cfg_.eos_token_id;
            int32_t t1 = (idx >= 1) ? tokens[idx - 1] : cfg_.eos_token_id;
            int32_t t0 = tokens[idx];
            int cnt = 0;
            hash_ngrams(t2, t1, t0, rows, cnt);
            for (int h = 0; h < cnt; ++h) {
                const uint64_t file_off = trellis_file_offset_ + (rows[h] % total_rows_) * kTrellisRowBytes;
                const uint64_t p0 = file_off >> 12;
                const uint32_t off0 = static_cast<uint32_t>(file_off & 4095ULL);
                bool hit = touch_page(p0);
                if (off0 + kTrellisRowBytes > 4096u) hit = touch_page(p0 + 1) && hit;
                if (count_in_stats) {
                    ++stats_.lookups;
                    if (hit) ++stats_.cache_hits;
                }
            }
            if (reqs.size() >= 2048 || idx + 1 - epoch_start >= cache_capacity_rows_ / (kMaxHeads * 2)) {
                epoch_start = idx + 1;
                auto t_a = std::chrono::steady_clock::now();
                reader_.read_batch(reqs.data(), static_cast<int>(reqs.size()));
                auto t_b = std::chrono::steady_clock::now();
                if (count_in_stats) {
                    stats_.nvme_reads += reqs.size();
                    stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t_b - t_a).count();
                }
                reqs.clear();
                if (++cur_epoch_ == 0) {
                    std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
                    cur_epoch_ = 1;
                }
            }
        }
        if (!reqs.empty()) {
            auto t_a = std::chrono::steady_clock::now();
            reader_.read_batch(reqs.data(), static_cast<int>(reqs.size()));
            auto t_b = std::chrono::steady_clock::now();
            if (count_in_stats) {
                stats_.nvme_reads += reqs.size();
                stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t_b - t_a).count();
            }
        }
        return;
    }

    const size_t entry_bytes = cfg_.qwen4_concat_mode
        ? (static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t))
        : row_bytes_;
    const size_t entries_per_page = row_bytes_ / entry_bytes;

    std::vector<UringBatchReader::ReadReq> reqs;
    reqs.reserve(std::min<size_t>(len * 16, 4096));

    if (++cur_epoch_ == 0) {
        std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
        cur_epoch_ = 1;
    }

    uint64_t rows[kMaxHeads];
    int cnt = 0;
    size_t epoch_start = 0;
    for (size_t idx = 0; idx < len; ++idx) {
        int32_t t2 = (idx >= 2) ? tokens[idx - 2] : cfg_.eos_token_id;
        int32_t t1 = (idx >= 1) ? tokens[idx - 1] : cfg_.eos_token_id;
        int32_t t0 = tokens[idx];
        hash_ngrams(t2, t1, t0, rows, cnt);
        for (int i = 0; i < cnt; ++i) {
            const uint64_t page_key = rows[i] / entries_per_page;
            uint32_t slot = key_to_slot_.find(page_key);
            if (slot != FlatKeyMap::kNotFound) {
                if (slot_freq_[slot] < 3) ++slot_freq_[slot];
                slot_epoch_[slot] = cur_epoch_;
                if (count_in_stats) {
                    ++stats_.lookups;
                    ++stats_.cache_hits;
                }
            } else {
                uint32_t new_slot = allocate_slot_s3fifo(page_key);
                uint8_t* dst_slot = cache_slab_ + static_cast<size_t>(new_slot) * row_bytes_;
                reqs.push_back({page_key * row_bytes_, dst_slot, static_cast<uint32_t>(row_bytes_)});
                if (count_in_stats) {
                    ++stats_.lookups;
                }
            }
        }
        // Cache hits also pin pages, even when no I/O has been queued.
        if (reqs.size() >= 2048 || idx + 1 - epoch_start >= cache_capacity_rows_ / kMaxHeads) {
            epoch_start = idx + 1;
            auto t_a = std::chrono::steady_clock::now();
            reader_.read_batch(reqs.data(), static_cast<int>(reqs.size()));
            auto t_b = std::chrono::steady_clock::now();
            if (count_in_stats) {
                stats_.nvme_reads += reqs.size();
                stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t_b - t_a).count();
            }
            reqs.clear();
            if (++cur_epoch_ == 0) {
                std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
                cur_epoch_ = 1;
            }
        }
    }

    if (!reqs.empty()) {
        auto t_a = std::chrono::steady_clock::now();
        reader_.read_batch(reqs.data(), static_cast<int>(reqs.size()));
        auto t_b = std::chrono::steady_clock::now();
        if (count_in_stats) {
            stats_.nvme_reads += reqs.size();
            stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t_b - t_a).count();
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
    std::memcpy(job_t2_.data(), tok_m2, static_cast<size_t>(M) * sizeof(int32_t));
    std::memcpy(job_t1_.data(), tok_m1, static_cast<size_t>(M) * sizeof(int32_t));
    std::memcpy(job_t0_.data(), tok_cur, static_cast<size_t>(M) * sizeof(int32_t));
    job_gpu_dst_ = d_gpu_dst;
    job_stream_ = dma_stream;
    job_event_ = ready_event;
    job_prewarm_only_ = false;
    has_job_ = true;
    job_done_ = false;
    lk.unlock();
    cv_req_.notify_one();
}

void TieredEngramStore::prewarm_window_async(
    const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur, int M)
{
    if (M <= 0 || trellis_full_ram_) return;
    if (M > kMaxBatchM) M = kMaxBatchM;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return job_done_; });
    job_M_ = M;
    std::memcpy(job_t2_.data(), tok_m2, static_cast<size_t>(M) * sizeof(int32_t));
    std::memcpy(job_t1_.data(), tok_m1, static_cast<size_t>(M) * sizeof(int32_t));
    std::memcpy(job_t0_.data(), tok_cur, static_cast<size_t>(M) * sizeof(int32_t));
    job_gpu_dst_ = nullptr;
    job_stream_ = nullptr;
    job_event_ = nullptr;
    job_prewarm_only_ = true;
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
    std::vector<int32_t> t2(static_cast<size_t>(kMaxBatchM));
    std::vector<int32_t> t1(static_cast<size_t>(kMaxBatchM));
    std::vector<int32_t> t0(static_cast<size_t>(kMaxBatchM));

    while (true) {
        int M = 1;
        __half* dst = nullptr;
        hipStream_t stream = nullptr;
        hipEvent_t ev = nullptr;
        bool prewarm_only = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [&] { return stop_ || has_job_; });
            if (stop_) return;
            M = job_M_;
            std::memcpy(t2.data(), job_t2_.data(), static_cast<size_t>(M) * sizeof(int32_t));
            std::memcpy(t1.data(), job_t1_.data(), static_cast<size_t>(M) * sizeof(int32_t));
            std::memcpy(t0.data(), job_t0_.data(), static_cast<size_t>(M) * sizeof(int32_t));
            dst = job_gpu_dst_;
            stream = job_stream_;
            ev = job_event_;
            prewarm_only = job_prewarm_only_;
            has_job_ = false;
        }

        if (prewarm_only) {
            if (trellis_mode_) {
                gather_trellis_batch_to_pinned(t2.data(), t1.data(), t0.data(), M, nullptr);
            } else {
                gather_batch_to_host_impl(t2.data(), t1.data(), t0.data(), M, nullptr);
            }
        } else if (trellis_mode_) {
            const int num_heads = cfg_.heads_per_ngram * 2;
            gather_trellis_batch_to_pinned(t2.data(), t1.data(), t0.data(), M, pinned_trellis_);
            const size_t copy_bytes = static_cast<size_t>(M) * static_cast<size_t>(num_heads) *
                                      kTrellisRowWords * sizeof(uint16_t);
            HIP_CHECK(hipMemcpyAsync(d_trellis_buf_, pinned_trellis_, copy_bytes,
                                     hipMemcpyHostToDevice, stream));
            engram_decode_mul1_k4_fp16(d_trellis_buf_, d_head_bias_, dst, M, num_heads, stream);
            if (ev) HIP_CHECK(hipEventRecord(ev, stream));
        } else {
            gather_batch_to_host_impl(t2.data(), t1.data(), t0.data(), M, pinned_out_);

            // Async 4 KiB..1 MiB DMA over PCIe 5.0 x16 + signal Layer 1 PLE event
            HIP_CHECK(hipMemcpyAsync(dst, pinned_out_, static_cast<size_t>(M) * out_vec_bytes_,
                                     hipMemcpyHostToDevice, stream));
            if (ev) HIP_CHECK(hipEventRecord(ev, stream));
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_done_ = true;
        }
        cv_done_.notify_one();
    }
}

}  // namespace qwen4
