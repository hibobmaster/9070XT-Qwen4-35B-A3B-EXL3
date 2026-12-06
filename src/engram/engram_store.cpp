#include "engram/engram_store.hpp"
#include "core/hip_utils.hpp"
#include "kernels/exl3_codebook.cuh"

#include <fcntl.h>
#include <immintrin.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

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
// TieredEngramStore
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
    if (miss_scratch_) std::free(miss_scratch_);
}

void TieredEngramStore::init(
    const std::string& packed_engram_path,
    uint64_t total_rows,
    const EngramConfig& cfg)
{
    cfg_ = cfg;
    total_rows_ = total_rows;
    row_bytes_ = static_cast<size_t>(cfg_.embed_dim) * sizeof(uint16_t);  // 4096 B

    reader_.open(packed_engram_path, cfg_.uring_queue_depth, cfg_.use_o_direct);

    cache_capacity_rows_ = cfg_.lru_cache_bytes / row_bytes_;
    if (cache_capacity_rows_ < 64) cache_capacity_rows_ = 64;

    if (posix_memalign(reinterpret_cast<void**>(&cache_slab_), 4096,
                       cache_capacity_rows_ * row_bytes_) != 0) {
        throw std::runtime_error("TieredEngramStore: posix_memalign failed for LRU slab");
    }
    if (posix_memalign(reinterpret_cast<void**>(&miss_scratch_), 4096,
                       64 * row_bytes_) != 0) {
        throw std::runtime_error("TieredEngramStore: posix_memalign failed for miss scratch");
    }

    slot_key_.assign(cache_capacity_rows_, UINT64_MAX);
    slot_ref_.assign(cache_capacity_rows_, 0);
    key_to_slot_.reserve(cache_capacity_rows_);

    HIP_CHECK(hipHostMalloc(&pinned_out_, row_bytes_, hipHostMallocDefault));

    stop_ = false;
    job_done_ = true;
    worker_ = std::thread(&TieredEngramStore::worker_loop, this);
}

void TieredEngramStore::hash_ngrams(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
    uint64_t* out_rows, int& out_count) const
{
    const int H = cfg_.heads_per_ngram;
    out_count = 0;
    // Bigram (tok_m1, tok_cur) across H heads
    uint64_t bi_base = (static_cast<uint64_t>(static_cast<uint32_t>(tok_m1)) << 32) |
                        static_cast<uint32_t>(tok_cur);
    for (int h = 0; h < H; ++h) {
        out_rows[out_count++] = mix64(bi_base ^ (static_cast<uint64_t>(h + 1) * 0x517cc1b727220a95ULL)) % total_rows_;
    }
    // Trigram (tok_m2, tok_m1, tok_cur) across H heads
    uint64_t tri_base = mix64(static_cast<uint64_t>(static_cast<uint32_t>(tok_m2))) ^ bi_base;
    for (int h = 0; h < H; ++h) {
        out_rows[out_count++] = mix64(tri_base ^ (static_cast<uint64_t>(h + 17) * 0x2545f4914f6cdd1dULL)) % total_rows_;
    }
}

void TieredEngramStore::gather_rows_to_host(const uint64_t* row_ids, int count, __half* dst_fp16) {
    const uint16_t* row_ptrs[32];
    UringBatchReader::ReadReq miss_reqs[32];
    int miss_slot_idx[32];
    int miss_pos_in_call[32];
    int n_miss = 0;

    for (int i = 0; i < count; ++i) {
        ++stats_.lookups;
        uint64_t key = row_ids[i];
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            ++stats_.cache_hits;
            uint32_t slot = it->second;
            slot_ref_[slot] = 1;
            row_ptrs[i] = reinterpret_cast<const uint16_t*>(cache_slab_ + static_cast<size_t>(slot) * row_bytes_);
        } else {
            // Clock eviction to acquire a 4 KiB-aligned cache slot directly as io_uring destination!
            while (slot_ref_[clock_hand_] != 0) {
                slot_ref_[clock_hand_] = 0;
                clock_hand_ = (clock_hand_ + 1) % cache_capacity_rows_;
            }
            uint32_t victim = static_cast<uint32_t>(clock_hand_);
            clock_hand_ = (clock_hand_ + 1) % cache_capacity_rows_;

            if (slot_key_[victim] != UINT64_MAX) {
                key_to_slot_.erase(slot_key_[victim]);
            }
            slot_key_[victim] = key;
            slot_ref_[victim] = 1;
            key_to_slot_.emplace(key, victim);

            uint8_t* dst_slot = cache_slab_ + static_cast<size_t>(victim) * row_bytes_;
            row_ptrs[i] = reinterpret_cast<const uint16_t*>(dst_slot);
            miss_reqs[n_miss] = {key * row_bytes_, dst_slot, static_cast<uint32_t>(row_bytes_)};
            miss_slot_idx[n_miss] = static_cast<int>(victim);
            miss_pos_in_call[n_miss] = i;
            ++n_miss;
        }
    }

    if (n_miss > 0) {
        auto t0 = std::chrono::steady_clock::now();
        reader_.read_batch(miss_reqs, n_miss);
        auto t1 = std::chrono::steady_clock::now();
        stats_.nvme_reads += static_cast<uint64_t>(n_miss);
        stats_.total_nvme_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    // AVX2 sum of all `count` BF16 rows -> FP16 output vector (2048 dims)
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
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc);
        for (int j = 0; j < 8; ++j) {
            out_u16[d + j] = f32_to_fp16_bits(tmp[j]);
        }
    }
    (void)miss_slot_idx;
    (void)miss_pos_in_call;
}

void TieredEngramStore::prefetch_async(
    int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
    __half* d_gpu_dst, hipStream_t dma_stream, hipEvent_t ready_event)
{
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return job_done_; });
    job_t2_ = tok_m2;
    job_t1_ = tok_m1;
    job_t0_ = tok_cur;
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
        int32_t t2, t1, t0;
        __half* dst = nullptr;
        hipStream_t stream = nullptr;
        hipEvent_t ev = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [&] { return stop_ || has_job_; });
            if (stop_) return;
            t2 = job_t2_; t1 = job_t1_; t0 = job_t0_;
            dst = job_gpu_dst_; stream = job_stream_; ev = job_event_;
            has_job_ = false;
        }

        uint64_t rows[32];
        int count = 0;
        hash_ngrams(t2, t1, t0, rows, count);
        gather_rows_to_host(rows, count, pinned_out_);

        // Async 4 KiB DMA over PCIe 5.0 x16 (<1 us) + signal Layer 2 event
        HIP_CHECK(hipMemcpyAsync(dst, pinned_out_, row_bytes_, hipMemcpyHostToDevice, stream));
        if (ev) HIP_CHECK(hipEventRecord(ev, stream));

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_done_ = true;
        }
        cv_done_.notify_one();
    }
}

}  // namespace qwen4
