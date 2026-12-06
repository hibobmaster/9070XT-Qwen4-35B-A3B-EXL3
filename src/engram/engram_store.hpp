#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct EngramConfig {
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int embed_dim = 2048;                       // 4096 bytes per row (exact 4 KiB NVMe page!)
    size_t lru_cache_bytes = 8ULL << 30;        // 8 GiB Zipfian LRU cache on 22 GiB RAM host
    int uring_queue_depth = 64;
    bool use_o_direct = true;
};

struct EngramStats {
    uint64_t lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t nvme_reads = 0;
    double total_nvme_us = 0.0;
};

// Zero-dependency Linux io_uring batch reader for 4 KiB-aligned NVMe random reads.
class UringBatchReader {
public:
    UringBatchReader() = default;
    ~UringBatchReader();
    UringBatchReader(const UringBatchReader&) = delete;
    UringBatchReader& operator=(const UringBatchReader&) = delete;

    void open(const std::string& file_path, int queue_depth = 64, bool use_o_direct = true);
    void close();

    struct ReadReq {
        uint64_t file_offset;
        void* dst_aligned_buf;
        uint32_t length;
    };

    // Submit all requests in a single io_uring_enter syscall and wait for completion.
    void read_batch(const ReadReq* reqs, int count);

    bool is_open() const { return file_fd_ >= 0; }
    bool using_uring() const { return ring_fd_ >= 0; }

private:
    int file_fd_ = -1;
    int ring_fd_ = -1;
    void* sq_ring_ = nullptr;
    size_t sq_ring_sz_ = 0;
    void* cq_ring_ = nullptr;
    size_t cq_ring_sz_ = 0;
    void* sqes_ = nullptr;
    size_t sqes_sz_ = 0;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_mask_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_mask_ = nullptr;
    void* cqes_ = nullptr;
    int qdepth_ = 0;
};

// Tiered Engram (PLE) store:
//   Tier 1: Bounded 4 KiB-aligned Clock/LRU RAM cache (up to 8 GiB = 2M rows)
//   Tier 2: Batched Linux io_uring O_DIRECT reads from NVMe
//   Tier 3: AVX2 row gather -> HIP pinned host staging -> async PCIe 5.0 x16 DMA to GPU
class TieredEngramStore {
public:
    TieredEngramStore() = default;
    ~TieredEngramStore();
    TieredEngramStore(const TieredEngramStore&) = delete;
    TieredEngramStore& operator=(const TieredEngramStore&) = delete;

    void init(const std::string& packed_engram_path,
              uint64_t total_rows,
              const EngramConfig& cfg = {});

    // Compute the 16 n-gram row indices (8 bigram + 8 trigram heads) for token window.
    void hash_ngrams(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
                     uint64_t* out_rows, int& out_count) const;

    // Synchronous gather + AVX2 sum into pinned host staging buffer [2048] FP16.
    void gather_rows_to_host(const uint64_t* row_ids, int count, __half* dst_fp16);

    // Kick off asynchronous prefetch + AVX2 gather + PCIe 5.0 DMA to d_gpu_dst [2048] FP16.
    // Call at t=0 (before Layer 0) so data arrives before Layer 2!
    void prefetch_async(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
                        __half* d_gpu_dst, hipStream_t dma_stream, hipEvent_t ready_event);

    // Wait for the CPU worker to finish submitting the async DMA (before hipStreamWaitEvent).
    void wait_prefetch_submitted();

    EngramStats stats() const { return stats_; }

private:
    void worker_loop();

    EngramConfig cfg_{};
    uint64_t total_rows_ = 0;
    size_t row_bytes_ = 4096;

    UringBatchReader reader_;

    // Pre-allocated 4 KiB-aligned LRU slab + clock-eviction table
    size_t cache_capacity_rows_ = 0;
    uint8_t* cache_slab_ = nullptr;
    std::vector<uint64_t> slot_key_;
    std::vector<uint8_t> slot_ref_;
    std::unordered_map<uint64_t, uint32_t> key_to_slot_;
    size_t clock_hand_ = 0;

    // Pinned host staging buffer for zero-copy PCIe 5.0 DMA
    __half* pinned_out_ = nullptr;
    uint8_t* miss_scratch_ = nullptr;

    // Background worker thread
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    bool has_job_ = false;
    bool job_done_ = true;

    int32_t job_t2_ = 0, job_t1_ = 0, job_t0_ = 0;
    __half* job_gpu_dst_ = nullptr;
    hipStream_t job_stream_ = nullptr;
    hipEvent_t job_event_ = nullptr;

    EngramStats stats_{};
};

}  // namespace qwen4
