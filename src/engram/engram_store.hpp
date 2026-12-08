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
#include <vector>

namespace qwen4 {

struct EngramConfig {
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int embed_dim = 2048;                       // output embedding dim (2048 FP16 = 4096 B)
    size_t lru_cache_bytes = 8ULL << 30;        // 8 GiB Zipfian S3-FIFO cache on 22 GiB RAM host
    int uring_queue_depth = 256;                // Deep NVMe queue depth for M=256 chunked prefill
    bool use_o_direct = true;

    // Exact Qwen4MoeTextNGramEmbedding mode (16 heads x 128 BF16 concatenated -> 2048 FP16,
    // reading 4 KiB-aligned pages from flat [total_rows, 128] BF16 engram.bin with zero SSD writes).
    bool qwen4_concat_mode = false;
    int head_dim = 128;
    int32_t eos_token_id = 248044;
    int64_t layer_multipliers[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    int64_t head_vocab_sizes[16] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    int64_t head_offsets[16] = {
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    };
};

struct EngramStats {
    uint64_t lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t inline_fast_batches = 0;
    uint64_t nvme_reads = 0;
    uint64_t ghost_hits = 0;
    uint64_t small_promotions = 0;
    double total_nvme_us = 0.0;

    double hit_rate() const {
        return lookups ? (100.0 * static_cast<double>(cache_hits) / static_cast<double>(lookups)) : 0.0;
    }
};

// Zero-allocation flat open-addressing hash map (uint64_t -> uint32_t) with backward-shift deletion.
// Eliminates per-entry heap allocations and pointer chasing of std::unordered_map at 2M+ rows.
class FlatKeyMap {
public:
    static constexpr uint64_t kEmptyKey = UINT64_MAX;
    static constexpr uint32_t kNotFound = UINT32_MAX;

    void init(size_t max_entries);
    void clear();

    uint32_t find(uint64_t key) const;
    void insert(uint64_t key, uint32_t value);
    bool erase(uint64_t key);
    size_t size() const { return size_; }

private:
    static inline uint64_t hash_key(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        return x ^ (x >> 33);
    }

    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

// Fixed-capacity circular FIFO queue (zero heap allocations on push/pop).
template <typename T>
class RingQueue {
public:
    void init(size_t capacity) {
        cap_ = capacity;
        buf_.resize(capacity + 1);
        head_ = tail_ = count_ = 0;
    }
    void clear() { head_ = tail_ = count_ = 0; }
    bool empty() const { return count_ == 0; }
    size_t size() const { return count_; }
    size_t capacity() const { return cap_; }

    void push_back(T v) {
        buf_[tail_] = v;
        if (++tail_ == buf_.size()) tail_ = 0;
        ++count_;
    }
    T pop_front() {
        T v = buf_[head_];
        if (++head_ == buf_.size()) head_ = 0;
        --count_;
        return v;
    }

private:
    std::vector<T> buf_;
    size_t cap_ = 0;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;
};

// Zero-dependency Linux io_uring batch reader for 4 KiB-aligned NVMe random reads.
class UringBatchReader {
public:
    UringBatchReader() = default;
    ~UringBatchReader();
    UringBatchReader(const UringBatchReader&) = delete;
    UringBatchReader& operator=(const UringBatchReader&) = delete;

    void open(const std::string& file_path, int queue_depth = 256, bool use_o_direct = true);
    void close();

    struct ReadReq {
        uint64_t file_offset;
        void* dst_aligned_buf;
        uint32_t length;
    };

    // Submit all requests in batched io_uring_enter syscalls and wait for completion.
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
//   Tier 1: Bounded 4 KiB-aligned S3-FIFO scan-resistant RAM cache (up to 8 GiB = 2M pages)
//           with zero-allocation open-addressing hash map (10% Small + 90% Main + Ghost queue)
//   Tier 2: Batched Linux io_uring O_DIRECT reads from NVMe (deduplicated across up to M=512 tokens)
//   Tier 3: Inline zero-sync AVX2 + F16C RAM-cache fast path (~1.2 us for M=1) + async worker fallback
class TieredEngramStore {
public:
    static constexpr int kMaxBatchM = 512;
    static constexpr int kMaxHeads  = 32;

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

    // Synchronous gather + AVX2/F16C sum/concat into host buffer [2048] FP16.
    void gather_rows_to_host(const uint64_t* row_ids, int count, __half* dst_fp16);

    // Synchronous batched gather for M in [1..kMaxBatchM] tokens (single deduplicated io_uring batch!).
    void gather_batch_to_host(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                              int M, __half* dst_fp16);

    // Zero-sync inline fast path: if all 16*M page keys are already resident in the RAM S3-FIFO cache,
    // gathers via AVX2+F16C (~1.2 us for M=1) and enqueues H2D copy directly on `compute_stream`,
    // allowing a single unified 40-layer HIP Graph launch with zero thread synchronization!
    // Returns false without side effects if any page requires an NVMe read.
    bool try_stage_cached_batch(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                                int M, __half* d_gpu_dst, hipStream_t compute_stream);

    // Pre-warm S3-FIFO RAM cache with deduplicated 4 KiB pages for a token stream in bulk io_uring batches.
    void prewarm_sequence(const int32_t* tokens, size_t len, bool count_in_stats = false);

    // Non-blocking background prewarm of S3-FIFO RAM cache for M token windows (no H2D DMA/event).
    void prewarm_window_async(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur, int M);

    // Kick off asynchronous single-token prefetch + AVX2/F16C gather + PCIe 5.0 DMA to d_gpu_dst [2048] FP16.
    // Call at t=0 (before Layer 0) so data arrives before Layer 1 PLE!
    void prefetch_async(int32_t tok_m2, int32_t tok_m1, int32_t tok_cur,
                        __half* d_gpu_dst, hipStream_t dma_stream, hipEvent_t ready_event);

    // Kick off asynchronous batched M-token (M in [1..kMaxBatchM]) prefetch + PCIe 5.0 DMA to d_gpu_dst [M, 2048] FP16.
    void prefetch_batch_async(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                              int M, __half* d_gpu_dst, hipStream_t dma_stream, hipEvent_t ready_event);

    // Wait for the CPU worker to finish submitting the async DMA (before hipStreamWaitEvent).
    void wait_prefetch_submitted();

    EngramStats stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    void worker_loop();
    void gather_batch_to_host_impl(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                                   int M, __half* dst_fp16);
    void populate_batch_slots(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur,
                              int M, bool count_in_stats, bool record_ptrs);
    void prewarm_batch_to_cache(const int32_t* tok_m2, const int32_t* tok_m1, const int32_t* tok_cur, int M);
    void push_ghost(uint64_t key);
    void evict_small();
    void evict_main();
    uint32_t allocate_slot_s3fifo(uint64_t key);
    void sum_rows_avx2_f16c(const uint16_t* const* row_ptrs, int count, __half* dst_fp16) const;
    void concat_heads_avx2_f16c(const uint16_t* const* row_ptrs, int count, __half* dst_fp16) const;

    EngramConfig cfg_{};
    uint64_t total_rows_ = 0;
    size_t row_bytes_ = 4096;        // S3-FIFO slot size (always 4096 B NVMe page!)
    size_t out_vec_bytes_ = 4096;    // output FP16 vector size (embed_dim * 2 = 4096 B)

    UringBatchReader reader_;

    // Pre-allocated 4 KiB-aligned S3-FIFO slab + zero-malloc open-addressing hash map
    size_t cache_capacity_rows_ = 0;
    size_t small_cap_ = 0;
    size_t main_cap_ = 0;
    size_t ghost_cap_ = 0;
    uint8_t* cache_slab_ = nullptr;

    std::vector<uint64_t> slot_key_;
    std::vector<uint8_t> slot_freq_;     // 2-bit saturating frequency counter (0..3)
    std::vector<uint32_t> slot_epoch_;   // pins slots in-flight during current batch gather
    uint32_t cur_epoch_ = 1;

    FlatKeyMap key_to_slot_;
    FlatKeyMap ghost_map_;
    RingQueue<uint32_t> small_q_;
    RingQueue<uint32_t> main_q_;
    RingQueue<uint64_t> ghost_q_;
    std::vector<uint32_t> free_slots_;

    // Pre-allocated batch gather scratch (zero stack overflow & zero runtime mallocs at M=512)
    std::vector<uint64_t> scratch_rows_;
    std::vector<const uint16_t*> scratch_ptrs_;
    std::vector<int> scratch_counts_;
    std::vector<UringBatchReader::ReadReq> scratch_miss_reqs_;

    // Pinned host staging buffer for zero-copy PCIe 5.0 DMA (sized for kMaxBatchM * out_vec_bytes_ = 2 MiB)
    __half* pinned_out_ = nullptr;

    // Background worker thread
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    bool has_job_ = false;
    bool job_done_ = true;
    bool job_prewarm_only_ = false;

    int job_M_ = 1;
    std::vector<int32_t> job_t2_;
    std::vector<int32_t> job_t1_;
    std::vector<int32_t> job_t0_;
    __half* job_gpu_dst_ = nullptr;
    hipStream_t job_stream_ = nullptr;
    hipEvent_t job_event_ = nullptr;

    EngramStats stats_{};
};

}  // namespace qwen4
