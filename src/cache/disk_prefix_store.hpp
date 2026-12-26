#pragma once

#include "core/hip_utils.hpp"
#include "kernels/qsa_attention.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct Hash128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool operator==(const Hash128& o) const { return hi == o.hi && lo == o.lo; }
    bool operator!=(const Hash128& o) const { return !(*this == o); }
    std::string to_hex() const;
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.hi ^ (h.lo * 0x9e3779b97f4a7c15ULL + (h.hi << 6) + (h.hi >> 2)));
    }
};

Hash128 hash_tokens_128(const int32_t* tokens, size_t len);
uint32_t crc32c_update(uint32_t crc, const void* data, size_t len);
inline uint32_t crc32c_compute(const void* data, size_t len) {
    return crc32c_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}
inline uint32_t crc32c_final(uint32_t crc) { return crc ^ 0xFFFFFFFFu; }

struct DiskCheckpointRecord {
    uint64_t ckpt_id = 0;
    std::vector<int32_t> tokens;
    Hash128 token_hash{};
    uint64_t last_used_tick = 0;
    uint64_t hit_count = 0;
    bool is_priority_boundary = false;
    bool has_next_tok = false;
    int32_t next_tok = -1;
    bool is_deterministic = false;
    std::vector<int32_t> det_continuation;
    bool det_hit_stop = false;
    std::vector<Hash128> block_hashes;
    uint32_t num_tail_pages = 0;
    uint64_t ckpt_file_bytes = 0;
};

struct DiskStoreConfig {
    std::string dir;
    uint64_t max_bytes = 32ULL << 30;
    std::string model_fingerprint;
    int num_kv_layers = 0;
    int page_tokens = 16;
    size_t recurrent_slab_bytes = 0;
    size_t kv_page_bytes_per_layer = 0;
    int idx_blocks_per_page = 0;
    Int4Group32* const* d_k_layer_ptrs = nullptr;
    Int4Group32* const* d_v_layer_ptrs = nullptr;
    Int8Vec128* const* d_idx_layer_ptrs = nullptr;
};

struct DiskStoreStats {
    uint64_t snapshots_saved = 0;
    uint64_t snapshots_evicted = 0;
    uint64_t corruption_fallbacks = 0;
    size_t active_snapshots = 0;
    size_t active_superblocks = 0;
    uint64_t bytes_used = 0;
    uint64_t bytes_max = 0;
    double total_save_ms = 0.0;
    double total_restore_ms = 0.0;
};

// Tier-2 NVMe SSD Prefix & Recurrent Checkpoint Store:
//   - Fixed 24 MiB Host RAM (2 x 8 MiB double-buffered staging + 1 x 8 MiB writer buf), 0 B permanent VRAM.
//   - 4K-aligned O_DIRECT I/O (falls back to pread/pwrite + POSIX_FADV_DONTNEED on tmpfs/unsupported FS).
//   - Hardware CRC32C checksums on headers, superblocks, tail pages, and recurrent slabs.
//   - Atomic .tmp -> rename() persistence and crash-safe index.journal recovery.
//   - MTP 1-token lag finality rule (e05aa88): 16-page (256-tok) superblock b is finalized only when
//     L >= 256*(b+1) + 1 and keyed by hash_tokens_128(tokens, 256*(b+1) + 1).
class DiskPrefixStore {
public:
    static constexpr int kSuperblockPages = 16;
    static constexpr size_t kStageBytes = 8ULL << 20;      // 8 MiB per staging slot
    static constexpr size_t kPageListBytes = 4096;         // 4 KiB device-mapped page index list
    static constexpr size_t kHeaderBytes = 4096;           // 4 KiB aligned file header
    static constexpr uint32_t kFormatVersion = 1;

    DiskPrefixStore() = default;
    ~DiskPrefixStore();

    DiskPrefixStore(const DiskPrefixStore&) = delete;
    DiskPrefixStore& operator=(const DiskPrefixStore&) = delete;

    // Initialize store directory, validate compatibility header, recover journal, clean orphans.
    // Returns surviving checkpoints loaded from disk.
    std::vector<DiskCheckpointRecord> init(const DiskStoreConfig& cfg);

    // Drain background writer, release staging buffers and events.
    void reset();

    // Wipe all on-disk files (blocks/, ckpts/, index.journal) while keeping store initialized.
    void clear_all();

    bool is_open() const { return open_; }
    const std::string& dir() const { return cfg_.dir; }

    // Wait for all pending background write tasks to complete.
    void wait_write_idle();

    // Protect a checkpoint ID from LRU eviction during a restore.
    void set_protected_ckpt(uint64_t ckpt_id) { protected_ckpt_id_.store(ckpt_id, std::memory_order_release); }

    // Save a checkpoint (finalized missing superblocks + inline tail + recurrent slab).
    // Returns ckpt_id (> 0) on success, 0 on failure.
    // When sync_writer is true, waits for the background writer before returning.
    // Caller guarantees `pinned_recurrent` remains valid until wait_write_idle() completes
    // (or immediately after return when sync_writer == true).
    uint64_t save_checkpoint(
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
        bool sync_writer = false);

    // Restore a checkpoint into `d_recurrent_slab` and freshly allocated `new_phys_pages`.
    // Returns false (and evicts/unlinks corrupt files) on any I/O or CRC32C error.
    bool restore_checkpoint(
        uint64_t ckpt_id,
        const std::vector<int32_t>& new_phys_pages,
        void* d_recurrent_slab,
        hipStream_t stream);

    // Update checkpoint metadata in-memory & journal (non-blocking).
    void touch_checkpoint(uint64_t ckpt_id,
                          uint64_t last_used_tick,
                          uint64_t hit_count,
                          bool is_priority_boundary,
                          bool has_next_tok,
                          int32_t next_tok,
                          bool is_deterministic);

    void update_continuation(uint64_t ckpt_id,
                             const std::vector<int32_t>& generated_tokens,
                             bool hit_stop_token);

    // Remove a checkpoint and unlink any superblocks whose refcount drops to 0.
    bool delete_checkpoint(uint64_t ckpt_id, bool write_journal = true);

    // Helper: compute number of finalized superblocks for a sequence length L.
    size_t num_finalized_blocks(size_t token_len) const;
    bool has_checkpoint(uint64_t ckpt_id) const;

    DiskStoreStats stats() const;
    void reset_stats();

private:
    struct BlockEntry {
        uint32_t refcount = 0;
        uint64_t file_bytes = 0;
    };

    struct StageSlot {
        uint8_t* host = nullptr;
        uint8_t* dev = nullptr;
        size_t alloc_bytes = 0;
        bool registered = false;
        int32_t* phys_list_host = nullptr;
        int32_t* phys_list_dev = nullptr;
        hipEvent_t ev = nullptr;
    };

    struct PendingBlockWrite {
        Hash128 hash{};
        size_t buf_offset = 0;  // offset inside io_write_buf_ (header at buf_offset, payload at +4096)
    };

    struct WriteTask {
        bool is_save = false;
        bool is_touch = false;
        bool is_cont = false;
        bool is_del = false;
        bool is_compact = false;

        DiskCheckpointRecord rec;
        std::vector<PendingBlockWrite> pending_blocks;
        bool has_tail_in_buf = false;
        size_t tail_buf_offset = 0;
        size_t tail_payload_bytes = 0;
        size_t tail_aligned_bytes = 0;
        const void* pinned_recurrent = nullptr;
        uint64_t saved_tick_id = 0;
    };

    bool alloc_stage_slot(StageSlot& s);
    void free_stage_slot(StageSlot& s);

    std::string block_path(const Hash128& h) const;
    std::string ckpt_path(uint64_t ckpt_id) const;
    std::string journal_path() const;
    std::string meta_path() const;

    bool check_or_write_meta_header();
    void cleanup_tmp_files();
    void load_and_recover_journal(std::vector<DiskCheckpointRecord>& out);
    void append_journal_put(const DiskCheckpointRecord& rec);
    void append_journal_touch(uint64_t ckpt_id, uint64_t tick, uint64_t hit_count,
                              bool priority, bool has_next, bool is_det, int32_t next_tok);
    void append_journal_cont(uint64_t ckpt_id, const std::vector<int32_t>& cont, bool hit_stop);
    void append_journal_del(uint64_t ckpt_id);
    void compact_journal_locked();

    bool write_superblock_file(const Hash128& h, uint8_t* slot_base, uint64_t& out_file_bytes);
    bool write_ckpt_file(const DiskCheckpointRecord& rec,
                         uint8_t* tail_slot_base,
                         size_t tail_payload_bytes,
                         size_t tail_aligned_bytes,
                         const void* pinned_recurrent,
                         uint64_t& out_file_bytes);
    bool read_superblock_file(const Hash128& h, uint8_t* slot_base, size_t max_bytes);

    void enforce_quota_locked(uint64_t protected_ckpt_id);
    bool evict_one_locked(uint64_t protected_ckpt_id);

    void writer_loop();
    void execute_write_task(const WriteTask& task);
    void enqueue_task(WriteTask task);

    // Aligned file I/O (O_DIRECT with automatic tmpfs/EINVAL fallback + POSIX_FADV_DONTNEED)
    bool write_file_atomic_direct(const std::string& final_path, const void* data, size_t aligned_bytes);
    bool write_ckpt_atomic_streaming(const std::string& final_path,
                                     const void* hdr_and_tail, size_t hdr_and_tail_bytes,
                                     const void* recurrent_src, size_t recurrent_bytes,
                                     size_t recurrent_aligned_bytes,
                                     uint32_t& out_recurrent_crc);
    bool pread_exact_direct(int fd, bool& is_direct, const std::string& path,
                            void* buf, size_t bytes, off_t offset);

    DiskStoreConfig cfg_{};
    bool open_ = false;
    bool use_o_direct_ = true;

    size_t idx_bytes_per_page_ = 0;
    size_t layer_page_stride_ = 0;
    size_t page_bytes_all_layers_ = 0;
    size_t sb_payload_bytes_ = 0;
    size_t sb_aligned_bytes_ = 0;
    size_t sb_file_bytes_ = 0;       // kHeaderBytes + sb_aligned_bytes_
    int max_sb_per_slot_ = 1;
    size_t recurrent_aligned_bytes_ = 0;
    size_t superblock_tokens_ = 256;

    StageSlot stage_[2];
    StageSlot io_write_slot_;
    hipEvent_t gather_ev_ = nullptr;

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, DiskCheckpointRecord> ckpts_;
    std::unordered_map<Hash128, BlockEntry, Hash128Hasher> blocks_;
    uint64_t bytes_used_ = 0;
    uint64_t next_ckpt_id_ = 1;
    uint64_t pending_save_ckpt_id_ = 0;
    std::atomic<uint64_t> protected_ckpt_id_{0};
    uint64_t journal_ops_since_compact_ = 0;
    bool journal_dirty_ = false;

    std::atomic<uint64_t> tmp_seq_{1};

    // Background single-writer thread
    std::thread writer_thread_;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::condition_variable idle_cv_;
    std::deque<WriteTask> queue_;
    bool writer_stop_ = false;
    bool writer_busy_ = false;

    mutable DiskStoreStats stats_{};
};

}  // namespace qwen4
