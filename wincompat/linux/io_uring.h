// Minimal io_uring structure/constant surface so the engine compiles.
// No actual io_uring available on Windows: sys_io_uring_setup() always fails,
// driving the engine's pread fallback. These definitions only need to satisfy
// the compiler (field names and constants used in engram_store.cpp).
#pragma once
#ifdef _WIN32
#include <cstdint>

struct io_uring_sqe {
    uint8_t  opcode;
    uint8_t  flags;
    uint16_t ioprio;
    int32_t  fd;
    uint64_t off;
    uint64_t addr;
    uint32_t len;
    uint32_t rw_flags;
    uint64_t user_data;
    uint16_t buf_index;
    uint16_t personality;
    uint64_t splice_fd_in;
    uint64_t __pad2[3];
};

struct io_uring_cqe {
    uint64_t user_data;
    int32_t  res;
    uint32_t flags;
    uint64_t big_cqe[2];
};

struct io_sqring_offsets {
    uint32_t head;
    uint32_t tail;
    uint32_t ring_mask;
    uint32_t ring_entries;
    uint32_t flags;
    uint32_t dropped;
    uint32_t array;
    uint32_t resv1;
    uint64_t resv2;
};

struct io_cqring_offsets {
    uint32_t head;
    uint32_t tail;
    uint32_t ring_mask;
    uint32_t ring_entries;
    uint32_t overflow;
    uint32_t cqes;
    uint32_t flags;
    uint32_t resv1;
    uint64_t resv2;
};

struct io_uring_params {
    uint32_t sq_entries;
    uint32_t cq_entries;
    uint32_t flags;
    uint32_t sq_thread_cpu;
    uint32_t sq_thread_idle;
    uint32_t features;
    uint32_t wq_fd;
    uint32_t resv[3];
    struct io_sqring_offsets sq_off;
    struct io_cqring_offsets cq_off;
};

#define IORING_FEAT_SINGLE_MMAP (1U << 0)
#define IORING_OFF_SQ_RING       0ULL
#define IORING_OFF_CQ_RING       0x8000000ULL
#define IORING_OFF_SQES          0x10000000ULL
#define IORING_OP_READ           22
#define IORING_ENTER_GETEVENTS   (1U << 0)

#endif
