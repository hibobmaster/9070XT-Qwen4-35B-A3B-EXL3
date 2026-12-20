// Minimal syscall() shim: all io_uring syscalls fail so the engine uses its
// built-in pread fallback (see UringBatchReader::open / read_batch).
#pragma once
#ifdef _WIN32
#include <cerrno>
#include <cstdarg>
#include <cstdint>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif

inline long syscall(long id, ...) {
    (void)id;
    errno = ENOSYS;
    return -1;
}
#endif
