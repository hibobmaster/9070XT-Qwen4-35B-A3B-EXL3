// Windows POSIX compatibility layer for Qwen4-HIP engine.
// Force-included via -include in CMake for MSVC-target clang builds.
#pragma once

#ifdef _WIN32

// Exclude legacy winsock.h from windows.h so winsock2.h can be used cleanly.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
// windows.h defines min/max macros that break std::min/std::max.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <cstddef>
#include <cstdint>
#include <cerrno>

// --- POSIX integer types ---------------------------------------------------
#ifndef _SSIZE_T_DEFINED
#define _SSIZE_T_DEFINED
using ssize_t = int64_t;
#endif
// ucrt defines off_t as `long` (32-bit even on x64), which truncates the
// 9.83 GiB Engram file offsets -> NaN injection. Override with 64-bit off_t.
// We must also define _off_t (ucrt <sys/stat.h> uses it) since we take over
// the _OFF_T_DEFINED guard.
#ifndef _OFF_T_DEFINED
#define _OFF_T_DEFINED
typedef long _off_t;
using off_t = int64_t;
#endif

// --- errno aliases used by the codebase -----------------------------------
#ifndef EWOULDBLOCK
#define EWOULDBLOCK EAGAIN
#endif

// --- io_uring forced-unavailable -------------------------------------------
// sys_io_uring_setup() in engram_store.cpp calls syscall(__NR_io_uring_setup,...).
// We make it return -1 so the engine's built-in pread fallback path is used.
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif

// --- sigaction -> signal() -------------------------------------------------
// qwen4_server.cpp uses struct sigaction/sigemptyset/sigaction for SIGINT/SIGTERM.
#include <csignal>
// SIGPIPE does not exist on Windows (no SIGPIPE semantics). Define a dummy.
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef _SIGSET_T_DEFINED
#define _SIGSET_T_DEFINED
using qw_sigset_t = unsigned long long;
#endif
struct sigaction {
    void (*sa_handler)(int) = nullptr;
    int    sa_flags = 0;
    qw_sigset_t sa_mask{};
};
inline int sigemptyset(qw_sigset_t*) { return 0; }
inline int sigaction(int sig, const struct sigaction* act, struct sigaction* /*old*/) {
    if (act) std::signal(sig, act->sa_handler ? act->sa_handler : SIG_DFL);
    return 0;
}

// posix_memalign buffers must be freed with _aligned_free on Windows.
// The engine calls std::free(); provide a qw_aligned_free helper and redirect
// the specific aligned-buffer frees in engram_store.cpp via a macro.
#include <cstdlib>
#include <malloc.h>
#include <cstdio>
#include <cstdarg>
inline void qw_aligned_free(void* p) { _aligned_free(p); }

// POSIX setenv/unsetenv over the Windows CRT environment.
inline int setenv(const char* name, const char* value, int overwrite) {
    if (!name) return -1;
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value ? value : "") == 0 ? 0 : -1;
}
inline int unsetenv(const char* name) {
    if (!name) return -1;
    return _putenv_s(name, "") == 0 ? 0 : -1;
}

// dprintf(fd, fmt, ...): POSIX "print to fd". Used only on the lease control
// fd (a socket) in qwen4_server.cpp. Format into a buffer then write().
inline int qw_dprintf(int fd, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return -1;
    extern ssize_t qw_write(int, const void*, size_t);
    return static_cast<int>(qw_write(fd, buf, static_cast<size_t>(n)));
}
#define dprintf qw_dprintf

#endif  // _WIN32
