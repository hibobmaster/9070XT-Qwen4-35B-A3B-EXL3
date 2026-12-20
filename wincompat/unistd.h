// POSIX unistd shim for the subset used by the engine.
#pragma once
#ifdef _WIN32

#include <windows.h>
#include <io.h>
#include <direct.h>
#include <process.h>
#include <cstddef>
#include <cstdint>
#include <cerrno>

#include "wsock_shim.hpp"

#ifndef _SSIZE_T_DEFINED
#define _SSIZE_T_DEFINED
using ssize_t = int64_t;
#endif

#define _SC_PAGESIZE 1
#define _SC_NPROCESSORS_ONLN 2
#define _SC_PHYS_PAGES 3
#define _SC_AVPHYS_PAGES 4

inline long sysconf(int name) {
    if (name == _SC_PAGESIZE) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return static_cast<long>(si.dwPageSize);
    }
    if (name == _SC_NPROCESSORS_ONLN) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return static_cast<long>(si.dwNumberOfProcessors);
    }
    if (name == _SC_PHYS_PAGES || name == _SC_AVPHYS_PAGES) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        unsigned long long bytes = (name == _SC_PHYS_PAGES) ? ms.ullTotalPhys : ms.ullAvailPhys;
        return static_cast<long>(bytes / si.dwPageSize);
    }
    errno = EINVAL;
    return -1;
}

// Positional read via Overlapped on the CRT fd's underlying OS handle.
// Thread-safe: each call carries its own OVERLAPPED offset, no shared file pointer.
inline ssize_t pread(int fd, void* buf, size_t count, int64_t offset) {
    HANDLE fh = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (fh == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(uint64_t(offset) & 0xFFFFFFFF);
    ov.OffsetHigh = static_cast<DWORD>((uint64_t(offset) >> 32) & 0xFFFFFFFF);
    DWORD got = 0;
    if (!ReadFile(fh, buf, static_cast<DWORD>(count), &got, &ov)) {
        errno = EIO;
        return -1;
    }
    return static_cast<ssize_t>(got);
}

inline int posix_memalign(void** out, size_t alignment, size_t size) {
    void* p = _aligned_malloc(size, alignment);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}

// close(): dispatch to closesocket() for registered socket fds, else _close().
inline int close(int fd) {
    if (qw_is_socket(fd)) {
        SOCKET s = qw_get_socket(fd);
        qw_erase_socket(fd);
        return ::closesocket(s) == 0 ? 0 : -1;
    }
    return _close(fd);
}

// write()/read(): on a socket fd, route through send()/recv(); else CRT I/O.
// Defined as macros so they win over ucrt's POSIX-name deprecated declarations.
inline ssize_t qw_write(int fd, const void* buf, size_t count) {
    if (qw_is_socket(fd)) {
        return qw_write_sock(fd, buf, count);
    }
    return static_cast<ssize_t>(_write(fd, buf, static_cast<unsigned int>(count)));
}
#define write qw_write

inline ssize_t qw_read(int fd, void* buf, size_t count) {
    if (qw_is_socket(fd)) {
        return qw_recv(fd, buf, count, 0);
    }
    return static_cast<ssize_t>(_read(fd, buf, static_cast<unsigned int>(count)));
}
#define read qw_read

inline int getpid_shim() { return _getpid(); }

#endif
