// mmap/munmap emulation via Win32 file mapping.
// madvise is intentionally a no-op and MADV_* are NOT defined, so the engine's
// #ifdef-guarded prefetch_language()/release_pages() bodies compile out.
#pragma once
#ifdef _WIN32

#include <windows.h>
#include <io.h>
#include <cstddef>
#include <cstdint>
#include <cerrno>

#define PROT_READ  0x1
#define PROT_WRITE 0x2
#define PROT_EXEC  0x4
#define PROT_NONE  0x0

#define MAP_SHARED  0x01
#define MAP_PRIVATE 0x02
#define MAP_POPULATE 0x08000
#define MAP_ANONYMOUS 0x20
#define MAP_FAILED  (reinterpret_cast<void*>(static_cast<intptr_t>(-1)))

inline void* mmap(void* /*addr*/, size_t length, int prot, int flags,
                  int fd, int64_t offset) {
    (void)prot; (void)flags;
    HANDLE fh = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (fh == INVALID_HANDLE_VALUE) return MAP_FAILED;

    DWORD protect = PAGE_READONLY;
    DWORD access  = FILE_MAP_READ;
    if ((prot & PROT_WRITE) && !(flags & MAP_PRIVATE)) {
        protect = PAGE_READWRITE;
        access  = FILE_MAP_ALL_ACCESS;
    } else if (prot & PROT_WRITE) {
        protect = PAGE_WRITECOPY;
        access  = FILE_MAP_COPY;
    }

    // CreateFileMapping uses a 64-bit max size; pass 0 => use current file size.
    HANDLE mh = CreateFileMappingA(fh, nullptr, protect, 0, 0, nullptr);
    if (!mh) return MAP_FAILED;

    void* p = MapViewOfFile(mh, access,
                            static_cast<DWORD>((uint64_t(offset) >> 32) & 0xFFFFFFFF),
                            static_cast<DWORD>(uint64_t(offset) & 0xFFFFFFFF),
                            length);
    // The view keeps the mapping alive; the mapping handle can be closed here.
    CloseHandle(mh);
    return p ? p : MAP_FAILED;
}

inline int munmap(void* addr, size_t /*length*/) {
    return UnmapViewOfFile(addr) ? 0 : -1;
}

inline int madvise(void* /*addr*/, size_t /*length*/, int /*advice*/) {
    return 0;
}

#endif
