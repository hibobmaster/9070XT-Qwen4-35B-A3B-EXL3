// poll() emulation via Winsock WSAPoll().
// Winsock2.h defines pollfd (SOCKET fd) and POLL* constants. The engine fills
// pollfd.fd with our registry int fds; poll() translates them to real SOCKETs.
#pragma once
#ifdef _WIN32

#include "wsock_shim.hpp"
#include <vector>

#ifndef nfds_t
using nfds_t = unsigned long;
#endif

inline int poll(struct pollfd* fds, nfds_t nfds, int timeout) {
    if (nfds == 0) {
        if (timeout > 0) Sleep(timeout);
        return 0;
    }
    // Translate registry int fds -> real SOCKET handles in-place, remember originals.
    static thread_local std::vector<int> saved;
    saved.clear();
    saved.reserve(nfds);
    for (nfds_t i = 0; i < nfds; ++i) {
        saved.push_back(static_cast<int>(fds[i].fd));
        int orig = saved.back();
        // Registry fds are >= 100000; control fds may be raw SOCKETs passed in.
        SOCKET s = qw_is_socket(orig) ? qw_get_socket(orig) : static_cast<SOCKET>(orig);
        fds[i].fd = s;
    }
    int r = WSAPoll(fds, static_cast<ULONG>(nfds), timeout);
    if (r == SOCKET_ERROR) { qw_set_wsa_errno(); }
    for (nfds_t i = 0; i < nfds; ++i) fds[i].fd = static_cast<SOCKET>(saved[i]);
    return r;
}

#endif
