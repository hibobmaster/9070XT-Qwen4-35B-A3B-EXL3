// Winsock2 compatibility: BSD-socket API emulation used by the engine.
// Included by sys/socket.h shim. Socket fds are stored as small positive ints
// in a registry so close()/write() can dispatch to closesocket()/send().
#pragma once
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <mutex>
#include <unordered_set>
#include <unordered_map>
#include <cerrno>
#include <cstdint>

// Map Windows WSA error codes to POSIX errno values the engine checks.
inline int qw_wsa_errno(int wsa) {
    switch (wsa) {
        case WSAEINTR:        return EINTR;
        case WSAEWOULDBLOCK:  return EAGAIN;
        case WSAEBADF:        return EBADF;
        case WSAEINVAL:       return EINVAL;
        case WSAECONNRESET:   return ECONNRESET;
        case WSAECONNABORTED: return ECONNABORTED;
        case WSAETIMEDOUT:    return ETIMEDOUT;
        case WSAENOTSOCK:     return ENOTSOCK;
        case WSAEMSGSIZE:     return EMSGSIZE;
        case WSAENOTCONN:     return ENOTCONN;
        default:              return EIO;
    }
}
inline void qw_set_wsa_errno() { errno = qw_wsa_errno(WSAGetLastError()); }

// One-time WSAStartup via function-local static.
inline void qw_wsa_init() {
    static const bool ok = [] {
        WSADATA wsa;
        return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    (void)ok;
}

// Registry mapping our small int fd -> SOCKET handle.
inline std::mutex& qw_sock_mu() { static std::mutex m; return m; }
inline std::unordered_map<int, SOCKET>& qw_sock_map() {
    static std::unordered_map<int, SOCKET> m;
    return m;
}
inline int qw_alloc_sock_fd(SOCKET s) {
    std::lock_guard<std::mutex> lk(qw_sock_mu());
    static int next_fd = 100000;
    int fd = next_fd++;
    qw_sock_map()[fd] = s;
    return fd;
}
inline SOCKET qw_get_socket(int fd) {
    std::lock_guard<std::mutex> lk(qw_sock_mu());
    auto& m = qw_sock_map();
    auto it = m.find(fd);
    return it == m.end() ? INVALID_SOCKET : it->second;
}
inline void qw_erase_socket(int fd) {
    std::lock_guard<std::mutex> lk(qw_sock_mu());
    qw_sock_map().erase(fd);
}
inline bool qw_is_socket(int fd) { return qw_get_socket(fd) != INVALID_SOCKET; }

// Explicit socket close for server call sites (::close would bind to ucrt's
// deprecated POSIX alias on MSVC, which treats our fd as invalid -> abort).
inline int qw_close_socket(int fd) {
    std::lock_guard<std::mutex> lk(qw_sock_mu());
    auto& m = qw_sock_map();
    auto it = m.find(fd);
    if (it == m.end()) return -1;
    SOCKET s = it->second;
    m.erase(it);
    return ::closesocket(s) == 0 ? 0 : -1;
}

// --- Socket API wrappers ---------------------------------------------------
#define MSG_NOSIGNAL 0
#define MSG_DONTWAIT 0x80000000  // custom bit, handled in qw_recv

inline int qw_socket(int domain, int type, int protocol) {
    qw_wsa_init();
    SOCKET s = ::socket(domain, type, protocol);
    if (s == INVALID_SOCKET) { qw_set_wsa_errno(); return -1; }
    return qw_alloc_sock_fd(s);
}
inline int qw_bind(int fd, const struct sockaddr* addr, socklen_t len) {
    if (::bind(qw_get_socket(fd), addr, len) == SOCKET_ERROR) { qw_set_wsa_errno(); return -1; }
    return 0;
}
inline int qw_listen(int fd, int backlog) {
    if (::listen(qw_get_socket(fd), backlog) == SOCKET_ERROR) { qw_set_wsa_errno(); return -1; }
    return 0;
}
inline int qw_accept(int fd, struct sockaddr* addr, socklen_t* len) {
    SOCKET s = ::accept(qw_get_socket(fd), addr, len);
    if (s == INVALID_SOCKET) { qw_set_wsa_errno(); return -1; }
    return qw_alloc_sock_fd(s);
}
inline int qw_connect(int fd, const struct sockaddr* addr, socklen_t len) {
    if (::connect(qw_get_socket(fd), addr, len) == SOCKET_ERROR) { qw_set_wsa_errno(); return -1; }
    return 0;
}
inline int qw_getsockname(int fd, struct sockaddr* addr, socklen_t* len) {
    if (::getsockname(qw_get_socket(fd), addr, len) == SOCKET_ERROR) { qw_set_wsa_errno(); return -1; }
    return 0;
}
inline int qw_shutdown(int fd, int how) {
    if (::shutdown(qw_get_socket(fd), how) == SOCKET_ERROR) { qw_set_wsa_errno(); return -1; }
    return 0;
}
inline int qw_setsockopt(int fd, int level, int opt, const void* val, socklen_t len) {
    // Winsock SO_RCVTIMEO/SO_SNDTIMEO want DWORD milliseconds, not timeval.
    if (level == SOL_SOCKET && (opt == SO_RCVTIMEO || opt == SO_SNDTIMEO)) {
        if (val && len == sizeof(struct timeval)) {
            const auto* tv = static_cast<const struct timeval*>(val);
            DWORD ms = static_cast<DWORD>(tv->tv_sec * 1000 + tv->tv_usec / 1000);
            if (::setsockopt(qw_get_socket(fd), level, opt,
                             reinterpret_cast<const char*>(&ms), sizeof(ms)) == SOCKET_ERROR) {
                qw_set_wsa_errno(); return -1;
            }
            return 0;
        }
    }
    if (::setsockopt(qw_get_socket(fd), level, opt,
                     static_cast<const char*>(val), len) == SOCKET_ERROR) {
        qw_set_wsa_errno(); return -1;
    }
    return 0;
}
inline ssize_t qw_send(int fd, const void* buf, size_t len, int flags) {
    flags &= ~MSG_DONTWAIT;
    int n = ::send(qw_get_socket(fd), static_cast<const char*>(buf),
                   static_cast<int>(len), flags);
    if (n == SOCKET_ERROR) { qw_set_wsa_errno(); return -1; }
    return n;
}
inline ssize_t qw_recv(int fd, void* buf, size_t len, int flags) {
    bool nonblocking = (flags & MSG_DONTWAIT) != 0;
    flags &= ~MSG_DONTWAIT;
    SOCKET s = qw_get_socket(fd);
    if (nonblocking) {
        u_long mode = 1;
        (void)ioctlsocket(s, FIONBIO, &mode);
    }
    int n = ::recv(s, static_cast<char*>(buf), static_cast<int>(len), flags);
    if (n == SOCKET_ERROR) {
        int e = WSAGetLastError();
        if (nonblocking && (e == WSAEWOULDBLOCK)) {
            if (errno == 0) errno = EAGAIN;
        } else {
            qw_set_wsa_errno();
        }
        if (nonblocking) { u_long mode = 0; (void)ioctlsocket(s, FIONBIO, &mode); }
        return -1;
    }
    if (nonblocking) { u_long mode = 0; (void)ioctlsocket(s, FIONBIO, &mode); }
    return n;
}
inline ssize_t qw_write_sock(int fd, const void* buf, size_t len) {
    return qw_send(fd, buf, len, 0);
}

// --- Socket-name macros: redirect POSIX names to our wrappers --------------
// The engine calls ::socket/bind/listen/... so we define matching inline
// functions in the global namespace via macros from sys/socket.h shim.

#endif
