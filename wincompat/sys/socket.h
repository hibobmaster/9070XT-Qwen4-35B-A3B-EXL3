// BSD socket API -> Winsock2 redirection.
#pragma once
#ifdef _WIN32

#include "wsock_shim.hpp"

// POSIX constants not defined by Winsock.
#define SHUT_RDWR 2
#define SHUT_RD   0
#define SHUT_WR   1

// Redirect engine's POSIX socket calls to Winsock wrappers.
#define socket      qw_socket
#define bind        qw_bind
#define listen      qw_listen
#define accept      qw_accept
#define connect     qw_connect
#define getsockname qw_getsockname
#define shutdown    qw_shutdown
#define setsockopt  qw_setsockopt
#define send        qw_send
#define recv        qw_recv

#endif
