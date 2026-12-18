#pragma once
#ifdef _WIN32
#include "wsock_shim.hpp"
// inet_pton / inet_ntop are provided by ws2tcpip.h included above.
#endif
