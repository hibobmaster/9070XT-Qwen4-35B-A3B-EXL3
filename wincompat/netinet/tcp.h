#pragma once
#ifdef _WIN32
#include "wsock_shim.hpp"
#ifndef TCP_NODELAY
#define TCP_NODELAY 0x0001
#endif
#endif
