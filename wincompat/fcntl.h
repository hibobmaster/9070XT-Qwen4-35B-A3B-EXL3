// fcntl shim: chain to the real ucrt fcntl.h then add O_DIRECT.
#pragma once
#ifdef _WIN32
#include_next <fcntl.h>

// O_DIRECT is unsupported on Windows; define as 0 so open() ignores it.
#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#endif
