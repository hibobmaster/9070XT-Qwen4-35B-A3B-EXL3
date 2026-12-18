// sys/stat.h shim: force 64-bit st_size.
// ucrt's default fstat -> _fstat64i32 uses a 32-bit st_size (max 2 GB), which
// fails on the 10.5 GB ngram_embedding safetensors. Map stat/fstat to the
// 64-bit variants so st_size is __int64.
#pragma once
#ifdef _WIN32
#include_next <sys/stat.h>

// ucrt defines these as 32-bit-size variants; override to 64-bit.
#ifdef stat
#undef stat
#endif
#ifdef fstat
#undef fstat
#endif
#define stat  _stat64
#define fstat _fstat64

#endif
