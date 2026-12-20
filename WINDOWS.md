# Native Windows port (RX 9070 XT / gfx1201)

A `wincompat/` shim layer that lets the unmodified engine sources build and run
natively on Windows with the AMD HIP SDK (MSVC-target clang) — no WSL, no
MinGW runtime. Everything is gated behind `WIN32` in `CMakeLists.txt`, so the
Linux build is unchanged.

Tested: Windows 11, RX 9070 XT 16 GB (gfx1201), AMD HIP SDK 10.1.0
(HIP 7.16, AMD clang 24), Ninja, CMake >= 3.21, MSVC CRT / Windows SDK
(Visual Studio Build Tools).

## What it does

`wincompat/` provides shadow headers picked up before the system ones
(`include_directories(BEFORE wincompat)`) plus a force-include
(`-include wincompat/win_compat.hpp`):

| POSIX / Linux | Windows replacement |
| --- | --- |
| `sys/mman.h` `mmap`/`munmap` | Win32 `CreateFileMapping` / `MapViewOfFile` |
| `madvise` / `MADV_*` | no-op, `MADV_*` left undefined (prefetch/release blocks compile out) |
| `linux/io_uring.h` + `syscall()` | stub structs; `syscall()` fails -> engine's built-in `pread` fallback |
| `unistd.h` `pread` | `ReadFile` + `OVERLAPPED` offset (thread-safe, 64-bit offset) |
| `posix_memalign` | `_aligned_malloc` (+ `qw_aligned_free`) |
| BSD sockets (`sys/socket.h`, `poll.h`, `arpa/inet.h`, `netinet/*`) | Winsock2 wrappers in `wsock_shim.hpp` (fd registry, `WSAPoll`, timeout conversion) |
| `sys/stat.h` `stat`/`fstat` | `_stat64` / `_fstat64` (64-bit `st_size`) |
| `fcntl.h` `O_DIRECT` | defined as 0 |
| `sigaction` / `SIGPIPE` / `dprintf` | `signal()` / dummy / shim |
| zlib, libwebp | vendored MSVC x64 headers+libs in `wincompat/{include,lib}` |

Source touches are minimal (everything else is the shim):

- `src/engram/engram_store.cpp`: 5x `std::free(...)` -> `qw_aligned_free(...)`
  (buffers come from `posix_memalign` = `_aligned_malloc` on Windows).
- `src/server/http_api.cpp`: 5x `::close(fd)` -> `qw_close_socket(fd)`;
  one `static_cast<SOCKET>` in the `pollfd` initializer.
- `CMakeLists.txt`: `if(WIN32)` block (include path, force-include, ws2_32,
  `zlib`/`webpdecoder` link) and no other changes.

## Bugs the port had to fix (worth knowing)

1. **`off_t` is 32-bit on Windows** (`long` even on x64). The Engram preload
   did `static_cast<off_t>(aligned_file_start + chunk_off + got_tot)` on a
   9.83 GiB file: offsets wrapped, `pread` read garbage, NaN leaked into the
   hidden state and every token decoded to id 0 (`!`).
   `wincompat/win_compat.hpp` now defines a 64-bit `off_t` (and `_off_t` for
   ucrt's `<sys/stat.h>`).
2. **ucrt `fstat` uses a 32-bit `st_size`** (`_fstat64i32`): files > 2 GB failed
   to open. `wincompat/sys/stat.h` maps `stat`/`fstat` to `_stat64`/`_fstat64`.
3. **`::close()` binds to ucrt's deprecated POSIX alias**, not to the shim
   inline overload: closing a socket fd aborted the process (invalid parameter
   handler). Server call sites now use `qw_close_socket()`.

## Build

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CXX_COMPILER="D:/ROCm/10.1.0/lib/llvm/bin/clang++.exe" ^
  -DCMAKE_RC_COMPILER="<path>/windres.exe" ^
  -DCMAKE_PREFIX_PATH="D:/ROCm/10.1.0" ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1201

cmake --build build --target qwen4_server -j4
```

- `-DCMAKE_PREFIX_PATH` must point at the HIP SDK root
  (e.g. `D:/ROCm/10.1.0`); the source tree still has `/opt/rocm` paths for Linux.
- `windres.exe` (from w64devkit or any MinGW) is required by CMake's
  Windows-Clang platform files as the RC compiler.
- Copy `wincompat/lib/libwebp.dll` next to `qwen4_server.exe`
  (`zlib.dll` too if you link the import lib), or add `wincompat/lib` to PATH.
- Put `<HIP SDk>/bin` on PATH for `amdhip64_7.dll`, `rocblas.dll`.

## Run

```bat
set QWEN4_ENGRAM_RAM=sync
set PATH=%CD%\build;D:\ROCm\10.1.0\bin;%PATH%
build\qwen4_server.exe --load-weights --model-dir <model dir> --no-vision ^
  --effort off --prompt "What is 2+2?" --max-tokens 8
```

Batch helpers are included (`run_cli.bat`, `run_server.bat`,
`run_benchmark.bat`). Edit the `ROOT`/`MODEL` paths at the
top before use. `run_server.bat` also sets the API key (`QWEN4_SESSION_KEY`);
clients must send `Authorization: Bearer <key>` (only this header is
accepted, not `x-api-key`).

## Live dashboard (built into the server)

`qwen4_server` serves its own real-time dashboard on the same port, no extra
process needed:

- `GET /stats` — embedded HTML page (auto-opened by `run_server.bat` via
  `--open-stats`; also printed at startup as `Web dashboard: http://.../stats?key=...`).
- `GET /stats/data` — JSON snapshot (bearer key required, same as `/v1/metrics`):
  prefill/decode live speed + progress, context usage, VRAM, system RAM and
  hardware power.

Six panels, refreshed every second with a 2-minute sparkline each:

| Panel | Source |
| --- | --- |
| PREFILL 速度 | engine lock-free prefill progress (`prefill_done/total`, prefill-only ms). Cache hits show 前缀缓存命中 instead of a bogus rate |
| DECODE 速度 | live tokens/s while decoding + last request; speculative accept % |
| 功耗 | dGPU board power (RX 9070 XT, ADL PMLOG_BOARD_POWER sensor 73) + CPU package + iGPU GFX power, temps, fan |
| 内存占用 | `GlobalMemoryStatusEx` |
| 显存占用 | `hipMemGetInfo` |
| 上下文占用 | prompt + generated tokens vs `--ctx` limit, KV page usage |

ADL is loaded dynamically (`atiadlxx.dll`); without it the power panel shows
"不可用" and everything else keeps working. The engine records `prefill_ms`
separately from TTFT (which includes queueing/snapshot restore) and reports it
in `GenerateResult` / `/stats/data`; response `timings` still carry `ttft_ms`.

## Measured on RX 9070 XT (Windows 11, `--no-vision`)

| | Windows | Linux (author, reference) |
| --- | --- | --- |
| `--eval` live decode, 5 tasks, 593 tok | **350.1 tok/s**, spec accept 84.4% | 344-360 tok/s |
| `--benchmark --ctx 327680`, M=1 decode | 8.21 ms/tok (121.9 tok/s) | 6.49 ms/tok (154 tok/s) |
| TTFT (short prompts) | 34-210 ms | 31 ms |
| Engram, 9.83 GiB to RAM | 1.4 s (~7.5 GB/s) | 1.8 s (~5.7 GB/s) |

Correctness: the 5-task `--eval` gives the same answers as Linux (Paris/Seine,
66 km/h, working `is_balanced`, Qwen4 `<tool_call>` XML, x=7).

Notable: VRAM must be free. If another process holds several GB of VRAM,
Windows WDDM pages the weights out and decode drops to ~1/5 speed
(25 ms/tok instead of 8 ms/tok). Check with Task Manager / `Get-Counter`.

## 3.0 bpw checkpoint (mul1, experts at 3.0 bpw)

The 3.0 bpw re-quant (same tensor names, all `mul1` codebook: routed experts
3.0 bpw, shared expert 5.0, linear/full-attn projections 5.0, indexer 6.0,
lm_head 6.0, MTP 4.0) now runs on the same binary:

- `exl3_gemv.hip`: `case 3` added to the mul1 branch of `dispatch_bpw_m`
  (GEMV) and `dispatch_reconstruct_bpw`.
- `exl3_wmma.hip`: `case 3` added to the mul1 branch of `dispatch_wmma_bpw`
  (covers the MTP-layer 4.0 path and any 3.0 dense projection).
- `moe_grouped.hip`: decode combo `(shared 5, gate/up 3, down 3)` in
  `moe_decode_exl3_batch`, and `bpw == 3` in the mul1 branch of
  `moe_prefill_wmma_exl3` (`moe_grouped_wmma_kernel<3, 1, ...>`).

Measured (RX 9070 XT, `--no-vision`, `--ctx 327680 --kvmem --kv-int8`):

| | 3.0 bpw |
| --- | --- |
| free VRAM after load | 1.64 GiB |
| pinned host KV (int8) | 3960 MiB |
| `--eval --effort high`, 5 tasks, 604 tok | 333.2 tok/s, spec accept 78.8%, 5/5 answers correct |
| 34-tok prompt, 96-tok reasoning reply (server) | TTFT 71 ms, 268 tok/s decode |
| 2045-tok prompt prefill | TTFT 673 ms (~3.0k tok/s), answer correct |

Note: the model dir's `model.safetensors.index.json` / `quantization_config.json`
are still the originals from the 2.5 bpw upload; the engine reads safetensors
headers directly, so this is harmless.

## Known limits

- Only the 16 GB / 2.5 bpw and 3.0 bpw checkpoints were exercised end-to-end.
  Vision and `--continuous-batch` are untested (they compile and link).
- `--benchmark`'s MTP micro-timings (draft/verify) are not reliable on
  Windows yet; use `--eval` / `--prompt` end-to-end numbers.
- `QWEN4_PROFILE` / benchmark timing hooks were removed from the tree;
  the diagnostics above were taken from temporary instrumentation.
