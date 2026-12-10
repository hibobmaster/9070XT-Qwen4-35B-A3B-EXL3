# Qwen4-HIP Inference Engine (`gfx1201`)

A standalone **C++20 + HIP** LLM inference engine and multi-protocol HTTP server engineered to run **35B-A3B EXL3 models** (`Qwen4-35B-A3B-EXL3-16GB` and `Cyber-Frost-35B-EXL3-16GB`) at **full 327,680 (320K) context + Vision** inside a single **16 GB AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4)** GPU with zero GTT spillover and zero Python overhead in the hot path.

![Qwen4-35B EXL3 Speed & Quality](benchmarks/01_hero_speed_and_quality.png)

---

## Highlights (Measured on Single RX 9070 XT 16 GB · ROCm 10.1.0 / HIP 7.16)

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **Live Speculative Decode (`C=1`, `--eval`)** | **217.6 – 227.9 tok/s** | Qwen4 `217.6` (greedy) / `219.7` (stoch), Cyber-Frost `221.6` / `227.9 tok/s`, peaking at `259.8–264.7 tok/s` |
| **Batched WMMA Prefill (`pp`, `512 → 32K`)** | **2,973 – 3,725 tok/s** | Peak `3,725.3 tok/s` at `2K`, `3,491.3` at `16K`, `3,543.9 tok/s` at `33.7K` (`M=256/512` chunked prefill) |
| **Warm Prefix-Cache `TTFT` (`0.5K → 32K`)** | **14.1 – 14.6 ms** | **`670.9x`** speedup at `33.7K` tokens (`9,517.0 ms → 14.2 ms`), `0.043 ms` average Tier 1 restore |
| **Context-Length Decode (`4K → 320K`)** | **139.4 → 122.7 tok/s** (`M=1`) | `~12%` drop over `80x` expansion; `M=4` verify `1.08x–1.12x` (`284.4 → 249.0 tok/s` `K=3 @ 80%`) |
| **All-In VRAM (`327,680` ctx + RealViT)** | **14.92 / 15.92 GiB** | **`1.00 GiB` free** (FP16 KV projects to `19.73 GiB` and OOMs past `~145K`) |
| **Frontier Reasoning (`xhigh`, 32K budget)** | **90.0% AIME 2025 (27/30)** | **86.0%** GPQA Diamond (`43/50`) · **63.3%** LiveCodeBench v6 (`19/30`) · **98.0%** 50-task suite (`49/50`) |
| **EXL3 vs. BF16 Fidelity (`128,266` tok)** | **KL 0.03877 · 94.26% Top-1** | EXL3 PPL `2.291` vs. BF16 `2.300` (`2.67 bpw` mixed-precision MoE) |

See **[benchmarks/README.md](benchmarks/README.md)** for full context sweeps, prompt-processing/TTFT tables, per-workload numbers, VRAM breakdowns, quality evaluations, and reproducibility commands.

---

## Key Architecture & Features

See [DESIGN.md](DESIGN.md) for the full architectural deep dive.

- **RDNA 4 (`gfx1201`) EXL3 Kernels & Mixed-BPW MoE:** Custom Wave32 EXL3 `mcg` GEMV and `gfx12` `16×16×16` WMMA kernels (`M=256/512` chunked prefill) with dynamic per-layer mixed precision (`2/3/4 bpw` routed experts + `6 bpw` dense projections + `8 bpw` hyper-connections).
- **3:1 Hybrid Attention + Exact Dynamic QSA Indexer:**
  - `30` **Gated DeltaNet** linear-attention layers with `O(1)` FP32 recurrent state (`~61 MiB` total across any context length).
  - `10` **Full-Attention + QSA** layers (`16` Q / `2` KV heads, `head_dim=256`, INT4 group-32 paged KV cache) with exact `fdot2` + `11/10/11-bit` warp radix + Wave32 bitonic **Top-512** block selection (`>2K` context).
- **Fused HIP-Graph MTP Speculative Decoding:** Native `mtp.layers.0` drafting (`K=1..3` / adaptive `auto` via mapped pinned `embed_tokens`), 2-stage multi-block parallel sampling & verification (`[DEVMETA_SPEC] TVD=0.0116`), and Case-1 recovery after rejections.
- **Tiered NVMe Engram Memory:** Streams the `38.15 GiB` (`40.96 GB`) Layer-2 Engram table over `io_uring` (`O_DIRECT`) backed by an `8 GiB` host-RAM `S3-FIFO` cache and async prewarm overlapped with MTP drafting.
- **Effort-Invariant Prefix Cache:** `32`-slot pre-pooled pinned-RAM snapshot cache supporting mid-conversation thinking-level switches (`off`/`low`/`high`/`xhigh`) without invalidating prior turn KV/recurrent state.
- **Layer-Streamed Qwen4-VL Vision:** Offloads the `0.83 GiB` BF16 Vision tower (`model.visual.*`) to pinned host RAM and streams weights layer-by-layer (`58.52 MiB` transient VRAM vs. `851.77 MiB` whole-tower, bit-exact parity) with PNG, JPEG, WebP, BMP, PPM, and GIF decoding.
- **Multi-Model Auto-Discovery & Hot-Swap:** Point `--model-dir` at a root folder containing multiple EXL3 checkpoints (e.g. `Qwen4-35B-A3B-EXL3-16GB` and `Cyber-Frost-35B-EXL3-16GB`) to discover them automatically and hot-swap dynamically via HTTP `"model"` parameter.

---

## Requirements & Build

### Tested Host Environment
- **GPU:** AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB GDDR6, 640 GB/s)
- **Software:** **ROCm 10.1.0 (`HIP 7.16.26385`)**, AMD Clang 24, CMake `>= 3.21`, Ninja
- **System Libraries:** `zlib` (`-lz`), `libwebpdecoder` (`-lwebpdecoder`)

### Build Commands

```bash
cmake -B build -G Ninja
cmake --build build -j
```

`CMakeLists.txt` defaults `CMAKE_HIP_ARCHITECTURES` to `gfx1201`. Override with `-DCMAKE_HIP_ARCHITECTURES=<arch>` if targeting another RDNA 4 / ROCm target.

---

## Quick Start

### 1. Start the Multi-Protocol HTTP Server

Single checkpoint (default `327,680` context, `65,536` max output tokens, `high` default reasoning effort, Vision enabled):

```bash
./build/qwen4_server \
  --load-weights \
  --model-dir /path/to/Qwen4-35B-A3B-EXL3-16GB \
  --host 127.0.0.1 \
  --port 8080
```

Multi-model root directory auto-discovery + hot-swap:

```bash
./build/qwen4_server \
  --load-weights \
  --model-dir /path/to/models_root \
  --model-name Qwen4-35B-A3B-EXL3-16GB \
  --host 127.0.0.1 \
  --port 8080
```

### 2. Built-in CLI & Benchmark Modes

```bash
# Microbenchmark M=1, MTP draft, M=4 verify, and K=3 scaling at 320K context
./build/qwen4_server --load-weights --model-dir /path/to/model --no-vision --benchmark --ctx 327680

# 5-task live answer-quality & speculative throughput evaluation (official Qwen4 sampling)
./build/qwen4_server --load-weights --model-dir /path/to/model --no-vision --eval

# Greedy mode for deterministic speculative evaluation
./build/qwen4_server --load-weights --model-dir /path/to/model --no-vision --eval --greedy

# Single prompt CLI test
./build/qwen4_server --load-weights --model-dir /path/to/model --effort low --prompt "Solve 3(x - 4) + 2x = 23."
```

### 3. Key Server Flags & Environment Variables

| Option / Env Var | Default | Description |
| :--- | :---: | :--- |
| `--ctx <N>` | `327680` | Maximum context window (`INT4` paged KV + QSA cache preallocation) |
| `--max-output-tokens <N>` | `65536` | Default maximum generation tokens per request |
| `--effort <level>` | `high` | Default thinking effort: `off`, `low`, `high`, or `xhigh` |
| `--no-vision` | off | Skip pinned Vision tower loading (text-only) |
| `--prefix-cache-slots <N>` | `32` | Number of Tier 1 pinned-RAM prefix snapshots |
| `--extra-model <id=dir>` | — | Register extra checkpoint(s) for HTTP hot-swap |
| `--no-prefix-cache` / `--no-hip-graph` / `--no-batched-prefill` / `--no-speculative` | enabled | Disable individual runtime subsystems for ablation/debugging |
| `QWEN4_MTP_TARGET_K` | `auto` | Speculative draft depth: `auto` (adaptive EMA `1..3`) or fixed `1`, `2`, `3` |
| `QWEN4_MTP_CASE1_RECOVERY` | `1` | Enable (`1`) or disable (`0`) 1-token recovery after speculative rejection |
| `QWEN4_MTP_ROPE_SHIFT` | `0` | Optional integer RoPE position offset for MTP layer |

---

## Supported HTTP API Endpoints

| Protocol / Category | Endpoints |
| :--- | :--- |
| **System & Telemetry** | `GET /health` · `GET /v1/metrics` · `GET /v1/models` · `GET /models` · `GET /v1/models/{id}` |
| **OpenAI Chat / Completions** | `POST /v1/chat/completions` · `POST /v1/completions` |
| **OpenAI Responses** | `POST /v1/responses` · `GET/DELETE /v1/responses/{id}` · `GET /v1/responses/{id}/input_items` · `POST /v1/responses/input_tokens` · `POST /v1/responses/compact` |
| **Conversations** | `POST/GET /v1/conversations` · `GET/POST/DELETE /v1/conversations/{id}` · `GET/POST /v1/conversations/{id}/items` · `GET/PATCH/DELETE /v1/conversations/{id}/items/{item_id}` · `POST /v1/conversations/{id}/compact` |
| **Anthropic Messages** | `POST /v1/messages` · `POST /v1/messages/count_tokens` |

All streaming endpoints support SSE (`text/event-stream`), tool calling, structured `reasoning_content` / `<think>` parsing, mid-conversation reasoning-effort switching, and multimodal image inputs.

---

## Verification & Test Suites

Ten C++ test/benchmark binaries are built alongside `qwen4_server`:

```bash
# Core kernel, engine, WMMA, MTP, and QSA parity suites
./build/test_exl3_parity
./build/test_phase2_ops
./build/test_phase3_engine
./build/test_phase4_wmma_mtp
./build/bench_gfx1201

# Tokenizer, prefix cache, API compatibility, and multimodal Vision suites
./build/test_tokenizer_and_loader
./build/test_api_core_components
./build/test_api_cache_perf
./build/test_api_compatibility
./build/test_vision_multimodal --model-dir /path/to/Qwen4-35B-A3B-EXL3-16GB
```

Python evaluation and integration scripts live in [scripts/](scripts/):
- [scripts/eval_competition_suites.py](scripts/eval_competition_suites.py) — AIME 2025, GPQA Diamond, and LiveCodeBench v6 runner
- [scripts/eval_thinking_efforts.py](scripts/eval_thinking_efforts.py) — Multi-domain reasoning-effort evaluation suite
- [scripts/test_omp_integration.py](scripts/test_omp_integration.py) — End-to-end multimodal & multi-protocol HTTP integration tests
- [scripts/plot_benchmarks.py](scripts/plot_benchmarks.py) — Reproducible generator for the 6 benchmark charts in [benchmarks/](benchmarks/)

---

## Repository Structure

```text
.
├── CMakeLists.txt           # C++20 + HIP build configuration (default gfx1201)
├── DESIGN.md                # Hardware constraints, memory layout, and kernel design spec
├── README.md                # Project overview and quick start
├── benchmarks/              # Benchmark documentation + 6 publication-grade 16:9 PNG charts
│   └── README.md
├── scripts/                 # Evaluation runners, OMP integration suite, and chart generator
├── src/
│   ├── cache/               # Effort-invariant Tier 0/Tier 1 prefix & CoW KV page cache
│   ├── core/                # HIP utilities and persistent HIP graph wrappers
│   ├── engram/              # Tiered NVMe (io_uring) + S3-FIFO RAM Engram store
│   ├── kernels/             # EXL3 GEMV/WMMA, DeltaNet, MoE grouped, QSA, Hyper-Conn, sampling
│   ├── loader/              # Safetensors reader and checkpoint/MTP/Engram loader
│   ├── model/               # 40-layer Qwen4 decode engine & MTP speculative orchestrator
│   ├── server/              # Multi-protocol OpenAI/Anthropic/Responses HTTP+SSE server
│   ├── tokenizer/           # BPE tokenizer with message-chunk caching & ChatML formatting
│   └── vision/              # Image decoders + layer-streamed Qwen4-VL ViT encoder
└── tests/                   # Parity, performance, API compatibility, and Vision C++ test suites
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).

