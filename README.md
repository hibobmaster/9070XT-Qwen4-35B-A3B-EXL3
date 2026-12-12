# Qwen4-HIP Inference Engine (`gfx1201`)

A standalone **C++20 + HIP** LLM inference engine and multi-protocol HTTP server engineered to run **35B-A3B EXL3 models** (`Qwen4-35B-A3B-EXL3-16GB` and `Cyber-Frost-35B-EXL3-16GB`) at **full 327,680 (320K) context + Vision** inside a single **16 GB AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4)** GPU with zero GTT spillover and zero Python overhead in the hot path.

On the RX 9070 XT, Qwen4 now delivers **267.5 tok/s greedy** and **261.2 tok/s sampled** in the five-prompt evaluation. The 47-token algebra prompt reaches its first token in **52.8 ms**. See the [before and after measurements](benchmarks/README.md#rx-9070-xt-inference-update) for the settings and run-to-run variation.

![Qwen4-35B EXL3 Speed & Quality](benchmarks/01_hero_speed_and_quality.png)

---

## Performance on the RX 9070 XT 16 GB

The engine measurements below use commit `2ccdff6`. Decode rates are medians of three runs per checkpoint and sampling mode.

| Measurement | Result | Conditions |
| :--- | ---: | :--- |
| Qwen4 live decode | **267.5 / 261.2 tok/s** | Greedy / sampled, up 20.9% / 18.1% over `4a86bf2` |
| Cyber-Frost live decode | **273.3 / 272.2 tok/s** | Greedy / sampled on the same five tasks |
| Qwen4 cold prefill | **3,810–4,412 tok/s** | 504 to 33,738 tokens using HTTP completions |
| Cached time to first token | **9.6–11.7 ms** | Each follow-up adds one token to its stored prompt |
| Raw single-token decode | **138.5 → 124.9 tok/s** | 4K to 320K context, vision disabled |
| VRAM with vision enabled | **14.87 / 15.92 GiB** | 1.05 GiB free after the HTTP sweep at 327,680 context |

The earlier quality evaluation recorded 90.0% on AIME 2025, 86.0% on GPQA Diamond and 63.3% on LiveCodeBench v6 at `xhigh`. The benchmark update retains these results and the original BF16 fidelity measurements.

See **[benchmarks/README.md](benchmarks/README.md)** for full context sweeps, prompt-processing/TTFT tables, per-workload numbers, VRAM breakdowns, quality evaluations, and reproducibility commands.

---

## Key Architecture & Features

See [DESIGN.md](DESIGN.md) for the full architectural deep dive.

- **RDNA 4 (`gfx1201`) EXL3 Kernels & Mixed-BPW MoE:** Custom Wave32 EXL3 `mcg` GEMV and `gfx12` `16×16×16` WMMA kernels (prefill chunks of up to 512 tokens, 16 or 32 routed rows per expert tile) with dynamic per-layer mixed precision (`2/3/4 bpw` routed experts + `6 bpw` dense projections + `8 bpw` hyper-connections).
- **3:1 Hybrid Attention + Exact Dynamic QSA Indexer:**
  - `30` **Gated DeltaNet** linear-attention layers with `O(1)` FP32 recurrent state (`~61 MiB` total across any context length).
  - `10` **Full-Attention + QSA** layers (`16` Q / `2` KV heads, `head_dim=256`, INT4 group-32 paged KV cache) with exact `fdot2` + `11/10/11-bit` warp radix + Wave32 bitonic **Top-512** block selection (`>2K` context).
- **Fused HIP-Graph MTP Speculative Decoding:** Native `mtp.layers.0` drafting (`K=1..3` / adaptive `auto` via mapped pinned `embed_tokens`), 2-stage multi-block parallel sampling & verification (`[DEVMETA_SPEC] TVD=0.0116`), and partial commits that keep verified tokens on a rejection.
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

# Greedy mode for speculative evaluation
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
| `QWEN4_MTP_CASE1_RECOVERY` | `1` | Keep accepted rows after a rejection (`1`, about 4.4 MiB extra VRAM) or roll back and replay them (`0`) |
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

