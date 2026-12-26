# Qwen4-HIP Inference Engine (`gfx1201`)

A **C++20 and HIP** inference engine and HTTP server for the **AMD Radeon RX 9070 XT 16 GB** (RDNA 4). It supports a 327,680-token context and vision with [Qwen4 EXL3 v3](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB) and [Cyber-Frost EXL3 v2](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB). The engine keeps the Engram table in host memory when RAM permits.

## Performance Highlights (`gfx1201`, 320K Context)

Measured on an **AMD Radeon RX 9070 XT 16 GB** (`ROCm 10.2`, Core Ultra 5 230F, 22 GiB RAM, 100% RAM-resident Trellis Engram). See **[benchmarks/README.md](benchmarks/README.md)** for the full methodology, context scaling, GuideLLM batching, agent reuse, ROCm 10.2 Vision/hardware acceleration, and reproducibility commands.

| Metric | Baseline (`b45135d`) | Current (`f8f0ee4`, ROCm 10.2) | Change |
| :--- | ---: | ---: | ---: |
| Qwen4 v3 live decode, sampled / greedy (`--eval`, 320K) | 344.1 / 343.6 tok/s | **351.3 / 346.6 tok/s** | **+2.1% / +0.9%** |
| Cyber-Frost v2 live decode, sampled / greedy (`--eval`, 320K) | 344.0 / 346.6 tok/s | **345.2 / 350.2 tok/s** | **+0.3% / +1.0%** |
| 33,738-token cold HTTP prefill (`Vision`, 8 slots) | 7.66 s (4,403 tok/s) | **6.30 s (5,359 tok/s)** | **+21.7%** |
| 327,440-token cold HTTP prefill (320K limit, `Vision`) | 69.19 s (ROCm 10.1) | **62.89 s (5,206 tok/s)** | **+10.0% (−6.30 s)** |
| 128K shared-repo new question TTFT (warm prefix cache) | 27.9 s | **0.55–0.59 s** | **47–51× faster** |
| Concurrent serving, 4 short streams (`--continuous-batch 4`) | 226.7 tok/s · 1,680 ms TTFT | **322.5 tok/s · 72.9 ms TTFT** | **+42.3% · 23× TTFT** |
| Interleaved agent branches, alternating turns | 831.9 ms TTFT | **40.5 ms TTFT** | **21× faster** |
| 32K / 128K cross-restart TTFT (Tier-2 NVMe prefix cache) | 5.72 s / 26.14 s | **148.1 ms / 428.7 ms** | **38.6× / 61.0× faster** |
| Interleaved 22K sessions in 32K pool (Tier-2 NVMe) | 3,918.1 ms (1/9 hits) | **123.8 ms (4/4 Tier-2)** | **31.6× faster** |
| 512K context (`--kv-host-layers 10 --kv-resident 81920`) | — | **346.4 tok/s · 2.51 GiB free** | fits 16 GiB |
| Vision ViT `256×256` / `2048×1536` Baseline JPEG decode | 44.69 ms / 120.21 ms | **31.84 ms / 5.31 ms** | **1.40× / 22.6×** |
| Free VRAM at 320K (`Vision`, `batch=1` / `batch=4`) | 1.42 GiB / — | **1.24 GiB / 1.00 GiB** | fits 16 GiB |

![Live speculative decode throughput and 8K-320K prefill scaling on RX 9070 XT](benchmarks/figures/01_overview_decode_and_prefill.png)

Upstream BF16 fidelity for `Qwen4-35B-A3B-EXL3-v3-16GB` (`2.5 bpw`, `12.03 GiB` GPU weights) measures **0.03576 KL**, **94.49% Top-1 agreement**, and **1.9850 vs. 1.9880 BF16 PPL** across 128,946 held-out tokens (`Cyber-Frost-35B-EXL3-v2-16GB`: **0.0320 KL**, **94.14% Top-1**). The reference v1 competition suite recorded **90.0%** on AIME 2025, **86.0%** on GPQA Diamond, and **63.3%** on LiveCodeBench v6 at `xhigh`.

---

## Key Architecture & Features

See [DESIGN.md](DESIGN.md) for the full architectural deep dive.

- **RDNA 4 (`gfx1201`) EXL3 v3/v2 Kernels & Mixed-BPW MoE:** Custom Wave32 EXL3 GEMV and `gfx12` `16×16×16` WMMA kernels supporting both `mul1` (`__builtin_amdgcn_sad_u8`) and `mcg` codebooks across `2 / 2.5 / 3 / 4 / 5 / 6 / 8 bpw`, prefill chunks up to 2,048 tokens, 16-, 32- or 64-row routed MoE tiles, and template-pruned decode dispatch.
- **Load-Time INT8 Hyper-Connections (`QWEN4_HC_INT8`, `QWEN4_HC_ORIGAMI`):** Quantizes the dense FP16/BF16 Hyper-Connection projections to per-row signed INT8 at load time (`QWEN4_HC_INT8=1` default) with fused RDNA 4 GEMV/WMMA kernels for decode and ROCm 10.2 `hipBLASLt 1.5.0` INT8 TN Origami acceleration (`QWEN4_HC_ORIGAMI=1`) for prefill down-projections, cutting memory traffic and accelerating long-context prefill with zero extra VRAM.
- **3:1 Hybrid Attention + Exact Dynamic QSA Indexer:**
  - `30` **Gated DeltaNet** linear-attention layers with `O(1)` FP32 recurrent state (`~61 MiB` total across any context length).
  - `10` **Full-Attention + QSA** layers (`16` Q / `2` KV heads, `head_dim=256`, INT4 group-32 paged KV cache) with exact `fdot2` + `11/10/11-bit` warp radix + Wave32 bitonic **Top-512** block selection (`>2K` context).
- **Fused HIP-Graph MTP Speculative Decoding:** Native `mtp.layers.0` drafting (`K=1..3` / adaptive `auto` via mapped pinned `embed_tokens`), 2-stage multi-block parallel sampling & verification (`[DEVMETA_SPEC] TVD=0.0116`), and partial commits that keep verified tokens on a rejection.
  - The MTP draft head uses a 60.6 MiB sign index to rank vocabulary blocks, then computes the original EXL3 logits on 128 selected blocks. Sampling uses the draft distribution actually proposed. The target still checks every vocabulary entry. Draft choices and generated text can change, including with a fixed seed. Set `QWEN4_MTP_SHORTLIST=0` to use the full draft head.
- **100% RAM-Resident GPU-Decoded Trellis Engram:** Loads the compact `9.83 GiB` `ngram_embedding.safetensors` (`160M` rows, `4.2×` smaller than `40.96 GB` BF16 `engram.bin`) into host RAM in `~1.8 s` (`5.7–6.0 GB/s`) via 2-thread 4 MiB `O_DIRECT` preload after releasing uploaded GPU shard pages (`MADV_DONTNEED`), then decodes rows bit-exactly on GPU (`2.26 µs` RDNA 4 kernel, `max_abs=0.000000`) for `100.0%` hit rate and `0` runtime NVMe reads (with automatic `QD=256` `io_uring` + S3-FIFO fallback on smaller-RAM hosts and legacy `engram.bin` support).
- **Effort-Invariant 3-Tier Prefix Cache (GPU / RAM / NVMe):** Tier 0 live GPU sequence, Tier 1 pre-pooled pinned-RAM snapshots (`32` default, or `8` automatically with Tier 2 enabled), and optional Tier 2 NVMe SSD persistence (`--disk-cache-dir`) using 4K-aligned `O_DIRECT` + `POSIX_FADV_DONTNEED`, fixed `24 MiB` HIP-mapped staging (`0 B` permanent VRAM), hardware CRC32C verification with automatic cold-prefill fallback, content-addressed 16-page (`256`-token) superblocks honoring MTP 1-token lag, and priority-boundary + Write-on-Evict persistence. Mid-conversation thinking-level switches (`off`/`low`/`high`/`xhigh`) and greedy continuation replays work seamlessly across all three tiers, including server restarts.
- **Layer-Streamed Qwen4-VL Vision:** Offloads the `0.83 GiB` BF16 Vision tower (`model.visual.*`) to pinned host RAM and streams weights layer-by-layer (`58.52 MiB` transient VRAM vs. `851.77 MiB` whole-tower, bit-exact parity) via direct `hipBLASLt 1.5.0` fused Bias/GELU/Residual GEMMs with PNG, JPEG (including optional `rocJPEG 1.13.0` VCN hardware decode), WebP, BMP, PPM, and GIF decoding.
- **Multi-Model Auto-Discovery & Hot-Swap:** Point `--model-dir` at a root folder containing multiple EXL3 checkpoints (e.g. `Qwen4-35B-A3B-EXL3-v3-16GB` and `Cyber-Frost-35B-EXL3-v2-16GB`) to discover them automatically and hot-swap dynamically via HTTP `"model"` parameter.

---

## Requirements & Build

### Tested Host Environment
- **OS / Kernel:** Ubuntu 26.04.1 LTS (`x86_64`), Linux `7.0.0-56-generic`
- **GPU:** AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 16 GiB GDDR6, 640 GB/s, PCIe 5.0 x16)
- **CPU / Host RAM:** Intel Core Ultra 5 230F (10C), 22 GiB system RAM
- **Storage:** Samsung SSD 990 EVO Plus 2 TB NVMe
- **Software:** **ROCm 10.2.0 (`HIP 7.17.26434`, `hipBLASLt 1.5.0`, `rocBLAS 5.8.0`, `rocPRIM 4.8.0`, optional `rocJPEG 1.13.0`)**, AMD Clang 24, CMake `>= 3.21` (tested `4.2.3`), Ninja (`1.13.2`)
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
  --model-dir /path/to/Qwen4-35B-A3B-EXL3-v3-16GB \
  --host 127.0.0.1 \
  --port 8080
```

Multi-model root directory auto-discovery + hot-swap:

```bash
./build/qwen4_server \
  --load-weights \
  --model-dir /path/to/models_root \
  --model-name Qwen4-35B-A3B-EXL3-v3-16GB \
  --host 127.0.0.1 \
  --port 8080
```

### 2. Built-in CLI & Benchmark Modes

```bash
# Microbenchmark M=1, MTP draft, M=4 verify, and K=3 scaling at 320K context
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir /path/to/model --no-vision --benchmark --ctx 327680

# 5-task live answer-quality & speculative throughput evaluation (official Qwen4 sampling)
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir /path/to/model --no-vision --eval

# Greedy mode for speculative evaluation
QWEN4_ENGRAM_RAM=sync ./build/qwen4_server --load-weights --model-dir /path/to/model --no-vision --eval --greedy

# Single prompt CLI test
./build/qwen4_server --load-weights --model-dir /path/to/model --effort low --prompt "Solve 3(x - 4) + 2x = 23."
```

### 3. Key Server Flags & Environment Variables

| Option / Env Var | Default | Description |
| :--- | :---: | :--- |
| `--ctx <N>` | `327680` | Maximum context window (`INT4` paged KV + QSA cache preallocation). With `--kv-host-layers 10` the 3.0bpw checkpoint loads `--ctx 524288`. |
| `--max-output-tokens <N>` | `65536` | Default maximum generation tokens per request |
| `--effort <level>` | `high` | Default thinking effort: `off`, `low`, `high`, or `xhigh` |
| `--no-vision` | off | Skip pinned Vision tower loading (text-only) |
| `--kv-host-layers <N>` | `0` | Keep the K/V pools of the first N QSA (full-attention) layers in pinned, coherent host RAM; any negative value offloads every QSA layer. Frees about 0.18 GiB per layer at 320K and trades PCIe reads for VRAM. |
| `--kv-resident <tokens>` | `0` | Optional VRAM page ring per host-backed QSA layer. Before decode attention the GPU resolver copies the selected pages from the pinned host pool into the ring. Requires `--kv-host-layers` and `--continuous-batch 1`; `0` disables it. Use e.g. `40960` or `81920`. |
| `--expert-ram-mib <MiB>` | `0` | Keep this much of the routed experts in pinned host RAM instead of VRAM. The GPU swaps in the experts decode needs. Needs a `mul1` checkpoint. |
| `--lora <path>` | — | Apply an adapter: the directory of a PEFT adapter that changes only the output layer (`lm_head`), or a llama.cpp LoRA (`.gguf`) that rescales directions of the layer outputs. |
| `--lora-scale <x>` | `1` | Strength of the `--lora` adapter |
| `--prefix-cache-slots <N>` | `32` | Number of Tier 1 pinned-RAM prefix snapshots (defaults to `8` automatically when `--disk-cache-dir` is enabled without an explicit override) |
| `--disk-cache-dir <PATH>` | — | Enable persistent Tier-2 NVMe SSD prefix & recurrent checkpoint cache at `<PATH>` |
| `--disk-cache-gb <N>` | `32` | Tier-2 NVMe cache quota in GiB (weighted LRU eviction with reference-counted superblock GC) |
| `--disk-cache-min-tokens <N>` | `256` | Minimum prefix length (tokens) eligible for Tier-2 NVMe persistence |
| `--no-disk-cache` | off | Disable Tier-2 NVMe persistence even if `QWEN4_DISK_CACHE_DIR` is set |
| `--continuous-batch <N>` | `1` | Allow 2–4 concurrent text decoders on one model with HIP graphs. Each enabled row costs about 62 MiB of additional VRAM. |
| `--extra-model <id=dir>` | — | Register extra checkpoint(s) for HTTP hot-swap |
| `--no-prefix-cache` / `--no-hip-graph` / `--no-batched-prefill` / `--no-speculative` | enabled | Disable individual runtime subsystems for ablation/debugging |
| `QWEN4_HC_INT8` | `1` | Load-time per-row INT8 Hyper-Connection projections (`1` enabled, `0` FP16) |
| `QWEN4_HC_ORIGAMI` | `1` | Use ROCm 10.2 `hipBLASLt 1.5.0` INT8 TN Origami for prefill Hyper-Connection down-projections (`1` enabled, `0` WMMA fallback) |
| `QWEN4_ROCJPEG` | `auto` | Hardware VCN baseline JPEG decode via `rocJPEG 1.13.0` (`auto`: large images >= 512×512 with >= 512 MiB free VRAM, `1` force, `0` CPU only) |
| `QWEN4_ENGRAM_FORMAT` | `auto` | Engram table loader selection: `auto` (prefers `ngram_embedding.safetensors`), `trellis`, or `bf16` |
| `QWEN4_ENGRAM_RAM` | `auto` | Trellis Engram residency: `auto` (async `O_DIRECT` RAM preload for tables up to 12 GiB when host RAM fits, else S3-FIFO), `async`, `sync` (block until loaded), or `s3fifo` (read rows from the NVMe drive and cache them in RAM). A table that does not fit in the available RAM is always read from the drive. |
| `QWEN4_ENGRAM_CACHE_MB` | `8192` | RAM cache limit, in MiB, of the `s3fifo` mode. Use at least 256: in a smaller cache the rows read ahead for a 2048-token prefill chunk evict each other. |
| `QWEN4_MTP_TARGET_K` | `auto` | Speculative draft depth: `auto` (adaptive EMA `1..3`) or fixed `1`, `2`, `3` |
| `QWEN4_MTP_SHORTLIST` | `128` | Number of 128-token blocks to rescore per draft. Set to `0` for full-vocabulary drafts. The index is skipped with `--no-speculative`, unsupported heads or insufficient VRAM. |
| `QWEN4_MTP_CASE1_RECOVERY` | `1` | Keep accepted rows after a rejection (`1`, about 4.4 MiB extra VRAM) or roll back and replay them (`0`) |
| `QWEN4_MTP_ROPE_SHIFT` | `0` | Optional integer RoPE position offset for MTP layer |
| `QWEN4_KV_HOST_LAYERS` | `0` | Default for `--kv-host-layers` when the flag is not passed. |
| `QWEN4_KV_RESIDENT` | `0` | Default for `--kv-resident` when the flag is not passed. |
| `QWEN4_EXPERT_RAM_MIB` | `0` | Default for `--expert-ram-mib` when the flag is not passed. |
| `QWEN4_DISK_CACHE_DIR` | — | Default for `--disk-cache-dir` when the flag is not passed. |
| `QWEN4_DISK_CACHE_GB` | `32` | Default for `--disk-cache-gb` when the flag is not passed. |
| `QWEN4_LORA` / `QWEN4_LORA_SCALE` | — / `1` | Defaults for `--lora` and `--lora-scale` when the flags are not passed. |
| `QWEN4_EXPERT_STATS` | off | Set to `1` to print expert cache counters (hits, misses, swaps) to stdout after each request. With `--continuous-batch` they cover a whole batch and are printed when it empties. |
| `QWEN4_KV_RING_STATS` | off | Set to `1` to print per-request resident-page-ring counters (hits, misses, evictions, unresolved pages, resolve calls) to stdout. `unresolved` must stay `0`. |

With `--kv-host-layers 10 --ctx 524288`, the 3.0bpw checkpoint fits the 512K
context on the RX 9070 XT; `--kv-resident 81920` adds a 450 MiB VRAM page
ring while keeping the MTP shortlist. The ring resolver
(`src/kernels/kv_ring.hip`, host side in `src/model/kv_stream.cpp`) runs on the
position-independent decode path and on the short decode-style tails of prompt
prefill; bulk WMMA prefill reads and writes the host pool directly. Every
resolve re-reads the pages written since the previous one, the whole ring is
invalidated at request start, before every WMMA prefill chunk and at each
prefix-cache checkpoint, and `--kv-resident` is disabled when
`--continuous-batch > 1`.

`--expert-ram-mib` splits the routed experts between VRAM and pinned host RAM. Each
expert is stored once, so 3000 MiB in RAM frees 3000 MiB of VRAM. Between the router and
the expert kernels, the GPU resolver (`src/kernels/expert_cache.hip`, host side in
`src/model/expert_store.cpp`) exchanges every absent expert with the least recently used
one of the same size in any layer. Prefill reads host-resident experts over PCIe and leaves
the cache alone, since one 2048-token chunk uses most experts of a layer. The kernels can
read either place, so the setting changes speed and memory but not the output. The n-gram
table stays in RAM only if it fits next to the experts. Loading stops with an error when
the experts and the RAM cache of that table do not fit either.

`--lora` never changes the EXL3 weights:

- **PEFT adapter of `lm_head`:** adds `scale * alpha / rank * B(A x)` to the logits, for the model and
  for the MTP drafts.
- **llama.cpp LoRA (`.gguf`) of the layer outputs:** abliteration removes the same few directions from
  every expert of a layer, `W' = W + V^T C W`. The server applies `V^T C` once to the sum of the
  experts, instead of running 257 LoRAs per layer. `C` is fitted at load time to the model's own
  weights, with rank 4 at most. The directions are checked for every expert, and `C` for 16 experts
  per layer.

Any other adapter is refused at load time, since a skipped layer would go unnoticed. The adapter
applies to every model that the server loads. Saved Tier-2 checkpoints are only valid with the
adapter and scale that made them, and starting with others clears the cache, so give each adapter its
own `--disk-cache-dir`.

The n-gram table can be a 4-bit (9.83 GiB) or an 8-bit (19.37 GiB) `exl3_ngram_trellis`;
the loader reads the width from the file. With `QWEN4_ENGRAM_RAM=s3fifo` only the cache
takes host RAM. Each token needs 16 rows. Prefill reads the rows of the next chunk while the
GPU runs the current one, so mostly the first chunk of a prompt waits for the drive.

`--disk-cache-dir` enables the Tier-2 NVMe SSD prefix cache using a fixed `24 MiB`
4K-aligned HIP-mapped staging pool (`0 B` permanent VRAM) and `O_DIRECT` I/O (falling back
to `pread`/`pwrite` + `POSIX_FADV_DONTNEED` on filesystems such as `tmpfs`). When enabled
without an explicit `--prefix-cache-slots`, Tier-1 RAM slots shrink automatically from `32`
to `8` (reclaiming `~1.44 GiB` of pinned host RAM). Checkpoints persist across server
restarts and remain reusable across runtime memory-mode changes (`--ctx`,
`--kv-host-layers`, `--kv-resident`, `--expert-ram-mib`, and `--continuous-batch`), as
long as the sequence fits within the active context window. Status and counters are exposed
via `GET /health` (`disk_cache_enabled`) and `GET /v1/metrics` (`prefix_cache.tier2_disk_hits`,
`disk_snapshots_*`, `disk_superblocks_active`, `disk_bytes_used`/`max`,
`disk_corruption_fallbacks`, and `avg_disk_restore_ms`/`save_ms`).

For standalone servers handling overlapping text requests, try `--continuous-batch 4`.
The server admits requests in arrival order when their combined input and output budgets
fit the paged KV pool. Prompt processing stays serial. A lone request uses speculative
decoding until a second request fits. The group then shares weight reads and generates
one token per active request per step. New prompts can fill vacated rows. Prompt
snapshots remain usable, while grouped decode skips saving generated continuations.
Vision and compaction take exclusive access to the engine.

Use `timings.batched_decode_tokens` in non-streaming Chat responses and
`engine.batched_decode_tokens` in `/v1/metrics` to check actual overlap.
Two simultaneous streams can have lower combined throughput than one speculative
stream. Keep the default for one-request leases or for minimum single-request latency.
Run `python3 tests/test_continuous_batch.py --model-dir /path/to/model` to check
the HTTP adapters, late arrivals and disconnects on a checkpoint.

### 4. Optional Supervisor Lease Protocol

For external orchestrators that manage a resident worker process, `qwen4_server` supports an optional private socketpair protocol (`QWEN4_LEASE_FD`). By default, a 64-byte lease key opens an isolated HTTP listener on loopback; sending `!` closes it, joins active handlers, clears all caches, and responds `OK\n`.

Setting `QWEN4_LEASE_SCOPED=1` appends a 64-character lowercase hexadecimal cache scope to each lease key. Consecutive leases with the same nonzero scope reuse prefix snapshots, tokenizer entries, and draft state; an all-zero scope or scope change clears all caches before opening the next listener. Each lease still receives a fresh bearer key, conversation store, and vision cache. When `--disk-cache-dir` is configured under `QWEN4_LEASE_FD`, Tier-2 disk lookup and persistence are completely disabled for unscoped and anonymous (`0000...`) leases, and isolated strictly under `<disk-cache-dir>/scopes/<scope>/` for nonzero scoped leases.

Run `python3 tests/test_lease_cache.py --model-dir "$MODEL_DIR"` to verify both modes (omit `--model-dir` for synthetic weights with `build/tokenizer.json`).

---

## Supported HTTP API Endpoints

| Protocol / Category | Endpoints |
| :--- | :--- |
| **System & Telemetry** | `GET /health` · `GET /v1/metrics` · `GET /v1/models` · `GET /models` · `GET /v1/models/{id}` |
| **OpenAI Chat / Completions** | `POST /v1/chat/completions` · `POST /v1/completions` |
| **OpenAI Responses** | `POST /v1/responses` · `GET/DELETE /v1/responses/{id}` · `GET /v1/responses/{id}/input_items` · `POST /v1/responses/input_tokens` · `POST /v1/responses/compact` |
| **Conversations** | `POST/GET /v1/conversations` · `GET/POST/DELETE /v1/conversations/{id}` · `GET/POST/DELETE /v1/conversations/{id}/items` · `GET/PATCH/DELETE /v1/conversations/{id}/items/{item_id}` · `POST /v1/conversations/{id}/compact` |
| **Anthropic Messages** | `POST /v1/messages` · `POST /v1/messages/count_tokens` |

All streaming endpoints support SSE (`text/event-stream`), tool calling, structured `reasoning_content` / `<think>` parsing, mid-conversation reasoning-effort switching, and multimodal image inputs.

For uncached or non-speculative measurements, set `"use_prefix_cache": false` or
`"use_speculative_decode": false` on a Completions, Chat, Responses or Messages
generation request. Omit either field to use the corresponding server default.

Model discovery lists `none`, `low`, `high` and `xhigh`. For compatibility the
server accepts `medium` as an alias for `high`. Select `low` explicitly for
shorter reasoning, or `off` / `none` to disable thinking.

---

## Verification & Test Suites

Twelve C++ test/benchmark binaries are built alongside `qwen4_server`:

```bash
# Core kernel, EXL3 mul1/mcg, INT8 HC, GPU trellis Engram, WMMA, MTP, and QSA parity suites
./build/test_exl3_parity --model-dir /path/to/Qwen4-35B-A3B-EXL3-v3-16GB
./build/test_phase2_ops
./build/test_phase3_engine
./build/test_phase4_wmma_mtp
./build/test_lora
./build/bench_gfx1201

# Tokenizer, prefix cache (Tier 1 & Tier 2 NVMe), API compatibility, and multimodal Vision suites
./build/test_tokenizer_and_loader --tokenizer /path/to/Qwen4-35B-A3B-EXL3-v3-16GB/tokenizer.json
./build/test_api_core_components
# test_api_cache_perf reads the checkpoint tokenizer at build/tokenizer.json
./build/test_api_cache_perf
./build/test_disk_prefix_cache
./build/test_api_compatibility
./build/test_vision_multimodal --model-dir /path/to/Qwen4-35B-A3B-EXL3-v3-16GB
```

Python evaluation and integration scripts live in [scripts/](scripts/):
- [scripts/bench_agent_latency.py](scripts/bench_agent_latency.py) — Interleaved coding prompts, long histories and snapshot counts
- [scripts/bench_agent_context.py](scripts/bench_agent_context.py) — Branch from a shared report near the context limit and measure page eviction
- [scripts/bench_disk_prefix_cache.py](scripts/bench_disk_prefix_cache.py) — Real-weights Tier-2 NVMe restore, parity, interleaved 22K switching, and optional 128K benchmark
- [scripts/bench_omp_tool_paths.py](scripts/bench_omp_tool_paths.py) — Seeded file path accuracy and tool-call latency with an isolated OMP request
- [scripts/bench_prefix_cache.py](scripts/bench_prefix_cache.py) — Cold prefill and Tier 1 prefix-cache TTFT sweep
- [scripts/eval_competition_suites.py](scripts/eval_competition_suites.py) — AIME 2025, GPQA Diamond, and LiveCodeBench v6 runner
- [scripts/eval_thinking_efforts.py](scripts/eval_thinking_efforts.py) — Multi-domain reasoning-effort evaluation suite
- [scripts/test_omp_effort.py](scripts/test_omp_effort.py) — Verify OMP reasoning controls on all three protocols against a local recorder
- [scripts/test_omp_integration.py](scripts/test_omp_integration.py) — End-to-end multimodal & multi-protocol HTTP integration tests
- [scripts/plot_benchmarks.py](scripts/plot_benchmarks.py) — Validate the measurements and render the benchmark figures

---

## Repository Structure

```text
.
├── CMakeLists.txt           # C++20 + HIP build configuration (default gfx1201)
├── DESIGN.md                # Hardware constraints, memory layout, and kernel design spec
├── README.md                # Project overview and quick start
├── benchmarks/              # Single-source benchmark report, data/, and figures/
│   ├── README.md
│   ├── data/                # Verified CSV / JSON / JSONL measurements
│   └── figures/             # Unified report charts rendered by scripts/plot_benchmarks.py
├── scripts/                 # Evaluation runners, OMP integration suite, and chart generator
├── src/
│   ├── cache/               # Effort-invariant Tier 0/Tier 1/Tier 2 (NVMe O_DIRECT) prefix & CoW KV cache
│   ├── core/                # HIP utilities and persistent HIP graph wrappers
│   ├── engram/              # 100% RAM-resident O_DIRECT trellis & io_uring/S3-FIFO Engram store
│   ├── kernels/             # EXL3 mul1/mcg GEMV/WMMA, INT8 HC, GPU trellis, DeltaNet, MoE, QSA
│   ├── loader/              # Safetensors reader, MADV_DONTNEED page release, MTP/Engram loader
│   ├── model/               # 40-layer Qwen4 decode engine & MTP speculative orchestrator
│   ├── server/              # Multi-protocol OpenAI/Anthropic/Responses HTTP+SSE server
│   ├── tokenizer/           # BPE tokenizer with message-chunk caching & ChatML formatting
│   └── vision/              # Image decoders + layer-streamed Qwen4-VL ViT encoder
└── tests/                   # Parity, performance, API compatibility, and Vision C++ test suites
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
