# Inference Speed & Quality Benchmarks

Comprehensive single-GPU speed, long-context scaling, memory efficiency, quantization fidelity, and frontier reasoning benchmarks for **Qwen4-35B-A3B-EXL3-16GB** and **Cyber-Frost-35B-EXL3-16GB** running on the native **Qwen4-HIP** C++20/HIP engine (`commit 266042b`).

All six `2400×1350` (`16:9`, 150 DPI) charts in this directory are generated reproducibly by [../scripts/plot_benchmarks.py](../scripts/plot_benchmarks.py).

---

## Testbed & Reproducibility Profile

| Component | Exact Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 64 CUs / 32 WGPs, 15.92 GiB GDDR6, 640 GB/s) |
| **CPU / Host RAM** | Intel Core Ultra 5 230F (10C) · 22 GiB system RAM |
| **NVMe Storage** | Samsung SSD 990 EVO Plus 2 TB NVMe (`38.15 GiB` / `40.96 GB` tiered Engram table via `io_uring`) |
| **OS / Kernel** | Linux `7.0.0-44-generic` (`x86_64`) |
| **ROCm / Compiler** | **ROCm 10.1.0 (`HIP 7.16.26385`)** · AMD Clang `24.0.0` |
| **Checkpoints** | `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` (`550992c508`) & `Mia-AiLab/Cyber-Frost-35B-EXL3-16GB` (`2.67 bpw` mixed 2/3/4 routed + `6 bpw` dense + updated 12/07 `3/3/4` EXL3 MTP) |
| **Engine Commit** | `266042b` (`--ctx 327680`, INT4 group-32 Paged KV, fused DeltaNet/QSA/HC decode, M=4 MoE dedup, double-buffered WMMA + FA2 INT4 prefill, M=1..3 MTP KV-sync graphs, layer-streamed RealViT) |

---

## 1. Executive Summary (Speed & Quality)

![Hero Speed & Quality Summary](01_hero_speed_and_quality.png)

- **Single-User (`C=1`) Speculative Decode (`--eval`):** **`219.7 tok/s`** (`Qwen4-35B`, stochastic) / **`217.6 tok/s`** (greedy) and **`227.9 tok/s`** (`Cyber-Frost-35B`, stochastic) / **`221.6 tok/s`** (greedy); up to **`264.7 tok/s`** (XML Tool Calling) and **`249.6 tok/s`** (Multi-Step Math).
- **Batched WMMA Prompt Processing (`pp`):** Scales up to **`3,725.3 tok/s`** (`2K` prompt) and sustains **`3,412.8–3,543.9 tok/s`** through `33.7K` prompt depth.
- **Prefix-Cache Warm `TTFT`:** Stays flat at **`14.1–14.6 ms`** from `0.5K` to `33.7K` prompt tokens (**`670.9x`** faster than cold `33.7K` prefill).
- **Long-Context Stability (`4K → 320K`):** Raw `M=1` decode scales from **`139.4 → 122.7 tok/s`** across an `80x` context expansion (`~12%` drop), while `M=4` verify stays at **`1.08x–1.12x`** of `M=1` (`7.83–9.12 ms`).
- **Frontier Reasoning (`xhigh`, `32K` budget):** **90.0%** AIME 2025 (`27/30`), **86.0%** GPQA Diamond (`43/50`), **63.3%** LiveCodeBench v6 (`19/30`), **98.0%** 50-task suite (`49/50`).

---

## 2. Context-Length Scaling: Prefill (`pp`), Decode (`tg`) & Prefix-Cache `TTFT`

![Context-Length Scaling: Prefill, Decode & Prefix Cache TTFT](02_speed_context_and_prefill.png)

### 2.1 Context-Length Decode & VRAM Sweep (`4K → 320K`)

Measured via `./build/qwen4_server --load-weights --model-dir .../Qwen4-35B-A3B-EXL3-16GB --no-vision --benchmark --ctx <N>` at position `pos = ctx - 5`:

| Context (`--ctx`) | Eval Pos | `M=1` Latency | `M=1` Decode | MTP 1L Draft | `M=4` Verify | `K=3` Step | `K=3 @ 70%` | `K=3 @ 80%` | `K=3 @ 100%` | VRAM Free |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4,096` (`4K`) | `4,091` | `7.17 ms` | `139.4 tok/s` | `0.83 ms` | `7.89 ms` (`1.10x`) | `10.38 ms` | `244.0 tok/s` | `284.4 tok/s` | `385.4 tok/s` | `3.04 / 15.92 GiB` |
| `16,384` (`16K`) | `16,379` | `7.18 ms` | `139.2 tok/s` | `0.83 ms` | `7.83 ms` (`1.09x`) | `10.32 ms` | `245.3 tok/s` | `285.9 tok/s` | `387.4 tok/s` | `2.93 / 15.92 GiB` |
| `32,768` (`32K`) | `32,763` | `7.43 ms` | `134.6 tok/s` | `0.87 ms` | `8.01 ms` (`1.08x`) | `10.62 ms` | `238.6 tok/s` | `278.0 tok/s` | `376.7 tok/s` | `2.84 / 15.92 GiB` |
| `65,536` (`64K`) | `65,531` | `7.43 ms` | `134.6 tok/s` | `0.85 ms` | `8.07 ms` (`1.09x`) | `10.61 ms` | `238.7 tok/s` | `278.1 tok/s` | `376.9 tok/s` | `2.63 / 15.92 GiB` |
| `131,072` (`128K`) | `131,067` | `7.68 ms` | `130.2 tok/s` | `0.86 ms` | `8.36 ms` (`1.09x`) | `10.96 ms` | `231.2 tok/s` | `269.4 tok/s` | `365.1 tok/s` | `2.23 / 15.92 GiB` |
| `262,144` (`256K`) | `262,139` | `7.95 ms` | `125.9 tok/s` | `0.90 ms` | `8.85 ms` (`1.11x`) | `11.54 ms` | `219.5 tok/s` | `255.8 tok/s` | `346.6 tok/s` | `1.41 / 15.92 GiB` |
| `327,680` (`320K`) | `327,675` | `8.15 ms` | `122.7 tok/s` | `0.91 ms` | `9.12 ms` (`1.12x`) | `11.86 ms` | `213.6 tok/s` | `249.0 tok/s` | `337.4 tok/s` | `1.00 / 15.92 GiB` |

> **Why decode stays nearly flat to 320K:** `30` of the `40` layers use `O(1)` Gated DeltaNet recurrent state, and the `10` full-attention layers use exact dynamic QSA **Top-512** block selection (`≤ 2,048` selected tokens) above `2K` context.

### 2.2 Live HTTP Prompt Processing (`pp`), Cold vs. Warm Prefix-Cache `TTFT` & Live `tg` (`0.5K → 32K`)

Measured over live SSE `POST /v1/completions` against the `--ctx 327680` server with RealViT enabled (`1.00 / 15.92 GiB` free), using unique technical multi-topic documents per length (`temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`, `use_prefix_cache=true`):

| Target | Actual Prompt Tokens | Cold Prefill `pp` | Cold `TTFT` | Warm Cache `TTFT` | `TTFT` Speedup | Live Cold `tg` *(prose, ~57% acc)* |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `~0.5K` | `510` | `2,973.3 tok/s` | `171.52 ms` | **`14.17 ms`** | **`12.1x`** | `148.0 tok/s` |
| `~1K` | `1,045` | `3,565.9 tok/s` | `293.05 ms` | **`14.13 ms`** | **`20.7x`** | `278.8 tok/s` |
| `~2K` | `2,128` | **`3,725.3 tok/s`** | `571.23 ms` | **`14.30 ms`** | **`40.0x`** | `145.2 tok/s` |
| `~4K` | `4,283` | `3,414.7 tok/s` | `1,254.27 ms` | **`14.51 ms`** | **`86.5x`** | `159.5 tok/s` |
| `~8K` | `8,282` | `3,412.8 tok/s` | `2,426.72 ms` | **`14.62 ms`** | **`166.0x`** | `173.5 tok/s` |
| `~16K` | `16,725` | `3,491.3 tok/s` | `4,790.50 ms` | **`14.19 ms`** | **`337.5x`** | `162.6 tok/s` |
| `~32K` | `33,727` | `3,543.9 tok/s` | `9,516.95 ms` | **`14.18 ms`** | **`670.9x`** | `164.0 tok/s` |

*Telemetry (`/v1/metrics`):* `avg_restore_ms = 0.043 ms` per Tier 1 snapshot hit, `100%` prefix-cache hit rate across all follow-up queries (`66,700` cached prompt tokens), and `97.6%` Engram RAM cache hit rate (`avg_nvme_us = 28.1 µs`).

---

## 3. Real-World Workload Profile & Speculative Decoding (`C=1`)

![Real-World Workload Throughput & Speculative Decoding Profile](03_speed_workloads_and_speculative.png)

### 3.1 Live 5-Task `--eval` Throughput & Acceptance Rate (`C=1` Interactive)

Measured via `./build/qwen4_server --load-weights --model-dir <model> --no-vision --eval [--greedy]` with default adaptive `QWEN4_MTP_TARGET_K=auto` and Case-1 recovery (`1.00 / 15.92 GiB` VRAM free):

| Workload (`--eval`) | Qwen4 Greedy | Qwen4 Stoch | Cyber-Frost Greedy | Cyber-Frost Stoch |
| :--- | :---: | :---: | :---: | :---: |
| **1. Factual QA (Engram)** (`off`) | `151.0 tok/s` (`46.9%`) | **`220.8 tok/s` (`83.3%`)** | `147.1 tok/s` (`42.9%`) | `146.7 tok/s` (`42.9%`) |
| **2. Multi-Step Math** (`off`) | `212.5 tok/s` (`65.4%`) | `222.3 tok/s` (`75.7%`) | `229.4 tok/s` (`77.4%`) | **`249.6 tok/s` (`85.7%`)** |
| **3. Python Code Generation** (`off`) | **`222.0 tok/s` (`70.2%`)** | `210.1 tok/s` (`70.0%`) | `213.8 tok/s` (`71.6%`) | `215.0 tok/s` (`71.7%`) |
| **4. Tool Calling (XML format)** (`off`) | **`264.7 tok/s` (`84.4%`)** | `259.9 tok/s` (`84.4%`) | `253.2 tok/s` (`84.4%`) | `259.8 tok/s` (`84.4%`) |
| **5. Thinking Mode** (`effort=low`) | `225.5 tok/s` (`71.6%`) | `224.7 tok/s` (`69.6%`) | `231.9 tok/s` (`71.0%`) | **`238.5 tok/s` (`76.0%`)** |
| **Overall `--eval` Summary (Default `auto`)** | **`217.6 tok/s` (`69.2%`)** | **`219.7 tok/s` (`71.9%`)** | **`221.6 tok/s` (`72.1%`)** | **`227.9 tok/s` (`75.1%`)** |

### 3.2 Decode Step Latency Anatomy (`@ 320K Context`, `pos=327,675`)

| Operation | Measured Latency | Ratio / Throughput |
| :--- | :---: | :--- |
| **`M=1` Raw Decode** (40L HIP Graph) | `8.15 ms` | `122.7 tok/s` baseline |
| **MTP Draft Layer** (`1× mtp.layers.0` + head) | `0.91 ms` | `0.11x` of `M=1` |
| **`M=4` Verify Batch** (40L HIP Graph + head) | `9.12 ms` | **`1.12x` of `M=1`** for verifying 4 tokens |
| **`K=3` Full Speculative Step** (Draft 3 + Verify 4) | `11.86 ms` | `213.6 tok/s @ 70%` · `249.0 tok/s @ 80%` · `337.4 tok/s @ 100%` |

Expected tokens per `K=3` step follow $E[\text{tok}] = 1 + \alpha + \alpha^2 + \alpha^3$, matching the live `--eval` points along the `~10.38 ms/step` (`4K`) to `11.86 ms/step` (`320K`) theoretical curves.

---

## 4. Single-GPU 16 GB Memory Scaling & Lossless Verification

![Single-GPU 16 GB Memory Scaling & System Verification](04_memory_scaling_and_specs.png)

### 4.1 Measured VRAM Scaling vs. Standard FP16 KV Cache

`O(1)` DeltaNet state across 30 linear-attention layers stays `~61 MiB` regardless of context length. The `11` full-attention layers (`10` main + `1` MTP, `2` KV heads, `head_dim=256`) require `6,688 B/tok` with group-32 INT4 KV + Int8 QSA indexer vs. `22,528 B/tok` for standard FP16 KV:

| Context Window | Measured Total VRAM Used | Measured Free VRAM | Standard FP16 KV Projection |
| ---: | ---: | ---: | ---: |
| `4,096` (`4K`) | `12.88 GiB` | `3.04 GiB` | `12.93 GiB` |
| `16,384` (`16K`) | `12.99 GiB` | `2.93 GiB` | `13.19 GiB` |
| `32,768` (`32K`) | `13.08 GiB` | `2.84 GiB` | `13.52 GiB` |
| `65,536` (`64K`) | `13.29 GiB` | `2.63 GiB` | `14.19 GiB` |
| `131,072` (`128K`) | `13.69 GiB` | `2.23 GiB` | `15.53 GiB` |
| `262,144` (`256K`) | `14.51 GiB` | `1.41 GiB` | **`18.22 GiB` (OOM)** |
| `327,680` (`320K`) | **`14.92 GiB`** | **`1.00 GiB`** | **`19.73 GiB` (`+3.81 GiB` OOM)** |

### 4.2 Full `320K` + RealViT Memory Budget (`15.92 GiB` VRAM + Host/NVMe)

- **GPU VRAM (`15.92 GiB` total):** `12.26 GiB` (`40L EXL3 + lm_head + 12/07 MTP`) + `2.42 GiB` (`320K INT4 KV + QSA + Scratch`) + `0.24 GiB` (`OS / HIP Runtime`) + **`1.00 GiB` free headroom**.
- **Host RAM / NVMe Tiering:** `38.15 GiB` (`40.96 GB`) NVMe Engram backed by `8 GiB` S3-FIFO RAM cache + `0.95 GiB` mapped pinned `embed_tokens` + `0.83 GiB` pinned BF16 RealViT (`58.52 MiB` transient VRAM during layer streaming vs. `851.77 MiB` whole-tower).

### 4.3 Numerical Parity & Test Verification (`Commit 266042b`)

- **Stochastic Speculative Verification:** `[DEVMETA_SPEC] parity=OK | stoch_max_tv=0.0116 (< 0.025)`
- **Exact Dynamic QSA Top-512 Union Parity:** `[QSA_M4_PER_TOK] max_rel_l2=2.652e-04 | min_cos=1.0000000`
- **Batched WMMA + FlashAttention-2 INT4 Prefill Parity:** `[PREFILL_GRAPH] parity=EXACT | [PREFIX_CACHE] parity=EXACT | [QSA_WMMA_IDX] 0.415 ms/layer`
- **Layer-Streamed RealViT Parity:** `[VIT_STREAMING] max_abs=0.000000 | cos=1.0000000`
- **End-to-End Suites:** `10/10` C++ suites (`test_exl3_parity`, `test_phase2_ops`, `test_phase3_engine`, `test_phase4_wmma_mtp`, `bench_gfx1201`, `test_tokenizer_and_loader`, `test_api_core_components`, `test_api_cache_perf`, `test_api_compatibility`, `test_vision_multimodal`) + live `320K + Vision` HTTP `/v1/completions` (`HTTP 200`, `1.00 / 15.92 GiB` free) **PASS**.

---

## 5. Frontier Quality Benchmarks & Test-Time Compute Scaling

![Frontier Quality Benchmarks & Test-Time Compute Scaling](05_quality_frontier_efforts.png)

Evaluated on **Qwen4-35B-A3B-EXL3-16GB (`550992c508`)** with the exact dynamic QSA Indexer (`--ctx 65536` for `xhigh`) and official Qwen4 sampling parameters:
- **`off`:** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5` (`max_tokens=2048`)
- **`low` / `high` / `xhigh`:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` (`max_tokens=6144 / 16384 / 32768`)

| Effort | Max Tokens | AIME 2025 (`30/30`) | GPQA Diamond (`50` MCQ) | LiveCodeBench v6 (`30`) | Combined (`110`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`off`** | `2,048` | `13/30` (`43.3%`) | `37/50` (`74.0%`) | `12/30` (`40.0%` · `8E/4M/0H`) | `62/110` (`56.4%`) |
| **`low`** | `6,144` | `17/30` (`56.7%`) | `40/50` (`80.0%`) | `14/30` (`46.7%` · `8E/5M/1H`) | `71/110` (`64.5%`) |
| **`high`** *(w/ QSA)* | `16,384` | `22/30` (`73.3%`) | `42/50` (`84.0%`) | `18/30` (`60.0%` · `10E/6M/2H`) | `82/110` (`74.5%`) |
| **`xhigh`** *(w/ QSA)* | `32,768` | **`27/30` (`90.0%`)** | **`43/50` (`86.0%`)** | **`19/30` (`63.3%` · `10E/7M/2H`)** | **`89/110` (`80.9%`)** |

### `xhigh` Non-Truncated Accuracy & Token Usage

| Suite (`xhigh`, `32K` budget) | Overall Score | Non-Truncated Accuracy | Truncated | Avg Think Tokens | Avg Total Tokens |
| :--- | :---: | :---: | :---: | ---: | ---: |
| **AIME 2025 (`30`)** | `27/30` (`90.0%`) | **`27/28` (`96.4%`)** | `2` | `7,774` | `8,501` (`~46s` @ `185 tok/s`) |
| **GPQA Diamond (`50`)** | `43/50` (`86.0%`) | **`43/48` (`89.6%`)** | `2` | `3,499` | `3,871` (`~21s` @ `185 tok/s`) |
| **LiveCodeBench v6 (`30`)** | `19/30` (`63.3%`) | **`19/25` (`76.0%`)** | `5` | `10,960` | `11,421` (`~62s` @ `185 tok/s`) |

---

## 6. EXL3 Quantization Fidelity vs. BF16 & 50-Task Multi-Domain Suite

![EXL3 Quantization Fidelity vs. BF16 & 50-Task Domain Accuracy](06_quality_domains_and_quant_fidelity.png)

### 6.1 EXL3 Series Pareto (`2.0 → 4.0 bpw`, Model Card Reference vs. BF16)

| Variant | Routed BPW | Model Card GPU VRAM | Qwen4 KL ↓ | Qwen4 Top-1 ↑ | Cyber-Frost KL ↓ | Cyber-Frost Top-1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2.0bpw` | `2.00` | `10.46 GiB` | `0.07526` | `91.79%` | `0.05549` | `92.41%` |
| `2.5bpw` | `2.50` | `12.37 GiB` | `0.04569` | `93.66%` | `0.03443` | `93.99%` |
| **`16GB` (this target)** | **`2.67`** | **`12.99 GiB`** | **`0.03877`** | **`94.26%`** | **`0.02917`** | **`94.41%`** |
| `3.0bpw` | `3.00` | `14.71 GiB` | `0.02743` | `95.25%` | `0.02063` | `95.45%` |
| `3.5bpw` | `3.50` | `16.64 GiB` | `0.01987` | `95.97%` | `0.01577` | `96.15%` |
| `24GB` | `4.00` | `18.51 GiB` | `0.01561` | `96.53%` | `0.01196` | `96.62%` |

*(Note: In our `qwen4-hip` runtime, offloading `0.83 GiB` ViT and `0.95 GiB` `embed_tokens` to pinned host RAM and adding `0.37 GiB` 12/07 MTP results in `12.26 GiB` resident GPU weights.)*

### 6.2 50-Task Multi-Domain Effort Suite (`200` Runs)

| Effort | Math (`18`) | Logic (`12`) | Code (`12`) | Tool/JSON (`8`) | Overall (`50`) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`off`** | `16/18` (`88.9%`) | `12/12` (`100.0%`) | `10/12` (`83.3%`) | `8/8` (`100.0%`) | `46/50` (`92.0%`) | `382` |
| **`low`** | `17/18` (`94.4%`) | `12/12` (`100.0%`) | `9/12` (`75.0%`) | `8/8` (`100.0%`) | `46/50` (`92.0%`) | `433` |
| **`high`** | `18/18` (`100.0%`) | `12/12` (`100.0%`) | `9/12` (`75.0%`) | `8/8` (`100.0%`) | `47/50` (`94.0%`) | `682` |
| **`xhigh`** | **`18/18` (`100.0%`)** | **`12/12` (`100.0%`)** | **`11/12` (`91.7%`)** | **`8/8` (`100.0%`)** | **`49/50` (`98.0%`)** | `672` |

### 6.3 11-Domain BF16 Fidelity (`Qwen4-35B-A3B-EXL3-16GB`, `128,266` Held-Out Tokens)

| Domain | Tokens | BF16 PPL | EXL3 PPL | KL vs. BF16 ↓ | Top-1 Agreement ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tools_parallel` | `8,614` | `1.339` | `1.334` | `0.01617` | `98.12%` |
| `tools` | `6,661` | `1.393` | `1.378` | `0.01643` | `97.78%` |
| `math` | `13,723` | `1.680` | `1.700` | `0.02922` | `95.12%` |
| `chat` | `20,332` | `2.880` | `2.861` | `0.03650` | `93.32%` |
| `code` | `11,770` | `2.449` | `2.472` | `0.03683` | `93.54%` |
| `tools_multistep` | `12,265` | `2.418` | `2.406` | `0.04205` | `93.99%` |
| `chat_multi` | `19,797` | `2.793` | `2.779` | `0.04392` | `93.16%` |
| `code_edit` | `11,082` | `1.857` | `1.845` | `0.04450` | `96.06%` |
| `chat_short` | `12,344` | `2.959` | `2.943` | `0.04623` | `92.60%` |
| `tools_nocall` | `8,390` | `2.793` | `2.784` | `0.04837` | `92.10%` |
| `code_agentic` | `3,288` | `2.413` | `2.288` | `0.08899` | `95.10%` |
| **Overall** | **`128,266`** | **`2.300`** | **`2.291`** | **`0.03877`** | **`94.26%`** |

---

## Reproducing Benchmarks & Regenerating Charts

```bash
# 1. Context-length decode & VRAM sweep (repeat for 4096..327680)
./build/qwen4_server --load-weights --model-dir /path/to/Qwen4-35B-A3B-EXL3-16GB --no-vision --benchmark --ctx 327680

# 2. Live 5-task speculative decode benchmark (official sampling / greedy)
./build/qwen4_server --load-weights --model-dir /path/to/Qwen4-35B-A3B-EXL3-16GB --no-vision --eval
./build/qwen4_server --load-weights --model-dir /path/to/Qwen4-35B-A3B-EXL3-16GB --no-vision --eval --greedy

# 3. 50-task reasoning effort & frontier competition evaluations (against running server)
python3 scripts/eval_thinking_efforts.py --host 127.0.0.1 --port 8080 --efforts off,low,high,xhigh
python3 scripts/eval_competition_suites.py --host 127.0.0.1 --port 8080 --suites aime25,gpqa,lcb --efforts off,low,high,xhigh

# 4. Regenerate all 6 PNG cards in benchmarks/
uv run --with matplotlib --with pillow python3 scripts/plot_benchmarks.py
```
