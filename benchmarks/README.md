# Inference Speed & Quality Benchmarks

## RX 9070 XT inference update

These measurements compare engine `2ccdff6` with `4a86bf2` on the same RX 9070 XT, using Qwen4-35B-A3B-EXL3-16GB and the default 327,680-token context allocation. Each figure is the median of three separate processes. The prompts are short and the evaluator disables prefix reuse. Decode throughput excludes prefill and the first generated token of each prompt.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Greedy decode | 221.2 tok/s | 267.5 tok/s | +20.9% |
| Sampled decode | 221.1 tok/s | 261.2 tok/s | +18.1% |
| Greedy draft acceptance | 69.2% | 83.4% | +14.2 points |
| Sampled draft acceptance | 71.9% | 81.3% | +9.4 points |
| Time to first token, 47-token algebra prompt, greedy | 110.9 ms | 52.8 ms | −52.4% |

The optimized runs ranged from 267.2 to 271.8 tok/s greedy and 260.9 to 265.9 tok/s sampled. Generated lengths varied across runs on both builds, including with greedy decoding. The acceptance and throughput gains depend on the workload. Raw single-token decode remained close to baseline.

The partial-commit test compared all 24 combinations of batch length, accepted prefix length and QSA alignment. The restored recurrent state and histories matched a direct prefix run byte for byte. Different batch sizes can still change token scores. In four additional greedy prompts, speculative and single-token decoding matched exactly on three, including a 4,195-token lookup. On the fourth, the generated Python loop used `result = result * i` instead of `result *= i`. Every draft was accepted on that prompt, so no state recovery occurred.

The [measurement file](inference.json) contains the individual runs used in the charts. The [plotting script](../scripts/plot_benchmarks.py) regenerates six 2400 × 1350 PNGs. Sections 1–4 use the new performance and verification results. Sections 5–6 retain the earlier quality and fidelity data.

## Testbed & Reproducibility Profile

| Component | Exact Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 64 CUs / 32 WGPs, 15.92 GiB GDDR6, 640 GB/s) |
| **CPU / Host RAM** | Intel Core Ultra 5 230F (10C) · 22 GiB system RAM |
| **NVMe Storage** | Samsung SSD 990 EVO Plus 2 TB NVMe (`38.15 GiB` / `40.96 GB` tiered Engram table via `io_uring`) |
| **OS / Kernel** | Linux `7.0.0-44-generic` (`x86_64`) |
| **ROCm / Compiler** | **ROCm 10.1.0 (`HIP 7.16.26385`)** · AMD Clang `24.0.0` |
| **Checkpoints** | `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` (`550992c508`) & `Mia-AiLab/Cyber-Frost-35B-EXL3-16GB` (`2.67 bpw` mixed 2/3/4 routed + `6 bpw` dense + updated 12/07 `3/3/4` EXL3 MTP) |
| **Engine** | `2ccdff6` with INT4 paged KV, adaptive MTP, partial commits and grouped WMMA prefill |

## 1. Speed and quality overview

![Qwen4 before and after live throughput and earlier quality results](01_hero_speed_and_quality.png)

The five-prompt evaluation uses a single request at a time. For Qwen4 the draft acceptance rate rose by **14.2 percentage points** in greedy mode and **9.4 points** in sampled mode. The engine keeps the accepted prefix after a rejection, avoiding a second pass over those tokens.

## 2. Context length, prefill and time to first token

![Context scaling for raw and projected decode, HTTP prefill and cached latency](02_speed_context_and_prefill.png)

### 2.1 Decode and VRAM sweep

For each row, `--benchmark --no-vision` places the decode step five tokens before the end of the allocated window. Raw decode, draft and verification latencies are measured. The three-token step time combines three draft calls and one four-row verification batch. The last three columns project throughput under fixed conditional acceptance rates.

| Context | Free VRAM | Raw decode | Raw time | Draft | Verify 4 | Step | 70% | 80% | 100% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 3.20 GiB | 138.5 tok/s | 7.22 ms | 0.83 ms | 7.78 ms | 10.27 ms | 246.7 tok/s | 287.5 tok/s | 389.6 tok/s |
| 16K | 3.09 GiB | 139.1 tok/s | 7.19 ms | 0.83 ms | 7.69 ms | 10.18 ms | 248.9 tok/s | 290.1 tok/s | 393.1 tok/s |
| 32K | 3.00 GiB | 136.4 tok/s | 7.33 ms | 0.83 ms | 7.74 ms | 10.24 ms | 247.5 tok/s | 288.4 tok/s | 390.8 tok/s |
| 64K | 2.80 GiB | 136.7 tok/s | 7.32 ms | 0.84 ms | 7.90 ms | 10.43 ms | 242.9 tok/s | 283.1 tok/s | 383.5 tok/s |
| 128K | 2.39 GiB | 132.6 tok/s | 7.54 ms | 0.86 ms | 8.17 ms | 10.75 ms | 235.6 tok/s | 274.6 tok/s | 372.1 tok/s |
| 256K | 1.57 GiB | 126.8 tok/s | 7.89 ms | 0.89 ms | 8.74 ms | 11.42 ms | 221.8 tok/s | 258.5 tok/s | 350.2 tok/s |
| 320K | 1.17 GiB | 124.9 tok/s | 8.01 ms | 0.91 ms | 8.94 ms | 11.66 ms | 217.2 tok/s | 253.1 tok/s | 343.0 tok/s |

Raw throughput declines 9.8% over the 80-fold context increase. Thirty layers retain fixed-size DeltaNet state. Above 2K tokens, the ten full-attention layers use QSA to choose the top 512 compressed blocks.

### 2.2 HTTP prompt processing

The [prefix-cache benchmark](../scripts/bench_prefix_cache.py) uses `POST /v1/completions` with the 320K window and vision enabled. It warms the engine once, then sends seven synthetic technical reports. Each pair consists of one uncached prompt and a follow-up with one additional token. The script checks both the number of tokens prefilled and the full prefix hit. The results use server timings and exclude network latency. Cold prefill throughput divides the prompt token count by time to first token (TTFT).

| Prompt tokens | Cold prefill | Cold TTFT | Cached TTFT | Cold / cached | Cold decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 504 | 4,412.3 tok/s | 114.23 ms | 11.74 ms | 9.7× | 189.3 tok/s |
| 1,036 | 4,360.7 tok/s | 237.57 ms | 11.71 ms | 20.3× | 179.2 tok/s |
| 2,104 | 4,363.0 tok/s | 482.24 ms | 11.62 ms | 41.5× | 167.0 tok/s |
| 4,282 | 3,810.2 tok/s | 1,123.83 ms | 11.70 ms | 96.0× | 200.2 tok/s |
| 8,281 | 3,844.0 tok/s | 2,154.26 ms | 11.52 ms | 186.9× | 255.2 tok/s |
| 16,737 | 3,902.5 tok/s | 4,288.74 ms | 10.83 ms | 395.9× | 246.6 tok/s |
| 33,738 | 3,908.3 tok/s | 8,632.49 ms | 9.60 ms | 899.4× | 252.1 tok/s |

All seven follow-ups hit Tier 1 snapshots, reusing **66,682** prompt tokens. The server reported an average restore time of **0.045 ms** and **98.1%** Engram cache hits across the sweep. Sampling used temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5, with a 96-token output limit.

## 3. Live workloads and speculative decoding

![Live workload throughput, fixed-depth projections and measured step times](03_speed_workloads_and_speculative.png)

### 3.1 Five-task evaluation

Each cell gives median decode throughput and median draft acceptance over three fresh processes with `--no-vision --eval`. Overall figures use the per-run `EVAL SUMMARY`, which accounts for each task's generated token count and decode time.

| Task | Qwen4 greedy | Qwen4 sampled | Cyber-Frost greedy | Cyber-Frost sampled |
| :--- | ---: | ---: | ---: | ---: |
| Factual QA | 199.9 tok/s (61.1%) | 221.8 tok/s (83.3%) | 259.4 tok/s (100.0%) | 257.6 tok/s (100.0%) |
| Multi-step math | 279.4 tok/s (89.6%) | 265.1 tok/s (85.3%) | 296.4 tok/s (98.3%) | 260.8 tok/s (83.1%) |
| Python code | 251.2 tok/s (75.9%) | 248.0 tok/s (75.1%) | 248.1 tok/s (75.0%) | 247.5 tok/s (75.4%) |
| XML tool call | 308.8 tok/s (100.0%) | 304.2 tok/s (100.0%) | 306.9 tok/s (100.0%) | 303.1 tok/s (100.0%) |
| Algebra (low effort) | 298.4 tok/s (94.6%) | 274.6 tok/s (84.8%) | 293.7 tok/s (94.8%) | 295.2 tok/s (93.8%) |
| **Overall** | 267.5 tok/s (83.4%) | 261.2 tok/s (81.3%) | 273.3 tok/s (86.3%) | 272.2 tok/s (86.4%) |

Cyber-Frost ranged from 264.1 to 273.5 tok/s greedy and 199.7 to 273.1 tok/s sampled. The lower sampled run includes slower math and Python responses. All three runs are included.

### 3.2 Step cost at 320K

At position 327,675, raw decode took **8.01 ms** and a four-row verification batch took **8.94 ms**. The benchmark estimates **11.66 ms** for three drafts plus verification from the unrounded component times. At a constant conditional acceptance rate $a$, expected tokens per step are $1+a+a^2+a^3$. The live engine varies the draft depth and incurs additional costs such as sampling and rejection handling.

## 4. Memory and verification

![Measured VRAM, projected FP16 use, server footprint and numerical checks](04_memory_scaling_and_specs.png)

### 4.1 Text-only VRAM after model load

The ten main attention layers and the MTP layer each store two KV heads with 256 elements for each key and value. INT4 uses 18 bytes per group of 32 elements, or 6,336 bytes per token across all eleven layers. The QSA index adds 396 bytes per token. The FP16 projection replaces just the KV payload with 22,528 bytes per token and keeps the QSA index and other allocations unchanged.

| Context | Measured used | Measured free | Projected with FP16 KV |
| ---: | ---: | ---: | ---: |
| 4,096 | 12.72 GiB | 3.20 GiB | 12.78 GiB |
| 16,384 | 12.83 GiB | 3.09 GiB | 13.08 GiB |
| 32,768 | 12.92 GiB | 3.00 GiB | 13.41 GiB |
| 65,536 | 13.12 GiB | 2.80 GiB | 14.11 GiB |
| 131,072 | 13.53 GiB | 2.39 GiB | 15.51 GiB |
| 262,144 | 14.35 GiB | 1.57 GiB | 18.30 GiB |
| 327,680 | 14.75 GiB | 1.17 GiB | 19.69 GiB |

### 4.2 Vision-enabled server

After the HTTP sweep, `/health` reported **1.05 GiB free out of 15.92 GiB**. The allocated 320K window accounts for 1.93 GiB of INT4 KV and 0.12 GiB of QSA index storage. Weights, scratch space, runtime and other allocations account for the remaining 12.82 GiB of used memory.

The 0.83 GiB vision tower resides in pinned host RAM. Streaming a layer uses 58.52 MiB of temporary VRAM. The 38.15 GiB Engram table on NVMe uses an 8 GiB S3-FIFO host cache.

### 4.3 Verification for `2ccdff6`

All nine C++ test suites passed. The `bench_gfx1201` microbenchmark also ran successfully.

- Partial speculative commits matched the reference FP32 recurrence and convolution, PLE and QSA histories at all 24 tested rejection points and alignments.
- The 16-row and 32-row expert tile paths matched bit for bit. Batched Engram gathers of 4 and 129 rows matched individual gathers.
- The stochastic verification test measured a maximum total variation distance of 0.0116. QSA Top-512 selection had a maximum relative L2 error of 2.652e-04.
- Streaming the real checkpoint's vision tower matched whole-tower output exactly at 256 × 256 and 1024 × 768.

---

## 5. Frontier Quality Benchmarks & Test-Time Compute Scaling

![Frontier Quality Benchmarks & Test-Time Compute Scaling](05_quality_frontier_efforts.png)

Sections 5 and 6 preserve the quality and quantization results published with `266042b`. These suites were not rerun for `2ccdff6`.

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
| **AIME 2025 (`30`)** | `27/30` (`90.0%`) | **`27/28` (`96.4%`)** | `2` | `7,774` | `8,501` |
| **GPQA Diamond (`50`)** | `43/50` (`86.0%`) | **`43/48` (`89.6%`)** | `2` | `3,499` | `3,871` |
| **LiveCodeBench v6 (`30`)** | `19/30` (`63.3%`) | **`19/25` (`76.0%`)** | `5` | `10,960` | `11,421` |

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

## Reproducing measurements and charts

Set `MODEL_DIR` to the local checkpoint directory. The context and HTTP sweeps use Qwen4. Repeat the live evaluation with Cyber-Frost for its comparison columns.

```bash
for ctx in 4096 16384 32768 65536 131072 262144 327680; do
    ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --benchmark --ctx "$ctx"
done

for run in 1 2 3; do
    ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --eval --ctx 327680 --greedy
    ./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --no-vision --eval --ctx 327680
done

# Start a fresh server for the cache sweep.
./build/qwen4_server --load-weights --model-dir "$MODEL_DIR" --ctx 327680 --host 127.0.0.1 --port 8080
```

In another terminal, run the cache sweep and read the server's final memory counters.

```bash
python3 scripts/bench_prefix_cache.py --port 8080
curl -fsS http://127.0.0.1:8080/health
```

The plotting command uses the checked-in measurements and runs independently of the server. To chart a new run, update `benchmarks/inference.json` with the sweep results, the five `STATS` lines per evaluation in task order and the corresponding `EVAL SUMMARY` figures.

```bash
uv run --with matplotlib --with pillow python3 scripts/plot_benchmarks.py
```

The historical quality suites have separate runners for a server with the relevant evaluation datasets available.

```bash
python3 scripts/eval_thinking_efforts.py --host 127.0.0.1 --port 8080 --efforts off,low,high,xhigh
python3 scripts/eval_competition_suites.py --host 127.0.0.1 --port 8080 --suites aime25,gpqa,lcb --efforts off,low,high,xhigh
```
