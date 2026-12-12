# Qwen4-35B-A3B-EXL3-16GB Inference Engine Design
**Target Hardware:** AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 16 GiB GDDR6) + Intel Core Ultra 5 230F (10C, 22 GiB RAM) + Samsung 990 EVO Plus 2 TB NVMe  
**Target Checkpoint:** [`Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)

---

## 1. Hardware Profile & Key Constraints (Measured)

Every architectural decision in this engine is derived from the exact measured capabilities and bottlenecks of this machine:

| Component | Measured Specification | Engine Design Implication |
| :--- | :--- | :--- |
| **GPU** | **AMD Radeon RX 9070 XT** (`gfx1201`, RDNA 4, Navi 48) | Native **Wave32** (1:1 warp compatibility with CUDA EXL3 algorithms); 64 CUs (32 WGPs); 128 AI/WMMA units. |
| **GPU Matrix Math** | RDNA 4 `gfx12` WMMA (`16×16×16` BF16/FP16/FP8/INT8, ~195 TFLOPs dense FP16/BF16) | Must use **`gfx12` VGPR layout** (`bf16x8` / `half8` per lane), **not** RDNA 3 `gfx11` duplicated layout. |
| **GPU Memory** | **15.92 GiB GDDR6** (`17,095,983,104 B`), **640 GB/s** (256-bit @ 20 Gbps) | Currently ~0.86 GiB used by display → **~15.06 GiB usable**. Strict zero-GTT-spill allocator required. |
| **GPU Cache / LDS** | **64 MiB Infinity Cache (L3)**, 8 MiB L2, 128 KiB LDS/WGP (64 KiB/WG), 256 B cacheline | 64 MiB L3 can pin hot activations, routers, QSA indexer tables, and active MoE tiles; align EXL3 tiles to 256 B. |
| **Host ↔ GPU Bus** | **PCIe 5.0 x16** (`32.0 GT/s × 16` active, ~50–55 GB/s sustained DMA) | Enables <1 µs per-token Engram/embedding transfers and ~17 ms on-demand Vision tower streaming. |
| **CPU** | **Intel Core Ultra 5 230F** (10C: 6P+4E, 5.0 GHz, AVX2, AVX-VNNI, F16C, 24 MiB L3) | Dedicated thread pool for tokenizer, Engram n-gram hashing, `io_uring` NVMe I/O, and AVX2 row gather. |
| **Host RAM** | **22 GiB total** (~18 GiB available) + 15 GiB swap, 11.36 GiB GTT | **CRITICAL BOTTLENECK:** Layer-2 Engram table is **40.96 GB** — **cannot fit in RAM**. Requires tiered NVMe + Zipfian LRU cache. |
| **Storage** | **Samsung SSD 990 EVO Plus 2 TB NVMe** (1.5 TB free, ~1M+ random 4K IOPS) | Fast enough for ~100–150 µs parallel `io_uring` `O_DIRECT` random reads of cold Engram rows, hidden behind Layers 0–1. |
| **Software Stack** | ROCm 7.x / HIP `7.16`, AMD Clang 24 (`hipcc`), `hipBLASLt`, `rocBLAS`, `ck_tile` | Build as a standalone **C++20 + HIP (`--offload-arch=gfx1201`)** native engine with zero Python overhead in the hot path. |

---

## 2. Model Architecture & Memory Budget

### 2.1 `Qwen4-35B-A3B-EXL3-16GB` Structural Summary
From `config.json` and `model.safetensors.index.json` (`128,641` tensors across 13 shards, `55.93 GB` total):
- **40 Transformer Layers** (3:1 hybrid attention):
  - **30 × Linear Attention (`linear_attention`, Gated DeltaNet):** layers `0–2, 4–6, ..., 36–38`
    - `16` key heads × `128` dim, `32` value heads × `128` dim, `conv1d` kernel `4`, **FP32 recurrent state**.
    - Recurrent state size: $30 \times (32 \times 128 \times 128 \times 4\text{ B} + \text{conv}) \approx \mathbf{61\text{ MiB}}$ (constant $O(1)$ across any context length).
  - **10 × Full Attention + QSA Indexer (`full_attention`):** layers `3, 7, 11, ..., 39`
    - GQA: `16` Q heads, `2` KV heads, `head_dim = 256`, `partial_rotary_factor = 0.25` (64 RoPE dims, interleaved M-RoPE `[11, 11, 10]`, $\theta = 10^7$).
    - **QSA Indexer:** `4` Q heads, `1` KV head, `128` dim, `compress_ratio = 4`, **`indexer_budget = 2048` blocks** (caps active attention span to $\le 8192$ tokens even at 256K–1M context).
- **Ultra-Sparse MoE (every layer):** `256` routed experts, `top_k = 8`, `moe_intermediate_size = 512`, `hidden_size = 2048`, plus `1` shared expert (`intermediate = 512`) with sigmoid gate.
  - Routed experts: EXL3 **`2,2,4` (`2.67 bpw`)**, `mcg` codebook, `out_scales=always` (`.trellis`, `.mcg`, `.suh`, `.svh`).
  - Dense projections (`linear_attn`, `self_attn`, QSA indexer, `shared_expert`, PLE projections, `lm_head`): EXL3 **`6 bpw`**.
- **Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`):** 4 parallel residual streams ($4 \times 2048$), mixed before/after attention and MLP via EXL3 **`8 bpw`** low-rank projections.
- **Layer-2 PLE / Engram (`ple_layer_ids = [2]`):** `ngram_size = 3`, `heads_per_ngram = 8`, ~10M-row table split into `128` shards (`40.96 GB` BF16) + Layer-2 `key_proj`/`value_proj` (EXL3 6 bpw) + `conv1d` (BF16).
- **MTP (`mtp.layers.0`):** 1 full-attention + 256-expert MoE head (`2,2,3` routed + `6 bpw` dense) for native speculative decoding.
- **Vision Tower (`model.visual.*`):** 27-block ViT (`hidden_size = 1152`, `intermediate = 4304`, BF16, ~0.85 GiB).

### 2.2 Strict 16 GiB VRAM Budget (Zero GTT Spill)

Because our RX 9070 XT has **15.92 GiB total VRAM** (~15.06 GiB usable with display active), we **offload the BF16 Vision tower (~0.85 GiB) to pinned host RAM by default** and stream it on-demand over PCIe 5.0 x16 (~17 ms) only when an image/video prompt arrives:

| VRAM Allocation | Text-Only Mode | Multimodal Mode (Peak) | Notes |
| :--- | ---: | ---: | :--- |
| Display / Desktop compositor | 0.86 GiB | 0.86 GiB | Measured (`927 MB`); 0 GiB if headless |
| Language + MTP Weights (EXL3) | 12.14 GiB | 12.14 GiB | `12.99 GiB` total GPU weights minus `~0.85 GiB` ViT |
| Vision Tower (`model.visual.*`) | **0.00 GiB** (pinned host) | 0.85 GiB (transient) | Streamed via PCIe 5.0 DMA during image prefill, then released |
| Gated DeltaNet SSM + Conv State | 0.06 GiB | 0.06 GiB | 30 layers × 2 MiB FP32 state |
| Paged KV Cache (INT4, Q4_0) | **1.55 GiB** | **1.10 GiB** | 11 full-attn layers (10 main + 1 MTP): **256K tok = 1.55 GiB** |
| QSA Indexer Key Cache (FP8) | 0.09 GiB | 0.06 GiB | 11 layers × 1 head × 128 dim / 4 compress @ 1 B/elem (256K) |
| Activations, Scratch, HIP Runtime | 0.50 GiB | 0.50 GiB | Static arena; zero dynamic `hipMalloc` during inference |
| **Total Used** | **15.20 GiB** | **15.57 GiB** | **Fits inside 15.92 GiB with zero GTT spillover** |

> **KV Cache Math Verification:**  
> Per token across 11 full-attention layers (10 main + 1 MTP): $2\text{ (K,V)} \times 2\text{ KV heads} \times 256\text{ head\_dim} = 1024\text{ elems/layer}$.  
> With group-32 INT4 quantization (`16 B` packed int4 + `2 B` FP16 scale per 32 elems = `0.5625 B/elem`):  
> $11 \times 1024 \times 0.5625\text{ B} = 6,336\text{ B/tok} \implies 262,144\text{ tokens} = \mathbf{1.547\text{ GiB}}$.

### 2.3 Host RAM Budget (22 GiB Total / ~18 GiB Available)

| Host RAM Allocation | Size | Purpose |
| :--- | ---: | :--- |
| `embed_tokens.weight` (pinned) | 1.02 GiB | Zero-copy CPU lookup + 4 KiB/tok PCIe DMA |
| Vision Tower (`model.visual.*`, pinned) | 0.85 GiB | Instant PCIe 5.0 x16 DMA when images/video arrive |
| **Engram Zipfian LRU Cache** (aligned 4 KiB) | **8.00 GiB** | Caches ~2M hottest n-gram rows (~85–92% hit rate on natural text/code) |
| Safetensors mmap / `io_uring` ring buffers | 0.50 GiB | Direct I/O descriptors + async staging buffers |
| Engine runtime, tokenizer, HTTP server | 0.50 GiB | C++20 runtime + thread pools |
| **Total Host RAM** | **~10.87 GiB** | **Leaves ~7+ GiB free; zero swap thrashing** |

---

## 3. System Architecture Overview

```mermaid
flowchart LR
    subgraph Host["Host CPU (Core Ultra 5 230F, 10C) + 22 GiB RAM + 990 EVO Plus NVMe"]
        TOK["Tokenizer & Scheduler"]
        EMB["embed_tokens (1.02 GiB Pinned)"]
        ENGRAM_CACHE["Engram Zipfian LRU Cache (8 GiB RAM)"]
        IOURING["io_uring O_DIRECT Pool (40.96 GB NVMe, 128 Shards)"]
        VIS_HOST["Vision Tower (0.85 GiB Pinned, On-Demand)"]
        ENGRAM_CACHE -- "Miss (~10%)" --> IOURING
    end

    subgraph GPU["AMD Radeon RX 9070 XT (gfx1201, 16 GiB GDDR6, 640 GB/s, 64 MiB L3)"]
        STAGING["Async DMA Ring (PCIe 5.0 x16)"]
        L01["Layers 0–1 (DeltaNet + MoE)"]
        L2["Layer 2 (PLE Engram Fusion + DeltaNet + MoE)"]
        L3_39["Layers 3–39 (27 DeltaNet + 10 QSA Full-Attn + 37 MoE)"]
        LMHEAD["EXL3 6-bpw lm_head (248K vocab)"]
        MTP["MTP Layer 0 (Speculative Draft & Tree Verify)"]
        KVC["Paged INT4 KV Cache + FP8 QSA Indexer Cache"]
    end

    TOK --> EMB
    TOK -- "Async Prefetch at t=0" --> ENGRAM_CACHE
    EMB -- "4 KiB/tok" --> STAGING
    ENGRAM_CACHE -- "4 KiB/tok (ready before Layer 2)" --> STAGING
    STAGING --> L01 --> L2 --> L3_39 --> LMHEAD --> MTP
    L3_39 <--> KVC
    MTP <--> KVC
```

### Design Principles
1. **Native C++20 + HIP Runtime (`qwen4-hip`):** No PyTorch/Python in the execution loop. Direct HIP stream/event/graph orchestration, static memory arenas, and custom `.hip` kernels compiled with `hipcc --offload-arch=gfx1201 -O3 -ffast-math`.
2. **Decode vs. Prefill Dual-Path Kernels:**
   - **Decode ($M \in [1, 8]$, including MTP verification):** Purely **memory-bandwidth bound** (640 GB/s GDDR6). Uses fused **register-only EXL3 dequant + Hadamard + dot-product GEMV** (Wave32 warp reductions, zero LDS round-trips for weights).
   - **Prefill ($M \ge 16$):** **Compute bound** (195 TFLOPs). Uses **LDS-staged EXL3 tile dequantization → `gfx1201` native `v_wmma_f32_16x16x16_bf16`** (or `hipBLASLt` for dense BF16 Vision blocks).
3. **Zero-Overhead Kernel Dispatch via HIP Graphs:** Captures the entire 40-layer + MTP decode step (for fixed shapes $M=1, 2, 3, 4$) into executable `hipGraphExec_t` instances, reducing ~2,000 launches/token down to **1 graph launch (<50 µs CPU overhead)**.

---

## 4. Custom `gfx1201` (RDNA 4) Kernel Suite

### 4.1 EXL3 (`mcg` Codebook + Trellis + Hadamard) Fused Linear Kernels

Each EXL3 quantized projection stores four tensors:
- `.trellis`: packed 16×16 tile bit-windows (`uint16` streams at $b \in \{2, 3, 4, 6, 8\}$ bits/weight)
- `.mcg`: procedural `mcg` codebook parameters (lookup-free arithmetic decode)
- `.suh`, `.svh`: FP16/BF16 input (`K`) and output (`N`) Hadamard sign/scale vectors (`out_scales=always`)

Mathematically, for input $X \in \mathbb{R}^{M \times K}$:
$$Y = \left( \left( \text{WHT}_{128}(X \odot s_{uh}) \cdot \widehat{W}_{\text{trellis}}^{\top} \right) \text{WHT}_{128}^{\top} \right) \odot s_{vh}$$

**RDNA 4 (`gfx1201`) Optimizations:**
1. **Wave32 Native Mapping:** EXL3's 16×16 trellis tile decoder was designed for 32-thread warps. On `gfx1201`, Wave32 means **zero emulation overhead**—each lane decodes 8 weights per 16×16 tile directly in VGPRs using bitwise shifts and `mcg` multiply-add (`v_mul_lo_u32` / `v_fma_f32`).
2. **Fused Register-Level 128-Point Walsh-Hadamard Transform (WHT):**
   - For decode ($M \le 4$), apply `suh` scaling + 128-point WHT directly in registers/LDS once per input vector (4 lanes × 32 or 128-thread WG using `__shfl_xor` / `ds_swizzle_b32` butterfly stages) and cache the rotated activation vector in **L2 / Infinity Cache** so all 8 active MoE experts reuse the exact same rotated input without recomputing WHT!
   - Output `svh` scaling + inverse 128-point WHT is fused into the GEMV epilogue before writing to global memory.
3. **256-Byte Coalesced Trellis Loads:** RDNA 4's L2/GDDR6 cacheline is **256 bytes** (`rocminfo` verified). Repack `.trellis` tiles at load time (one-time in-VRAM swizzle, zero disk change) so each Wave32 issues contiguous `global_load_dwordx4` (16 B/lane × 32 lanes = 512 B = 2 cachelines) with 100% bus utilization.
4. **Prefill WMMA Path (`gfx1201` Intrinsic):**
   - Dequantize 16×16 trellis tiles into BF16 directly into the **`gfx12` WMMA VGPR fragment layout** (`__bf16[8]` per lane, no redundant halves as in `gfx11`), feeding `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` directly without an LDS round-trip for weights!
   - Double-buffer activation tiles in 64 KiB LDS (bank-conflict-free swizzled layout).

### 4.2 Fused Grouped-Expert MoE Kernel (256 Experts, Top-8, `2,2,4` bpw)

In Qwen4-35B-A3B, each MoE layer routes every token to **8 of 256 experts** (`hidden=2048`, `intermediate=512`), plus **1 shared expert** (`intermediate=512`, 6 bpw).

- **Contiguous Expert Pointer Table:** At model load, pack all 256 experts' `.trellis`, `.suh`, `.svh` into contiguous per-layer slab arrays indexed by `expert_id` (`expert_stride`), eliminating pointer-chasing and enabling single-kernel dispatch.
- **Fused Decode MoE (`M ≤ 8`, 2-Kernel Pipeline):**
  1. **Kernel 1 (`moe_gate_up_silu_exl3`):**
     - Shared-memory router (`2048 → 256` BF16) + Top-8 softmax + shared-expert sigmoid gate + **shared input 128-pt WHT** (computed once!).
     - Launches 9 expert groups (8 routed at `2 bpw` + 1 shared at `6 bpw`) in a **single persistent grid** across all 64 CUs.
     - Fuses `gate_proj` (2 bpw) and `up_proj` (2 bpw) into one pass over the rotated input, applies `SiLU(gate) * up` + `down_proj` input `suh`/WHT in registers, and writes the $9 \times 512$ intermediate buffer to L2/Infinity Cache (~18 KiB total — **100% L2 hit**!).
  2. **Kernel 2 (`moe_down_reduce_exl3`):**
     - Reads the L2-resident intermediate buffer, runs `down_proj` (`4 bpw` routed + `6 bpw` shared), multiplies by router weights, applies `svh`/inverse-WHT, and reduces all 9 expert outputs directly into the Hyper-Connection residual stream.

**Grouped MoE prefill.** On gfx1201 the engine sends prompt segments of at least 21 tokens through WMMA in chunks of up to 512 rows. A final segment shorter than 21 tokens uses the decode kernels. Chunks stop at prefix snapshot boundaries.

The router counts assignments per expert. A GPU prefix sum gives each expert a contiguous range for its assigned rows. For batches of 256 tokens or more, each wave decodes a weight fragment once and multiplies it by two 16-row activation fragments. Smaller batches use one 16-row fragment to reduce padding. The host bounds the grid by the number of assignments and experts, so it can launch the grouped projections without reading the tile count back from the GPU.

### 4.3 Gated DeltaNet (Linear Attention, 30 Layers)

- **Decode (`M = 1..4`):**
  - Fused `in_proj_qkv` (6 bpw) + `in_proj_z` (6 bpw) + `in_proj_a`/`in_proj_b` (BF16) + causal `conv1d` (width 4, updating ring buffer in-place).
  - **Fused Delta-Rule State Update Kernel:** Each of the 32 value heads (`128 × 128` FP32 state = 64 KiB) is mapped to **2 CUs (or 1 WGP)** with each Wave32 owning 4 rows of the `128 × 128` state matrix. Reads state once from GDDR6 (or Infinity Cache across MTP steps!), performs $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$ and $o_t = S_t q_t$ in FP32 registers, applies RMSNorm + SiLU gate (`z`), and writes $S_t$ back in a **single pass** (~4 MB read+write/layer → ~6 µs/layer at 640 GB/s).
- **Prefill (`M ≥ 64`):**
  - **Chunkwise Parallel DeltaNet (`chunk_size = 64`):** Uses WY-representation / intra-chunk parallel matrix multiplies on `gfx1201` WMMA (`v_wmma_f32_16x16x16_bf16`) and inter-chunk recurrent state propagation in FP32, achieving >10× speedup over sequential recurrence.

### 4.4 Qwen Sparse Attention (QSA) + Paged INT4 KV Cache (10 Main + 1 MTP Layers)

- **Paged Memory Layout:** Block size = **16 tokens** (4 compressed QSA indexer groups of 4 tokens).
  - K and V quantized to **group-32 INT4** (`16 B` packed + `2 B` FP16 scale) on-the-fly right after `k_norm` + interleaved M-RoPE (`partial_rotary_factor = 0.25`, only first 64 dims rotated!).
  - **Compressed Indexer Key Cache:** Stored in **FP8 (E4M3)** (`1 head × 128 dim`, 1 vector per 4 tokens).
- **Two-Stage QSA Decode Kernel (for context > 8192 tokens):**
  1. **Stage 1 — QSA Indexer Top-K (`indexer_budget = 2048` blocks):**
     - Computes `index_qk_proj` (6 bpw), `q_layernorm`/`k_layernorm`, then scans the tiny FP8 compressed K-cache (`4 Q heads × 1 KV head × 128 dim`). Even at 256K context (64K compressed entries = 8 MB/layer), scanning takes **<15 µs** on RX 9070 XT!
     - Selects top-2048 compressed blocks (`≤ 8192` tokens) using warp-level bitonic/radix top-k in LDS.
  2. **Stage 2 — Sparse FlashDecoding on INT4 KV Cache:**
     - Attends **only** to the selected `≤ 8192` tokens (plus local sliding window / sink tokens).
     - Splits selected blocks across 64 CUs (Split-K FlashDecoding), dequantizes INT4 K/V tiles directly in registers (`v_bfe_i32` + FP16 scale), accumulates online softmax in FP32, and reduces across splits.
     - **Result:** Attention latency at **256K context** is capped at the same cost as **8K context** (~45 µs/layer)!

### 4.5 Hyper-Connections (`hc_count = 4`) & `lm_head` Optimization

- **Fused Hyper-Connection Mixing:** Every attention and MLP sublayer mixes 4 residual streams ($4 \times 2048$, 16 KiB BF16 — stays resident in L1/L2). Fuse `hc_norm` + `input_mix_weight_down` (8 bpw) + `input_mix_weight_up` (8 bpw) + `block_inject_weight` directly into the pre-norm and post-add kernels to avoid extra global memory round-trips.
- **`lm_head` Bottleneck Mitigation (`248,320 × 2048` at 6 bpw = 381 MB):**
  - `lm_head` accounts for **~32% of total decode memory traffic**!
  - Dedicate all 64 CUs with **Split-K / multi-row Wave32 GEMV** (`N`-tiled across 248,320 vocab rows, 4–8 rows per wave) to saturate >85% of the 640 GB/s GDDR6 bus (~0.70 ms for `lm_head`).
  - **Fused Top-K / Greedy Sampling Epilogue:** Compute per-workgroup top-64 logits in LDS and write only candidate logits (not the full 248K FP32 array) when full logprobs are not requested.

---

## 5. Solving the 40.96 GB Engram (PLE) vs. 22 GiB RAM Constraint

The Layer-2 Engram n-gram table (`128` shards, `40.96 GB` BF16) is **larger than our entire 22 GiB host RAM**. Treating it as naive `mmap` without management causes OS page-cache thrashing and severe latency spikes.

### 5.1 Three-Tier Engram Subsystem

1. **Shard Packing (One-Time Offline/First-Load Indexing):**
   - Map all 128 safetensors shard offsets into a direct `(shard_id, byte_offset)` lookup table; optionally consolidate into a single 4 KiB-aligned binary file (`engram.bin`) for clean `O_DIRECT` alignment (1 row = `2048 × 2 B = 4,096 B` = **exact 1 NVMe 4K page!**).
2. **Tier 1 — 8 GiB Zipfian Pin/LRU Cache in Host RAM:**
   - Stores **2,097,152 hot 4 KiB rows** in a lock-free segmented hash table (S3-FIFO / Clock-Pro eviction, resistant to one-time long-prompt scans).
   - Because natural language and code n-grams follow a steep Zipfian distribution, 2M rows capture **~85–92% of all lookups** in L3/DRAM (~100 ns latency).
3. **Tier 2 — Asynchronous `io_uring` (`O_DIRECT`, `IORING_SETUP_SQPOLL`) on Samsung 990 EVO Plus:**
   - On cache misses (~1–3 rows/token out of ~16 head lookups), submit all missing 4 KiB reads in a **single `io_uring` batch** to the NVMe queue.
   - Samsung 990 EVO Plus serves 1–16 parallel 4 KiB random reads in **~80–150 µs** (~10× faster than synchronous `pread` or page faults).
4. **Execution Overlap (Zero Exposed Latency!):**
   - At the start of decode step $t$, the token ID is already known on the host (or read back via a 4-byte GPU→CPU pinned flag).
   - **While the GPU executes `embed_tokens` + Layer 0 + Layer 1 (~250–350 µs on RX 9070 XT)**, the CPU Engram worker concurrently hashes the n-grams, gathers from the 8 GiB LRU + `io_uring` NVMe, sums/concatenates with AVX2 (`_mm256_add_ps`), and DMAs the resulting **4 KiB BF16 vector** over **PCIe 5.0 x16 (<1 µs)** into a GPU ring buffer.
   - By the time Layer 2 begins, the Engram vector is already in GPU L2/VRAM!
   - **For Prefill ($M$ prompt tokens):** All prompt n-grams are known upfront! The CPU prefetches all unique n-gram rows in parallel with `io_uring` (depth 256, deduplicating repeated n-grams in the prompt) while the GPU runs Vision/Layers 0–1.

---

## 6. Native MTP Speculative Decoding

Qwen4-35B-A3B includes a quantized **MTP head (`mtp.layers.0`)** trained specifically for multi-token prediction. On a 256-expert MoE model, MTP is a **force multiplier** on RX 9070 XT:

- **Why MTP Wins Big Here:**
  - At batch size 1, decode is **100% GDDR6 bandwidth-bound** (arithmetic intensity $\approx 2$ FLOPs/byte vs. RX 9070 XT's ridge point of ~305 FLOPs/byte!).
  - Verifying $K = 3$ or $4$ speculative tokens simultaneously (base token + 2–3 MTP drafts) reads the **same** dense weights (`~480 MB`) and `lm_head` (`381 MB`) **once**, and only slightly increases active MoE experts (e.g., 14–20 unique experts out of 256 instead of 8, due to expert overlap across adjacent tokens!).
  - **Net result:** Verifying 3 tokens costs only ~1.25× the latency of 1 token, yielding **1.8×–2.4× higher effective tokens/sec** (assuming ~70–80% MTP acceptance rate on code/chat/tools) with **exact lossless sampling equivalence** (standard rejection sampling).
- **Engram + MTP Synergy:** For speculative verification of $K$ draft tokens, the CPU prefetches the $K$ candidate n-gram lookups in one `io_uring` batch during Layers 0–1.

### Draft selection and partial commits

The default policy uses the neural head for one to three drafts. An exact match of at least eight recent tokens can supply a full three-token continuation from history. Models without an MTP head retain the shorter suffix and learned trigram paths. All candidates still pass through the main model's verifier.

The verification batch contains the previously emitted token followed by up to three drafts. If the verifier rejects a draft, the engine keeps the first row plus the accepted drafts. Each DeltaNet layer saves the FP32 key, delta and decay for all rows except the last, which can only be kept when the whole batch is accepted. A GPU kernel applies those updates to the pre-verification state in the original order, in parallel across layers and heads. A second kernel repairs the convolution and QSA histories. Only the first raw convolution input can fall out of a three-sample history in a four-row batch, so that input is saved separately.

The KV cache is append-only at this point. The next step overwrites rejected positions before reading them. The engine also restricts the sampling penalty mask, last hidden row and MTP synchronization to committed rows. The correction becomes the pending token for the next iteration. Setting `QWEN4_MTP_CASE1_RECOVERY=0` disables the update log and replays the verified prefix after a full rollback.

---

## 7. Roofline Performance Model (RX 9070 XT, 640 GB/s)

### Active Memory Traffic per Single-Token Decode Step ($M = 1$)
| Component | Active Params / Token | Bitrate | Bytes Read / Token |
| :--- | ---: | :---: | ---: |
| 40 × MoE Routed Experts (top-8 of 256) | 1,006.6 M | 2.67 bpw | **336 MB** |
| 40 × Dense (`linear_attn`/`self_attn`, shared expert, HC, PLE) | ~620 M | 6–8 bpw | **~480 MB** |
| `lm_head` (`248,320 × 2048`) | 508.6 M | 6 bpw | **381 MB** |
| 30 × DeltaNet FP32 State (read + write) | 15.7 M × 2 | 32-bit | **126 MB** |
| 10 × QSA Sparse KV Cache (at 8K active budget, INT4) | ~40 M | 4.5 bpw | **~23 MB** |
| **Total Memory Traffic ($M=1$)** | — | — | **~1.35 GB / token** |

### Projected Throughput Targets
- **Effective GDDR6 Bandwidth Target:** ~80% of 640 GB/s = **~512 GB/s** (boosted by 64 MiB Infinity Cache hits on DeltaNet states, routers, and activations).
- **Single-Token Decode (No MTP):**
  - Bandwidth floor: $1.35\text{ GB} / 512\text{ GB/s} = \mathbf{2.64\text{ ms/tok}}$ (**~379 tok/s** ideal).
  - Realistic target (including EXL3 dequant ALU, WHT, sync, HIP graph): **3.8–4.8 ms/tok → ~210–260 tok/s**.
- **With MTP Speculative Decoding ($K = 3$ drafts, ~75% acceptance, ~2.4 avg tokens/step):**
  - Step time (~1.3× base): **~5.0–6.2 ms/step → ~380–480 tok/s** effective!
- **Prefill (WMMA `gfx1201`, 4K–32K prompt):**
  - Compute-bound on `v_wmma_f32_16x16x16_bf16` + grouped MoE + chunkwise DeltaNet: **~2,500–4,500 tok/s** (depending on prompt length & QSA sparsity).

---

## 8. Implementation Roadmap & Repository Layout

Recommended directory layout inside `/home/bobmaster/project/llm-inference/`:

```text
llm-inference/
├── CMakeLists.txt                # HIP C++20 build (--offload-arch=gfx1201)
├── DESIGN.md                     # This architecture & optimization specification
├── src/
│   ├── core/                     # Static VRAM/pinned arenas, HIP streams, HIP Graph manager
│   ├── loader/                   # Safetensors zero-copy loader, EXL3 256B tile repacker, Engram indexer
│   ├── kernels/
│   │   ├── exl3_gemv.hip         # Wave32 mcg trellis dequant + fused WHT + GEMV (2/3/4/6/8 bpw)
│   │   ├── exl3_wmma.hip         # gfx1201 v_wmma_f32_16x16x16_bf16 prefill GEMM
│   │   ├── moe_grouped.hip       # Persistent decode MoE + radix-grouped prefill MoE
│   │   ├── deltanet.hip          # Gated DeltaNet FP32 recurrent decode + chunkwise prefill
│   │   ├── qsa_attention.hip     # QSA FP8 indexer top-k + INT4 paged FlashDecoding
│   │   ├── hyper_conn.hip        # hc_count=4 fused stream mixing + RMSNorm + M-RoPE
│   │   └── sampling.hip          # Fused lm_head top-k / nucleus / MTP rejection sampling
│   ├── engram/                   # 8 GiB S3-FIFO LRU cache + io_uring O_DIRECT NVMe + AVX2 gather
│   ├── model/                    # Qwen4MoeForConditionalGeneration graph, MTP controller, on-demand ViT
│   └── server/                   # OpenAI-compatible HTTP/SSE server + CLI benchmark harness
└── tests/
    ├── test_exl3_parity.cpp      # Bit-exact verification against EXL3 reference dequant (<1e-3 BF16)
    ├── test_deltanet_qsa.cpp     # Recurrent vs chunkwise parity + QSA indexer accuracy
    └── bench_gfx1201.cpp         # Microbenchmarks for GDDR6 BW%, WMMA TFLOPs, io_uring latency
```

### Phased Build & Verification Plan
1. **Phase 1 — Foundation & EXL3 `gfx1201` Kernels:** Safetensors loader + `exl3_gemv.hip` (`mcg` 2/3/4/6/8 bpw + 128-pt WHT) + unit tests verifying exact numerical parity against reference EXL3 dequantization and ≥80% GDDR6 bandwidth (>510 GB/s) on RX 9070 XT.
2. **Phase 2 — Core Qwen4 Operators:** Gated DeltaNet (`deltanet.hip`), Hyper-Connections (`hyper_conn.hip`), QSA Indexer + Paged INT4 KV Cache (`qsa_attention.hip`), and Fused MoE (`moe_grouped.hip`).
3. **Phase 3 — Tiered Engram (`io_uring` + 8 GiB LRU) & End-to-End Text Decode:** Wire all 40 layers + `embed_tokens` + `lm_head`, validate token-for-token greedy parity on short & long prompts, and capture decode HIP Graphs.
4. **Phase 4 — `gfx1201` WMMA Prefill, MTP Speculation, & On-Demand Vision:** Add `exl3_wmma.hip` + chunkwise DeltaNet for fast prefill, enable `mtp.layers.0` speculative verification, add pinned-RAM Vision streaming, and expose OpenAI-compatible serving API.
