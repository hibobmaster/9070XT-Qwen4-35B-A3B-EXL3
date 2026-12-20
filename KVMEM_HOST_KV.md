# KVMem-style host KV tier (`--kvmem`)

Borrows the core KVMem idea — keep the **full native KV history in host RAM**,
keep only what a step actually reads on the GPU — and applies it to Qwen4-HIP's
sparse attention:

- Qwen4's 10 full-attention layers use QSA: per token the indexer selects the
  top-512 compressed blocks (4 tokens each = 2048 tokens, ≤128 of the 16-token
  KV pages). Everything else is never touched during that step.
- So the INT4 KV page arrays do not need to live in VRAM at all. `--kvmem`
  allocates them in **pinned host memory** (`hipHostMalloc`, device-accessible
  zero-copy on HIP) and the sparse attention reads the selected blocks over
  PCIe directly. The GPU still keeps the stuff it scans in full every step:
  QSA indexer caches, DeltaNet/PLE recurrent states, the page table, scratch.

This is the zero-copy cut of the idea (no explicit VRAM block pool / staged
working set yet) — it needs only a handful of allocation changes.

## Changes

- `Qwen4ModelConfig::kvmem_host_kv` (`src/model/qwen4_model.hpp`)
- `Qwen4DecodeEngine::allocate_runtime_buffers()` (`src/model/qwen4_model.cpp`):
  `d_k_pages_` / `d_v_pages_` (10 full-attention layers) and
  `d_mtp_k_pages_` / `d_mtp_v_pages_` (MTP layer) are allocated via
  `hipHostMalloc` when enabled; tracked in `owned_host_ptrs_` and freed with
  `hipHostFree` in `free_all()`. Indexer caches stay in VRAM.
- `qwen4_server --kvmem` (or env `QWEN4_KVMEM=1`).

## Measured (RX 9070 XT 16 GB, 2.5 bpw 16GB checkpoint, 320K ctx, `--no-vision`)

| | baseline | `--kvmem` | delta |
| --- | ---: | ---: | ---: |
| free VRAM after load | 1.58 GiB | **3.51 GiB** | **+1.93 GiB** |
| M=1 decode (`--benchmark`) | 6.44 ms/tok (155.3 tok/s) | 6.82 ms/tok (146.7 tok/s) | +5.9% time |
| MTP draft | 0.32 ms | 0.36 ms | +12% |
| M=4 verify | 0.79 ms | 0.83 ms | +5% |
| effective @80% accept | 1677.7 tok/s | 1557.0 tok/s | −7.2% |
| `--eval` live decode (5 tasks) | 350.1 tok/s | 363.0 tok/s | flat (short ctx) |
| greedy 60-token output | identical | identical | bit-exact ✓ |

Host RAM price: **1980 MiB pinned** at 320K (scales linearly, ~6.3 GiB at 1M).

With +1.93 GiB of VRAM freed, the **3.0 bpw checkpoint (13.90 GiB weights,
+1.87 GiB vs 2.5 bpw) now fits at full 320K context** on the 16 GB card.

Measured on the 3.0 bpw checkpoint (`--ctx 327680 --kvmem --kv-int8`,
`--no-vision`): free VRAM after load 1.64 GiB, pinned host KV 3960 MiB,
`--eval --effort high` 5 tasks / 604 tok = **333.2 tok/s** decode, spec
accept 78.8%, all answers correct; 2045-token prompt prefill TTFT 673 ms.

## Limits / not done yet

- Zero-copy reads inside the attention kernel (PCIe), not an explicit
  VRAM block pool with spill/recall staging. No sink/recent pinning, no
  generation ring — everything is reachable in host RAM by construction.
- Pinned host KV is big: ~2 GiB @ 320K, ~6.3 GiB @ 1M. No SSD tier.
- `--continuous-batch` with `--kvmem` untested.

## INT8 KV option (`--kv-int8`)

The QSA KV groups are 32-element groups; `--kv-int8` (or `QWEN4_KV_INT8=1`)
switches the group storage type at runtime:

| | Int4Group32 (default) | Int8Group32 (`--kv-int8`) |
| --- | --- | --- |
| bytes / 32 elems | 18 B (`u16 scale` + 16 nibbles, bias +8) | 36 B (`u16 scale` + `u16 pad` + 32× int8) |
| bytes / 256-dim head | 144 B | 288 B (16 B aligned) |
| quant | `scale = max_abs/7`, `[-7..7]+8` | `scale = max_abs/127`, `[-127..127]` |
| dequant | fp16 mantissa trick | `unpack_i8` (fp16 mantissa trick), scaled |

Implementation: the 6 KV-touching kernels are templated on the group type
(`kv_cache_append`, `prep_qkv_append_fused`, `gqa8` sparse decode, generic
sparse split, `wmma` prefill, `gqa8` prefill); the C++ wrappers take `void*`
KV page pointers + `bool kv_i8` and dispatch `Int4Group32` / `Int8Group32`.
The indexer caches stay `Int8Vec128` (already FP8-ish) and are untouched.

Cost (9070 XT 16 GB, 2.5 bpw, 320K ctx, `--no-vision`):

| | int4 | int4 `--kvmem` | int8 `--kvmem` |
| --- | ---: | ---: | ---: |
| M=1 decode (`--benchmark`) | 6.44 ms (155.3 tok/s) | 6.82 ms (146.7) | 7.19 ms (139.1) |
| effective @80% accept | 1677.7 tok/s | 1557.0 tok/s | 1416.0 tok/s |
| `--eval` live decode (5 tasks) | 350.1 tok/s | 363.0 tok/s | 363.8 tok/s |
| host KV (pinned) | — | 1980 MiB | 3960 MiB |
| free VRAM after load | 1.58 GiB | 3.51 GiB | 3.51 GiB |

## Prefill throughput with host KV (measured)

Cold prefill on the 3.0 bpw checkpoint (`--no-vision`, one request, graph
warm, `prefill_tok_s` = prefilled tokens / prefill-only ms):

| KV placement | 5.5k-token prompt | 23.6k-token prompt |
| --- | ---: | ---: |
| VRAM int4 KV (`--ctx 65536`) | 4470 tok/s | 4322 tok/s |
| VRAM int8 KV (`--ctx 65536 --kv-int8`) | 4506 tok/s | 4357 tok/s |
| host int4 KV (`--ctx 1048576 --kvmem`) | 2231 tok/s | 1809 tok/s |
| host int8 KV (`--ctx 1048576 --kvmem --kv-int8`) | 1741 tok/s | 1364 tok/s |

So the prefill slowdown at large context comes from QSA sparse attention
reading past KV (up to 512 selected 4-token blocks per query token) from
pinned host RAM over PCIe: VRAM KV is ~2.4-3.2x faster. `--kv-int8` adds
another ~25% prefill / ~8% decode cost over int4 on the host tier (it doubles
KV bytes over PCIe), while on the VRAM tier int8 and int4 prefill are equal.
Practical options: keep context small enough for VRAM KV when prefill speed
matters, or run `--kvmem` (int4 host KV) if the extra KV precision is not
required. A VRAM hot-page cache for the host tier is the next step for
long-context prefill.

`--eval` 5/5 correct with int8 KV; default int4 path unchanged (regression
check 6.46 ms). INT8 doubles KV bytes: without `--kvmem` it fits only to
~170K ctx in 16 GB VRAM — use `--kvmem` for 320K/1M.
