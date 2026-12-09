# 2026/12/07 Qwen4 MTP Extraction & EXL3 Quantization Scripts

Tools for extracting the updated `2026/12/07` Multi-Token Prediction (`mtp.*`) module from `Qwen/Qwen4-35B-A3B` (`e45bb952`), quantizing it directly to EXL3 (`mcg` trellis codebook) on AMD ROCm GPUs, and replacing legacy `mtp.*` weights inside an existing EXL3 checkpoint without re-downloading or re-quantizing the full model.

## Files

- `exl3_quant_hip.hip` — HIP Viterbi trellis quantizer, trellis packer, and C++ host reconstruction verifier (`#include "kernels/exl3_codebook.cuh"`).
- `exl3_quant_core.py` — PyTorch/ctypes GPU EXL3 `mcg` quantizer (`QuantScratch`, `wht_128_left/right`, `g_scale_search`, `quantize_linear_exl3_mcg`).
- `test_quant_parity.py` — Bit-exact parity test across `bpw in [2, 3, 4, 6, 8]` (HIP tile round-trip, C++ host decode, relative L2, forward cosine similarity).
- `extract_mtp_1207.py` — HTTP Range-request extractor downloading only the 31 `mtp.*` BF16 tensors (`~1.60 GiB`) from shards 31–33.
- `quantize_mtp_exl3.py` — Quantizes the 31 BF16 tensors into 3,137-tensor EXL3 `mcg` shards (8 bpw HC mixers, 6 bpw attention/shared expert, configurable gate/up/down expert bpw such as `334` -> `~380 MiB`).
- `strip_old_mtp.py` — Atomically removes legacy `mtp.*` tensors from existing shards (streaming copy + `fsync` + `os.replace`) and updates `model.safetensors.index.json`.

## Prerequisites

- ROCm `hipcc` (default build targets `--offload-arch=gfx1201`; adjust for other AMD GPUs)
- Python 3 with ROCm PyTorch and `safetensors` (only Python stdlib is required for `strip_old_mtp.py`)

## Workflow

Run all commands from the repository root (`/path/to/llm-inference`):

### 1. Build the HIP quantizer shared library

```bash
hipcc -O3 -shared -fPIC --offload-arch=gfx1201 -Isrc \
  scripts/mtp_exl3/exl3_quant_hip.hip \
  -o scripts/mtp_exl3/libexl3_quant_hip.so
```

(Optionally set `EXL3_QUANT_HIP_LIB=/path/to/libexl3_quant_hip.so` to load the library from a custom location.)

### 2. Verify bit-exact EXL3 parity

```bash
python3 scripts/mtp_exl3/test_quant_parity.py
```

### 3. Extract the 2026/12/07 `mtp.*` BF16 tensors

```bash
python3 scripts/mtp_exl3/extract_mtp_1207.py \
  --output /tmp/mtp_1207_bf16.safetensors
```

Pass `--compare-old-shard /path/to/old-mtp-shard.safetensors` to confirm `mtp.fc_embedding.weight` differs from a pre-12/07 checkpoint.

### 4. Quantize to EXL3 (`3/3/4` expert bpw)

```bash
python3 scripts/mtp_exl3/quantize_mtp_exl3.py \
  --input /tmp/mtp_1207_bf16.safetensors \
  --output-dir /tmp \
  --variants 334 \
  --ref-index /path/to/model/model.safetensors.index.json
```

Pass `--variants 223,334` to emit both `2/2/3` and `3/3/4` shards.

### 5. Install the quantized MTP shard and strip legacy `mtp.*` tensors

Copy the quantized shard into the target EXL3 checkpoint directory as `00000-mtp-1207-exl3.safetensors`, then strip legacy `mtp.*` tensors from old shards and update `model.safetensors.index.json`:

```bash
cp /tmp/mtp_1207_exl3_334.safetensors /path/to/model/00000-mtp-1207-exl3.safetensors
python3 scripts/mtp_exl3/strip_old_mtp.py /path/to/model
```
