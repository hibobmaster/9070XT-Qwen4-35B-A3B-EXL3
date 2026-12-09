#!/usr/bin/env python3
"""Extract ONLY the 31 updated 2026/12/07 mtp.* BF16 tensors from Qwen/Qwen4-35B-A3B via HTTP Range requests."""

import argparse
import json
import os
import struct
import time
import urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_REV = "e45bb952"
SHARDS = [
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
]

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I32": torch.int32,
    "I16": torch.int16,
}


def fetch_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    expected = end - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != expected:
                raise RuntimeError(f"Short/wrong range read: got {len(data)} bytes, expected {expected}")
            return data
        except Exception as e:
            if attempt + 1 == retries:
                raise
            wait = 2.0 * (attempt + 1)
            print(f"  [retry {attempt+1}/{retries}] {start}-{end} failed: {e}; sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def fetch_header(url: str):
    probe = fetch_range(url, 0, 65535)
    hdr_len = struct.unpack("<Q", probe[:8])[0]
    if 8 + hdr_len <= len(probe):
        raw = probe[8 : 8 + hdr_len]
    else:
        full = fetch_range(url, 0, 8 + hdr_len - 1)
        raw = full[8 : 8 + hdr_len]
    return hdr_len, json.loads(raw)


def validate_output(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with safe_open(path, framework="pt") as f:
            keys = list(f.keys())
            if len(keys) != 31:
                print(f"[validate] expected 31 keys, found {len(keys)}")
                return False
            total_bytes = 0
            for k in keys:
                t = f.get_tensor(k)
                if t.dtype != torch.bfloat16:
                    print(f"[validate] {k} dtype={t.dtype}, expected bfloat16")
                    return False
                if not torch.isfinite(t.float()).all():
                    print(f"[validate] {k} has NaN/Inf")
                    return False
                total_bytes += t.numel() * t.element_size()
            print(f"[validate] {path} valid: {len(keys)} BF16 tensors, {total_bytes / (1024**2):.2f} MiB")
            return True
    except Exception as e:
        print(f"[validate] error reading {path}: {e}")
        return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract the 31 updated 2026/12/07 mtp.* BF16 tensors via HTTP Range requests."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="mtp_1207_bf16.safetensors",
        help="Destination BF16 safetensors path (default: %(default)s).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help="Hugging Face model repository ID (default: %(default)s).",
    )
    parser.add_argument(
        "--rev",
        default=DEFAULT_REV,
        help="Model revision / commit hash containing the 2026/12/07 MTP update (default: %(default)s).",
    )
    parser.add_argument(
        "--compare-old-shard",
        default=None,
        help="Optional local safetensors shard containing pre-12/07 mtp.fc_embedding.weight to assert diff > 0.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = args.output
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if validate_output(out_path):
        print(f"Existing {out_path} already valid; skipping download.")
    else:
        tensors = {}
        chunk_bytes = 64 * 1024 * 1024  # 64 MiB chunks
        for sh in SHARDS:
            url = f"https://huggingface.co/{args.repo}/resolve/{args.rev}/{sh}"
            print(f"Fetching header: {sh} @ {args.rev} ...", flush=True)
            hdr_len, hdr = fetch_header(url)
            data_base = 8 + hdr_len
            mtp_keys = sorted(k for k in hdr if k != "__metadata__" and k.startswith("mtp."))
            print(f"  Found {len(mtp_keys)} mtp.* tensors in {sh}", flush=True)
            for k in mtp_keys:
                meta = hdr[k]
                off0, off1 = meta["data_offsets"]
                nbytes = off1 - off0
                abs_start = data_base + off0
                abs_end = data_base + off1 - 1
                buf = bytearray()
                cur = abs_start
                while cur <= abs_end:
                    c_end = min(cur + chunk_bytes - 1, abs_end)
                    buf.extend(fetch_range(url, cur, c_end))
                    cur = c_end + 1
                if len(buf) != nbytes:
                    raise RuntimeError(f"{k}: got {len(buf)} bytes, expected {nbytes}")
                dt = DTYPE_MAP[meta["dtype"]]
                t = torch.frombuffer(buf, dtype=dt).reshape(meta["shape"]).clone()
                if t.dtype != torch.bfloat16:
                    t = t.to(torch.bfloat16)
                if not torch.isfinite(t.float()).all():
                    raise RuntimeError(f"Tensor {k} contains NaN/Inf!")
                tensors[k] = t
                print(f"  [OK] {k}: {meta['dtype']} {meta['shape']} ({nbytes / (1024**2):.2f} MiB)", flush=True)

        assert len(tensors) == 31, f"Expected 31 tensors, got {len(tensors)}"
        tmp_path = out_path + ".tmp"
        save_file(tensors, tmp_path)
        os.replace(tmp_path, out_path)
        assert validate_output(out_path)

    if args.compare_old_shard:
        with safe_open(out_path, framework="pt") as f_new, safe_open(args.compare_old_shard, framework="pt") as f_old:
            w_new = f_new.get_tensor("mtp.fc_embedding.weight").float()
            w_old = f_old.get_tensor("mtp.fc_embedding.weight").float()
            diff = (w_new - w_old).abs().max().item()
            l2_diff = (w_new - w_old).norm().item()
            print(f"Diff vs {args.compare_old_shard} mtp.fc_embedding.weight: max_abs={diff:.6f}, l2={l2_diff:.6f}")
            assert diff > 0.0, "ERROR: 12/07 weights match compared pre-12/07 weights!"


if __name__ == "__main__":
    main()
