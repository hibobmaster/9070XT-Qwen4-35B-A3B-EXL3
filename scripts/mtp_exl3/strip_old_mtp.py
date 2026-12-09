#!/usr/bin/env python3
"""Atomically strip legacy mtp.* tensors from checkpoint shards and update model.safetensors.index.json."""

import argparse
import json
import os
import struct

DEFAULT_NEW_MTP_SHARD = "00000-mtp-1207-exl3.safetensors"
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB


def read_safetensors_header(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return hdr_len, hdr


def strip_shard(shard_path: str) -> tuple[int, int, int]:
    """Strip mtp.* tensors from shard_path atomically. Returns (removed_count, bytes_before, bytes_after)."""
    bytes_before = os.path.getsize(shard_path)
    hdr_len, hdr = read_safetensors_header(shard_path)
    orig_data_base = 8 + hdr_len

    mtp_keys = [k for k in hdr if k != "__metadata__" and k.startswith("mtp.")]
    if not mtp_keys:
        print(f"  [SKIP] {os.path.basename(shard_path)}: already has 0 mtp.* tensors", flush=True)
        return 0, bytes_before, bytes_before

    kept_items = [
        (k, hdr[k])
        for k in hdr
        if k != "__metadata__" and not k.startswith("mtp.")
    ]
    kept_items.sort(key=lambda kv: kv[1]["data_offsets"][0])

    new_hdr = {}
    if "__metadata__" in hdr:
        new_hdr["__metadata__"] = hdr["__metadata__"]

    spans = []  # contiguous (orig_abs_start, orig_abs_end)
    cur_off = 0
    for k, meta in kept_items:
        o0, o1 = meta["data_offsets"]
        nbytes = o1 - o0
        abs0 = orig_data_base + o0
        abs1 = orig_data_base + o1
        if spans and spans[-1][1] == abs0:
            spans[-1][1] = abs1
        else:
            spans.append([abs0, abs1])
        new_hdr[k] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [cur_off, cur_off + nbytes],
        }
        cur_off += nbytes

    assert sum(b - a for a, b in spans) == cur_off

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = shard_path + ".tmp"
    try:
        with open(shard_path, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            for a, b in spans:
                fin.seek(a)
                rem = b - a
                while rem > 0:
                    buf = fin.read(min(CHUNK_SIZE, rem))
                    if not buf:
                        raise RuntimeError(f"Unexpected EOF reading {shard_path} at {fin.tell()}")
                    fout.write(buf)
                    rem -= len(buf)
            fout.flush()
            os.fsync(fout.fileno())

        expected_size = 8 + len(hdr_bytes) + cur_off
        actual_size = os.path.getsize(tmp_path)
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch on {tmp_path}: {actual_size} != {expected_size}")

        _, chk_hdr = read_safetensors_header(tmp_path)
        chk_mtp = [k for k in chk_hdr if k != "__metadata__" and k.startswith("mtp.")]
        chk_kept = [k for k in chk_hdr if k != "__metadata__"]
        assert len(chk_mtp) == 0, f"tmp shard still has {len(chk_mtp)} mtp keys"
        assert len(chk_kept) == len(kept_items), "kept tensor count mismatch"

        os.replace(tmp_path, shard_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    bytes_after = os.path.getsize(shard_path)
    print(
        f"  [STRIPPED] {os.path.basename(shard_path)}: removed {len(mtp_keys)} mtp.* tensors | "
        f"{bytes_before / (1024**2):.2f} MiB -> {bytes_after / (1024**2):.2f} MiB "
        f"(saved {(bytes_before - bytes_after) / (1024**2):.2f} MiB)",
        flush=True,
    )
    return len(mtp_keys), bytes_before, bytes_after


def detect_strip_shards(model_dir: str, new_mtp_shard: str) -> list[str]:
    detected = []
    for fname in sorted(os.listdir(model_dir)):
        if not fname.endswith(".safetensors") or fname == new_mtp_shard:
            continue
        _, hdr = read_safetensors_header(os.path.join(model_dir, fname))
        if any(k != "__metadata__" and k.startswith("mtp.") for k in hdr):
            detected.append(fname)
    return detected


def process_model_dir(
    model_dir: str,
    new_mtp_shard: str,
    strip_shards: list[str] | None,
    expected_mtp_keys: int,
    expected_total_tensors: int | None,
) -> int:
    print(f"=== Processing {model_dir} ===", flush=True)
    new_mtp_path = os.path.join(model_dir, new_mtp_shard)
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    assert os.path.isfile(new_mtp_path), f"Missing {new_mtp_path}"
    assert os.path.isfile(index_path), f"Missing {index_path}"

    # Pre-check: replacement MTP shard must cover every mtp.* key in weight_map
    with open(index_path, "r", encoding="utf-8") as f:
        index_data = json.load(f)
    wm = index_data["weight_map"]
    index_mtp_keys = {k for k in wm if k.startswith("mtp.")}

    _, new_hdr = read_safetensors_header(new_mtp_path)
    new_mtp_keys = {k for k in new_hdr if k != "__metadata__"}
    if expected_mtp_keys > 0:
        assert len(index_mtp_keys) == expected_mtp_keys, (
            f"Expected {expected_mtp_keys} index mtp keys, got {len(index_mtp_keys)}"
        )
    assert new_mtp_keys == index_mtp_keys, (
        f"Pre-check failed! extra={len(new_mtp_keys - index_mtp_keys)}, "
        f"missing={len(index_mtp_keys - new_mtp_keys)}"
    )
    print(f"  [PRE-CHECK OK] {new_mtp_shard} contains all {len(new_mtp_keys)} mtp.* keys", flush=True)

    targets = strip_shards if strip_shards is not None else detect_strip_shards(model_dir, new_mtp_shard)
    if targets:
        print(f"  [TARGETS] Stripping mtp.* from: {', '.join(targets)}", flush=True)
    else:
        print("  [SKIP] No legacy mtp.* tensors found in other shards", flush=True)

    reclaimed_bytes = 0
    for sh in targets:
        _, b0, b1 = strip_shard(os.path.join(model_dir, sh))
        reclaimed_bytes += (b0 - b1)

    # Update weight_map and metadata.total_size
    for k in index_mtp_keys:
        wm[k] = new_mtp_shard

    shard_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    all_keys_seen = {}
    total_tensor_bytes = 0
    for sh in shard_files:
        _, sh_hdr = read_safetensors_header(os.path.join(model_dir, sh))
        for k, meta in sh_hdr.items():
            if k == "__metadata__":
                continue
            if k in all_keys_seen:
                raise RuntimeError(f"Duplicate tensor {k} in {all_keys_seen[k]} and {sh}")
            all_keys_seen[k] = sh
            o0, o1 = meta["data_offsets"]
            total_tensor_bytes += (o1 - o0)

    index_data.setdefault("metadata", {})["total_size"] = total_tensor_bytes
    tmp_idx = index_path + ".tmp"
    with open(tmp_idx, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_idx, index_path)

    # Post-check integrity across all shards + index
    for sh in targets:
        _, h = read_safetensors_header(os.path.join(model_dir, sh))
        assert not any(k.startswith("mtp.") for k in h if k != "__metadata__"), f"{sh} still has mtp.*"

    _, nh = read_safetensors_header(new_mtp_path)
    new_mtp_count = sum(1 for k in nh if k != "__metadata__" and k.startswith("mtp."))
    if expected_mtp_keys > 0:
        assert new_mtp_count == expected_mtp_keys, f"Expected {expected_mtp_keys} mtp.* tensors, got {new_mtp_count}"
    if expected_total_tensors is not None:
        assert len(all_keys_seen) == expected_total_tensors, (
            f"Expected {expected_total_tensors} tensors, got {len(all_keys_seen)}"
        )
    assert set(wm.keys()) == set(all_keys_seen.keys()), "Index weight_map keys != shard keys"
    for k, sh in wm.items():
        if all_keys_seen[k] != sh:
            raise RuntimeError(f"Index mismatch for {k}: index={sh}, actual={all_keys_seen[k]}")

    print(
        f"  [POST-CHECK OK] {len(shard_files)} shards, {len(all_keys_seen)} unique tensors, "
        f"0 duplicates, total_size={total_tensor_bytes}, reclaimed={reclaimed_bytes / (1024**2):.2f} MiB",
        flush=True,
    )
    return reclaimed_bytes


def parse_args():
    parser = argparse.ArgumentParser(
        description="Strip legacy mtp.* tensors from EXL3 checkpoint shards after installing a standalone 12/07 MTP shard."
    )
    parser.add_argument(
        "model_dirs",
        nargs="+",
        help="One or more EXL3 model directories containing the new MTP shard and model.safetensors.index.json.",
    )
    parser.add_argument(
        "--new-mtp-shard",
        default=DEFAULT_NEW_MTP_SHARD,
        help="Filename of the replacement MTP shard in each model directory (default: %(default)s).",
    )
    parser.add_argument(
        "--strip-shards",
        nargs="*",
        default=None,
        help="Optional explicit shard filenames to strip; by default auto-detects all shards containing mtp.* keys.",
    )
    parser.add_argument(
        "--expected-mtp-keys",
        type=int,
        default=3137,
        help="Expected mtp.* tensor count (0 disables fixed count assertion; default: %(default)s).",
    )
    parser.add_argument(
        "--expected-total-tensors",
        type=int,
        default=None,
        help="Optional expected total unique tensor count across all shards.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    total_reclaimed = 0
    for d in args.model_dirs:
        total_reclaimed += process_model_dir(
            model_dir=d,
            new_mtp_shard=args.new_mtp_shard,
            strip_shards=args.strip_shards,
            expected_mtp_keys=args.expected_mtp_keys,
            expected_total_tensors=args.expected_total_tensors,
        )
    print(f"\nTOTAL RECLAIMED ACROSS {len(args.model_dirs)} MODEL(S): {total_reclaimed / (1024**2):.2f} MiB")


if __name__ == "__main__":
    main()
