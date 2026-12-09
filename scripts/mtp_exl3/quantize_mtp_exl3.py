#!/usr/bin/env python3
"""Quantize 2026/12/07 mtp.* BF16 tensors into bit-exact EXL3 (mcg) 2/2/3 and/or 3/3/4 shards."""

import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exl3_quant_core import QuantScratch, quantize_linear_exl3_mcg

EXPECTED_MTP_TENSOR_COUNT = 3137
SUPPORTED_BPWS = {2, 3, 4, 6, 8}
PRESET_VARIANTS = {
    "223": (2, 2, 3),
    "334": (3, 3, 4),
}

RAW_KEYS = [
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
]

NON_EXPERT_SPECS = [
    ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down", 8, "hc"),
    ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up", 8, "hc"),
    ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down", 8, "hc"),
    ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up", 8, "hc"),
    ("mtp.layers.0.self_attn.q_proj", 6, "attn"),
    ("mtp.layers.0.self_attn.k_proj", 6, "attn"),
    ("mtp.layers.0.self_attn.v_proj", 6, "attn"),
    ("mtp.layers.0.self_attn.o_proj", 6, "attn"),
    ("mtp.layers.0.self_attn.indexer.index_qk_proj", 6, "attn"),
    ("mtp.layers.0.mlp.shared_expert.gate_proj", 6, "shared"),
    ("mtp.layers.0.mlp.shared_expert.up_proj", 6, "shared"),
    ("mtp.layers.0.mlp.shared_expert.down_proj", 6, "shared"),
]


def parse_variants(spec: str) -> list[tuple[str, tuple[int, int, int]]]:
    variants = []
    seen = set()
    for raw_tag in spec.split(","):
        tag = raw_tag.strip()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        if tag in PRESET_VARIANTS:
            variants.append((tag, PRESET_VARIANTS[tag]))
            continue
        if len(tag) == 3 and tag.isdigit():
            bpws = tuple(int(ch) for ch in tag)
            if all(b in SUPPORTED_BPWS for b in bpws):
                variants.append((tag, bpws))
                continue
        raise ValueError(
            f"Unsupported variant {tag!r}. Use comma-separated 3-digit gate/up/down bitwidths "
            f"from {sorted(SUPPORTED_BPWS)} (e.g. '334' or '223,334')."
        )
    if not variants:
        raise ValueError("At least one variant must be specified.")
    return variants


def save_and_verify(tensors: dict, out_path: str, ref_mtp_keys: set[str] | None):
    if ref_mtp_keys is not None:
        assert set(tensors.keys()) == ref_mtp_keys, (
            f"Key mismatch! extra={len(set(tensors.keys()) - ref_mtp_keys)}, "
            f"missing={len(ref_mtp_keys - set(tensors.keys()))}"
        )
    else:
        assert len(tensors) == EXPECTED_MTP_TENSOR_COUNT, (
            f"Expected {EXPECTED_MTP_TENSOR_COUNT} output tensors, got {len(tensors)}"
        )
    tmp = out_path + ".tmp"
    save_file(tensors, tmp)
    os.replace(tmp, out_path)
    sz_mib = os.path.getsize(out_path) / (1024**2)
    print(f"[SAVED] {out_path}: {len(tensors)} tensors, {sz_mib:.2f} MiB", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantize 2026/12/07 mtp.* BF16 tensors to EXL3 (mcg) safetensors shards."
    )
    parser.add_argument(
        "-i",
        "--input",
        default="mtp_1207_bf16.safetensors",
        help="Input BF16 MTP safetensors path (default: %(default)s).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="Output directory for mtp_1207_exl3_<tag>.safetensors (default: %(default)s).",
    )
    parser.add_argument(
        "--variants",
        default="334",
        help="Comma-separated expert bpw variants, e.g. '334' or '223,334' (default: %(default)s).",
    )
    parser.add_argument(
        "--ref-index",
        default=None,
        help="Optional model.safetensors.index.json path to verify all 3,137 mtp.* keys match weight_map.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    variants = parse_variants(args.variants)
    os.makedirs(args.output_dir, exist_ok=True)

    ref_mtp_keys = None
    if args.ref_index:
        with open(args.ref_index, "r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        ref_mtp_keys = {k for k in wm if k.startswith("mtp.")}
        assert len(ref_mtp_keys) == EXPECTED_MTP_TENSOR_COUNT, (
            f"Expected {EXPECTED_MTP_TENSOR_COUNT} reference mtp keys, got {len(ref_mtp_keys)}"
        )

    assert torch.cuda.is_available(), "ROCm/CUDA device not available"
    device = torch.device("cuda:0")
    scratch = QuantScratch(device)

    t0 = time.time()
    base_tensors = {}
    group_nmses = {"hc": [], "attn": [], "shared": []}

    with safe_open(args.input, framework="pt") as f:
        for k in RAW_KEYS:
            base_tensors[k] = f.get_tensor(k).contiguous()

        for i, (pfx, bpw, grp) in enumerate(NON_EXPERT_SPECS):
            w = f.get_tensor(pfx + ".weight").to(device=device, dtype=torch.float32).t().contiguous()
            _, nmse, qdict = quantize_linear_exl3_mcg(w, bpw, seed=1000 + i, scratch=scratch)
            group_nmses[grp].append(nmse)
            for suf, ten in qdict.items():
                base_tensors[f"{pfx}.{suf}"] = ten.cpu()

        gate_up_all = f.get_tensor("mtp.layers.0.mlp.experts.gate_up_proj")  # [256, 1024, 2048]
        down_all = f.get_tensor("mtp.layers.0.mlp.experts.down_proj")        # [256, 2048, 512]

    print(
        f"[BASE] Quantized 12 non-expert EXL3 + 17 raw BF16 in {time.time() - t0:.1f}s | "
        f"avg NMSE: hc={sum(group_nmses['hc'])/4:.6f}, "
        f"attn={sum(group_nmses['attn'])/5:.6f}, "
        f"shared={sum(group_nmses['shared'])/3:.6f}",
        flush=True,
    )

    for tag, (g_bpw, u_bpw, d_bpw) in variants:
        t1 = time.time()
        out = dict(base_tensors)
        exp_nmse = {"gate": [], "up": [], "down": []}
        for e in range(256):
            w_g = gate_up_all[e, 0:512, :].to(device=device, dtype=torch.float32).t().contiguous()
            w_u = gate_up_all[e, 512:1024, :].to(device=device, dtype=torch.float32).t().contiguous()
            w_d = down_all[e, :, :].to(device=device, dtype=torch.float32).t().contiguous()

            for proj, w_mat, bpw, s_off in [
                ("gate_proj", w_g, g_bpw, 0),
                ("up_proj", w_u, u_bpw, 1),
                ("down_proj", w_d, d_bpw, 2),
            ]:
                _, nmse, qdict = quantize_linear_exl3_mcg(
                    w_mat, bpw, seed=2000 + e * 3 + s_off, scratch=scratch
                )
                exp_nmse[proj.split("_")[0]].append(nmse)
                epfx = f"mtp.layers.0.mlp.experts.{e}.{proj}"
                for suf, ten in qdict.items():
                    out[f"{epfx}.{suf}"] = ten.cpu()

            if (e + 1) % 64 == 0:
                print(f"  [{tag}] experts {e + 1}/256 done ({time.time() - t1:.1f}s)", flush=True)

        print(
            f"[{tag}] Expert avg NMSE: gate({g_bpw}bpw)={sum(exp_nmse['gate'])/256:.5f}, "
            f"up({u_bpw}bpw)={sum(exp_nmse['up'])/256:.5f}, "
            f"down({d_bpw}bpw)={sum(exp_nmse['down'])/256:.5f}",
            flush=True,
        )
        out_path = os.path.join(args.output_dir, f"mtp_1207_exl3_{tag}.safetensors")
        save_and_verify(out, out_path, ref_mtp_keys)


if __name__ == "__main__":
    main()
