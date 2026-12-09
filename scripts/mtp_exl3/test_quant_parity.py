#!/usr/bin/env python3
"""Unit test for bit-exact EXL3 mcg Viterbi quantization, packing, host reconstruct, and forward pass."""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exl3_quant_core import (
    QuantScratch,
    get_tc_perm,
    pack_trellis_hip,
    quantize_linear_exl3_mcg,
    quantize_tiles_hip,
    verify_reconstruct_host,
    wht_128_left,
    wht_128_right,
)


def main():
    assert torch.cuda.is_available(), "ROCm/CUDA device not available"
    device = torch.device("cuda:0")
    scratch = QuantScratch(device)

    K, N = 256, 256
    tiles_k, tiles_n = K // 16, N // 16
    perm, perm_i = get_tc_perm(str(device))

    rng_cpu = torch.Generator(device="cpu").manual_seed(20261207)
    # Realistic normally-distributed weight with channel scale variation
    col_scales = torch.exp(0.3 * torch.randn((1, N), generator=rng_cpu))
    w_orig = (torch.randn((K, N), generator=rng_cpu) * 0.03 * col_scales).to(device)
    x = torch.randn((16, K), generator=rng_cpu).to(device)
    y_ref = x @ w_orig

    rel_l2_limits = {
        2: 0.28,
        3: 0.16,
        4: 0.09,
        6: 0.03,
        8: 0.015,
    }
    cos_limits = {
        2: 0.96,
        3: 0.99,
        4: 0.995,
        6: 0.9995,
        8: 0.9995,
    }

    all_ok = True
    for bpw in [2, 3, 4, 6, 8]:
        # 0. Direct bit-exact tile round-trip check: quantize_tiles_hip -> pack_trellis_hip -> verify_reconstruct_host
        tiles_raw = w_orig.view(tiles_k, 16, tiles_n, 16).permute(0, 2, 1, 3).reshape(tiles_k * tiles_n, 256)
        tiles_tc = (tiles_raw / w_orig.std())[:, perm].contiguous()
        q_tiles_tc, idx_tc = quantize_tiles_hip(tiles_tc, bpw, scratch)
        packed_tc = pack_trellis_hip(idx_tc, tiles_k, tiles_n, bpw)
        q_host_rm = verify_reconstruct_host(packed_tc.cpu(), bpw)
        q_gpu_rm = q_tiles_tc[:, perm_i].cpu()
        tile_rt_diff = (q_gpu_rm - q_host_rm).abs().max().item()

        w_hat, nmse, tensors = quantize_linear_exl3_mcg(w_orig, bpw, seed=1207 + bpw, scratch=scratch)

        # 1. Host reconstruction from packed trellis via C++ reconstruct_tile_mcg_host
        trellis_cpu = tensors["trellis"].cpu()
        recon_tiles = verify_reconstruct_host(trellis_cpu, bpw)  # [num_tiles, 256] in row-major 16x16!
        Q_host = recon_tiles.reshape(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(K, N).to(device)

        suh = tensors["suh"].float()
        svh = tensors["svh"].float()
        w_hat_host = (suh.unsqueeze(1) * wht_128_right(wht_128_left(Q_host))) * svh.unsqueeze(0)
        max_abs_diff = (w_hat - w_hat_host).abs().max().item()

        # 2. Reconstruction relative L2 error
        rel_l2 = (w_orig - w_hat_host).norm().item() / w_orig.norm().item()

        # 3. End-to-end linear forward via WHT_128(WHT_128(x * suh) @ Q) * svh
        xr = wht_128_right(x * suh.unsqueeze(0))
        yr = wht_128_right(xr @ Q_host)
        y_q = yr * svh.unsqueeze(0)
        cos = F.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item()

        ok = (
            tile_rt_diff == 0.0
            and max_abs_diff < 1e-5
            and rel_l2 < rel_l2_limits[bpw]
            and cos > cos_limits[bpw]
        )
        all_ok &= ok
        print(
            f"[PARITY] bpw={bpw} | tile_rt_diff={tile_rt_diff:.1e} | w_diff={max_abs_diff:.2e} | "
            f"rel_l2={rel_l2:.4f} (nmse={nmse:.5f}) | fwd_cos={cos:.6f} | "
            f"{'PASS' if ok else 'FAIL'}"
        )

    assert all_ok, "One or more EXL3 parity tests failed!"
    print("ALL EXL3 QUANTIZER PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
