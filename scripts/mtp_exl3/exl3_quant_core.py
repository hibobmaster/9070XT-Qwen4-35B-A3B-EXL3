#!/usr/bin/env python3
"""Core GPU EXL3 (mcg codebook) quantizer module backed by libexl3_quant_hip.so."""

import ctypes
import math
import os
from functools import lru_cache

import torch

_DEFAULT_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libexl3_quant_hip.so")
CODEBOOK_SCALE = 1.24371088
MCG_MARKER_I32 = -877912083  # 0xCBAC1FED as signed int32

_lib = None


def _get_lib():
    """Lazily load libexl3_quant_hip.so and configure ctypes signatures."""
    global _lib
    if _lib is not None:
        return _lib

    lib_path = os.environ.get("EXL3_QUANT_HIP_LIB") or _DEFAULT_LIB_PATH
    if not os.path.isfile(lib_path):
        raise FileNotFoundError(
            f"EXL3 HIP quantizer library not found at {lib_path}. "
            "Build it from the repo root with:\n"
            "  hipcc -O3 -shared -fPIC --offload-arch=gfx1201 -Isrc "
            "scripts/mtp_exl3/exl3_quant_hip.hip -o scripts/mtp_exl3/libexl3_quant_hip.so\n"
            "or set EXL3_QUANT_HIP_LIB=/path/to/libexl3_quant_hip.so."
        )

    lib = ctypes.CDLL(lib_path)
    lib.exl3_quantize_tiles_mcg.argtypes = [
        ctypes.c_void_p,  # d_in_tiles
        ctypes.c_void_p,  # d_out_tiles
        ctypes.c_void_p,  # d_out_indices
        ctypes.c_void_p,  # d_temp_costs
        ctypes.c_void_p,  # d_temp_edges
        ctypes.c_int,     # num_tiles
        ctypes.c_int,     # K_bits
        ctypes.c_void_p,  # stream
    ]
    lib.exl3_quantize_tiles_mcg.restype = ctypes.c_int

    lib.exl3_pack_trellis.argtypes = [
        ctypes.c_void_p,  # d_packed
        ctypes.c_void_p,  # d_unpacked
        ctypes.c_int,     # rows
        ctypes.c_int,     # cols
        ctypes.c_int,     # K_bits
        ctypes.c_void_p,  # stream
    ]
    lib.exl3_pack_trellis.restype = ctypes.c_int

    lib.exl3_verify_reconstruct_host.argtypes = [
        ctypes.c_void_p,  # h_packed
        ctypes.c_int,     # K_bits
        ctypes.c_int,     # num_tiles
        ctypes.c_void_p,  # h_out_tiles
    ]
    lib.exl3_verify_reconstruct_host.restype = ctypes.c_int

    _lib = lib
    return _lib


@lru_cache(maxsize=4)
def get_hadamard_128(device_str: str) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128.0)).to(device=torch.device(device_str), dtype=torch.float32).contiguous()


@lru_cache(maxsize=4)
def get_tc_perm(device_str: str):
    perm_a = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm_a[t * 8 + 0] = r0 * 16 + c0
        perm_a[t * 8 + 1] = r1 * 16 + c0
        perm_a[t * 8 + 2] = r2 * 16 + c0
        perm_a[t * 8 + 3] = r3 * 16 + c0
        perm_a[t * 8 + 4] = r0 * 16 + c1
        perm_a[t * 8 + 5] = r1 * 16 + c1
        perm_a[t * 8 + 6] = r2 * 16 + c1
        perm_a[t * 8 + 7] = r3 * 16 + c1
    dev = torch.device(device_str)
    p = torch.tensor(perm_a, dtype=torch.long, device=dev)
    pi = torch.argsort(p)
    return p, pi


def wht_128_left(x: torch.Tensor) -> torch.Tensor:
    """Apply blockwise 128-point WHT along dim=0 of 2D tensor [K, N]."""
    K, N = x.shape
    assert K % 128 == 0
    h = get_hadamard_128(str(x.device))
    return (h @ x.view(K // 128, 128, N)).reshape(K, N)


def wht_128_right(x: torch.Tensor) -> torch.Tensor:
    """Apply blockwise 128-point WHT along dim=1 of 2D tensor [K, N]."""
    K, N = x.shape
    assert N % 128 == 0
    h = get_hadamard_128(str(x.device))
    return (x.view(K, N // 128, 128) @ h).reshape(K, N)


def _chunk_size_for_bpw(bpw: int) -> int:
    # Keep temp_edges <= ~1 GiB (edges = 65536 >> bpw; each tile uses 256 * edges * 2 bytes)
    return {2: 128, 3: 256, 4: 512, 6: 1024, 8: 2048}[bpw]


class QuantScratch:
    """Reusable GPU scratch buffers for chunked Viterbi tile quantization."""

    def __init__(self, device: torch.device):
        self.device = device
        self.bufs = {}

    def get(self, bpw: int, num_tiles: int):
        chunk = min(num_tiles, _chunk_size_for_bpw(bpw))
        edges = 65536 >> bpw
        key = bpw
        need_edges = chunk * 256 * edges
        need_costs = (chunk * 2 * edges) if bpw < 4 else 1
        if key not in self.bufs or self.bufs[key][0] < chunk:
            d_out_tiles = torch.empty((chunk, 256), dtype=torch.float32, device=self.device)
            d_out_idx = torch.empty((chunk, 256), dtype=torch.int16, device=self.device)
            d_temp_costs = torch.empty(need_costs, dtype=torch.float32, device=self.device)
            d_temp_edges = torch.empty(need_edges, dtype=torch.int16, device=self.device)
            self.bufs[key] = (chunk, d_out_tiles, d_out_idx, d_temp_costs, d_temp_edges)
        return self.bufs[key]


def quantize_tiles_hip(tiles_tc: torch.Tensor, bpw: int, scratch: QuantScratch | None = None):
    """Quantize [num_tiles, 256] float32 tiles (already in tensor-core perm) using HIP Viterbi."""
    lib = _get_lib()
    assert tiles_tc.is_cuda and tiles_tc.dtype == torch.float32 and tiles_tc.is_contiguous()
    num_tiles, width = tiles_tc.shape
    assert width == 256
    if scratch is None:
        scratch = QuantScratch(tiles_tc.device)
    max_chunk, d_out_buf, d_idx_buf, d_costs, d_edges = scratch.get(bpw, num_tiles)

    out_tiles = torch.empty_like(tiles_tc)
    out_indices = torch.empty((num_tiles, 256), dtype=torch.int16, device=tiles_tc.device)
    stream = torch.cuda.current_stream(tiles_tc.device).cuda_stream

    for start in range(0, num_tiles, max_chunk):
        cnt = min(max_chunk, num_tiles - start)
        inp = tiles_tc[start : start + cnt].contiguous()
        rc = lib.exl3_quantize_tiles_mcg(
            inp.data_ptr(),
            d_out_buf.data_ptr(),
            d_idx_buf.data_ptr(),
            d_costs.data_ptr(),
            d_edges.data_ptr(),
            cnt,
            bpw,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"exl3_quantize_tiles_mcg failed with HIP error {rc}")
        out_tiles[start : start + cnt] = d_out_buf[:cnt]
        out_indices[start : start + cnt] = d_idx_buf[:cnt]

    return out_tiles, out_indices


def pack_trellis_hip(indices_tc: torch.Tensor, tiles_k: int, tiles_n: int, bpw: int) -> torch.Tensor:
    """Pack [tiles_k * tiles_n, 256] int16 indices -> [tiles_k, tiles_n, 16 * bpw] int16 trellis."""
    lib = _get_lib()
    assert indices_tc.is_cuda and indices_tc.dtype == torch.int16 and indices_tc.is_contiguous()
    assert indices_tc.shape == (tiles_k * tiles_n, 256)
    packed = torch.empty((tiles_k, tiles_n, 16 * bpw), dtype=torch.int16, device=indices_tc.device)
    stream = torch.cuda.current_stream(indices_tc.device).cuda_stream
    rc = lib.exl3_pack_trellis(
        packed.data_ptr(),
        indices_tc.data_ptr(),
        tiles_k,
        tiles_n,
        bpw,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"exl3_pack_trellis failed with HIP error {rc}")
    return packed


def verify_reconstruct_host(packed_cpu: torch.Tensor, bpw: int) -> torch.Tensor:
    """Call C++ reconstruct_tile_mcg_host on CPU packed [tiles_k, tiles_n, 16*bpw] int16 -> [num_tiles, 256] float32."""
    lib = _get_lib()
    packed_cpu = packed_cpu.cpu().contiguous()
    tiles_k, tiles_n, _ = packed_cpu.shape
    num_tiles = tiles_k * tiles_n
    out = torch.empty((num_tiles, 256), dtype=torch.float32)
    rc = lib.exl3_verify_reconstruct_host(
        packed_cpu.data_ptr(),
        bpw,
        num_tiles,
        out.data_ptr(),
    )
    if rc != 0:
        raise RuntimeError(f"exl3_verify_reconstruct_host failed: {rc}")
    return out


def sample_scale_tiles(weight_r: torch.Tensor, width: int = 3) -> torch.Tensor:
    dev = weight_r.device
    tiles_k = weight_r.shape[0] // 16
    tiles_n = weight_r.shape[1] // 16
    w4 = weight_r.view(tiles_k, 16, tiles_n, 16)

    diag_len = max(tiles_k, tiles_n)
    ii = torch.arange(diag_len, device=dev).repeat_interleave(width)
    ww = torch.arange(width, device=dev).repeat(diag_len)
    kk = ii % tiles_k
    nn = (ii + ww) % tiles_n

    num_x = max(8, (diag_len * width) // 16)
    tile_ms = w4.square().mean(dim=(1, 3)).flatten()
    num_x = min(num_x, (tile_ms.shape[0] + 1) // 2)
    hi = torch.topk(tile_ms, num_x).indices
    lo = torch.topk(tile_ms, num_x, largest=False).indices
    xk = torch.cat((hi, lo)) // tiles_n
    xn = torch.cat((hi, lo)) % tiles_n

    tiles = w4[torch.cat((kk, xk)), :, torch.cat((nn, xn)), :].reshape(-1, 256)
    perm, _ = get_tc_perm(str(dev))
    return tiles[:, perm].contiguous()


def g_scale_search(weight_r: torch.Tensor, bpw: int, scratch: QuantScratch) -> float:
    tiles = sample_scale_tiles(weight_r, width=3)
    # Cap sample tiles so search stays fast even on wide tensors
    if tiles.shape[0] > 512:
        step = max(1, tiles.shape[0] // 512)
        tiles = tiles[::step][:512].contiguous()

    def eval_scales(scales):
        batch = torch.cat([tiles * s for s in scales], dim=0).contiguous()
        qw, _ = quantize_tiles_hip(batch, bpw, scratch)
        n = tiles.shape[0]
        mses = []
        for idx, s in enumerate(scales):
            sub = qw[idx * n : (idx + 1) * n]
            mses.append((sub / s - tiles).square().mean().item())
        return mses

    # Coarse grid: 0.3 .. 1.7 step 0.2
    coarse = [0.3 + 0.2 * i for i in range(8)]
    sub_tiles = tiles[::2].contiguous() if tiles.shape[0] >= 128 else tiles
    batch1 = torch.cat([sub_tiles * s for s in coarse], dim=0).contiguous()
    qw1, _ = quantize_tiles_hip(batch1, bpw, scratch)
    n1 = sub_tiles.shape[0]
    mses1 = [(qw1[i * n1 : (i + 1) * n1] / s - sub_tiles).square().mean().item() for i, s in enumerate(coarse)]
    center = coarse[min(range(len(coarse)), key=lambda i: mses1[i])]

    # Fine grid around coarse min, step 0.05
    fine = [max(0.05, center + 0.05 * (i - 2)) for i in range(5)]
    mses2 = eval_scales(fine)
    best_idx = min(range(len(fine)), key=lambda i: mses2[i])
    if 0 < best_idx < 4:
        y0, y1, y2 = mses2[best_idx - 1], mses2[best_idx], mses2[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if denom > 0 else 0.0
        offset = max(-0.5, min(0.5, offset))
    else:
        offset = 0.0
    return max(0.01, fine[best_idx] + offset * 0.05)


def quantize_linear_exl3_mcg(
    w_in_out: torch.Tensor,
    bpw: int,
    seed: int = 1207,
    scratch: QuantScratch | None = None,
    refit_iters: int = 3,
):
    """
    Quantize float32 [K, N] weight matrix (in_features, out_features) to EXL3 mcg format.
    Returns (w_hat, nmse, dict(trellis, suh, svh, mcg)).
    """
    assert w_in_out.ndim == 2
    K, N = w_in_out.shape
    assert K % 128 == 0 and N % 128 == 0, f"Shape {[K, N]} must be divisible by 128"
    dev = w_in_out.device
    if scratch is None:
        scratch = QuantScratch(dev)

    w_orig = w_in_out.float()
    w = w_orig.clone()

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    su = (torch.randn((K, 1), generator=gen, device=dev).sign() + 1e-5).sign().float()
    sv = (torch.randn((1, N), generator=gen, device=dev).sign() + 1e-5).sign().float()

    # Output channel scaling
    out_scales = w.square().mean(dim=0, keepdim=True).sqrt()
    mean_out = out_scales.mean().item()
    if mean_out > 1e-30:
        out_scales = out_scales / mean_out
        zero_out = out_scales.abs() < 1e-30
        out_scales = out_scales.clone()
        out_scales[zero_out] = 0.1
        sv = sv * out_scales
    else:
        zero_out = torch.ones((1, N), dtype=torch.bool, device=dev)

    w = w / sv
    if mean_out > 1e-30:
        sv = sv.clone()
        sv[zero_out] = 0.0
    w = wht_128_right(w)

    # Input channel scaling
    in_scales = w.square().mean(dim=1, keepdim=True).sqrt()
    in_scales = in_scales.clone()
    in_scales[in_scales.abs() < 1e-30] = 0.1
    su = su * in_scales / (-CODEBOOK_SCALE)
    w = w / su
    w = wht_128_left(w)

    # Global scale search
    g_scale = g_scale_search(w, bpw, scratch)
    w = w * g_scale
    su = su / g_scale

    # Quantize 16x16 tiles
    tiles_k, tiles_n = K // 16, N // 16
    perm, perm_i = get_tc_perm(str(dev))
    tiles = w.view(tiles_k, 16, tiles_n, 16).permute(0, 2, 1, 3).reshape(tiles_k * tiles_n, 256)
    tiles_tc = tiles[:, perm].contiguous()

    q_tiles_tc, idx_tc = quantize_tiles_hip(tiles_tc, bpw, scratch)
    trellis = pack_trellis_hip(idx_tc, tiles_k, tiles_n, bpw)

    q_tiles = q_tiles_tc[:, perm_i]
    Q = q_tiles.reshape(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(K, N)

    # Reconstruct Hadamard core A = H_L @ Q @ H_R
    A = wht_128_right(wht_128_left(Q))

    # Post-quantization su / sv alternating least-squares refit
    su_1d = su.flatten()
    sv_1d = sv.flatten()
    for _ in range(refit_iters):
        A_sv = A * sv_1d.unsqueeze(0)
        num_u = (w_orig * A_sv).sum(dim=1)
        den_u = A_sv.square().sum(dim=1).clamp_min(1e-12)
        su_1d = num_u / den_u

        A_su = A * su_1d.unsqueeze(1)
        num_v = (w_orig * A_su).sum(dim=0)
        den_v = A_su.square().sum(dim=0).clamp_min(1e-12)
        sv_1d = num_v / den_v

        alpha = sv_1d.abs().mean().clamp_min(1e-6)
        sv_1d = sv_1d / alpha
        su_1d = su_1d * alpha

    suh = su_1d.to(torch.float16).contiguous()
    svh = sv_1d.to(torch.float16).contiguous()
    assert torch.isfinite(suh).all() and torch.isfinite(svh).all(), "Non-finite suh/svh!"

    w_hat = (suh.float().unsqueeze(1) * A) * svh.float().unsqueeze(0)
    w_norm2 = w_orig.square().sum().item()
    nmse = (w_hat - w_orig).square().sum().item() / max(w_norm2, 1e-12)

    tensors = {
        "trellis": trellis,
        "suh": suh,
        "svh": svh,
        "mcg": torch.tensor(MCG_MARKER_I32, dtype=torch.int32),
    }
    return w_hat, nmse, tensors
