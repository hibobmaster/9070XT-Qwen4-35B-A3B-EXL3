#!/usr/bin/env python3
"""
Generate 6 publication-grade 2400x1350 (16:9) Inference Speed & Quality benchmark
cards styled for Hugging Face model cards and X (Twitter).

All numbers are taken directly from live measured `qwen4_server` sweeps,
`eval_competition_suites.py`, `eval_thinking_efforts.py`, safetensors headers,
and C++ parity tests on AMD Radeon RX 9070 XT 16 GB (gfx1201, ROCm 10.1.0 / HIP 7.16,
commit 00190c4).

Usage:
    uv run --with matplotlib --with pillow python3 scripts/plot_benchmarks.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import numpy as np


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks"

# ---------------------------------------------------------------------------
# Visual Design System
# ---------------------------------------------------------------------------
BG_FIG = "#0B101B"
BG_CARD = "#121A2A"
BG_CARD_DARK = "#0E1524"
BG_PILL = "#0E1A2E"
BORDER_CARD = "#24324A"
GRID_COLOR = "#1E2B42"

TEXT_PRI = "#F8FAFC"
TEXT_SEC = "#94A3B8"
TEXT_MUTED = "#64748B"

CYAN = "#38BDF8"       # Primary speed / Qwen4 / low effort / FP16 reference
EMERALD = "#34D399"    # Peak speed / Cyber-Frost / xhigh / Warm Prefix Cache
VIOLET = "#A78BFA"     # 320K QSA / high effort / KV cache
AMBER = "#FBBF24"      # 16 GB sweet spot / VRAM limit / highlights
SLATE = "#52627A"      # Cold prefill / baseline / off effort
ROSE = "#FB7185"       # OOM FP16 KV comparison

FOOTER_TEXT = (
    "AMD RX 9070 XT 16 GB (gfx1201, 640 GB/s) · Core Ultra 5 230F · 22 GiB RAM · "
    "ROCm 10.1.0 (HIP 7.16) · 327,680 ctx INT4 KV + RealViT · 0.45 / 15.92 GiB free · Commit 00190c4"
)
BADGE_TEXT = "RX 9070 XT 16 GB · ROCm 10.1.0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "axes.edgecolor": BORDER_CARD,
    "axes.labelcolor": TEXT_SEC,
    "xtick.color": TEXT_SEC,
    "ytick.color": TEXT_SEC,
    "text.color": TEXT_PRI,
    "figure.facecolor": BG_FIG,
    "savefig.facecolor": BG_FIG,
    "axes.unicode_minus": False,
})


# ---------------------------------------------------------------------------
# Verified Live Measured Data
# ---------------------------------------------------------------------------

# 1. Context-Length Decode & VRAM Sweep (--no-vision --benchmark --ctx N)
CTX_VALS = [4096, 16384, 32768, 65536, 131072, 262144, 327680]
CTX_M1_TPS = [118.0, 116.0, 115.3, 115.9, 113.6, 109.1, 108.2]
CTX_M1_MS = [8.47, 8.62, 8.67, 8.63, 8.81, 9.17, 9.24]
CTX_K3_70_TPS = [199.4, 206.3, 204.6, 206.1, 200.5, 190.9, 186.7]
CTX_K3_80_TPS = [232.3, 240.4, 238.5, 240.2, 233.7, 222.5, 217.6]
CTX_K3_100_TPS = [314.8, 325.8, 323.1, 325.5, 316.7, 301.5, 294.9]
CTX_VRAM_TOTAL_USED = [13.43, 13.54, 13.63, 13.84, 14.25, 15.06, 15.47]
CTX_VRAM_FREE = [2.49, 2.38, 2.29, 2.08, 1.67, 0.86, 0.45]

# 2. Live HTTP Prompt Processing (pp), Cold vs Warm Prefix-Cache TTFT, and Live tg
# Measured on --ctx 327680 + RealViT server (`Qwen4-35B-A3B-EXL3-16GB`)
HTTP_PROMPT_TOKS = [422, 942, 1828, 3645, 7260, 14702, 29699]
HTTP_PROMPT_LABELS = ["~0.5K\n(422)", "~1K\n(942)", "~2K\n(1,828)", "~4K\n(3,645)", "~8K\n(7,260)", "~16K\n(14,702)", "~32K\n(29,699)"]
HTTP_PP_TOKS = [2624.8, 3210.1, 3101.5, 3370.6, 3220.2, 3203.8, 3168.1]
HTTP_COLD_TTFT_MS = [160.78, 293.45, 589.39, 1081.42, 2254.54, 4588.97, 9374.27]
HTTP_WARM_TTFT_MS = [15.34, 15.47, 15.48, 16.50, 16.34, 16.15, 16.16]
HTTP_CACHE_SPEEDUP = [10.5, 19.0, 38.1, 65.5, 138.0, 284.1, 580.0]
HTTP_LIVE_TG_TOKS = [160.3, 130.5, 148.7, 152.4, 169.6, 179.6, 139.1]

# 3. Real-World 5-Task --eval Live Decode (C=1, Default auto K + recovery)
TASKS_5 = [
    "Factual QA\n(Engram)",
    "Multi-Step\nMath",
    "Python Code\nGeneration",
    "Tool Calling\n(XML format)",
    "Thinking\n(effort=low)",
]
TASK_QWEN_GREEDY_TPS = [241.7, 190.5, 196.8, 218.5, 208.4]
TASK_QWEN_GREEDY_ACC = [100.0, 66.9, 73.3, 81.2, 71.6]
TASK_QWEN_STOCH_TPS = [158.1, 194.3, 171.9, 233.0, 201.7]
TASK_QWEN_STOCH_ACC = [83.3, 78.2, 66.2, 84.4, 70.2]
TASK_CYBER_GREEDY_TPS = [204.1, 205.8, 189.3, 235.4, 206.9]
TASK_CYBER_GREEDY_ACC = [75.0, 77.4, 72.5, 84.4, 71.0]
TASK_CYBER_STOCH_TPS = [196.7, 217.3, 182.0, 226.6, 193.5]
TASK_CYBER_STOCH_ACC = [75.0, 81.1, 68.8, 84.4, 67.9]

# 4. Frontier Quality Suites (Qwen4-35B-A3B-EXL3-16GB, commit 550992c508 w/ QSA)
COMP_SUITES = ["AIME 2025\n(30/30)", "GPQA Diamond\n(50 MCQ)", "LiveCodeBench\nv6 (30)", "Combined\n(110 Tasks)"]
EFFORTS = ["off", "low", "high", "xhigh"]
COMP_PCT = {
    "off":   [43.3, 74.0, 40.0, 56.4],
    "low":   [56.7, 80.0, 46.7, 64.5],
    "high":  [73.3, 84.0, 60.0, 74.5],
    "xhigh": [90.0, 86.0, 63.3, 80.9],
}
COMP_FRAC = {
    "off":   ["13/30", "37/50", "12/30", "62/110"],
    "low":   ["17/30", "40/50", "14/30", "71/110"],
    "high":  ["22/30", "42/50", "18/30", "82/110"],
    "xhigh": ["27/30", "43/50", "19/30", "89/110"],
}
COMP_AVG_TOKS = {
    "aime25": [1583, 3638, 7856, 8501],
    "gpqa":   [761,  1280, 2706, 3871],
    "lcb":    [630,  2764, 5701, 11421],
}
LCB_EASY = [8, 8, 10, 10]
LCB_MED  = [4, 5, 6, 7]
LCB_HARD = [0, 1, 2, 2]

# 5. 50-Task Multi-Domain Suite (eval_efforts_50.jsonl, 200 runs)
EVAL50_CATS = ["Math\n(18)", "Logic\n(12)", "Code\n(12)", "Tool/JSON\n(8)", "Overall\n(50)"]
EVAL50_PCT = {
    "off":   [88.9, 100.0, 83.3, 100.0, 92.0],
    "low":   [94.4, 100.0, 75.0, 100.0, 92.0],
    "high":  [100.0, 100.0, 75.0, 100.0, 94.0],
    "xhigh": [100.0, 100.0, 91.7, 100.0, 98.0],
}

# 6. EXL3 Series Pareto & 11-Domain BF16 Fidelity
EXL3_BPW_LABELS = ["2.0", "2.5", "2.67", "3.0", "3.5", "4.0"]
EXL3_VRAM_GIB = [10.46, 12.37, 12.99, 14.71, 16.64, 18.51]
EXL3_QWEN4_KL = [0.07526, 0.04569, 0.03877, 0.02743, 0.01987, 0.01561]
EXL3_CYBER_KL = [0.05549, 0.03443, 0.02917, 0.02063, 0.01577, 0.01196]

DOMAINS_11 = [
    ("tools_parallel (8.6K)", 0.01617, 98.12),
    ("tools (6.7K)",          0.01643, 97.78),
    ("math (13.7K)",          0.02922, 95.12),
    ("chat (20.3K)",          0.03650, 93.32),
    ("code (11.8K)",          0.03683, 93.54),
    ("tools_multistep (12.3K)", 0.04205, 93.99),
    ("chat_multi (19.8K)",    0.04392, 93.16),
    ("code_edit (11.1K)",     0.04450, 96.06),
    ("chat_short (12.3K)",    0.04623, 92.60),
    ("tools_nocall (8.4K)",   0.04837, 92.10),
    ("code_agentic (3.3K)",   0.08899, 95.10),
]

# 7. VRAM Budget Segments (15.92 GiB total @ 320K + RealViT)
VRAM_SEGMENTS = [
    ("40L EXL3 + lm_head + 12/07 MTP", 12.26, CYAN),
    ("320K INT4 KV + QSA + Scratch", 2.42, VIOLET),
    ("OS / HIP Runtime", 0.79, SLATE),
    ("Free Headroom", 0.45, EMERALD),
]


# ---------------------------------------------------------------------------
# Shared Layout & Drawing Helpers
# ---------------------------------------------------------------------------
def new_canvas(title: str, subtitle: str) -> plt.Figure:
    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=BG_FIG)

    fig.text(0.030, 0.944, title, fontsize=22, fontweight="bold", color=TEXT_PRI, va="top")
    fig.text(0.030, 0.903, subtitle, fontsize=11.1, color=TEXT_SEC, va="top")

    pill_x, pill_y, pill_w, pill_h = 0.735, 0.904, 0.235, 0.044
    badge = FancyBboxPatch(
        (pill_x, pill_y), pill_w, pill_h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        transform=fig.transFigure, facecolor=BG_PILL, edgecolor=CYAN, linewidth=1.3, zorder=2,
    )
    fig.patches.append(badge)
    fig.text(
        pill_x + pill_w / 2.0, pill_y + pill_h / 2.0,
        BADGE_TEXT, fontsize=10.2, fontweight="bold", color=CYAN,
        ha="center", va="center", family="monospace",
    )

    line = plt.Line2D(
        [0.030, 0.970], [0.052, 0.052],
        transform=fig.transFigure, color=BORDER_CARD, linewidth=0.9,
    )
    fig.lines.append(line)
    fig.text(0.030, 0.029, FOOTER_TEXT, fontsize=8.6, color=TEXT_MUTED, family="monospace", va="center")

    return fig


def add_card(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "",
    subtitle: str = "",
    accent_top: str | None = None,
    edgecolor: str = BORDER_CARD,
    facecolor: str = BG_CARD,
    lw: float = 1.2,
) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        zorder=0.5,
    )
    fig.patches.append(patch)

    if accent_top:
        bar_h = 0.0065
        strip = FancyBboxPatch(
            (x + 0.008, y + h - bar_h - 0.001), w - 0.016, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            transform=fig.transFigure, facecolor=accent_top, edgecolor="none",
            zorder=1.0,
        )
        fig.patches.append(strip)

    if title:
        fig.text(x + 0.016, y + h - 0.022, title, fontsize=13.4, fontweight="bold", color=TEXT_PRI, va="top")
    if subtitle:
        fig.text(x + 0.016, y + h - 0.049, subtitle, fontsize=9.6, color=TEXT_SEC, va="top")


def add_kpi_card(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    value: str,
    label: str,
    detail: str,
) -> None:
    add_card(fig, x, y, w, h, accent_top=accent)
    fig.text(x + 0.016, y + h - 0.030, value, fontsize=22, fontweight="bold", color=accent, va="top")
    fig.text(x + 0.016, y + h - 0.082, label, fontsize=10.6, fontweight="bold", color=TEXT_PRI, va="top")
    fig.text(x + 0.016, y + 0.020, detail, fontsize=9.0, color=TEXT_SEC, va="bottom")


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_zorder(3)
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_CARD)
    ax.spines["bottom"].set_color(BORDER_CARD)
    ax.tick_params(colors=TEXT_SEC, labelsize=9.5, length=3.5)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linestyle="--", linewidth=0.75, alpha=0.8)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, filename: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    size_kb = path.stat().st_size / 1024.0
    print(f"Generated: {path} ({size_kb:.0f} KiB)")


# ---------------------------------------------------------------------------
# Card 1: Hero Speed & Quality Summary
# ---------------------------------------------------------------------------
def build_card_01() -> None:
    fig = new_canvas(
        "Qwen4-35B EXL3 (16 GB Single-GPU): Speed & Quality",
        "Native C++/HIP engine on RX 9070 XT — 194–201 tok/s live decode, 3,371 tok/s WMMA prefill, flat 320K speed, and 90.0% AIME 2025",
    )

    kpi_y, kpi_h, kpi_w, kpi_gap = 0.715, 0.155, 0.222, 0.0173
    kpis = [
        (CYAN, "200.6 tok/s", "Live Speculative Decode (C=1)", "Qwen4 200.6 (greedy) · Cyber-Frost 194.1 (stoch)"),
        (EMERALD, "3,371 tok/s", "Batched WMMA Prefill (pp)", "15–17 ms warm prefix-cache TTFT (580x)"),
        (VIOLET, "90.0% AIME 25", "Frontier Reasoning (xhigh)", "27/30 AIME · 86.0% GPQA · 98% 50-Task"),
        (AMBER, "320K Ctx + ViT", "All-In 15.92 GiB VRAM", "0.0388 KL vs BF16 · 0.45 GiB VRAM free"),
    ]
    for i, (acc, val, lbl, det) in enumerate(kpis):
        add_kpi_card(fig, 0.030 + i * (kpi_w + kpi_gap), kpi_y, kpi_w, kpi_h, acc, val, lbl, det)

    # Bottom-Left: Decode Throughput (tg) Across Context Length (4K -> 320K)
    add_card(
        fig, 0.030, 0.075, 0.460, 0.612,
        title="Decode Throughput (tg) Across Context Length",
        subtitle="Qwen4-35B-A3B EXL3-16GB: <9% drop across an 80x context expansion (4K -> 320K)",
    )
    ax1 = fig.add_axes([0.078, 0.155, 0.394, 0.440])
    style_axes(ax1, "both")
    ax1.set_xscale("log", base=2)

    ax1.plot(CTX_VALS, CTX_K3_80_TPS, color=EMERALD, marker="s", markersize=6.5, linewidth=2.4, label="MTP K=3 @ 80% Accept")
    ax1.plot(CTX_VALS, CTX_K3_70_TPS, color=CYAN, marker="o", markersize=6.5, linewidth=2.4, label="MTP K=3 @ 70% Accept")
    ax1.plot(CTX_VALS, CTX_M1_TPS, color=VIOLET, marker="^", markersize=6.5, linewidth=2.4, label="M=1 Raw Decode (No Spec)")

    # Endpoint annotations at 4K and 320K
    for series, col in [(CTX_K3_80_TPS, EMERALD), (CTX_K3_70_TPS, CYAN), (CTX_M1_TPS, VIOLET)]:
        ax1.annotate(f"{series[0]:.1f}", (CTX_VALS[0], series[0]), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.8, fontweight="bold", color=col)
        ax1.annotate(f"{series[-1]:.1f}", (CTX_VALS[-1], series[-1]), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.8, fontweight="bold", color=col)

    ax1.set_xlim(3000, 440000)
    ax1.set_xticks([4096, 16384, 32768, 65536, 131072, 327680])
    ax1.get_xaxis().set_major_formatter(mticker.FixedFormatter(["4K", "16K", "32K", "64K", "128K", "320K"]))
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_ylim(60, 272)
    ax1.set_yticks([75, 100, 125, 150, 175, 200, 225, 250])
    ax1.set_xlabel("Context Depth (Tokens, log2 scale)", fontsize=9.8, color=TEXT_SEC)
    ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=10.0, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="lower left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=8.8, labelcolor=TEXT_PRI,
    )
    leg1.get_frame().set_linewidth(0.9)
    fig.text(
        0.046, 0.090,
        "Measured via qwen4_server --benchmark --ctx N (40L HIP Graph + fdot2 QSA Top-512 + INT4 KV)",
        fontsize=8.5, color=TEXT_MUTED,
    )

    # Bottom-Right: Frontier Quality Scaling by Reasoning Effort
    add_card(
        fig, 0.510, 0.075, 0.460, 0.612,
        title="Frontier Quality Scaling by Reasoning Effort",
        subtitle="Qwen4-35B-A3B EXL3-16GB (550992c508) w/ exact QSA Indexer",
    )
    ax2 = fig.add_axes([0.556, 0.155, 0.398, 0.415])
    style_axes(ax2, "y")

    q_groups = ["AIME 2025\n(30)", "GPQA\nDiamond (50)", "LiveCodeBench\nv6 (30)", "50-Task\nMulti-Domain"]
    q_data = {
        "off (2K)":    [43.3, 74.0, 40.0, 92.0],
        "low (6K)":    [56.7, 80.0, 46.7, 92.0],
        "high (16K)":  [73.3, 84.0, 60.0, 94.0],
        "xhigh (32K)": [90.0, 86.0, 63.3, 98.0],
    }
    q_colors = [SLATE, CYAN, VIOLET, EMERALD]
    xg = np.arange(len(q_groups))
    w = 0.195
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for idx, (lbl, vals) in enumerate(q_data.items()):
        bars = ax2.bar(xg + offsets[idx], vals, w * 0.92, color=q_colors[idx], label=lbl, edgecolor="none")
        for b in bars:
            h = b.get_height()
            is_top = idx == 3
            ax2.text(
                b.get_x() + b.get_width() / 2, h + 1.8,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=8.3 if not is_top else 8.8,
                fontweight="bold" if is_top else "normal",
                color=EMERALD if is_top else TEXT_SEC,
            )

    ax2.set_xticks(xg)
    ax2.set_xticklabels(q_groups, fontsize=9.6, color=TEXT_PRI)
    ax2.set_ylabel("Accuracy / Pass Rate (%)", fontsize=10.0, color=TEXT_SEC)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])

    leg2 = ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4,
        frameon=True, facecolor=BG_CARD_DARK, edgecolor=BORDER_CARD,
        fontsize=8.7, labelcolor=TEXT_PRI, columnspacing=0.9, handletextpad=0.4,
    )
    leg2.get_frame().set_linewidth(0.9)
    fig.text(
        0.526, 0.090,
        "Official Qwen4 sampling: off (T=0.7, p=0.80, k=20, pen=1.5) · think (T=1.0, p=0.95, k=20)",
        fontsize=8.5, color=TEXT_MUTED,
    )

    save_fig(fig, "01_hero_speed_and_quality.png")


# ---------------------------------------------------------------------------
# Card 2: Context-Length Scaling: Prefill (pp), Decode (tg) & Prefix-Cache TTFT
# ---------------------------------------------------------------------------
def build_card_02() -> None:
    fig = new_canvas(
        "Context-Length Scaling: Prefill, Decode & Prefix Cache TTFT",
        "3:1 hybrid attention (30x O(1) DeltaNet + 10x QSA Top-512) sustains flat decode to 320K with 15–17 ms prefix-cache TTFT",
    )

    # Top-Left: Token Generation (tg) vs Context Depth (512 -> 320K)
    add_card(
        fig, 0.030, 0.475, 0.460, 0.392,
        title="Token Generation (tg) vs. Context Depth",
        subtitle="M=1, MTP K=3 curves (4K–320K) + live HTTP C=1 streaming decode (0.5K–32K)",
    )
    ax1 = fig.add_axes([0.078, 0.538, 0.394, 0.242])
    style_axes(ax1, "both")
    ax1.set_xscale("log", base=2)

    # Shaded sparse QSA region (>2048 tokens)
    ax1.axvspan(2048, 450000, color=VIOLET, alpha=0.06, zorder=1)
    ax1.axvline(2048, color=VIOLET, linestyle=":", linewidth=1.1, alpha=0.6)
    ax1.text(2350, 274, "QSA Sparse Top-512 Active (>2K ctx)", fontsize=8.0, color=VIOLET, fontweight="bold", va="top")

    ax1.plot(CTX_VALS, CTX_K3_80_TPS, color=EMERALD, marker="s", markersize=5.5, linewidth=2.1, label="MTP K=3 @ 80% Accept")
    ax1.plot(CTX_VALS, CTX_K3_70_TPS, color=CYAN, marker="o", markersize=5.5, linewidth=2.1, label="MTP K=3 @ 70% Accept")
    ax1.plot(CTX_VALS, CTX_M1_TPS, color=VIOLET, marker="^", markersize=5.5, linewidth=2.1, label="M=1 Raw Decode (No Spec)")
    ax1.plot(HTTP_PROMPT_TOKS, HTTP_LIVE_TG_TOKS, color=AMBER, marker="D", markersize=5.5, linewidth=1.8, linestyle="--",
             label="Live HTTP tg (cold prose, ~57% acc)")

    ax1.annotate(f"{CTX_K3_80_TPS[0]:.1f}", (CTX_VALS[0], CTX_K3_80_TPS[0]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)
    ax1.annotate(f"{CTX_K3_80_TPS[-1]:.1f}", (CTX_VALS[-1], CTX_K3_80_TPS[-1]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)
    ax1.annotate(f"{CTX_M1_TPS[-1]:.1f}", (CTX_VALS[-1], CTX_M1_TPS[-1]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.0, fontweight="bold", color=VIOLET)
    ax1.annotate(f"{HTTP_LIVE_TG_TOKS[0]:.1f}", (HTTP_PROMPT_TOKS[0], HTTP_LIVE_TG_TOKS[0]), textcoords="offset points", xytext=(4, 7), ha="left", fontsize=8.0, fontweight="bold", color=AMBER)

    ax1.set_xlim(320, 450000)
    ax1.set_xticks([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 327680])
    ax1.get_xaxis().set_major_formatter(mticker.FixedFormatter(["0.5K", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "320K"]))
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_ylim(50, 286)
    ax1.set_yticks([50, 100, 150, 200, 250])
    ax1.set_ylabel("Decode (tok/s)", fontsize=9.3, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="lower left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=7.6, labelcolor=TEXT_PRI, ncol=2, columnspacing=0.8,
    )
    leg1.get_frame().set_linewidth(0.8)

    # Bottom-Left: Prompt Processing (pp) vs Prompt Length (512 -> 32K)
    add_card(
        fig, 0.030, 0.075, 0.460, 0.376,
        title="Prompt Processing (pp) vs. Prompt Length",
        subtitle="Batched WMMA chunked prefill (M=256/512) measured over HTTP /v1/completions",
    )
    ax2 = fig.add_axes([0.078, 0.135, 0.394, 0.228])
    style_axes(ax2, "both")
    ax2.set_xscale("log", base=2)

    ax2.plot(HTTP_PROMPT_TOKS, HTTP_PP_TOKS, color=CYAN, marker="o", markersize=6.8, linewidth=2.4, label="Batched WMMA Prefill (pp)")
    ax2.fill_between(HTTP_PROMPT_TOKS, HTTP_PP_TOKS, color=CYAN, alpha=0.14)

    pp_offs = [(8, 8), (0, 9), (0, -15), (0, 9), (0, 9), (0, 9), (-6, -15)]
    for i, (px, py) in enumerate(zip(HTTP_PROMPT_TOKS, HTTP_PP_TOKS)):
        dx, dy = pp_offs[i]
        ax2.annotate(
            f"{py:,.0f}", (px, py), textcoords="offset points", xytext=(dx, dy),
            ha="center", fontsize=8.4, fontweight="bold",
            color=EMERALD if py == max(HTTP_PP_TOKS) else TEXT_PRI,
        )

    ax2.set_xlim(340, 44000)
    ax2.set_xticks([512, 1024, 2048, 4096, 8192, 16384, 32768])
    ax2.get_xaxis().set_major_formatter(mticker.FixedFormatter(["512", "1K", "2K", "4K", "8K", "16K", "32K"]))
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_ylim(0, 4150)
    ax2.set_yticks([0, 1000, 2000, 3000, 4000])
    ax2.set_xlabel("Prompt Length (Tokens, log2 scale)", fontsize=9.3, color=TEXT_SEC)
    ax2.set_ylabel("Prefill (tok/s)", fontsize=9.3, color=TEXT_SEC)

    # Right Card (full height): Cold Prefill vs Warm Prefix-Cache TTFT
    add_card(
        fig, 0.510, 0.075, 0.460, 0.792,
        title="Time-to-First-Token (TTFT): Cold vs. Warm Prefix Cache",
        subtitle="Effort-invariant Tier 1 snapshots cut 32K TTFT from 9.4s to 16.2 ms (580.0x)",
    )
    ax3 = fig.add_axes([0.595, 0.195, 0.356, 0.565])
    style_axes(ax3, "x")
    ax3.set_xscale("log", base=10)

    y3 = np.arange(len(HTTP_PROMPT_TOKS))
    h3 = 0.34
    ax3.barh(y3 - h3 / 2, HTTP_COLD_TTFT_MS, h3, color=SLATE, edgecolor="#64748B", linewidth=0.8, label="Cold Prefill TTFT (0% cache)")
    ax3.barh(y3 + h3 / 2, HTTP_WARM_TTFT_MS, h3, color=EMERALD, edgecolor="none", label="Warm Prefix-Cache Hit (Tier 1)")

    for i in range(len(HTTP_PROMPT_TOKS)):
        c_ms = HTTP_COLD_TTFT_MS[i]
        w_ms = HTTP_WARM_TTFT_MS[i]
        sp = HTTP_CACHE_SPEEDUP[i]
        c_lbl = f"{c_ms:,.0f} ms ({c_ms/1000:.1f}s)" if c_ms >= 1000 else f"{c_ms:.0f} ms"
        ax3.text(c_ms * 1.15, y3[i] - h3 / 2, c_lbl, va="center", ha="left", fontsize=8.5, fontweight="bold", color=TEXT_PRI)
        ax3.text(w_ms * 1.15, y3[i] + h3 / 2, f"{w_ms:.1f} ms  ({sp:.1f}x faster)", va="center", ha="left", fontsize=8.5, fontweight="bold", color=EMERALD)

    ax3.set_yticks(y3)
    ax3.set_yticklabels(HTTP_PROMPT_LABELS, fontsize=9.1, color=TEXT_PRI)
    ax3.invert_yaxis()
    ax3.set_xlim(8, 95000)
    ax3.set_xticks([10, 100, 1000, 10000])
    ax3.get_xaxis().set_major_formatter(mticker.FixedFormatter(["10 ms", "100 ms", "1 s", "10 s"]))
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax3.set_xlabel("Time-to-First-Token (ms, log10 scale · Lower Is Better)", fontsize=9.4, color=TEXT_SEC)
    leg3 = ax3.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2,
        frameon=True, facecolor=BG_CARD_DARK, edgecolor=BORDER_CARD,
        fontsize=8.6, labelcolor=TEXT_PRI, columnspacing=1.0,
    )
    leg3.get_frame().set_linewidth(0.8)

    banner = FancyBboxPatch(
        (0.526, 0.095), 0.428, 0.052,
        boxstyle="round,pad=0.0,rounding_size=0.009",
        transform=fig.transFigure, facecolor=BG_CARD_DARK, edgecolor=EMERALD, linewidth=1.0, zorder=2,
    )
    fig.patches.append(banner)
    fig.text(
        0.740, 0.121,
        "Tier 1 Restore: 0.038 ms avg · 97.6% Engram RAM Hit Rate · 100% Follow-up Cache Hit",
        fontsize=8.9, fontweight="bold", color=EMERALD, ha="center", va="center",
    )

    save_fig(fig, "02_speed_context_and_prefill.png")


# ---------------------------------------------------------------------------
# Card 3: Real-World Workload Profile & Speculative Scaling (C=1)
# ---------------------------------------------------------------------------
def build_card_03() -> None:
    fig = new_canvas(
        "Real-World Workload Throughput & Speculative Decoding Profile",
        "Single-user (C=1) live --eval benchmarks across 5 task families on Qwen4-35B-A3B & Cyber-Frost-35B EXL3-16GB",
    )

    # Left Card (full height): Per-Task Throughput & Acceptance Rate
    add_card(
        fig, 0.030, 0.075, 0.480, 0.792,
        title="Per-Workload Live Decode Speed & MTP Accept Rate",
        subtitle="All 5 --eval benchmark prompts (C=1 interactive, default auto K + recovery)",
    )
    ax1 = fig.add_axes([0.122, 0.135, 0.370, 0.610])
    style_axes(ax1, "x")

    y1 = np.arange(len(TASKS_5))
    h1 = 0.19
    offs1 = [-1.5 * h1, -0.5 * h1, 0.5 * h1, 1.5 * h1]
    series1 = [
        ("Qwen4 Greedy (200.6)", TASK_QWEN_GREEDY_TPS, TASK_QWEN_GREEDY_ACC, "#60A5FA"),
        ("Qwen4 Stoch (187.4)", TASK_QWEN_STOCH_TPS, TASK_QWEN_STOCH_ACC, CYAN),
        ("Cyber-Frost Greedy (200.1)", TASK_CYBER_GREEDY_TPS, TASK_CYBER_GREEDY_ACC, VIOLET),
        ("Cyber-Frost Stoch (194.1)", TASK_CYBER_STOCH_TPS, TASK_CYBER_STOCH_ACC, EMERALD),
    ]
    for idx, (lbl, tps, acc, col) in enumerate(series1):
        ax1.barh(y1 + offs1[idx], tps, h1 * 0.92, color=col, label=lbl)
        for j in range(5):
            ax1.text(
                tps[j] + 3.5, y1[j] + offs1[idx],
                f"{tps[j]:.1f} ({acc[j]:.1f}%)" if acc[j] < 100.0 else f"{tps[j]:.1f} (100%)",
                va="center", ha="left", fontsize=8.2, fontweight="bold", color=col,
            )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(TASKS_5, fontsize=9.3, color=TEXT_PRI)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 345)
    ax1.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax1.set_xlabel("Live Decode Speed (tok/s) & MTP Accept Rate", fontsize=9.6, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2,
        frameon=True, facecolor=BG_CARD_DARK, edgecolor=BORDER_CARD,
        fontsize=8.3, labelcolor=TEXT_PRI, columnspacing=0.9,
    )
    leg1.get_frame().set_linewidth(0.8)

    # Top-Right Card: Effective Speed vs MTP Acceptance Rate
    add_card(
        fig, 0.530, 0.475, 0.440, 0.392,
        title="Speculative Speed vs. MTP Acceptance Rate (K=3)",
        subtitle="Expected tokens/step = 1 + a + a^2 + a^3 · measured live points overlaid",
    )
    ax2 = fig.add_axes([0.580, 0.535, 0.372, 0.245])
    style_axes(ax2, "both")

    a_pct = np.linspace(0.0, 100.0, 201)
    a = a_pct / 100.0
    e_toks = 1.0 + a + a**2 + a**3
    tps_4k = 1000.0 * e_toks / 12.71
    tps_320k = 1000.0 * e_toks / 13.56

    ax2.plot(a_pct, tps_4k, color=CYAN, linewidth=2.3, label="K=3 Curve @ 4K ctx (12.71 ms/step)")
    ax2.plot(a_pct, tps_320k, color=VIOLET, linewidth=2.1, linestyle="--", label="K=3 Curve @ 320K ctx (13.56 ms/step)")
    ax2.axhline(118.0, color=SLATE, linestyle=":", linewidth=1.3, label="M=1 No-Spec Baseline (118.0 @ 4K)")

    # Overlay measured live operating points
    pts = [
        (72.3, 200.6, "Qwen4 Greedy\n200.6 (72.3%)", (-86, 18), CYAN),
        (71.0, 187.4, "Qwen4 Stoch\n187.4 (71.0%)", (-64, -40), TEXT_PRI),
        (71.8, 194.1, "Cyber Stoch\n194.1 (71.8%)", (24, -22), EMERALD),
        (84.4, 235.4, "XML Tool Call\n235.4 (84.4%)", (-86, 16), AMBER),
    ]
    for px, py, lbl, (dx, dy), col in pts:
        ax2.scatter([px], [py], color=col, s=55, zorder=6, edgecolors=BG_FIG, linewidths=1.0)
        ax2.annotate(
            lbl, (px, py), textcoords="offset points", xytext=(dx, dy),
            fontsize=7.8, fontweight="bold", color=col, zorder=7,
            bbox=dict(facecolor=BG_CARD, edgecolor="none", pad=0.5),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.8),
        )

    ax2.set_xlim(25, 103)
    ax2.set_ylim(85, 345)
    ax2.set_yticks([100, 150, 200, 250, 300])
    ax2.set_xlabel("MTP Token Acceptance Rate (%)", fontsize=9.2, color=TEXT_SEC)
    ax2.set_ylabel("Effective tok/s", fontsize=9.2, color=TEXT_SEC)
    leg2 = ax2.legend(
        loc="upper left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=7.6, labelcolor=TEXT_PRI,
    )
    leg2.get_frame().set_linewidth(0.8)

    # Bottom-Right Card: Decode Step Latency Anatomy @ 320K Context
    add_card(
        fig, 0.530, 0.075, 0.440, 0.376,
        title="Decode Step Latency Anatomy (@ 320K Context)",
        subtitle="Measured at pos=327,675 · 1.16x M=1 time verifies 4 tokens in parallel",
    )
    ax3 = fig.add_axes([0.635, 0.160, 0.316, 0.195])
    style_axes(ax3, "x")

    anat_labels = [
        "K=3 Full Spec Step\n(Draft 3 + Verify 4)",
        "M=4 Verify Batch\n(40L HIP Graph)",
        "M=1 Raw Decode\n(40L HIP Graph)",
        "MTP Draft Layer\n(1x mtp.layers.0)",
    ]
    anat_ms = [13.56, 10.74, 9.24, 0.94]
    anat_cols = [EMERALD, VIOLET, CYAN, AMBER]
    anat_notes = [
        "13.56 ms  (187–295 tok/s)",
        "10.74 ms  (1.16x of M=1)",
        "9.24 ms  (108.2 tok/s)",
        "0.94 ms  (0.10x of M=1)",
    ]
    y3 = np.arange(len(anat_labels))
    ax3.barh(y3, anat_ms, height=0.58, color=anat_cols)
    for i, (ms, note) in enumerate(zip(anat_ms, anat_notes)):
        ax3.text(ms + 0.35, y3[i], note, va="center", ha="left", fontsize=8.4, fontweight="bold", color=anat_cols[i])

    ax3.set_yticks(y3)
    ax3.set_yticklabels(anat_labels, fontsize=8.7, color=TEXT_PRI)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 23.5)
    ax3.set_xticks([0, 5, 10, 15, 20])
    ax3.set_xlabel("Step Latency (ms · Lower Is Better)", fontsize=9.1, color=TEXT_SEC)

    fig.text(
        0.546, 0.092,
        "Memory-BW bound on RX 9070 XT 640 GB/s GDDR6: EXL3 2.67 bpw active ~1.8 GB/step (~10x smaller than dense 35B)",
        fontsize=8.2, color=TEXT_MUTED,
    )

    save_fig(fig, "03_speed_workloads_and_speculative.png")


# ---------------------------------------------------------------------------
# Card 4: Single-GPU 16 GB Memory Scaling & System Verification
# ---------------------------------------------------------------------------
def build_card_04() -> None:
    fig = new_canvas(
        "Single-GPU 16 GB Memory Scaling & System Verification",
        "INT4 Paged KV + QSA Indexer + O(1) DeltaNet fits 327,680 context + RealViT inside 15.92 GiB where FP16 KV OOMs past ~120K",
    )

    # Left Card (full height): VRAM Footprint vs Context Length (4K -> 320K)
    add_card(
        fig, 0.030, 0.075, 0.460, 0.792,
        title="VRAM Scaling vs. Context Length (4K -> 320K)",
        subtitle="Measured hipMemGetInfo footprint vs. standard FP16 KV cache projection",
    )
    ax1 = fig.add_axes([0.078, 0.155, 0.394, 0.595])
    style_axes(ax1, "both")

    # Use even categorical positions for clean readable stacked area progression
    xc = np.arange(len(CTX_VALS))
    os_arr = np.full(len(CTX_VALS), 0.79)
    wt_arr = np.full(len(CTX_VALS), 12.26)
    kv_arr = np.array(CTX_VRAM_TOTAL_USED) - os_arr - wt_arr
    tot_arr = np.array(CTX_VRAM_TOTAL_USED)

    # Standard FP16 KV comparison (11 full-attn layers * 2 * 2 heads * 256 dim * 2 B = 22,528 B/tok)
    base_non_kv = 0.79 + 12.26 + 0.35
    fp16_tot = base_non_kv + (np.array(CTX_VALS) * 22528.0) / (1024.0**3)

    ax1.stackplot(
        xc, os_arr, wt_arr, kv_arr,
        labels=["OS / HIP Runtime (0.79 GiB)", "40L EXL3 + 12/07 MTP Weights (12.26 GiB)", "INT4 Paged KV + QSA + Scratch (0.38–2.42 GiB)"],
        colors=[SLATE, CYAN, VIOLET], alpha=0.88, zorder=2,
    )
    ax1.plot(xc, tot_arr, color=EMERALD, marker="o", markersize=6.0, linewidth=2.2, zorder=4, label="Measured Total Used (0.45 GiB Free @ 320K)")
    ax1.plot(xc, fp16_tot, color=ROSE, linestyle="--", marker="x", markersize=6.5, linewidth=2.2, zorder=4, label="Standard FP16 KV Projection (OOM > ~120K)")
    ax1.fill_between(xc, 15.92, np.maximum(fp16_tot, 15.92), color=ROSE, alpha=0.14, zorder=1.5)

    ax1.axhline(15.92, color=AMBER, linestyle="--", linewidth=1.6, zorder=5)
    ax1.text(0.05, 16.18, "RX 9070 XT 16 GB VRAM Limit (15.92 GiB)", fontsize=8.8, fontweight="bold", color=AMBER)

    ax1.annotate(
        "FP16 KV: 20.28 GiB\n(+4.36 GiB OOM!)",
        xy=(6, fp16_tot[-1]), xytext=(4.05, 19.3),
        fontsize=8.4, fontweight="bold", color=ROSE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_CARD_DARK, edgecolor=ROSE, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.1),
        zorder=6,
    )
    ax1.annotate(
        "320K INT4: 15.47 GiB\n(0.45 GiB Free)",
        xy=(6, tot_arr[-1]), xytext=(3.85, 14.35),
        fontsize=8.4, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_CARD_DARK, edgecolor=EMERALD, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.1),
        zorder=6,
    )

    ax1.set_xticks(xc)
    ax1.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "320K"], fontsize=9.6, color=TEXT_PRI)
    ax1.set_xlim(-0.15, 6.25)
    ax1.set_ylim(0, 22.0)
    ax1.set_yticks([0, 4, 8, 12, 15.92, 20])
    ax1.set_yticklabels(["0", "4", "8", "12", "15.92", "20"])
    ax1.set_xlabel("Allocated Context Window (Tokens)", fontsize=9.6, color=TEXT_SEC)
    ax1.set_ylabel("GPU VRAM Footprint (GiB)", fontsize=9.8, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="lower left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=7.9, labelcolor=TEXT_PRI,
    )
    leg1.get_frame().set_linewidth(0.85)
    fig.text(
        0.046, 0.090,
        "O(1) DeltaNet recurrent state (30 layers) stays ~61 MiB across all context lengths",
        fontsize=8.5, color=TEXT_MUTED,
    )

    # Top-Right Card: All-In 16 GB VRAM Snapshot
    add_card(
        fig, 0.510, 0.545, 0.460, 0.322,
        title="All-In 16 GB VRAM Snapshot (320K Ctx + RealViT)",
        subtitle="15.92 GiB total GDDR6 · 0.45 GiB free headroom · zero GTT spillover",
    )
    ax2 = fig.add_axes([0.528, 0.700, 0.424, 0.072])
    ax2.set_zorder(3)
    ax2.set_facecolor(BG_CARD)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_yticks([])
    ax2.set_xticks([0, 4, 8, 12, 15.92])
    ax2.set_xticklabels(["0", "4 GiB", "8 GiB", "12 GiB", "15.92 GiB"], fontsize=8.4, color=TEXT_MUTED)
    ax2.tick_params(axis="x", length=3, pad=2)
    ax2.set_xlim(0, 15.92)
    ax2.set_ylim(0, 1.0)

    left = 0.0
    for lbl, val, col in VRAM_SEGMENTS:
        ax2.barh(0.5, val, left=left, height=0.68, color=col, edgecolor=BG_CARD, linewidth=1.5)
        if val >= 2.0:
            ax2.text(left + val / 2.0, 0.5, f"{val:.2f} GiB", ha="center", va="center",
                     fontsize=9.3, fontweight="bold", color=BG_FIG)
        left += val

    row_x = [0.528, 0.748, 0.528, 0.748]
    row_y = [0.635, 0.635, 0.602, 0.602]
    for i, (lbl, val, col) in enumerate(VRAM_SEGMENTS):
        sw = FancyBboxPatch(
            (row_x[i], row_y[i] - 0.007), 0.011, 0.016,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=2,
        )
        fig.patches.append(sw)
        fig.text(row_x[i] + 0.016, row_y[i], f"{lbl}: {val:.2f} GiB",
                 fontsize=8.6, fontweight="bold", color=TEXT_PRI, va="center")

    fig.text(
        0.528, 0.567,
        "Host/NVMe Offload: 38.15 GiB NVMe Engram (8 GiB S3-FIFO) · 0.95 GiB Pinned Embed · 0.83 GiB ViT (58.5 MiB transient)",
        fontsize=8.1, color=TEXT_SEC, va="center",
    )

    # Bottom-Right Card: Hardware/Software Spec Sheet & Verification Matrix
    add_card(
        fig, 0.510, 0.075, 0.460, 0.450,
        title="System Spec Sheet & Lossless Verification",
        subtitle="Exact runtime environment, model configuration, and C++/HTTP test coverage",
    )

    specs = [
        ("GPU Hardware", "RX 9070 XT 16 GB · 640 GB/s", "gfx1201 · RDNA 4 · 64 CUs", CYAN),
        ("ROCm Stack", "ROCm 10.1.0 (HIP 7.16)", "AMD Clang 24 · Linux 7.0", CYAN),
        ("Quantization", "EXL3 2.67 bpw + 12/07 MTP", "Mixed 2/3/4 routed · 6 bpw dense", EMERALD),
        ("Engine Core", "C++20 / HIP Graphs", "WMMA prefill · 2-stage radix", EMERALD),
        ("Long Context", "327,680 ctx INT4 + QSA", "Top-512 sparse · Effort-inv cache", VIOLET),
        ("API & Vision", "OpenAI / Anthropic / ViT", "Pinned host ViT · layer-streamed", AMBER),
    ]
    for idx, (name, val, sub, col) in enumerate(specs):
        col_i = idx % 2
        row_i = idx // 2
        bx = 0.525 + col_i * 0.220
        by = 0.402 - row_i * 0.056
        bw_box, bh_box = 0.212, 0.048
        box = FancyBboxPatch(
            (bx, by), bw_box, bh_box,
            boxstyle="round,pad=0.0,rounding_size=0.007",
            transform=fig.transFigure, facecolor=BG_CARD_DARK, edgecolor=BORDER_CARD, linewidth=0.85, zorder=2,
        )
        fig.patches.append(box)
        fig.text(bx + 0.008, by + bh_box - 0.011, name, fontsize=8.3, fontweight="bold", color=col, va="top")
        fig.text(bx + bw_box - 0.008, by + bh_box - 0.011, val, fontsize=8.1, fontweight="bold", color=TEXT_PRI, va="top", ha="right", family="monospace")
        fig.text(bx + 0.008, by + 0.008, sub, fontsize=7.9, color=TEXT_SEC, va="bottom")

    vbox = FancyBboxPatch(
        (0.525, 0.093), 0.432, 0.180,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure, facecolor="#0B1F1C", edgecolor=EMERALD, linewidth=1.2, zorder=2,
    )
    fig.patches.append(vbox)
    fig.text(0.538, 0.256, "VERIFICATION: ALL 10 C++ SUITES + 320K VISION HTTP PASS",
             fontsize=9.3, fontweight="bold", color=EMERALD, va="top", family="monospace")
    vlines = [
        "• Stoch Spec Verify: [DEVMETA_SPEC] parity=OK, TVD=0.0116 (< 0.025)",
        "• QSA Top-512 Union: [QSA_M4_PER_TOK] rel_l2=2.7e-4, cos=1.0000000",
        "• RealViT Streaming: [VIT_STREAMING] max_abs=0.0000, cos=1.0000000",
        "• 320K + Vision HTTP /v1/completions: HTTP 200 (0.45 GiB free)",
        "• Zero-Spill Kernels: DeltaNet (0B), Sampling (0B), MoE Dedup (0B)",
        "• Suites: exl3, phase2-4, tok, api_core/cache/compat, vision PASS",
    ]
    for j, vl in enumerate(vlines):
        fig.text(0.538, 0.228 - j * 0.023, vl, fontsize=8.1, color=TEXT_PRI, va="top", family="monospace")

    save_fig(fig, "04_memory_scaling_and_specs.png")


# ---------------------------------------------------------------------------
# Card 5: Frontier Quality Benchmarks & Test-Time Compute Scaling
# ---------------------------------------------------------------------------
def build_card_05() -> None:
    fig = new_canvas(
        "Frontier Quality Benchmarks & Test-Time Compute Scaling",
        "Qwen4-35B-A3B EXL3-16GB (2.67 bpw, 550992c508) w/ exact dynamic QSA Indexer across 110 official competition tasks",
    )

    add_card(
        fig, 0.030, 0.075, 0.540, 0.792,
        title="Official Competition Suites Across 4 Reasoning Efforts",
        subtitle="Official Qwen4 sampling: off (T=0.7, p=0.80, k=20, pen=1.5) · think (T=1.0, p=0.95, k=20)",
    )
    ax1 = fig.add_axes([0.075, 0.215, 0.478, 0.525])
    style_axes(ax1, "y")

    eff_labels = ["off (2K)", "low (6K)", "high (16K+QSA)", "xhigh (32K+QSA)"]
    eff_colors = [SLATE, CYAN, VIOLET, EMERALD]
    xg = np.arange(len(COMP_SUITES))
    w = 0.195
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for idx, eff in enumerate(EFFORTS):
        vals = COMP_PCT[eff]
        fracs = COMP_FRAC[eff]
        bars = ax1.bar(xg + offsets[idx], vals, w * 0.90, color=eff_colors[idx], label=eff_labels[idx])
        for j, b in enumerate(bars):
            h = b.get_height()
            is_top = idx == 3
            ax1.text(
                b.get_x() + b.get_width() / 2, h + 1.5,
                f"{h:.1f}%", ha="center", va="bottom",
                fontsize=8.6 if not is_top else 9.0,
                fontweight="bold", color=EMERALD if is_top else TEXT_PRI,
            )
            ax1.text(
                b.get_x() + b.get_width() / 2, h / 2.0,
                fracs[j], ha="center", va="center", rotation=90,
                fontsize=8.4, fontweight="bold",
                color=BG_FIG if idx in (1, 3) else TEXT_PRI,
            )

    ax1.set_xticks(xg)
    ax1.set_xticklabels(COMP_SUITES, fontsize=10.0, color=TEXT_PRI)
    ax1.set_ylabel("Pass Rate / Accuracy (%)", fontsize=10.2, color=TEXT_SEC)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])

    leg1 = ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
        frameon=True, facecolor=BG_CARD_DARK, edgecolor=BORDER_CARD,
        fontsize=8.8, labelcolor=TEXT_PRI, columnspacing=0.9, handletextpad=0.4,
    )
    leg1.get_frame().set_linewidth(0.9)

    callout = FancyBboxPatch(
        (0.048, 0.095), 0.504, 0.054,
        boxstyle="round,pad=0.0,rounding_size=0.009",
        transform=fig.transFigure, facecolor=BG_CARD_DARK, edgecolor=EMERALD, linewidth=1.0, zorder=2,
    )
    fig.patches.append(callout)
    fig.text(
        0.300, 0.122,
        "xhigh Accuracy on Completed (Non-Truncated):   AIME 96.4% (27/28) · GPQA 89.6% (43/48) · LCB v6 76.0% (19/25)",
        fontsize=9.3, fontweight="bold", color=EMERALD, ha="center", va="center",
    )

    add_card(
        fig, 0.590, 0.485, 0.380, 0.382,
        title="Test-Time Compute Scaling (Avg Tokens)",
        subtitle="At ~195 tok/s live decode: xhigh GPQA averages ~20s, AIME ~44s",
    )
    ax2 = fig.add_axes([0.638, 0.542, 0.315, 0.238])
    style_axes(ax2, "both")
    ax2.set_xscale("log")

    series_cfg = [
        ("AIME 2025", COMP_AVG_TOKS["aime25"], [COMP_PCT[e][0] for e in EFFORTS], CYAN, "o",
         [(8, -11), (-28, 9), (-44, 6), (-18, 9)]),
        ("GPQA Diamond", COMP_AVG_TOKS["gpqa"], [COMP_PCT[e][1] for e in EFFORTS], EMERALD, "s",
         [(8, -9), (6, 8), (-6, 9), (8, -5)]),
        ("LiveCodeBench v6", COMP_AVG_TOKS["lcb"], [COMP_PCT[e][2] for e in EFFORTS], VIOLET, "^",
         [(-10, -14), (6, -13), (6, -13), (-8, 9)]),
    ]
    eff_short = ["off", "low", "high", "xhigh"]

    for name, xs, y_vals, col, mk, offs in series_cfg:
        ax2.plot(xs, y_vals, color=col, marker=mk, markersize=6.8, linewidth=2.2, label=name)
        for k in range(4):
            dx, dy = offs[k]
            ax2.annotate(
                f"{eff_short[k]} {y_vals[k]:.0f}%",
                (xs[k], y_vals[k]),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=7.8, fontweight="bold" if k == 3 else "normal",
                color=col if k == 3 else TEXT_SEC,
            )

    ax2.set_xlim(430, 22000)
    ax2.set_xticks([500, 1000, 2000, 4000, 8000, 16000])
    ax2.get_xaxis().set_major_formatter(mticker.FixedFormatter(["0.5K", "1K", "2K", "4K", "8K", "16K"]))
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_ylim(30, 104)
    ax2.set_yticks([40, 60, 80, 100])
    ax2.set_xlabel("Avg Completion Tokens (log scale)", fontsize=9.2, color=TEXT_SEC)
    ax2.set_ylabel("Pass Rate (%)", fontsize=9.2, color=TEXT_SEC)
    leg2 = ax2.legend(
        loc="lower right", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=8.3, labelcolor=TEXT_PRI,
    )
    leg2.get_frame().set_linewidth(0.8)

    add_card(
        fig, 0.590, 0.075, 0.380, 0.385,
        title="LiveCodeBench v6 Difficulty Split (30 Tasks)",
        subtitle="10 Easy · 10 Medium · 10 Hard — execution-verified public+private tests",
    )
    ax3 = fig.add_axes([0.638, 0.132, 0.315, 0.240])
    style_axes(ax3, "y")

    xl = np.arange(len(EFFORTS))
    bw3 = 0.52
    e_arr = np.array(LCB_EASY)
    m_arr = np.array(LCB_MED)
    h_arr = np.array(LCB_HARD)

    ax3.bar(xl, e_arr, bw3, color=EMERALD, label="Easy (10)")
    ax3.bar(xl, m_arr, bw3, bottom=e_arr, color=CYAN, label="Medium (10)")
    ax3.bar(xl, h_arr, bw3, bottom=e_arr + m_arr, color=VIOLET, label="Hard (10)")

    for i in range(4):
        ax3.text(xl[i], e_arr[i] / 2.0, f"{e_arr[i]}E", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BG_FIG)
        ax3.text(xl[i], e_arr[i] + m_arr[i] / 2.0, f"{m_arr[i]}M", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BG_FIG)
        if h_arr[i] > 0:
            ax3.text(xl[i], e_arr[i] + m_arr[i] + h_arr[i] / 2.0, f"{h_arr[i]}H", ha="center", va="center",
                     fontsize=7.4 if h_arr[i] == 1 else 8.0, fontweight="bold", color=BG_FIG)
        tot = int(e_arr[i] + m_arr[i] + h_arr[i])
        ax3.text(xl[i], tot + 0.9, f"{tot}/30 ({100*tot/30:.1f}%)", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=EMERALD if i == 3 else TEXT_PRI)

    ax3.set_xticks(xl)
    ax3.set_xticklabels(["off (2K)", "low (6K)", "high (16K)", "xhigh (32K)"], fontsize=9.2, color=TEXT_PRI)
    ax3.set_ylabel("Problems Solved", fontsize=9.2, color=TEXT_SEC)
    ax3.set_ylim(0, 27.5)
    ax3.set_yticks([0, 5, 10, 15, 20, 25])
    leg3 = ax3.legend(
        loc="upper left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=8.2, labelcolor=TEXT_PRI, ncol=3, columnspacing=0.8,
    )
    leg3.get_frame().set_linewidth(0.8)

    save_fig(fig, "05_quality_frontier_efforts.png")


# ---------------------------------------------------------------------------
# Card 6: EXL3 Quantization Fidelity vs. BF16 & 50-Task Domain Accuracy
# ---------------------------------------------------------------------------
def build_card_06() -> None:
    fig = new_canvas(
        "EXL3 Quantization Fidelity vs. BF16 & 50-Task Domain Accuracy",
        "2.67 bpw mixed-precision MoE (12.99 GiB) preserves 94.26–94.41% Top-1 BF16 agreement and hits 49/50 (98.0%) on 4-domain suite",
    )

    add_card(
        fig, 0.030, 0.475, 0.455, 0.392,
        title="EXL3 Series Pareto: Assistant KL ↓ vs. GPU VRAM",
        subtitle="6 variants (2.0–4.0 bpw) measured directly against exact BF16 reference",
    )
    ax1 = fig.add_axes([0.084, 0.535, 0.382, 0.242])
    style_axes(ax1, "both")

    ax1.plot(EXL3_VRAM_GIB, EXL3_QWEN4_KL, color=CYAN, marker="o", markersize=6.5, linewidth=2.2, label="Qwen4-35B-A3B EXL3")
    ax1.plot(EXL3_VRAM_GIB, EXL3_CYBER_KL, color=EMERALD, marker="s", markersize=6.2, linewidth=2.2, label="Cyber-Frost-35B EXL3")

    ax1.axvline(15.92, color=AMBER, linestyle="--", linewidth=1.4, alpha=0.9)
    ax1.text(16.08, 0.048, "RX 9070 XT\n15.92 GiB Cap", fontsize=8.3, color=AMBER, fontweight="bold", va="center")

    ax1.scatter([12.99, 12.99], [0.03877, 0.02917], s=140, facecolors="none", edgecolors=AMBER, linewidths=2.0, zorder=5)
    ax1.annotate(
        "16GB Sweet Spot (2.67 bpw)\nQwen4: 0.0388 KL · 94.26% Top-1\nCyber-Frost: 0.0292 KL · 94.41% Top-1",
        xy=(12.99, 0.03877), xytext=(12.18, 0.058),
        fontsize=8.0, fontweight="bold", color=TEXT_PRI,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_CARD_DARK, edgecolor=AMBER, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2, connectionstyle="arc3,rad=0.18"),
    )

    bpw_offsets = [(6, 4), (4, 6), (-12, -16), (4, 6), (4, 6), (-26, 6)]
    for i, bpw in enumerate(EXL3_BPW_LABELS):
        dx, dy = bpw_offsets[i]
        y_ref = EXL3_CYBER_KL[i] if bpw == "2.67" else EXL3_QWEN4_KL[i]
        ax1.annotate(
            f"{bpw}b", (EXL3_VRAM_GIB[i], y_ref),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=8.0, color=AMBER if bpw == "2.67" else TEXT_SEC,
            fontweight="bold" if bpw == "2.67" else "normal",
        )

    ax1.set_xlim(9.8, 19.3)
    ax1.set_ylim(0.005, 0.086)
    ax1.set_xlabel("Model GPU VRAM Footprint (GiB)", fontsize=9.2, color=TEXT_SEC)
    ax1.set_ylabel("Assistant KL vs BF16 ↓", fontsize=9.2, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="upper right", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=8.2, labelcolor=TEXT_PRI,
    )
    leg1.get_frame().set_linewidth(0.8)

    add_card(
        fig, 0.030, 0.075, 0.455, 0.376,
        title="50-Task Multi-Domain Effort Suite (200 Runs)",
        subtitle="Avg total tokens: off 382 · low 433 · high 682 · xhigh 672 (0 truncations at high/xhigh)",
    )
    ax2 = fig.add_axes([0.084, 0.132, 0.382, 0.232])
    style_axes(ax2, "y")

    xc = np.arange(len(EVAL50_CATS))
    w2 = 0.195
    offs2 = [-1.5 * w2, -0.5 * w2, 0.5 * w2, 1.5 * w2]
    eff_cols = [SLATE, CYAN, VIOLET, EMERALD]
    for idx, eff in enumerate(EFFORTS):
        vals = EVAL50_PCT[eff]
        bars = ax2.bar(xc + offs2[idx], vals, w2 * 0.88, color=eff_cols[idx], label=eff)
        for j, b in enumerate(bars):
            h = b.get_height()
            is_top = idx == 3
            ax2.text(
                b.get_x() + b.get_width() / 2, h + 1.8,
                f"{h:.0f}" if h == 100.0 else f"{h:.1f}",
                ha="center", va="bottom",
                fontsize=6.9 if not is_top else 7.4,
                fontweight="bold" if is_top else "normal",
                color=EMERALD if is_top else TEXT_SEC,
            )

    ax2.set_xticks(xc)
    ax2.set_xticklabels(EVAL50_CATS, fontsize=9.2, color=TEXT_PRI)
    ax2.set_ylabel("Pass Rate (%)", fontsize=9.2, color=TEXT_SEC)
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 25, 50, 75, 100])
    leg2 = ax2.legend(
        loc="upper left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=8.1, labelcolor=TEXT_PRI, ncol=4, columnspacing=0.9,
    )
    leg2.get_frame().set_linewidth(0.8)

    add_card(
        fig, 0.505, 0.075, 0.465, 0.792,
        title="BF16 Fidelity Across 11 Domains (128,266 Tokens)",
        subtitle="Qwen4-35B-A3B-EXL3-16GB (2.67 bpw) vs. exact Qwen/Qwen4-35B-A3B BF16",
    )
    ax3 = fig.add_axes([0.625, 0.195, 0.326, 0.575])
    style_axes(ax3, "x")

    names = [d[0] for d in DOMAINS_11]
    kls = [d[1] for d in DOMAINS_11]
    top1s = [d[2] for d in DOMAINS_11]
    y_pos = np.arange(len(DOMAINS_11))

    bar_cols = [EMERALD if kl < 0.030 else (CYAN if kl <= 0.045 else (VIOLET if kl < 0.060 else AMBER)) for kl in kls]
    ax3.barh(y_pos, kls, height=0.62, color=bar_cols, edgecolor="none", zorder=2)
    ax3.axvline(0.03877, color=AMBER, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2.5)
    ax3.text(0.0410, -0.58, "Overall KL 0.0388", fontsize=8.5, color=AMBER, fontweight="bold", va="center", zorder=5)

    for i, (kl, t1) in enumerate(zip(kls, top1s)):
        ax3.text(
            kl + 0.0022, i, f"{kl:.4f}  ({t1:.1f}% Top-1)",
            va="center", ha="left", fontsize=8.7, fontweight="bold", color=TEXT_PRI, zorder=5,
            bbox=dict(facecolor=BG_CARD, edgecolor="none", pad=0.7),
        )

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names, fontsize=9.2, color=TEXT_PRI, family="monospace")
    ax3.set_ylim(10.6, -1.0)
    ax3.set_xlim(0, 0.140)
    ax3.set_xticks([0.00, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax3.set_xlabel("KL Divergence vs BF16 (Lower Is Better)", fontsize=9.6, color=TEXT_SEC)

    banner = FancyBboxPatch(
        (0.522, 0.095), 0.431, 0.052,
        boxstyle="round,pad=0.0,rounding_size=0.009",
        transform=fig.transFigure, facecolor=BG_CARD_DARK, edgecolor=CYAN, linewidth=1.0, zorder=2,
    )
    fig.patches.append(banner)
    fig.text(
        0.7375, 0.121,
        "Overall (128,266 tok): EXL3 PPL 2.291 vs BF16 2.300 · KL 0.03877 (-20.1% vs v1) · Top-1 94.26%",
        fontsize=9.1, fontweight="bold", color=CYAN, ha="center", va="center",
    )

    save_fig(fig, "06_quality_domains_and_quant_fidelity.png")


def main() -> None:
    build_card_01()
    build_card_02()
    build_card_03()
    build_card_04()
    build_card_05()
    build_card_06()


if __name__ == "__main__":
    main()
