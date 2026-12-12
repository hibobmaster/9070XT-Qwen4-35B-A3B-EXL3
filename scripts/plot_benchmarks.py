#!/usr/bin/env python3
"""
Generate 6 publication-grade 2400x1350 (16:9) Inference Speed & Quality benchmark
cards styled for Hugging Face model cards and X (Twitter).

Speed and memory measurements come from benchmarks/inference.json. The quality
suites and checkpoint fidelity measurements retain their original provenance.

Usage:
    uv run --with matplotlib --with pillow python3 scripts/plot_benchmarks.py
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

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
DATA = json.loads((OUT_DIR / "inference.json").read_text())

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
TEXT_MUTED = "#899AB2"

CYAN = "#38BDF8"       # Primary speed / Qwen4 / low effort / FP16 reference
EMERALD = "#34D399"    # Peak speed / Cyber-Frost / xhigh / Warm Prefix Cache
VIOLET = "#A78BFA"     # 320K QSA / high effort / KV cache
AMBER = "#FBBF24"      # 16 GB sweet spot / VRAM limit / highlights
SLATE = "#52627A"      # Cold prefill / baseline / off effort
ROSE = "#FB7185"       # OOM FP16 KV comparison

FOOTER_TEXT = (
    "AMD RX 9070 XT 16 GB (gfx1201) · Core Ultra 5 230F · 22 GiB RAM · ROCm 10.1.0 (HIP 7.16) · "
    f"Qwen4-HIP {DATA['engine']}"
)
QUALITY_FOOTER = (
    "Historical quality results · Qwen4-35B-A3B EXL3-16GB · Checkpoint 550992c508 · "
    f"Quality suites were not rerun for engine {DATA['engine']}"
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

# Independent processes for each checkpoint and sampling mode. Compute
# overall throughput from the reported summaries, never a mean of task rates.
def overall(mode, metric="tps"):
    return median(run[metric] for run in DATA[mode])


def per_task(mode, metric):
    return np.median([run[metric] for run in DATA[mode]], axis=0)


CTX = DATA["context"]
CTX_VALS = [r["tokens"] for r in CTX]
CTX_M1_TPS = [r["decode_tps"] for r in CTX]
CTX_K3_70_TPS = [r["tps_70"] for r in CTX]
CTX_K3_80_TPS = [r["tps_80"] for r in CTX]
FIRST, LAST = CTX[0], CTX[-1]

HTTP = DATA["http"]
METRICS = DATA["http_metrics"]
HTTP_PROMPT_TOKS = [r["tokens"] for r in HTTP]
HTTP_PROMPT_LABELS = [f"{n:,} tokens" for n in HTTP_PROMPT_TOKS]
HTTP_PP_TOKS = [1000 * r["tokens"] / r["cold_ms"] for r in HTTP]
HTTP_COLD_TTFT_MS = [r["cold_ms"] for r in HTTP]
HTTP_WARM_TTFT_MS = [r["warm_ms"] for r in HTTP]
HTTP_CACHE_SPEEDUP = [r["cold_ms"] / r["warm_ms"] for r in HTTP]
HTTP_LIVE_TG_TOKS = [r["decode_tps"] for r in HTTP]
TASKS_5 = [
    "Factual QA", "Multi-step\nmath", "Python code", "Tool call\n(XML)", "Algebra\n(low effort)",
]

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

# Each token has 11 layers of KV (2 heads, 256 elements each for K and
# V) plus a 144-byte QSA index entry per four tokens per layer.
KV_ELEMENTS = 11 * 2 * 2 * 256
KV_INT4_BYTES = KV_ELEMENTS // 32 * 18
QSA_BYTES = 11 * 144 / 4
TOTAL_GIB = METRICS["total_gib"]
FREE_GIB = METRICS["server_free_gib"]
CTX_VRAM_TOTAL_USED = np.array([TOTAL_GIB - r["free_gib"] for r in CTX])
KV_GIB = np.array(CTX_VALS) * KV_INT4_BYTES / 2**30
IDX_GIB = np.array(CTX_VALS) * QSA_BYTES / 2**30
FP16_GIB = CTX_VRAM_TOTAL_USED - KV_GIB + np.array(CTX_VALS) * KV_ELEMENTS * 2 / 2**30
VRAM_SEGMENTS = [
    ("Weights, runtime and other use", TOTAL_GIB - FREE_GIB - KV_GIB[-1] - IDX_GIB[-1], CYAN),
    ("INT4 keys and values", KV_GIB[-1], VIOLET),
    ("QSA index", IDX_GIB[-1], AMBER),
    ("Free after HTTP sweep", FREE_GIB, EMERALD),
]


# ---------------------------------------------------------------------------
# Shared Layout & Drawing Helpers
# ---------------------------------------------------------------------------
def new_canvas(title: str, subtitle: str, footer: str = FOOTER_TEXT) -> plt.Figure:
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
    fig.text(0.030, 0.029, footer, fontsize=8.6, color=TEXT_MUTED, family="monospace", va="center")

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
        "Qwen4-35B on one RX 9070 XT",
        "Live decode across five prompts · Cold and cached prompt processing · Historical quality scores",
    )

    greedy = overall("qwen_greedy")
    sampled = overall("qwen_sampled")
    latency = overall("qwen_greedy", "algebra_ttft_ms")
    old_latency = overall("baseline_greedy", "algebra_ttft_ms")
    kpi_y, kpi_h, kpi_w, kpi_gap = 0.715, 0.155, 0.222, 0.0173
    kpis = [
        (CYAN, f"{greedy:.1f} tok/s", "Greedy decode", f"{overall('qwen_greedy', 'accept_pct'):.1f}% of draft tokens accepted"),
        (EMERALD, f"{sampled:.1f} tok/s", "Sampled decode", f"{overall('qwen_sampled', 'accept_pct'):.1f}% of draft tokens accepted"),
        (VIOLET, f"{latency:.1f} ms", "Time to first token", f"47-token prompt · down from {old_latency:.1f} ms"),
        (AMBER, f"{max(HTTP_PP_TOKS):,.0f} tok/s", "Peak cold prefill", f"{HTTP_PROMPT_TOKS[np.argmax(HTTP_PP_TOKS)]:,} tokens · HTTP completions"),
    ]
    for i, (acc, val, lbl, det) in enumerate(kpis):
        add_kpi_card(fig, 0.030 + i * (kpi_w + kpi_gap), kpi_y, kpi_w, kpi_h, acc, val, lbl, det)

    add_card(
        fig, 0.030, 0.075, 0.460, 0.612,
        title="Live decode throughput",
        subtitle="Median of three runs per mode · 320K context allocation · Prefix cache disabled",
    )
    ax1 = fig.add_axes([0.095, 0.185, 0.373, 0.355])
    style_axes(ax1, "x")
    for i, (name, after, color) in enumerate([("greedy", greedy, CYAN), ("sampled", sampled, EMERALD)]):
        before = overall("baseline_" + name)
        y = 1 - i
        ax1.barh(y + 0.17, before, height=0.28, color=SLATE)
        ax1.barh(y - 0.17, after, height=0.28, color=color)
        ax1.text(before - 6, y + 0.17, f"{before:.1f}", ha="right", va="center",
                 color=TEXT_PRI, fontsize=10, fontweight="bold")
        ax1.text(after - 6, y - 0.17, f"{after:.1f}", ha="right", va="center",
                 color=BG_FIG, fontsize=10, fontweight="bold")
        ax1.text(after + 5, y - 0.17, f"+{(after/before - 1):.1%}", va="center",
                 color=color, fontsize=10.5, fontweight="bold")
    ax1.set_yticks([1, 0], ["Greedy", "Sampled"])
    ax1.set_xlim(0, 326)
    ax1.set_ylim(-0.53, 1.53)
    ax1.set_xlabel("Decode throughput (tokens per second)", fontsize=9.8)
    for x, col, label in [(0.103, SLATE, f"Baseline   {DATA['baseline']}"),
                          (0.272, CYAN, f"Optimized   {DATA['engine']}")]:
        if col == CYAN:
            fig.text(x - 0.010, 0.57, "■", va="center", color=EMERALD, fontsize=15)
        fig.text(x, 0.57, "■", va="center", color=col, fontsize=15)
        fig.text(x + 0.016, 0.57, label, va="center", color=TEXT_PRI, fontsize=9.5)
    fig.text(0.046, 0.098, "The engine keeps verified tokens after a rejection and avoids replaying them.",
             fontsize=9.0, color=TEXT_MUTED)

    # Bottom-Right: Frontier Quality Scaling by Reasoning Effort
    add_card(
        fig, 0.510, 0.075, 0.460, 0.612,
        title="Quality by reasoning effort",
        subtitle="Earlier results for checkpoint 550992c508 · Quality suites were not rerun",
    )
    ax2 = fig.add_axes([0.556, 0.155, 0.398, 0.415])
    style_axes(ax2, "y")

    q_groups = ["AIME 2025\n(30)", "GPQA\nDiamond (50)", "LiveCodeBench\nv6 (30)", "50-Task\nMulti-Domain"]
    q_data = {
        f"{effort} ({budget}K)": COMP_PCT[effort][:3] + [EVAL50_PCT[effort][-1]]
        for effort, budget in zip(EFFORTS, [2, 6, 16, 32])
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
        "Each legend entry gives the reasoning effort and maximum output length.",
        fontsize=8.5, color=TEXT_MUTED,
    )

    save_fig(fig, "01_hero_speed_and_quality.png")


# ---------------------------------------------------------------------------
# Card 2: Context-Length Scaling: Prefill (pp), Decode (tg) & Prefix-Cache TTFT
# ---------------------------------------------------------------------------
def build_card_02() -> None:
    fig = new_canvas(
        "Inference speed across context lengths",
        f"Raw decode fell {(1 - CTX_M1_TPS[-1] / CTX_M1_TPS[0]):.1%} from 4K to 320K · Cached requests reached the first token in {min(HTTP_WARM_TTFT_MS):.1f}–{max(HTTP_WARM_TTFT_MS):.1f} ms",
    )

    # Top-Left: Token Generation (tg) vs Context Depth (512 -> 320K)
    add_card(
        fig, 0.030, 0.475, 0.460, 0.392,
        title="Decode throughput by context length",
        subtitle="Measured raw and HTTP rates with two projections for three-token drafts",
    )
    ax1 = fig.add_axes([0.078, 0.538, 0.394, 0.242])
    style_axes(ax1, "both")
    ax1.set_xscale("log", base=2)

    # Shaded sparse QSA region (>2048 tokens)
    ax1.axvspan(2048, 450000, color=VIOLET, alpha=0.06, zorder=1)
    ax1.axvline(2048, color=VIOLET, linestyle=":", linewidth=1.1, alpha=0.6)
    ax1.text(7400, 328, "QSA selects the top 512 blocks beyond 2K", fontsize=8.0, color=VIOLET, fontweight="bold", va="top")

    ax1.plot(CTX_VALS, CTX_K3_80_TPS, color=EMERALD, marker="s", markersize=5.5, linewidth=2.1, label="Projected at 80% acceptance")
    ax1.plot(CTX_VALS, CTX_K3_70_TPS, color=CYAN, marker="o", markersize=5.5, linewidth=2.1, label="Projected at 70% acceptance")
    ax1.plot(CTX_VALS, CTX_M1_TPS, color=VIOLET, marker="^", markersize=5.5, linewidth=2.1, label="Raw decode (M=1)")
    ax1.plot(HTTP_PROMPT_TOKS, HTTP_LIVE_TG_TOKS, color=AMBER, marker="D", markersize=5.5, linewidth=1.8, linestyle="--",
             label="HTTP completions")

    ax1.annotate(f"{CTX_K3_80_TPS[0]:.1f}", (CTX_VALS[0], CTX_K3_80_TPS[0]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)
    ax1.annotate(f"{CTX_K3_80_TPS[-1]:.1f}", (CTX_VALS[-1], CTX_K3_80_TPS[-1]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)
    ax1.annotate(f"{CTX_M1_TPS[-1]:.1f}", (CTX_VALS[-1], CTX_M1_TPS[-1]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.0, fontweight="bold", color=VIOLET)
    ax1.annotate(f"{HTTP_LIVE_TG_TOKS[0]:.1f}", (HTTP_PROMPT_TOKS[0], HTTP_LIVE_TG_TOKS[0]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.0, fontweight="bold", color=AMBER)

    ax1.set_xlim(320, 450000)
    ax1.set_xticks([512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 327680])
    ax1.get_xaxis().set_major_formatter(mticker.FixedFormatter(["0.5K", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "320K"]))
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_ylim(18, 338)
    ax1.set_yticks([50, 100, 150, 200, 250, 300])
    ax1.set_ylabel("Decode (tok/s)", fontsize=9.3, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="lower left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=7.6, labelcolor=TEXT_PRI, ncol=2, columnspacing=0.8,
    )
    leg1.get_frame().set_linewidth(0.8)

    # Bottom-Left: Prompt Processing (pp) vs Prompt Length (512 -> 32K)
    add_card(
        fig, 0.030, 0.075, 0.460, 0.376,
        title="Cold prefill throughput",
        subtitle="Prompt tokens divided by server time to first token · No cached prefix",
    )
    ax2 = fig.add_axes([0.078, 0.135, 0.394, 0.228])
    style_axes(ax2, "both")
    ax2.set_xscale("log", base=2)

    ax2.plot(HTTP_PROMPT_TOKS, HTTP_PP_TOKS, color=CYAN, marker="o", markersize=6.8, linewidth=2.4, label="Batched WMMA Prefill (pp)")
    ax2.fill_between(HTTP_PROMPT_TOKS, HTTP_PP_TOKS, color=CYAN, alpha=0.14)

    pp_offs = [(8, 8), (0, 9), (0, 9), (0, -15), (0, -15), (0, 9), (-6, 9)]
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
    ax2.set_ylim(0, max(HTTP_PP_TOKS) * 1.2)
    ax2.set_yticks([0, 1000, 2000, 3000, 4000])
    ax2.set_xlabel("Prompt Length (Tokens, log2 scale)", fontsize=9.3, color=TEXT_SEC)
    ax2.set_ylabel("Prefill (tok/s)", fontsize=9.3, color=TEXT_SEC)

    # Right Card (full height): Cold Prefill vs Warm Prefix-Cache TTFT
    add_card(
        fig, 0.510, 0.075, 0.460, 0.792,
        title="Time to first token with and without a cached prefix",
        subtitle="Each follow-up extends the cached prompt by one token · Server timings",
    )
    ax3 = fig.add_axes([0.595, 0.195, 0.356, 0.565])
    style_axes(ax3, "x")
    ax3.set_xscale("log", base=10)

    y3 = np.arange(len(HTTP_PROMPT_TOKS))
    h3 = 0.34
    ax3.barh(y3 - h3 / 2, HTTP_COLD_TTFT_MS, h3, color=SLATE, edgecolor="#64748B", linewidth=0.8, label="Cold prompt")
    ax3.barh(y3 + h3 / 2, HTTP_WARM_TTFT_MS, h3, color=EMERALD, edgecolor="none", label="Cached prefix + one token")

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
    ax3.set_xlim(5, 95000)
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
        f"{METRICS['restore_ms']:.3f} ms average restore · {METRICS['engram_hit_pct']:.1f}% Engram hits · All {len(HTTP)} prefixes reused",
        fontsize=8.9, fontweight="bold", color=EMERALD, ha="center", va="center",
    )

    save_fig(fig, "02_speed_context_and_prefill.png")


# ---------------------------------------------------------------------------
# Card 3: Real-World Workload Profile & Speculative Scaling (C=1)
# ---------------------------------------------------------------------------
def build_card_03() -> None:
    fig = new_canvas(
        "Speculative decoding across five tasks",
        "Qwen4-35B-A3B and Cyber-Frost-35B · One request at a time · Median of three runs per checkpoint and sampling mode",
    )

    # Left Card (full height): Per-Task Throughput & Acceptance Rate
    add_card(
        fig, 0.030, 0.075, 0.480, 0.792,
        title="Live decode throughput by task",
        subtitle="Labels show tokens per second and draft acceptance · Legend includes overall rates",
    )
    ax1 = fig.add_axes([0.122, 0.135, 0.370, 0.610])
    style_axes(ax1, "x")

    y1 = np.arange(len(TASKS_5))
    h1 = 0.19
    offs1 = [-1.5 * h1, -0.5 * h1, 0.5 * h1, 1.5 * h1]
    series1 = [
        ("Qwen4 greedy", "qwen_greedy", "#60A5FA"),
        ("Qwen4 sampled", "qwen_sampled", CYAN),
        ("Cyber-Frost greedy", "cyber_greedy", VIOLET),
        ("Cyber-Frost sampled", "cyber_sampled", EMERALD),
    ]
    for idx, (name, mode, col) in enumerate(series1):
        lbl = f"{name} ({overall(mode):.1f})"
        tps = per_task(mode, "task_tps")
        acc = per_task(mode, "task_accept_pct")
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
    ax1.set_xlim(0, 405)
    ax1.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])
    ax1.set_xlabel("Measured throughput (tokens per second)", fontsize=9.6, color=TEXT_SEC)
    leg1 = ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2,
        frameon=True, facecolor=BG_CARD_DARK, edgecolor=BORDER_CARD,
        fontsize=8.3, labelcolor=TEXT_PRI, columnspacing=0.9,
    )
    leg1.get_frame().set_linewidth(0.8)

    # Top-Right Card: Effective Speed vs MTP Acceptance Rate
    add_card(
        fig, 0.530, 0.475, 0.440, 0.392,
        title="Projected throughput for three-token drafts",
        subtitle="Fixed draft depth · Assumes the same conditional acceptance rate at each step",
    )
    ax2 = fig.add_axes([0.580, 0.535, 0.372, 0.245])
    style_axes(ax2, "both")

    a_pct = np.linspace(0.0, 100.0, 201)
    a = a_pct / 100.0
    e_toks = 1.0 + a + a**2 + a**3
    for r, label, color, style in [(FIRST, "4K", CYAN, "-"), (LAST, "320K", VIOLET, "--")]:
        ax2.plot(a_pct, 1000.0 * e_toks / r["step_ms"], color=color, linewidth=2.1,
                 linestyle=style, label=f"{label} projection ({r['step_ms']:.2f} ms/step)")
        ax2.scatter(80, r["tps_80"], color=color, s=38, zorder=5)
        ax2.annotate(f"{r['tps_80']:.1f} at 80%", (80, r["tps_80"]),
                     xytext=(-8, 12) if r is FIRST else (8, -14),
                     ha="right" if r is FIRST else "left", textcoords="offset points",
                     color=color, fontsize=8.4, fontweight="bold")
    ax2.axhline(FIRST["decode_tps"], color=TEXT_SEC, linestyle=":", linewidth=1.3,
                label=f"4K raw decode ({FIRST['decode_tps']:.1f} tok/s)")

    ax2.set_xlim(25, 103)
    ax2.set_ylim(95, 415)
    ax2.set_yticks([100, 150, 200, 250, 300, 350, 400])
    ax2.set_xlabel("Assumed draft acceptance (%)", fontsize=9.2, color=TEXT_SEC)
    ax2.set_ylabel("Effective tok/s", fontsize=9.2, color=TEXT_SEC)
    leg2 = ax2.legend(
        loc="upper left", frameon=True, facecolor=BG_CARD_DARK,
        edgecolor=BORDER_CARD, fontsize=7.6, labelcolor=TEXT_PRI,
    )
    leg2.get_frame().set_linewidth(0.8)

    # Bottom-Right Card: Decode Step Latency Anatomy @ 320K Context
    add_card(
        fig, 0.530, 0.075, 0.440, 0.376,
        title="Time per decode step at 320K",
        subtitle=f"At position 327,675 a four-token batch takes {LAST['verify_ms']/LAST['decode_ms']:.2f}× the time of one token",
    )
    ax3 = fig.add_axes([0.635, 0.160, 0.316, 0.195])
    style_axes(ax3, "x")

    anat_labels = [
        "K=3 Full Spec Step\n(Draft 3 + Verify 4)",
        "M=4 Verify Batch\n(40L HIP Graph)",
        "M=1 Raw Decode\n(40L HIP Graph)",
        "MTP Draft Layer\n(1x mtp.layers.0)",
    ]
    anat_ms = [LAST[key] for key in ("step_ms", "verify_ms", "decode_ms", "draft_ms")]
    anat_cols = [EMERALD, VIOLET, CYAN, AMBER]
    anat_notes = [
        f"{anat_ms[0]:.2f} ms  (estimated)",
        f"{anat_ms[1]:.2f} ms  ({anat_ms[1] / anat_ms[2]:.2f}× raw)",
        f"{anat_ms[2]:.2f} ms  ({LAST['decode_tps']:.1f} tok/s)",
        f"{anat_ms[3]:.2f} ms  ({anat_ms[3] / anat_ms[2]:.2f}× raw)",
    ]
    y3 = np.arange(len(anat_labels))
    ax3.barh(y3, anat_ms, height=0.58, color=anat_cols)
    for i, (ms, note) in enumerate(zip(anat_ms, anat_notes)):
        ax3.text(ms + 0.35, y3[i], note, va="center", ha="left", fontsize=8.4, fontweight="bold", color=anat_cols[i])

    ax3.set_yticks(y3)
    ax3.set_yticklabels(anat_labels, fontsize=8.7, color=TEXT_PRI)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 21.0)
    ax3.set_xticks([0, 5, 10, 15, 20])
    ax3.set_xlabel("Step Latency (ms · Lower Is Better)", fontsize=9.1, color=TEXT_SEC)

    fig.text(
        0.546, 0.092,
        "The step estimate combines three draft calls and one verification batch. Live runs use adaptive depth.",
        fontsize=8.2, color=TEXT_MUTED,
    )

    save_fig(fig, "03_speed_workloads_and_speculative.png")


# ---------------------------------------------------------------------------
# Card 4: Single-GPU 16 GB Memory Scaling & System Verification
# ---------------------------------------------------------------------------
def build_card_04() -> None:
    fig = new_canvas(
        "Memory use and verification on a 16 GB GPU",
        f"With the 320K window allocated, the server reported {FREE_GIB:.2f} GiB free after the HTTP sweep with vision enabled.",
    )

    # Left Card (full height): VRAM Footprint vs Context Length (4K -> 320K)
    add_card(
        fig, 0.030, 0.075, 0.460, 0.792,
        title="VRAM use from 4K to 320K",
        subtitle="After model load with vision disabled · FP16 projection changes only the KV format",
    )
    ax1 = fig.add_axes([0.078, 0.155, 0.394, 0.595])
    style_axes(ax1, "both")

    # Use even categorical positions for clean readable stacked area progression
    xc = np.arange(len(CTX_VALS))
    tot_arr = CTX_VRAM_TOTAL_USED
    ax1.stackplot(
        xc, tot_arr - KV_GIB - IDX_GIB, KV_GIB + IDX_GIB,
        labels=["Weights, runtime and other use", "INT4 KV and QSA index"],
        colors=[CYAN, VIOLET], alpha=0.88, zorder=2,
    )
    ax1.plot(xc, tot_arr, color=EMERALD, marker="o", markersize=6.0, linewidth=2.2, zorder=4,
             label="Measured total")
    ax1.plot(xc, FP16_GIB, color=ROSE, linestyle="--", marker="x", markersize=6.5,
             linewidth=2.2, zorder=4, label="Projected total with FP16 KV")
    ax1.fill_between(xc, 15.92, np.maximum(FP16_GIB, 15.92), color=ROSE, alpha=0.14, zorder=1.5)

    ax1.axhline(15.92, color=AMBER, linestyle="--", linewidth=1.6, zorder=5)
    ax1.text(0.05, 16.18, "RX 9070 XT 16 GB VRAM Limit (15.92 GiB)", fontsize=8.8, fontweight="bold", color=AMBER)

    ax1.annotate(
        f"FP16 KV   {FP16_GIB[-1]:.2f} GiB\n{FP16_GIB[-1]-TOTAL_GIB:.2f} GiB over capacity",
        xy=(6, FP16_GIB[-1]), xytext=(3.75, 19.2),
        fontsize=8.4, fontweight="bold", color=ROSE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_CARD_DARK, edgecolor=ROSE, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.1),
        zorder=6,
    )
    ax1.annotate(
        f"INT4 KV   {tot_arr[-1]:.2f} GiB\n{LAST['free_gib']:.2f} GiB free",
        xy=(6, tot_arr[-1]), xytext=(3.8, 11.4),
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
        title="320K memory use with vision enabled",
        subtitle="Server reading after 15 HTTP requests · Cache sizes calculated from tensor dimensions",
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
        "Host memory holds the 0.83 GiB vision tower. Streaming one layer at a time uses 58.52 MiB of temporary VRAM.",
        fontsize=8.1, color=TEXT_SEC, va="center",
    )

    # Bottom-Right Card: Hardware/Software Spec Sheet & Verification Matrix
    add_card(
        fig, 0.510, 0.075, 0.460, 0.450,
        title="Hardware and verification",
        subtitle="Engine configuration, numerical parity and API coverage",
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
    fig.text(0.538, 0.256, "9 C++ TEST SUITES PASSED  /  320K HTTP SWEEP COMPLETE",
             fontsize=9.3, fontweight="bold", color=EMERALD, va="top", family="monospace")
    vlines = [
        "• Partial commits matched all 24 reference states byte for byte",
        "• Routed MoE prefill matched across 16-row and 32-row tiles",
        "• Speculative sampling passed with max total variation of 0.0116",
        "• QSA Top-512 maximum relative L2 error was 2.652e-04",
        "• Streamed vision matched whole-tower output at both sizes",
        "• All seven follow-ups reused the entire stored prompt",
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
        footer=QUALITY_FOOTER,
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
        subtitle="Each point shows the average output length and pass rate for one effort level",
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
        footer=QUALITY_FOOTER,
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
