"""Figures for experiments/2026-11-24-prefill-decode.md (SVG source, PNG via rsvg-convert).

Numbers are medians from the traces of the 2026-11-24 run (see the experiment note).
Usage: python3 prefill-decode-figures.py <out_dir>
"""

import sys
from pathlib import Path

FONT = "DejaVu Sans, sans-serif"
INK, MUTED = "#2C2C2A", "#5F5E5A"
CPU_LAUNCH = ("#F0997B", "#993C1D")
CPU_PY = ("#F5C4B3", "#993C1D")
CPU_API = ("#D85A30", "#712B13")
GPU_GEMM = ("#5DCAA5", "#0F6E56")
GPU_SMALL = ("#C8EEDF", "#0F6E56")
IDLE = ("#FFFFFF", "#888780")
MEM_FLOOR = ("#D3D1C7", "#5F5E5A")
FOOTER = "github.com/vkolupaev/gpu-infra-lab · CC BY-NC-ND 4.0"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def rect(self, x, y, w, h, col, dash=False, rx=4, sw=1.5):
        d = ' stroke-dasharray="8 6"' if dash else ""
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{col[0]}" stroke="{col[1]}" stroke-width="{sw}"{d}/>'
        )

    def text(self, x, y, s, size=22, color=INK, anchor="start", weight="normal"):
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" '
            f'font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}" dominant-baseline="central">{esc(s)}</text>'
        )

    def save(self, path):
        self.text(self.w - 24, self.h - 22, FOOTER, size=16, color=MUTED, anchor="end")
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}"><rect width="{self.w}" height="{self.h}" '
            'fill="#FFFFFF"/>'
        )
        Path(path).write_text(head + "".join(self.items) + "</svg>", encoding="utf-8")


def legend(s, x, y, entries, size=19):
    for col, dash, label in entries:
        s.rect(x, y - 12, 34, 24, col, dash=dash)
        s.text(x + 44, y, label, size=size)
        x += 44 + len(label) * size * 0.6 + 40


def step_figure(out):
    s = Svg(1800, 560)
    s.text(40, 44, "One decode step: the CPU is busy the whole time, the GPU 51% of it", size=32, weight="bold")
    s.text(
        40,
        90,
        "Qwen3-8B BF16, A100 SXM 80 GB, HF transformers eager, batch 1, context "
        "1024. Times without tracing (torch profiler); CPU split from an Nsight Systems trace.",
        size=20,
        color=MUTED,
    )
    x0, W, total = 300, 1150, 31.2

    def bar(y, label, segs):
        s.text(60, y + 30, label, size=26, weight="bold")
        x = x0
        for val, col, lab, dash in segs:
            w = W * val / total
            s.rect(x, y, w, 60, col, dash=dash)
            txt = f"{lab} {val:g} ms ({round(100 * val / total)}%)"
            if len(txt) * 11.5 < w - 10:
                s.text(x + w / 2, y + 30, txt, size=19, anchor="middle", color=MUTED if dash else INK)
            else:
                s.text(x + w / 2, y + 30, f"{round(100 * val / total)}%", size=18, anchor="middle")
                s.text(x + w / 2, y + 82, f"{lab} {val:g} ms", size=18, anchor="middle")
            x += w

    s.text(60, 170, "CPU", size=26, weight="bold")
    s.rect(x0, 140, W * 0.71, 60, CPU_PY)
    s.text(x0 + W * 0.355, 170, "Python + PyTorch dispatcher ~70%", size=19, anchor="middle")
    s.rect(x0 + W * 0.71, 140, W * 0.29, 60, CPU_API)
    s.text(x0 + W * 0.855, 170, "CUDA API ~30%", size=19, anchor="middle")
    bar(
        250,
        "GPU",
        [
            (10.7, GPU_GEMM, "matrix math", False),
            (5.3, GPU_SMALL, "other kernels", False),
            (15.2, IDLE, "idle, waiting for the CPU", True),
        ],
    )
    s.text(x0 + W + 30, 170, "busy all step", size=21)
    s.text(x0 + W + 30, 280, "busy 51%", size=21, weight="bold")
    s.text(
        60,
        380,
        "Why: the CPU queues ~2,100 kernels one by one (~14 µs each); the GPU runs most of them in 2–5 µs, then waits.",
        size=21,
    )
    s.text(
        60,
        414,
        "Host syncs are not the cause: 2 per step, ~12 µs together. CPU split "
        "measured under tracing (step 45.3 ms there), so it is a structure, not times.",
        size=21,
    )
    legend(
        s,
        60,
        490,
        [
            (CPU_PY, False, "Python + dispatcher"),
            (CPU_API, False, "CUDA API"),
            (GPU_GEMM, False, "matrix math (weights)"),
            (GPU_SMALL, False, "other kernels (incl. attention)"),
            (IDLE, True, "GPU idle"),
        ],
    )
    s.save(out / "2026-11-24-prefill-decode-step.svg")


def levers_figure(out):
    s = Svg(1800, 820)
    s.text(40, 44, "What each lever is worth per token: the engine, not the card", size=32, weight="bold")
    s.text(
        40,
        90,
        "Qwen3-8B BF16, A100 SXM 80 GB, batch 1, context 1024. Time per generated token (decode step).",
        size=20,
        color=MUTED,
    )
    x0, k = 470, 29.0
    rows = [
        (
            "HF eager",
            "measured",
            [(15.2, CPU_LAUNCH, "CPU queueing"), (10.7, GPU_GEMM, "matrix math"), (5.3, GPU_SMALL, "kernel floor")],
            "31.2 ms",
            "$9.66 per 1M tokens",
        ),
        (
            "+ CUDA Graphs",
            "calculated",
            [(10.7, GPU_GEMM, "matrix math"), (5.3, GPU_SMALL, "kernel floor")],
            "~16 ms",
            "whole step as one launch",
        ),
        ("+ kernel fusion", "calculated", [(10.7, GPU_GEMM, "matrix math")], "~11 ms", "fewer, larger kernels"),
        ("vLLM", "measured, p50@TPOT", [(11.2, GPU_GEMM, "")], "11.2 ms", "$3.47 per 1M tokens"),
        ("card limit", "calculated", [(8.61, MEM_FLOOR, "")], "8.6 ms", "15.1 GB of weights / 1.76 TB/s"),
    ]
    y = 140
    for name, conf, segs, total, note in rows:
        s.text(60, y + 22, name, size=24, weight="bold")
        s.text(60, y + 52, conf, size=18, color=MUTED)
        x = x0
        for val, col, lab in segs:
            w = val * k
            s.rect(x, y, w, 62, col)
            if lab and len(lab) * 11 < w - 8:
                s.text(x + w / 2, y + 31, lab, size=18, anchor="middle")
            x += w
        s.text(x + 16, y + 20, total, size=24, weight="bold")
        s.text(x + 16, y + 50, note, size=18, color=MUTED)
        y += 105
    s.text(
        60,
        700,
        "A faster or bigger card does not help while the CPU holds the step "
        "(the GPU is idle 49% of it). Price: $1.114/h, batch 1.",
        size=21,
    )
    legend(
        s,
        60,
        760,
        [
            (CPU_LAUNCH, False, "CPU queueing kernels"),
            (GPU_GEMM, False, "matrix math (weights)"),
            (GPU_SMALL, False, "per-kernel floor"),
            (MEM_FLOOR, False, "card limit: memory bandwidth"),
        ],
    )
    s.save(out / "2026-11-24-prefill-decode-levers.svg")


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    step_figure(out)
    levers_figure(out)
