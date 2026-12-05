"""P01 figure: launch-bound decode (stream queue: full, empty, host sync).

Usage: python3 P01-figures.py <out_dir>
"""

import sys
from pathlib import Path

FONT = "DejaVu Sans, sans-serif"
INK = "#2C2C2A"
MUTED = "#5F5E5A"


CPU_LAUNCH = ("#F0997B", "#993C1D")
CPU_PY = ("#F5C4B3", "#993C1D")
CPU_API = ("#D85A30", "#712B13")
CPU_WAIT = ("#F4C0D1", "#993556")
GPU_GEMM = ("#5DCAA5", "#0F6E56")
GPU_SMALL = ("#C8EEDF", "#0F6E56")
GPU_ATT = ("#FAC775", "#854F0B")  # attention
IDLE = ("#FFFFFF", "#888780")
MEM_FLOOR = ("#D3D1C7", "#5F5E5A")
FIX = ("#F7C1C1", "#A32D2D")
GEN_FRAME = "#3B6D11"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def rect(self, x, y, w, h, fill, stroke, dash=False, rx=6, sw=1.5):
        d = ' stroke-dasharray="8 6"' if dash else ""
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
        )

    def text(self, x, y, s, size=22, color=INK, anchor="start", weight="normal"):
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{color}" text-anchor="{anchor}" font-weight="{weight}" '
            f'dominant-baseline="central">{esc(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=MUTED, sw=1.5, arrow=False, dash=False):
        a = ' marker-end="url(#arr)"' if arrow else ""
        d = ' stroke-dasharray="6 5"' if dash else ""
        self.items.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{sw}"{a}{d}/>'
        )

    def box(self, x, y, w, h, col, label=None, size=20, dash=False, color=INK):
        self.rect(x, y, w, h, col[0], col[1], dash=dash)
        if label:
            self.text(x + w / 2, y + h / 2, label, size=size, color=color, anchor="middle")

    def save(self, path):
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" '
            f'height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
            '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="8" markerHeight="8" orient="auto">'
            f'<path d="M1 1L9 5L1 9" fill="none" stroke="{MUTED}" stroke-width="1.6"/>'
            "</marker></defs>"
            f'<rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>'
        )
        Path(path).write_text(head + "".join(self.items) + "</svg>", encoding="utf-8")


def legend(s, x, y, entries, size=20):
    for col, dash, label in entries:
        s.rect(x, y - 12, 34, 24, col[0], col[1], dash=dash, rx=4)
        s.text(x + 44, y, label, size=size)
        x += 44 + len(label) * size * 0.6 + 40


def queue_diagram(out):
    s = Svg(1800, 1130)
    s.text(40, 44, "Launch-bound decode: the GPU waits for the CPU", size=34, weight="bold")
    s.text(
        40,
        92,
        "Kernel launches are asynchronous: the CPU puts a command into the stream queue "
        "(Python → PyTorch dispatcher → cudaLaunchKernel) and moves on;",
        size=21,
        color=MUTED,
    )
    s.text(40, 124, "the GPU takes commands in order and idles only when the queue is empty.", size=21, color=MUTED)
    x0 = 300

    def lanes(y):
        s.text(60, y + 50, "CPU", size=24, weight="bold")
        s.text(60, y + 130, "GPU", size=24, weight="bold")
        s.line(x0, y + 180, 1760, y + 180, color="#D3D1C7", sw=1)

    y = 170
    s.text(
        40,
        y,
        "A. Queue full: the CPU is ahead of the GPU (prefill; in decode only behind long GEMMs)",
        size=24,
        weight="bold",
    )
    y += 20
    lanes(y)
    for i in range(8):
        s.box(x0 + i * 64, y + 30, 60, 40, CPU_LAUNCH)
    s.text(x0 + 8 * 64 + 20, y + 50, "CPU is free: it is many kernels ahead", size=20, color=MUTED)
    for i in range(7):
        s.box(x0 + 60 + i * 174, y + 110, 170, 40, GPU_GEMM, f"kernel {i + 1}", size=19)
    for i in range(3):
        s.line(x0 + i * 64 + 58, y + 72, x0 + 60 + i * 174 + 10, y + 106, arrow=True)
    s.text(x0 + 60 + 7 * 174 + 20, y + 130, "no gaps", size=20, color=GPU_GEMM[1])

    y = 410
    s.text(
        40,
        y,
        "B. Queue empty: the CPU queues kernels slower than the GPU runs them (eager decode)",
        size=24,
        weight="bold",
    )
    y += 20
    lanes(y)
    for i in range(9):
        x = x0 + i * 160
        s.box(x, y + 30, 156, 40, CPU_LAUNCH, f"launch {i + 1}", size=19)
        s.line(x + 150, y + 72, x + 162, y + 106, arrow=True)
        s.box(x + 160, y + 110, 46, 40, GPU_GEMM)
        if i < 8:
            s.box(x + 210, y + 110, 106, 40, IDLE, "idle", size=18, dash=True, color=MUTED)
    s.text(
        x0,
        y + 205,
        "~13 µs to queue a kernel, ~3–5 µs to run it → GPU busy 35% of the step (Qwen3-8B, A100, nsys)",
        size=20,
        color=MUTED,
    )

    y = 680
    s.text(
        40,
        y,
        "C. Host sync: the CPU waits for a GPU result (.item(), .cpu(), bool(t)) and queues nothing",
        size=24,
        weight="bold",
    )
    y += 20
    lanes(y)
    for i in range(3):
        s.box(x0 + i * 84, y + 30, 80, 40, CPU_LAUNCH)
    s.box(x0 + 252, y + 30, 740, 40, CPU_WAIT, "CPU waits for GPU (cudaStreamSynchronize)", size=20)
    s.box(x0 + 996, y + 30, 156, 40, CPU_LAUNCH, "launch 4", size=19)
    for i in range(3):
        s.box(x0 + 90 + i * 300, y + 110, 296, 40, GPU_GEMM, f"kernel {i + 1}", size=19)
    s.box(x0 + 990, y + 110, 168, 40, IDLE, "idle", size=18, dash=True, color=MUTED)
    s.line(x0 + 1146, y + 72, x0 + 1160, y + 106, arrow=True)
    s.box(x0 + 1162, y + 110, 46, 40, GPU_GEMM)
    s.text(
        x0,
        y + 205,
        "after the wait the queue is empty; in this decode: 2 per step, ~11 µs, not the cause",
        size=20,
        color=MUTED,
    )

    legend(
        s,
        40,
        960,
        [
            (CPU_LAUNCH, False, "CPU queues a kernel"),
            (CPU_WAIT, False, "CPU waits for GPU"),
            (GPU_GEMM, False, "kernel runs (GPU)"),
            (IDLE, True, "GPU idle"),
        ],
    )
    s.text(
        40,
        1010,
        "Fixes: CUDA Graphs launch the whole step at once (B → A); kernel fusion "
        "leaves fewer kernels and per-kernel floors.",
        size=21,
    )
    s.text(
        40,
        1044,
        "Little's law: queue length L = λ · W; λ (CPU launch rate) below the GPU rate → L ≈ 0, the GPU waits.",
        size=21,
    )
    s.text(
        40, 1090, "Schematic, not to scale.  github.com/vkolupaev/gpu-infra-lab · CC BY-NC-ND 4.0", size=19, color=MUTED
    )
    s.save(out / "P01-launch-bound-decode.svg")


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    queue_diagram(out)
