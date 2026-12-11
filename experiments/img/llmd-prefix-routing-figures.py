"""Figures for notes/llmd-prefix-routing.md: a model of the mechanism, not a measurement.

Figure 1 (paths): how a repeated turn is routed on each path and where the KV cache of every
conversation ends up on two replicas (illustrative units: KV room for two conversations each).
Figure 2 (capacity-window): hit rate vs total active history, hit rate = min(1, useful KV / L).
Figure 3 (scaling-n): what adding replicas does to the fleet's useful KV and to the hit rate.

Usage: python3 experiments/img/llmd-prefix-routing-figures.py
Writes experiments/img/llmd-prefix-routing-{paths,capacity-window,scaling-n}.png next to itself.
Figure 1 is drawn as SVG in a temporary directory and rendered with rsvg-convert (librsvg).
"""

import html
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend must be set first
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent
CREDIT = "github.com/vkolupaev/gpu-infra-lab · CC BY-NC-ND 4.0"

INK, INK2, GRID = "#111111", "#52514e", "#bdbcb6"
WEIGHTS = "#D3D1C7"  # weights: gray, as in the other lab figures
CONV = {"a": "#2a78d6", "b": "#eb6834", "c": "#1f9e74", "d": "#8a5cd6"}
EVICT = "#B03A2E"
A_LINE, A_FILL, A_BOX = "#0F6E56", "#F3FBF8", "#E1F5EE"
B_LINE, B_FILL, B_BOX = "#B5532B", "#FEF6F2", "#FCE9E1"
HIT, MISS = "#C8EEDF", "#F7C1C1"
HL = "#D85A30"  # numbered callouts

# The setup only turns the model's units (C1) into conversations; the mechanism does not depend on it.
# 128K conversations per replica = KV budget per GPU / 18 GiB (Qwen3-4B, BF16 KV). Re-render after renting.
SETUPS = {
    "L40S": 1.75,  # ~31.5 GiB KV budget
    "RTX PRO 6000": 4.06,  # ~73 GiB KV budget
    "RTX 3090, FP8 KV": 1.4,
}
SETUP = "L40S"
SETUP_NOTE = "planned setup"  # "measured setup" once the runs are done

W, H = 1600, 720
COL_W = 760
WEIGHT_W, SLOT_W, BAR_H = 120, 105, 46
BAR_W = WEIGHT_W + 2 * SLOT_W

o = []


def esc(s):
    return html.escape(s, quote=False)


def text(x, y, s, size=15, anchor="middle", fill=INK, bold=False):
    weight = ' font-weight="bold"' if bold else ""
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{weight}>{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke="none", sw=1.5, rx=0, dash=None, extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}"{d}{extra}/>'
    )


def box(x, y, w, h, lines, fill, stroke):
    """A component box: first line bold, the rest regular, centered."""
    rect(x, y, w, h, fill, stroke, 2, rx=4)
    top = y + h / 2 - (len(lines) - 1) * 10 + 5
    for i, s in enumerate(lines):
        text(x + w / 2, top + i * 20, s, 15 if i == 0 else 14, bold=(i == 0))


def arrow(x1, y1, x2, y2, color, sw=2.0, label=None, lx=None, ly=None, anchor="middle"):
    mid = "ga" if color == A_LINE else "gb"
    o.append(
        f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{sw}" fill="none" marker-end="url(#{mid})"/>'
    )
    if label:
        lx = (x1 + x2) / 2 if lx is None else lx
        ly = (y1 + y2) / 2 if ly is None else ly
        text(lx, ly, label, 13, anchor=anchor, fill=color, bold=True)


def block(x, y, w, color, label, ghost=False):
    if ghost:
        rect(x, y, w, BAR_H, "url(#hatch)", EVICT, 1.6, dash="6 4")
        text(x + w / 2, y + BAR_H / 2 + 6, label, 17, fill=EVICT, bold=True)
        return
    rect(x, y, w, BAR_H, color, "white", 2)
    text(
        x + w / 2,
        y + BAR_H / 2 + 6,
        label,
        17 if color != WEIGHTS else 14,
        fill=INK if color == WEIGHTS else "white",
        bold=True,
    )


def replica(x, y, name, kv):
    """A replica as a GPU-memory bar: weights, then two KV slots."""
    text(x, y - 8, name, 13, anchor="start", fill=INK2)
    block(x, y, WEIGHT_W, WEIGHTS, "weights")
    for i in range(2):
        sx = x + WEIGHT_W + i * SLOT_W
        if i < len(kv):
            block(sx, y, SLOT_W, CONV[kv[i]], kv[i])
        else:
            rect(sx, y, SLOT_W, BAR_H, "white", GRID, 1.5, dash="5 4")
            text(sx + SLOT_W / 2, y + BAR_H / 2 + 5, "free", 13, fill=INK2)
    rect(x, y, BAR_W, BAR_H, "none", INK, 1.6)


def callout(x, y, n):
    o.append(f'<circle cx="{x}" cy="{y}" r="14" fill="{HL}" stroke="white" stroke-width="2"/>')
    text(x, y + 5, str(n), 15, fill="white", bold=True)


def plate(x, y, w, h, title, body, fill, stroke):
    rect(x, y, w, h, fill, stroke, 2, rx=4)
    text(x + w / 2, y + 26, title, 16, bold=True)
    for i, s in enumerate(body):
        text(x + w / 2, y + 50 + i * 20, s, 14)


def column(x0, path):
    a = path == "A"
    line, fill, boxc = (A_LINE, A_FILL, A_BOX) if a else (B_LINE, B_FILL, B_BOX)
    rect(x0, 18, COL_W, 650, fill, line, 2.5, rx=10)
    title = "Path A: llm-d (prefix-aware routing)" if a else "Path B: plain Service (random routing)"
    text(x0 + COL_W / 2, 48, title, 19, fill=line, bold=True)

    cx = x0 + COL_W / 2
    rect(cx - 210, 66, 420, 44, "#F4F3EE", "#888", 1.2, rx=4)
    text(cx, 86, "Client: conversations a, b", 15, bold=True)
    text(cx, 103, "each turn = whole history + new message", 13, fill=INK2)

    if a:
        box(
            cx - 230,
            140,
            460,
            66,
            ["Router (EPP + Envoy)", "sends a turn to the replica that probably holds its history"],
            boxc,
            line,
        )
    else:
        box(
            cx - 230,
            140,
            460,
            66,
            ["Kubernetes Service", "picks a replica at random, blind to the KV cache"],
            boxc,
            line,
        )
    arrow(cx, 110, cx, 138, line)

    r1x, r2x = x0 + 30, x0 + COL_W - 30 - BAR_W
    y1 = 290
    if a:
        arrow(cx - 120, 206, r1x + BAR_W / 2, y1 - 26, line, 3.5, "turns of a", lx=cx - 175, ly=232, anchor="end")
        arrow(cx + 120, 206, r2x + BAR_W / 2, y1 - 26, line, 3.5, "turns of b", lx=cx + 175, ly=232, anchor="start")
        replica(r1x, y1, "replica 1", ["a"])
        replica(r2x, y1, "replica 2", ["b"])
    else:
        arrow(cx - 120, 206, r1x + BAR_W / 2, y1 - 26, line, 2, "any turn", lx=cx - 175, ly=232, anchor="end")
        arrow(cx + 120, 206, r2x + BAR_W / 2, y1 - 26, line, 2, "any turn", lx=cx + 175, ly=232, anchor="start")
        replica(r1x, y1, "replica 1", ["a", "b"])
        replica(r2x, y1, "replica 2", ["a", "b"])

    y2 = 400
    text(x0 + 22, 370, "Same fleet, 4 conversations: a, b, c, d", 15, anchor="start", bold=True)
    if a:
        replica(r1x, y2, "replica 1", ["a", "c"])
        replica(r2x, y2, "replica 2", ["b", "d"])
    else:
        replica(r1x, y2, "replica 1", ["c", "d"])
        replica(r2x, y2, "replica 2", ["a", "d"])
        gy = y2 + BAR_H + 34
        text(
            x0 + 22,
            gy - 8,
            "evicted copies: their next turn recomputes the whole history",
            13,
            anchor="start",
            fill=EVICT,
            bold=True,
        )
        for j, c in enumerate(["a", "b"]):
            block(r1x + WEIGHT_W + j * SLOT_W, gy, SLOT_W, None, c, ghost=True)
        for j, c in enumerate(["b", "c"]):
            block(r2x + WEIGHT_W + j * SLOT_W, gy, SLOT_W, None, c, ghost=True)

    if a:
        plate(
            x0 + 30,
            560,
            COL_W - 60,
            86,
            "One copy of every history",
            ["useful KV of the fleet = 2 replicas' worth", "a repeated turn prefills only its new message"],
            HIT,
            A_LINE,
        )
    else:
        plate(
            x0 + 30,
            560,
            COL_W - 60,
            86,
            "A copy of every history on every replica",
            ["useful KV of the fleet = 1 replica's worth", "past it, histories are evicted and recomputed"],
            MISS,
            EVICT,
        )
    return r1x, r2x, y1, y2


def fig_paths():
    o.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="DejaVu Sans, sans-serif">'
    )
    o.append("<defs>")
    for mid, col in (("ga", A_LINE), ("gb", B_LINE)):
        o.append(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
            f'orient="auto"><path d="M1 1L9 5L1 9z" fill="{col}"/></marker>'
        )
    o.append(
        f'<pattern id="hatch" width="10" height="10" patternUnits="userSpaceOnUse" '
        f'patternTransform="rotate(45)"><rect width="10" height="10" fill="white"/>'
        f'<line x1="0" y1="0" x2="0" y2="10" stroke="{EVICT}" stroke-width="2" opacity="0.45"/></pattern>'
    )
    o.append("</defs>")
    rect(0, 0, W, H, "white")

    ax0, bx0 = 30, 810
    a1, a2, y1, y2 = column(ax0, "A")
    b1, b2, _, _ = column(bx0, "B")

    # Callouts in reading order: left panel first (top to bottom), then the right one.
    callout(a1 - 2, y1 + BAR_H / 2, 1)  # weights in every replica: data parallelism
    callout(ax0 + COL_W / 2 - 110, 240, 2)  # the router keeps a conversation on one replica
    callout(b2 + BAR_W + 4, y1 - 14, 4)  # every replica holds every conversation
    callout(a2 + BAR_W + 4, y2 - 14, 3)  # four conversations still fit
    callout(b2 + BAR_W + 4, y2 + BAR_H + 34 - 14, 5)  # evicted copies

    rect(30, H - 40, 470, 28, "white", EVICT, 1.5, rx=4)
    text(265, H - 20, "ILLUSTRATIVE (idealized), not a measurement", 14, fill=EVICT, bold=True)
    text(W - 20, H - 18, CREDIT, 12, anchor="end", fill=INK2)
    o.append("</svg>")

    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "paths.svg"
        svg.write_text("\n".join(o), encoding="utf-8")
        png = OUT / "llmd-prefix-routing-paths.png"
        subprocess.run(["rsvg-convert", "-z", "2", str(svg), "-o", str(png)], check=True)


def capacity_window():
    """Figure 2: idealized hit rate vs total active history, both paths, N = 2."""
    n = 2
    conv_per_replica = SETUPS[SETUP]
    x = np.linspace(0.01, 4, 800)
    bypass = np.minimum(1, 1 / x)
    llmd = np.minimum(1, n / x)

    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set_facecolor("#fcfcfb")
    # The whole effect: area between the curves = history tokens llm-d saves from recompute.
    ax.fill_between(
        x,
        bypass * 100,
        llmd * 100,
        color="#C8EEDF",
        alpha=0.75,
        lw=0,
        label="prefill llm-d saves from recompute (GPU work)",
    )
    ax.plot(x, bypass * 100, color=B_LINE, lw=3, label="Path B: plain Service (useful KV = 1 replica)")
    ax.plot(x, llmd * 100, color=A_LINE, lw=3, label="Path A: llm-d (useful KV = 2 replicas)")
    under = x <= 1  # both paths at 100%: dash the top line so the other one shows through
    ax.plot(x[under], bypass[under] * 100, color=B_LINE, lw=3, ls=(0, (4, 4)))
    ax.text(0.5, 102, "both keep every history", ha="center", fontsize=9, color=INK2)
    for p in (0.5, 1, 1.5, 2, 2.5):
        ax.axvline(p, color="#bdbcb6", lw=0.8, ls=":", zorder=0)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 112)
    ax.set_xlabel("L = total size of active histories / KV capacity of one replica", color=INK2, fontsize=10)
    ax.set_ylabel("Prefix-cache hit rate on history tokens, %", color=INK2, fontsize=10)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#e6e5e0")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
    ax.set_xticklabels(["0", "0.5x", "1x", "1.5x", "2x", "2.5x", "3x", "3.5x", "4x"])

    top = ax.secondary_xaxis("top", functions=(lambda v: v * conv_per_replica, lambda v: v / conv_per_replica))
    top.set_xlabel(
        f"Active 128K conversations on 2x {SETUP} ({conv_per_replica} per replica, calculated; {SETUP_NOTE})",
        color=INK2,
        fontsize=10,
    )
    top.tick_params(colors=INK2, labelsize=9)
    top.spines["top"].set_color("#e6e5e0")

    # The window: bracket above the plot, not a fill, so the fill keeps one meaning.
    ax.annotate(
        "",
        xy=(1, 104.5),
        xytext=(2, 104.5),
        arrowprops=dict(arrowstyle="|-|,widthA=0.4,widthB=0.4", color=A_LINE, lw=1.2),
    )
    ax.text(1.5, 107.2, "window: llm-d keeps every history", ha="center", va="bottom", fontsize=9, color=A_LINE)
    ax.text(2.32, 55, "saved prefill\n= GPU work not repeated", ha="left", va="center", fontsize=9.5, color=A_LINE)
    ax.text(
        3.98,
        104,
        "MODEL (upper bound), not a measurement:\nthe runs check it on a synthetic load",
        ha="right",
        va="top",
        fontsize=9,
        color=EVICT,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=EVICT, lw=1),
    )
    ax.annotate(
        "1/3",
        (3, 100 / 3),
        xytext=(3.25, 20),
        fontsize=10,
        color=B_LINE,
        arrowprops=dict(arrowstyle="-", color=B_LINE, lw=1),
    )
    ax.annotate(
        "2/3",
        (3, 200 / 3),
        xytext=(3.25, 80),
        fontsize=10,
        color=A_LINE,
        arrowprops=dict(arrowstyle="-", color=A_LINE, lw=1),
    )

    def mark(xv, yv, k):
        ax.plot(xv, yv, "o", ms=17, color=HL, mec="white", mew=1.5, zorder=6, clip_on=False)
        ax.text(xv, yv, str(k), ha="center", va="center", fontsize=10, color="white", fontweight="bold", zorder=7)

    # Callouts in reading order, left to right.
    mark(1, 100 + 0.1, 1)  # plain Service starts losing histories at one replica's worth
    mark(1.5, 104.5, 2)  # the window between the two thresholds
    mark(2, 100 + 0.1, 3)  # llm-d starts losing them at the fleet's worth
    mark(2.17, 55, 4)  # the area between the curves: the whole effect
    mark(3.55, 43, 5)  # past both: llm-d still hits N times more

    h, lab = ax.get_legend_handles_labels()
    order = [2, 0, 1]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="lower left", frameon=False, fontsize=9.5)
    fig.text(0.98, 0.01, CREDIT, ha="right", va="bottom", fontsize=7.5, color=INK2)
    fig.subplots_adjust(bottom=0.14)
    fig.savefig(OUT / "llmd-prefix-routing-capacity-window.png", dpi=150, facecolor="white")
    plt.close(fig)


def scaling_n():
    """Figure 3: what adding replicas does on each path (model, not a measurement)."""
    n = np.arange(1, 9)
    load = 4.0  # active histories = 4 replicas' worth of KV (about 7 x 128K conversations on L40S)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.6))

    def style(ax, ylabel):
        ax.set_facecolor("#fcfcfb")
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
        ax.set_xlabel("N = number of replicas", color=INK2, fontsize=10)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#e6e5e0")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.set_xticks(n)

    def mark(ax, xv, yv, k):
        ax.plot(xv, yv, "o", ms=17, color=HL, mec="white", mew=1.5, zorder=6, clip_on=False)
        ax.text(xv, yv, str(k), ha="center", va="center", fontsize=10, color="white", fontweight="bold", zorder=7)

    # Left: how - useful KV of the fleet
    style(ax1, "Useful KV of the fleet, replicas' worth")
    ax1.plot(n, n, "-o", color=A_LINE, lw=3, ms=5, label="llm-d: one copy per history -> N")
    ax1.plot(n, np.ones_like(n), "-o", color=B_LINE, lw=3, ms=5, label="plain Service: a copy on every replica -> 1")
    ax1.set_ylim(0, 9)
    ax1.set_title(
        "How: with llm-d each new replica adds its KV;\nwith a plain Service it adds only another copy",
        fontsize=11,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    ax1.text(
        1.2,
        6.9,
        "+1 replica = +1 replica of KV:\nmemory adds up instead\nof being copied",
        fontsize=9.5,
        color=A_LINE,
        va="top",
        fontweight="bold",
    )
    ax1.text(2.0, 1.55, "+1 replica = +0 for the cache", fontsize=9.5, color=B_LINE, fontweight="bold")
    ax1.legend(loc="upper left", frameon=False, fontsize=9.5)
    mark(ax1, 5, 5 + 0.75, 1)
    mark(ax1, 6, 1 + 0.75, 2)

    # Right: benefit - hit rate at a fixed load
    style(ax2, "Prefix-cache hit rate on history tokens, %")
    llmd = np.minimum(1, n / load) * 100
    bypass = np.minimum(1, 1 / load) * np.ones_like(n, dtype=float) * 100
    ax2.fill_between(n, bypass, llmd, color="#C8EEDF", alpha=0.75, lw=0, label="prefill llm-d saves from recompute")
    ax2.plot(n, llmd, "-o", color=A_LINE, lw=3, ms=5, label="llm-d")
    ax2.plot(n, bypass, "-o", color=B_LINE, lw=3, ms=5, label="plain Service")
    ax2.set_ylim(0, 112)
    ax2.set_title(
        "Benefit: at a fixed load, more replicas never help\na plain Service's cache; llm-d reaches 100%",
        fontsize=11,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    ax2.text(8.0, 19, "plain Service: 25% at any N", fontsize=9.5, color=B_LINE, ha="right", fontweight="bold")
    ax2.text(
        4.3,
        93,
        "llm-d: 100% from N = 4.\nSaturation: N_cache = ceil(D / C1) = 4,\nmore replicas add no hits",
        fontsize=9.5,
        color=A_LINE,
        fontweight="bold",
        va="top",
    )
    ax2.axvline(4, color=A_LINE, lw=1, ls="--", zorder=1)
    ax2.text(
        1.0,
        9.5,
        f"fixed load: D = 4 x C1 (~{4 * SETUPS[SETUP]:.0f} x 128K chats on {SETUP}, {SETUP_NOTE})",
        fontsize=8.5,
        color=INK2,
        bbox=dict(fc="#fcfcfb", ec="none", pad=1),
    )
    ax2.text(
        1.0,
        3,
        "D = tokens of all active histories; C1 = KV capacity of one replica, tokens",
        fontsize=8.5,
        color=INK2,
        bbox=dict(fc="#fcfcfb", ec="none", pad=1),
    )
    h, lab = ax2.get_legend_handles_labels()
    ax2.legend(
        [h[1], h[0], h[2]],
        [lab[1], lab[0], lab[2]],
        loc="center right",
        bbox_to_anchor=(1.0, 0.42),
        frameon=False,
        fontsize=9.5,
    )
    mark(ax2, 2, 25 + 7, 3)
    mark(ax2, 4, 100 + 0.1, 4)
    ax2.text(
        8.2,
        111,
        "MODEL (upper bound), not a measurement",
        ha="right",
        va="top",
        fontsize=9,
        color=EVICT,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=EVICT, lw=1),
    )

    fig.text(0.98, 0.01, CREDIT, ha="right", va="bottom", fontsize=7.5, color=INK2)
    fig.subplots_adjust(bottom=0.13, top=0.84, wspace=0.25)
    fig.savefig(OUT / "llmd-prefix-routing-scaling-n.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_paths()
    capacity_window()
    scaling_n()
