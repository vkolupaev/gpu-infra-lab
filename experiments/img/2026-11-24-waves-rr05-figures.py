"""Figures for experiments/2026-11-24-waves-rr05.md.

Figure 1 (model, not a measurement): a step-level model of vLLM continuous batching for
the two closed-loop runs at C = 8, fixed vs +/-50% request lengths.
Figure 2 (measured): nvidia-smi utilization.memory and power.draw, ~1 sample/s, for the
same two runs (results/raw/<group>/gpu-monitor.csv).

Usage: python3 experiments/img/2026-11-24-waves-rr05-figures.py [results/raw]
Writes experiments/img/2026-11-24-waves-rr05-{mechanism,telemetry}.png next to itself.
"""

import csv
import datetime as dt
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parent.parent / "results" / "raw"
CREDIT = "github.com/vkolupaev/gpu-infra-lab · CC BY-NC-ND 4.0"

C = 8
STEP_S = 0.0121  # pure decode step: p50@ITL = 12.05-12.15 ms (measured)
PREFILL_S_PER_TOKEN = 13.9e9 / 235e12  # 13.9 GFLOP/token at ~235 TFLOP/s (from 485 ms)
BUDGET = 8192  # max_num_batched_tokens
T_END = 7.6

PREFILL_C = "#5DCAA5"
DECODE_C = "#C8EEDF"
EDGE = "#2F4F4F"
END_C = "#B03A2E"
HL_C = "#D85A30"  # callouts: what to look at

RUNS = [
    ("20261025T101616Z_qwen3-8b_0798e2f", "2026-10-25 10:20:45", 36.07, "Fixed lengths (1024 in / 256 out)"),
    (
        "20261124T044713Z_qwen3-8b_74e520b",
        "2026-11-24 04:49:57",
        38.64,
        "Lengths spread ±50% (512-1536 in / 128-384 out)",
    ),
]


def simulate(fixed, seed=0):
    """Each step: one decode token for every running request + chunked prefill."""
    rng = random.Random(seed)

    def new_req(slot, t):
        inp, out = (1024, 256) if fixed else (rng.randint(512, 1536), rng.randint(128, 384))
        return {"slot": slot, "arr": t, "pf_left": inp, "out_left": out, "pf_start": None, "first": None, "end": None}

    t, waiting, running, done, steps = 0.0, [new_req(s, 0.0) for s in range(C)], [], [], []
    while t < T_END:
        budget = BUDGET - len(running)
        chunks = []
        for r in waiting:
            if budget <= 0:
                break
            take = min(r["pf_left"], budget)
            budget -= take
            chunks.append((r, take))
        pf_tokens = sum(take for _, take in chunks)
        t_next = t + STEP_S + pf_tokens * PREFILL_S_PER_TOKEN
        steps.append((t, t_next, pf_tokens))
        for r in running:
            r["out_left"] -= 1
        for r, take in chunks:
            r["pf_start"] = t if r["pf_start"] is None else r["pf_start"]
            r["pf_left"] -= take
            if r["pf_left"] == 0:  # first token at the end of its last chunk
                r["first"] = t_next
                r["out_left"] -= 1
                waiting.remove(r)
                running.append(r)
        for r in [r for r in running if r["out_left"] <= 0]:
            r["end"] = t_next
            running.remove(r)
            done.append(r)
            waiting.append(new_req(r["slot"], t_next))  # closed loop
        t = t_next
    return done + running + waiting, steps


def draw_model(ax, ax_steps, fixed, title):
    reqs, steps = simulate(fixed)
    for r in reqs:
        if r["pf_start"] is None:
            continue
        y = C - 1 - r["slot"]
        first = r["first"] if r["first"] is not None else T_END
        ax.add_patch(Rectangle((r["pf_start"], y + 0.15), first - r["pf_start"], 0.7, fc=PREFILL_C, ec=EDGE, lw=0.6))
        if r["first"] is not None:
            end = r["end"] if r["end"] is not None else T_END
            ax.add_patch(Rectangle((first, y + 0.15), end - first, 0.7, fc=DECODE_C, ec=EDGE, lw=0.6))
        if r["end"] is not None and r["end"] < T_END:
            ax.plot([r["end"]] * 2, [y + 0.05, y + 0.95], color=END_C, lw=1.6)
    ax.set_xlim(0, T_END)
    ax.set_ylim(0, C + 0.8)
    ax.set_yticks([i + 0.5 for i in range(C)])
    ax.set_yticklabels([f"client slot {C - i}" for i in range(C)], fontsize=9)
    ax.set_title(title, fontsize=13, loc="left", fontweight="bold")
    ax.tick_params(axis="x", labelbottom=False)
    for t0, t1, pf in steps:
        if pf:
            ax_steps.bar(t0, pf, width=max(t1 - t0, 0.03), align="edge", color=PREFILL_C, ec=EDGE, lw=0.5)
    ax_steps.axhline(BUDGET, color="#888", ls="--", lw=1)
    ax_steps.text(T_END - 0.05, BUDGET * 0.92, "step limit 8192 tokens", ha="right", va="top", fontsize=9, color="#555")
    ax_steps.set_xlim(0, T_END)
    ax_steps.set_ylim(0, 9000)
    ax_steps.set_yticks([0, 4096, 8192])
    ax_steps.set_ylabel("prefill tokens\nper step", fontsize=9.5)
    return reqs


BOX = dict(boxstyle="round,pad=0.4", fc="#FFF6E0", ec=HL_C, lw=1.5)


def mark(ax, x, y, n):
    ax.text(
        x,
        y,
        n,
        fontsize=13,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=6,
        bbox=dict(boxstyle="circle,pad=0.25", fc=HL_C, ec="none"),
    )


def annotate(a1, a2, r1, r2):
    """Callouts: what the reader should look at (numbers match the caption)."""
    wave = sorted(r["end"] for r in r1 if r["end"] is not None)[0]
    nxt = min(r["first"] for r in r1 if r["first"] is not None and r["first"] > wave)
    a1.axvspan(wave - 0.03, wave + 0.03, color=HL_C, alpha=0.35, zorder=5)
    mark(a1, wave, 8.35, "1")
    a1.annotate(
        "1  All 8 requests end on the same step,\n    so the next 8 arrive together",
        xy=(wave - 0.04, 6.5),
        xytext=(0.9, 6.2),
        fontsize=11,
        va="center",
        bbox=BOX,
        arrowprops=dict(arrowstyle="->", color=HL_C, lw=2),
        zorder=7,
    )
    a1.annotate("", xy=(wave, 3.5), xytext=(nxt, 3.5), zorder=7, arrowprops=dict(arrowstyle="<->", color=HL_C, lw=2.2))
    mark(a1, (wave + nxt) / 2, 2.9, "2")
    a1.annotate(
        "2  They share one 8192-token prefill:\n    every request waits ~0.5 s for its first token",
        xy=((wave + nxt) / 2, 3.4),
        xytext=(4.5, 1.6),
        fontsize=11,
        va="center",
        bbox=BOX,
        zorder=7,
        arrowprops=dict(arrowstyle="->", color=HL_C, lw=2),
    )
    first0 = max(r["first"] for r in r2 if r["arr"] == 0 and r["first"] is not None)
    a2.axvspan(0, first0, color=HL_C, alpha=0.18, zorder=5)
    mark(a2, first0 / 2, 8.35, "4")
    a2.annotate(
        "4  The start is still a wave: the first 8 requests\n    are sent together. This is the slow tail (p95)",
        xy=(first0, 6.5),
        xytext=(0.9, 5.2),
        fontsize=11,
        va="center",
        bbox=BOX,
        zorder=7,
        arrowprops=dict(arrowstyle="->", color=HL_C, lw=2),
    )
    late = sorted((r for r in r2 if r["first"] is not None and 2.0 < r["pf_start"] < 4.5), key=lambda r: r["pf_start"])[
        0
    ]
    y = C - 1 - late["slot"] + 0.5
    mark(a2, late["pf_start"] - 0.15, y + 0.75, "3")
    a2.annotate(
        "3  Requests now end one at a time: each prefill is short,\n    the first token comes ~4x sooner",
        xy=(late["pf_start"], y),
        xytext=(0.75, 2.5),
        fontsize=11,
        va="center",
        bbox=BOX,
        zorder=7,
        arrowprops=dict(arrowstyle="->", color=HL_C, lw=2),
    )


def figure_mechanism():
    fig = plt.figure(figsize=(16, 10.5), dpi=100)
    gs = fig.add_gridspec(5, 1, height_ratios=[3, 0.9, 0.3, 3, 0.9], hspace=0.12)
    a1, s1, a2, s2 = (fig.add_subplot(gs[i]) for i in (0, 1, 3, 4))
    r1 = draw_model(a1, s1, True, RUNS[0][3] + ": requests move in waves")
    r2 = draw_model(a2, s2, False, RUNS[1][3] + ": the waves break up")
    annotate(a1, a2, r1, r2)
    s1.tick_params(axis="x", labelbottom=True)
    s2.set_xlabel("time, s", fontsize=10)
    handles = [
        Rectangle((0, 0), 1, 1, fc=PREFILL_C, ec=EDGE),
        Rectangle((0, 0), 1, 1, fc=DECODE_C, ec=EDGE),
        plt.Line2D([0], [0], color=END_C, lw=2),
    ]
    fig.legend(
        handles,
        [
            "prefill (first token at its end)",
            "decode: one token per step (~12 ms), one step for all requests",
            "request done: the client sends the next one (closed loop, C = 8)",
        ],
        loc="upper center",
        ncol=3,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.text(
        0.01,
        0.005,
        "Model, not a measurement: vLLM continuous batching with chunked "
        "prefill; decode step 12.1 ms, prefill 13.9 GFLOP/token at 235 TFLOP/s. "
        "TTFT values are measured.",
        fontsize=9,
        color="#555",
    )
    fig.text(0.99, 0.005, CREDIT, ha="right", fontsize=9, color="#555")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.07)
    fig.savefig(OUT / "2026-11-24-waves-rr05-mechanism.png")


def load(group, end, dur):
    end_t = dt.datetime.fromisoformat(end)
    start_t = end_t - dt.timedelta(seconds=dur)
    rows = []
    with open(RAW / group / "gpu-monitor.csv") as f:
        for row in csv.reader(f):
            if row[0].startswith("timestamp"):
                continue
            t = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
            x = (t - start_t).total_seconds()
            if 0.5 <= x <= dur:
                rows.append((x, float(row[2].split()[0]), float(row[4].split()[0])))
    return rows


def figure_telemetry():
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), dpi=100, sharex=True)
    for col, (group, end, dur, label) in enumerate(RUNS):
        rows = load(group, end, dur)
        xs = [r[0] for r in rows]
        for row_i, (idx, name, ylim) in enumerate(
            [(1, "utilization.memory, %", (0, 100)), (2, "power.draw, W", (250, 460))]
        ):
            ax = axes[row_i][col]
            ys = [r[idx] for r in rows]
            ax.plot(xs, ys, color="#2F7F68", lw=1.1)
            ax.scatter(xs, ys, s=28, color=PREFILL_C, edgecolor="#2F7F68", zorder=3)
            ax.set_ylim(*ylim)
            if col == 0:
                ax.set_ylabel(name, fontsize=10)
            if row_i == 0:
                ax.set_title(label, fontsize=12, loc="left", fontweight="bold")
        axes[1][col].set_xlabel("time from the start of the run, s", fontsize=10)
    fig.text(
        0.01,
        0.005,
        "Measured: nvidia-smi, ~1 sample/s, 1x A100-SXM4-80GB. "
        "utilization.memory is the share of time in the last sampling window; "
        "power.draw is a short-window reading.",
        fontsize=9,
        color="#555",
    )
    fig.text(0.99, 0.005, CREDIT, ha="right", fontsize=9, color="#555")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.11, hspace=0.12, wspace=0.08)
    fig.savefig(OUT / "2026-11-24-waves-rr05-telemetry.png")


if __name__ == "__main__":
    figure_mechanism()
    figure_telemetry()
