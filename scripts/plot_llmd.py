#!/usr/bin/env python3
"""plot_llmd.py - hits and tail latency of the llm-d capacity series, router against bypass.

hits:      reads results/<date>-llmd-prefix-routing/points.jsonl (capacity points: K = 6, S >= 40K
           words): hit share of repeat turns against the load L, and p95@TTFT of repeat turns,
           with the model of the approach (Figure 2 there) as dashed lines.
placement: reads one router point's results/raw/<group>/ and the router pod's Envoy access log,
           matches every request to the pod that served it (start time and duration), and draws
           each conversation's turns over time and the conversations each replica holds.

Usage:
    python3 scripts/plot_llmd.py hits results/2026-12-13-llmd-prefix-routing/points.jsonl OUT.png
    python3 scripts/plot_llmd.py placement results/raw/<group> results/raw/<access-log>/envoy-access.jsonl OUT.png
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plotstyle import FOOTER_IN, INK, INK2, add_footer, style_axis  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"

PATH_A, PATH_B, CALLOUT = "#0F6E56", "#B5532B", "#D85A30"
C1 = 221_696  # KV capacity of one replica, tokens (vLLM log, measured setup)
N = 2  # replicas
FIRST_TOUCH = 0.81  # bypass share on repeat turns when everything fits, K = 6 (first-touch model)
MARKER = {40_000: "o", 60_000: "s", 90_000: "^"}
FULL_MISS_S = {40_000: 4.2, 60_000: 8.1, 90_000: 16.3}  # first turn, one conversation (measured)
HIT_S = (0.17, 0.54)  # a hit inside a pod, 40K-128K (probe 2026-12-14, measured)
SLO = "#4B3F9E"  # SLO lines (indigo, used only for SLO)
SLO_S = (
    (2.0, "-", "SLO 2 s (MLPerf server, Llama 3.1 8B, prompts ~0.8K tokens)"),
    (6.0, "--", "SLO 6 s (MLPerf, Llama 3.1 405B, set for long context)"),
)
TURN_TOKENS = 300  # tokens one turn adds (question + answer, load script defaults)
# Largest M that kept its hits / smallest M that broke, on N = 2 (measured: series 2026-12-13, rule 2026-12-14)
HELD_BROKE = {40_000: (10, 11), 60_000: (6, 7), 90_000: (4, 5)}
PARAMS, ATTN, PEAK = 4.02e9, 36 * 32 * 128, 362e12  # Qwen3-4B parameters, layers x heads x d_head; L40S BF16


def load(path: str) -> list[dict]:
    rows = [json.loads(line) for line in open(path)]
    return [r for r in rows if r["turns"] == 6 and r["start_words"] >= 40_000]


def badge(ax, n: int, x: float, y: float, **kw) -> None:
    ax.text(
        x,
        y,
        str(n),
        fontsize=8,
        color="white",
        ha="center",
        va="center",
        fontweight="bold",
        bbox={"boxstyle": "circle,pad=0.25", "fc": CALLOUT, "ec": "none"},
        zorder=6,
        **kw,
    )


def scatter(ax, rows: list[dict], y_of, pause: str) -> None:
    for r in rows:
        if r["pause_dist"] != pause:
            continue
        color = PATH_A if r["path"] == "router" else PATH_B
        ax.plot(
            r["load_x_end"],
            y_of(r),
            MARKER[r["start_words"]],
            ms=7.5,
            mec=color,
            mew=1.6,
            mfc=color if pause == "exp" else "white",
            zorder=4,
        )


# --- reference block: Notation, Formulas, Colors ------------------------------------------


def reference(
    fig,
    ax,
    columns: list[tuple[str, list[tuple]]],
    widths: list[float],
    step: float = 0.13,
    tops: list[tuple[float, float]] | None = None,
) -> None:
    """Blocks of items: side by side (widths) or at given (x, top) positions (tops). Items:
    ("sym", bold, text) and ("eq", bold, text) - bold term, regular rest; ("text", text);
    ("mark", plot kwargs, text), ("patch", Rectangle kwargs, text), ("line", plot kwargs, text)."""
    from matplotlib.patches import Rectangle

    ax.axis("off")
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    if tops is None:
        xs = [sum(widths[:i]) for i in range(len(widths))]
        tops = [(x, 1.0) for x in xs]
    for (head, items), (x0, top) in zip(columns, tops, strict=True):
        ax.text(x0, top, head, fontsize=9.6, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
        y = top - step * 1.35
        for item in items:
            kind = item[0]
            if kind in ("sym", "eq"):
                t = ax.text(
                    x0, y, item[1], fontsize=8.8, fontweight="bold", color=INK, va="center", transform=ax.transAxes
                )
                right = inv.transform(t.get_window_extent(renderer).p1)[0]
                ax.text(
                    right,
                    y,
                    (" - " if kind == "sym" else " ") + item[2],
                    fontsize=8.8,
                    color=INK2,
                    va="center",
                    transform=ax.transAxes,
                )
            elif kind == "text":
                ax.text(x0, y, item[1], fontsize=8.8, color=INK2, va="center", transform=ax.transAxes)
            else:
                cx = x0 + 0.015
                if kind == "mark":
                    ax.plot([cx], [y], transform=ax.transAxes, clip_on=False, ls="none", **item[1])
                elif kind == "line":
                    ax.plot([x0, x0 + 0.03], [y, y], transform=ax.transAxes, clip_on=False, **item[1])
                elif kind == "patch":
                    ax.add_patch(
                        Rectangle(
                            (x0, y - step * 0.35), 0.03, step * 0.7, transform=ax.transAxes, clip_on=False, **item[1]
                        )
                    )
                ax.text(x0 + 0.042, y, item[-1], fontsize=8.8, color=INK2, va="center", transform=ax.transAxes)
            y -= step


def _per100(y):
    """Replicas needed for 100 conversations from conversations per replica (and back)."""
    import numpy as np

    y = np.asarray(y, dtype=float)
    return 100 / np.clip(y, 1e-9, None)


def m_rows(ax, pairs: dict) -> None:
    """M under the points: one row per document length, so labels of close points do not collide."""
    from matplotlib.transforms import blended_transform_factory

    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for k, s in enumerate(sorted(MARKER)):
        y = 0.035 + k * 0.045
        ax.plot([0.27], [y], MARKER[s], ms=5, color=INK2, transform=tr, clip_on=False)
        ax.text(0.205, y, "M", fontsize=7.4, color=INK2, va="center", transform=tr, clip_on=False)
        for (s2, m), d in pairs.items():
            if s2 == s:
                ax.text(
                    d["router"]["load_x_end"],
                    y,
                    str(m),
                    fontsize=7.4,
                    color=INK,
                    ha="center",
                    va="center",
                    transform=tr,
                )


def saved_gpu_seconds(router: dict, bypass: dict) -> tuple[float, float]:
    """GPU-seconds of prefill per repeat turn that the router does not recompute and the Service does.

    Recomputed tokens differ by (bypass - router); a token of a full prefill of n tokens costs
    F(n) / n = 2 P + 2 x layers x heads x d_head x n FLOP (n = S + 1.1K, the mean repeat-turn prompt),
    at 52% (measured, calibration) and 35% (assumed) of the 362 TFLOPS BF16 dense peak."""
    n = router["start_words"] + 1100
    per_token_flop = 2 * PARAMS + 2 * ATTN * n
    tokens = (bypass["recomputed_prompt_tokens"] - router["recomputed_prompt_tokens"]) / router["ttft_ms"][
        "repeat_turns"
    ]["n"]
    return tokens * per_token_flop / (0.52 * PEAK), tokens * per_token_flop / (0.35 * PEAK)


def main(points: str, out: str) -> int:
    rows = load(points)
    pairs: dict[tuple[int, int], dict[str, dict]] = {}
    for r in rows:
        if r["pause_dist"] == "exp":
            pairs.setdefault((r["start_words"], r["dialogs"]), {})[r["path"]] = r
    fig = plt.figure(figsize=(19, 14))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.2, left=0.05, right=0.95, top=0.86, bottom=FOOTER_IN / 14 + 0.02)
    ax1, ax2, ax3, ref = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    xs = [i / 100 for i in range(30, 271)]

    # --- panel 1: hits ---
    style_axis(ax1, "hit share of repeat turns (prompt tokens from cache)   ↑ better")
    ax1.fill_between(
        xs, [FIRST_TOUCH * min(1, 1 / x) for x in xs], [min(1, N / x) for x in xs], color=PATH_A, alpha=0.07, lw=0
    )
    ax1.plot(xs, [min(1, N / x) for x in xs], "--", color=PATH_A, lw=1.3)
    ax1.plot(xs, [FIRST_TOUCH * min(1, 1 / x) for x in xs], "--", color=PATH_B, lw=1.3)
    for xv, txt in ((1.0, "one replica's KV\n(L = 1)"), (2.0, "the fleet's KV\n(L = N = 2)")):
        ax1.axvline(xv, color=INK2, lw=0.8, ls=(0, (2, 3)), zorder=1)
        ax1.text(xv + 0.02, 0.36, txt, fontsize=7.8, color=INK2, va="top")
    scatter(ax1, rows, lambda r: r["hit_share_repeat_turns"], "exp")
    scatter(ax1, rows, lambda r: r["hit_share_repeat_turns"], "fixed")
    ax1.set_xlim(0.3, 2.7)
    ax1.set_ylim(-0.2, 1.08)
    ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel("L = active history / KV of one replica (measured, end of the conversations)", color=INK2)
    ax1.set_title(
        "1. The router keeps every history while each replica's conversations fit in its KV whole;\n"
        "the plain Service loses one repeat turn in five even then",
        loc="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
        pad=34,
    )
    ax1.text(
        1.75,
        0.06,
        "dashed: MODEL (upper bound),\nnot a measurement",
        fontsize=8,
        color=INK2,
        bbox={"fc": "white", "ec": INK2, "lw": 0.6, "boxstyle": "round,pad=0.3"},
    )
    top = ax1.secondary_xaxis("top", functions=(lambda x: x * C1 / 1000, lambda k: k * 1000 / C1))
    top.set_xlabel("active history, thousand tokens on 2x L40S (measured setup)", color=INK2, fontsize=9)
    top.tick_params(colors=INK2, labelsize=8.5)
    m_rows(ax1, pairs)
    badge(ax1, 1, 0.38, 0.62)
    ax1.text(
        0.44,
        0.62,
        "Service: ~0.8 - a turn lands on a\nreplica that has not seen it",
        fontsize=8.6,
        color=PATH_B,
        va="center",
    )
    badge(ax1, 2, 1.1, 1.035)
    ax1.text(1.16, 1.035, "router: 1.00 - no conversation ever moved", fontsize=8.6, color=PATH_A, va="center")
    badge(ax1, 3, 1.04, 0.925)
    ax1.text(
        1.1,
        0.925,
        "near L = 2 a replica gets one conversation too many;\nthe router moves conversations, each move a full miss",
        fontsize=8.2,
        color=PATH_A,
        va="top",
    )
    ax1.annotate("", xy=(1.94, 0.80), xytext=(1.88, 0.855), arrowprops={"arrowstyle": "-", "color": CALLOUT, "lw": 1.1})
    badge(ax1, 4, 1.06, 0.2)
    ax1.text(1.12, 0.2, "fixed 30 s pauses (control): both collapse", fontsize=8.2, color=INK, va="center")
    ax1.annotate("", xy=(2.43, 0.19), xytext=(2.0, 0.2), arrowprops={"arrowstyle": "-", "color": CALLOUT, "lw": 1.1})

    # --- panel 2: tail latency, linear scale: the true size of the difference ---
    style_axis(ax2, "p95@TTFT of repeat turns, seconds   ↓ better")
    ax2.axhspan(0, HIT_S[1], color=PATH_A, alpha=0.12, lw=0)
    for s, sec in FULL_MISS_S.items():
        ax2.axhline(sec, color=INK2, lw=0.7, ls=":")
        ax2.text(
            2.72,
            sec,
            f"full miss,\n{s // 1000}K: {sec} s",
            fontsize=7.6,
            color=INK2,
            ha="left",
            va="center",
            clip_on=False,
        )
    scatter(ax2, rows, lambda r: r["ttft_ms"]["repeat_turns"]["p95"] / 1000, "exp")
    scatter(ax2, rows, lambda r: r["ttft_ms"]["repeat_turns"]["p95"] / 1000, "fixed")
    ax2.set_xlim(0.3, 2.7)
    ax2.set_ylim(-9, 40)
    ax2.set_yticks([0, 5, 10, 15, 20, 25, 30, 35, 40])
    ax2.set_xlabel("L = active history / KV of one replica", color=INK2)
    ax2.set_title(
        "2. Users feel it in the slowest turns: seconds of waiting for the first token on the\n"
        "Service (a full prefill of the history), under half a second on the router",
        loc="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
        pad=10,
    )
    m_rows(ax2, pairs)
    ax2.text(
        2.68,
        -1.5,
        f"zone of a hit: {HIT_S[0]}-{HIT_S[1]} s (measured inside a pod)",
        fontsize=8,
        color=PATH_A,
        ha="right",
        va="center",
    )
    badge(ax2, 5, 0.62, 26)
    ax2.text(
        0.68,
        26,
        "Service, all fits: the 1-in-5 miss is the p95 - a full\nprefill of the history, 4-21 s; past L = 1 up to 37 s",
        fontsize=8.6,
        color=PATH_B,
        va="center",
    )
    badge(ax2, 6, 0.62, 3.3)
    ax2.text(
        0.68,
        3.3,
        "router: 0.23-0.49 s - tokenizing the history + ~300 new tokens",
        fontsize=8.6,
        color=PATH_A,
        va="center",
    )
    for sec, ls, label in SLO_S:
        ax2.axhline(sec, color=SLO, lw=1.2, ls=ls, zorder=2)
        ax2.text(
            2.68,
            sec + (0.3 if sec > 3 else -0.3),
            label,
            fontsize=7.8,
            color=SLO,
            va="bottom" if sec > 3 else "top",
            ha="right",
        )
    badge(ax2, 7, 0.62, 34)
    ax2.text(
        0.68,
        34,
        "past L = 2 the router's tail reaches full misses too.\nCapacity at SLO 2 s: router up to L = 1.66, Service 0;\nat 6 s the Service passes only 40K with L <= 1",
        fontsize=8.2,
        color=PATH_A,
        va="center",
    )

    # --- panel 3: whole conversations one replica keeps, and the replicas a fleet needs ---
    style_axis(ax3, "conversations one replica keeps whole (floor(C1 / S_end))   \u2191 better")
    ax3.set_xscale("log")
    sizes = [10_000 * 1.02**i for i in range(0, 245)]
    fit = [C1 // (x + 6 * TURN_TOKENS) for x in sizes]
    ax3.step(sizes, fit, where="post", color=PATH_A, lw=2, zorder=3)
    limit = C1 - 6 * TURN_TOKENS  # longest document whose conversation still fits one replica
    ax3.axvspan(limit, 1.3e6, color=INK2, alpha=0.10, lw=0)
    ax3.axvline(limit, color=INK, lw=1.3)
    ax3.text(limit * 1.03, 17.6, f"one replica's KV:\nC1 = {C1 / 1000:.0f}K tokens", fontsize=8.4, color=INK, va="top")
    ax3.text(
        1.05e6,
        14.5,
        "routing\ncannot help:\na conversation\nis larger than\none replica's KV",
        fontsize=8.2,
        color=INK,
        ha="right",
        va="top",
    )
    for x, txt in ((128_000, "today: 128K"), (1_000_000, "next: 1M")):
        ax3.axvline(x, color=INK2, lw=0.9, ls=(0, (2, 3)))
        ax3.text(
            x * (1.03 if x < 500_000 else 0.97),
            19.3,
            txt,
            fontsize=8.4,
            color=INK2,
            va="top",
            ha="left" if x < 500_000 else "right",
        )
    for s, (held, broke) in HELD_BROKE.items():
        ax3.plot(s, held / N, MARKER[s], ms=8, color=PATH_A, zorder=5)
        ax3.plot(s, broke / N, MARKER[s], ms=8, mfc="white", mec=MISS, mew=1.6, zorder=5)
    ax3.set_xlim(9_000, 1.3e6)
    ax3.set_ylim(0, 20)
    ax3.set_xticks([10_000, 30_000, 100_000, 300_000, 1_000_000])
    ax3.set_xticklabels(["10K", "30K", "100K", "300K", "1M"])
    ax3.minorticks_off()
    ax3.set_xlabel("S = opening document, tokens (log scale); a conversation ends at S + 6 turns x ~300", color=INK2)
    right = ax3.secondary_yaxis("right", functions=(_per100, _per100))
    right.set_ylabel("replicas the router needs for 100 conversations", color=INK2, fontsize=9.5)
    right.set_yticks([5, 7, 10, 20, 50, 100])
    right.tick_params(colors=INK2, labelsize=9)
    ax3.set_title(
        "3. What a fleet needs: a replica keeps only whole conversations - 5 at 40K, 1 at 128K,\n"
        "none at 1M; past one replica's KV no number of replicas helps (C1 of the measured setup)",
        loc="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
        pad=10,
    )
    badge(ax3, 8, 10_300, 3.2)
    ax3.text(
        11_000,
        3.2,
        "steps - calculated (model);\npoints - measured, N = 2,\nboth sides of each step:\nfilled - largest M that kept hits,\n"
        "hollow - next M, broke (cascade);\nthe model predicted both",
        fontsize=8.4,
        color=PATH_A,
        va="center",
        bbox={"fc": "white", "ec": INK2, "lw": 0.6, "boxstyle": "round,pad=0.3"},
    )
    badge(ax3, 9, 135_000, 6.5)
    ax3.text(
        142_000,
        6.5,
        "128K: 1 conversation per replica -\n100 conversations need 100 replicas;\n"
        "the Service: the whole fleet keeps 1",
        fontsize=8.4,
        color=INK,
        va="center",
    )
    badge(ax3, 10, 300_000, 3.0)
    ax3.text(
        315_000,
        3.0,
        "1M: KV offload (tiered\ncache) or more memory\nper replica, not routing",
        fontsize=8.4,
        color=INK,
        va="center",
    )

    gray = {"mec": INK2, "mfc": INK2, "ms": 7}
    reference(
        fig,
        ref,
        [
            (
                "Notation",
                [
                    ("sym", "L", "how many replicas' worth of KV all active conversations need:"),
                    ("text", "      L = 1 fills one replica, L = 2 both (end of the conversations)"),
                    ("sym", "C1", "KV of one replica: 221,696 tokens (measured setup)"),
                    ("sym", "N", "replicas: 2 in the runs"),
                    ("sym", "S", "opening document: 40K / 60K / 90K words (~tokens)"),
                    ("sym", "K", "turns per conversation: 6;  S_end = S + K x ~300"),
                    ("sym", "M", "conversations at once (rows under panels 1-2)"),
                    ("sym", "SLO", "p95@TTFT target (MLPerf references; p99 there)"),
                    ("text", "a marker - one run (one path, one S, one M)"),
                ],
            ),
            (
                "Colors and markers",
                [
                    ("mark", {"marker": "o", "mec": PATH_A, "mfc": PATH_A, "ms": 7}, "path A, llm-d router"),
                    ("mark", {"marker": "o", "mec": PATH_B, "mfc": PATH_B, "ms": 7}, "path B, plain Service"),
                    (
                        "mark",
                        {"marker": "o", "mec": INK2, "mfc": "white", "mew": 1.5, "ms": 7},
                        "fixed 30 s pauses (control)",
                    ),
                    ("mark", {"marker": "o", **gray}, "40K   (square 60K, triangle 90K)"),
                    (
                        "mark",
                        {"marker": "o", "mec": MISS, "mfc": "white", "mew": 1.6, "ms": 7},
                        "M that broke on N = 2 (panel 3)",
                    ),
                    ("line", {"color": PATH_A, "ls": "--", "lw": 1.3}, "model, router (Service: brown)"),
                    ("line", {"color": INK2, "ls": ":", "lw": 1.0}, "full miss: first turn, one conversation"),
                    ("line", {"color": SLO, "lw": 1.2}, "SLO 2 s  (dashed: 6 s)"),
                    ("patch", {"fc": PATH_A, "alpha": 0.12, "ec": "none"}, "hits the router keeps / zone of a hit"),
                    ("patch", {"fc": INK2, "alpha": 0.10, "ec": "none"}, "routing cannot help (panel 3)"),
                ],
            ),
            (
                "Formulas",
                [
                    ("eq", "router model:", "min(1, N / L) - the fleet's KV holds distinct histories"),
                    ("eq", "Service model:", "0.81 x min(1, 1 / L) - every replica keeps a copy of every history"),
                    ("eq", "0.81", "= 1 - (E - 1) / (K - 1),  E = N (1 - (1 - 1/N)^K) replicas a conversation touches"),
                    ("eq", "capacity at SLO", "= largest L with p95@TTFT <= SLO"),
                    ("eq", "per replica", "= floor(C1 / S_end) whole conversations (a conversation is not split)"),
                    ("eq", "replicas needed", "= ceil(M / floor(C1 / S_end)), plus headroom; none if S_end > C1"),
                    ("eq", "the Service", "keeps floor(C1 / S_end) conversations for the whole fleet, whatever N"),
                ],
            ),
        ],
        widths=[],
        step=0.052,
        tops=[(0.0, 1.0), (0.55, 1.0), (0.0, 0.42)],
    )
    fig.suptitle(
        "Hits llm-d keeps \u2192 the seconds users wait \u2192 the replicas a fleet needs, from 40K to 1M of context",
        x=0.05,
        ha="left",
        y=0.975,
        fontsize=15,
        color=INK,
        fontweight="bold",
    )
    fig.text(
        0.05,
        0.945,
        "llm-d prefix routing against a plain Kubernetes Service: two replicas of Qwen3-4B on "
        "2x L40S, conversations with long documents (measured 2026-12-13 and 14)",
        fontsize=10.5,
        color=INK2,
    )
    add_footer(fig)
    fig.savefig(out, dpi=150)
    return 0


# --- placement ------------------------------------------------------------------------------

BOX = {"fc": "#fcfcfb", "ec": "none", "pad": 1.5}  # callout text above the move lines
POD_A, POD_B, MISS = "#2a78d6", "#E8A317", "#B03A2E"  # replicas A and B, eviction and misses


def ts(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def match_pods(requests: list[dict], access_log: str, pods: dict[str, str]) -> list[dict]:
    """Serving pod of each request: the access-log line nearest in start time (< 1 s) and duration (< 300 ms)."""
    by_ip = {addr.split(":")[0]: name for name, addr in pods.items()}
    lines = [json.loads(x) for x in open(access_log) if x.startswith("{")]
    log = [(ts(x["start_time"]), x["duration_ms"], x["upstream"].split(":")[0]) for x in lines]
    used: set[int] = set()
    out = []
    for r in requests:
        t = ts(r["t_start_utc"])
        best = None
        for i, (start, dur, _) in enumerate(log):
            dt, dd = abs(start - t), abs(dur - r["e2el_ms"])
            if i not in used and dt < 1.0 and dd < 300 and (best is None or dt + dd / 1000 < best[0]):
                best = (dt + dd / 1000, i)
        pod = None
        if best:
            used.add(best[1])
            pod = by_ip.get(log[best[1]][2])
        out.append({**r, "pod": pod})
    return out


def placement(group_dir: str, access_log: str, out: str) -> int:
    g = Path(group_dir)
    meta = json.loads((g / "meta.json").read_text())
    reqs = match_pods([json.loads(x) for x in open(g / "requests.jsonl")], access_log, meta["pods"])
    names = sorted(meta["pods"])
    color = {names[0]: POD_A, names[1]: POD_B}
    label = {names[0]: "replica A", names[1]: "replica B"}
    t0 = min(ts(r["t_start_utc"]) for r in reqs)
    size = max(r["prompt_tokens"] for r in reqs)  # largest history, tokens
    fit = C1 // size  # whole conversations one replica's KV holds

    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.2, 2.4, 1.15],
        hspace=0.5,
        left=0.07,
        right=0.985,
        top=0.86,
        bottom=FOOTER_IN / 8.4 + 0.02,
    )
    ax2, ax1, ref = (fig.add_subplot(gs[i]) for i in range(3))
    ref.axis("off")
    style_axis(ax1, "conversation")
    holder: dict[int, str] = {}
    events = []
    moves: list[float] = []
    for r in sorted(reqs, key=lambda r: ts(r["t_start_utc"])):
        start = ts(r["t_start_utc"]) - t0
        miss = r["turn"] > 1 and (r["cached_tokens"] or 0) < 0.9 * r["prompt_tokens"]
        moved = r["turn"] > 1 and holder.get(r["dialog"]) not in (None, r["pod"])
        ax1.barh(
            r["dialog"],
            r["e2el_ms"] / 1000,
            left=start,
            height=0.56,
            color=color[r["pod"]],
            hatch="////" if miss else None,
            edgecolor=MISS if miss else color[r["pod"]],
            lw=1.4 if miss else 0,
        )
        if moved:
            ax1.plot(start, r["dialog"], marker=">", color=MISS, ms=7, zorder=5)
            moves.append(start)
        holder[r["dialog"]] = r["pod"]
        events.append((start, dict(holder)))
    ax1.set_yticks(sorted({r["dialog"] for r in reqs}))
    ax1.invert_yaxis()
    ax1.set_xlabel("seconds since the first request (bar: request from send to last token)", color=INK2)
    ax2.set_title(
        "Near L = 2 the router's stickiness turns into a cascade:\none replica holds a conversation too many "
        "\u2192 it evicts \u2192 the router moves conversations \u2192 every move is a full miss (~8 s to the first token)",
        loc="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
    )

    style_axis(ax2, "conversations held")
    end = max(ts(r["t_start_utc"]) + r["e2el_ms"] / 1000 for r in reqs) - t0
    for name in names:
        xs, ys = [0.0], [0]
        for t, h in events:
            xs.append(t)
            ys.append(sum(1 for v in h.values() if v == name))
        xs.append(end)
        ys.append(ys[-1])
        ax2.step(xs, ys, where="post", color=color[name], lw=2, label=label[name])
    ax2.axhline(fit + 0.5, color=MISS, ls="--", lw=1.1)
    ax2.text(
        end,
        fit + 0.62,
        f"KV of one replica holds {fit} whole conversations of ~{size // 1000}K tokens",
        color=MISS,
        fontsize=8.4,
        ha="right",
    )
    ax2.set_ylim(0, max(fit + 2, 5))
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xlabel("seconds since the first request", color=INK2)
    ax1.set_title(
        "Each conversation's turns, colored by the replica that served them", loc="left", fontsize=10, color=INK
    )
    for t in moves:  # a move links a step in the upper panel to a turn in the lower one
        for ax in (ax1, ax2):
            ax.axvline(t, color=MISS, ls=":", lw=0.9, alpha=0.8, zorder=1)
    if Path(group_dir).name.endswith("cap60k-m7-r1"):  # callouts are placed for this point
        badge(ax2, 1, 12, 4.55)
        ax2.text(15, 4.55, "B takes a 4th conversation", fontsize=8.4, color=INK, va="center", bbox=BOX, zorder=5)
        badge(ax2, 2, 82, 4.55)
        ax2.text(
            85,
            4.55,
            "two moves within 5 s, in opposite directions",
            fontsize=8.4,
            color=INK,
            va="center",
            bbox=BOX,
            zorder=5,
        )
        badge(ax1, 3, 44, 1.5)
        ax1.text(
            47,
            1.5,
            "B runs out of KV (calculated); the router moves conversation 2 to A - a full miss",
            fontsize=8.4,
            color=INK,
            va="center",
            bbox=BOX,
            zorder=5,
        )
        badge(ax1, 4, 62, 3.5)
        ax1.text(
            65,
            3.5,
            "A now holds 4 as well: misses on both replicas (cascade)",
            fontsize=8.4,
            color=INK,
            va="center",
            bbox=BOX,
            zorder=5,
        )
        badge(ax1, 5, 128, 0.5)
        ax1.text(
            131,
            0.5,
            "the replica holding 4 keeps missing \u2192 each miss: ~8 s to the first token instead of ~0.3 s \u2192 ~8 GPU-s of prefill",
            fontsize=8.4,
            color=INK,
            va="center",
            bbox=BOX,
            zorder=5,
        )
    return finish_placement(fig, ax1, ax2, ref, reqs, names, label, out)


def finish_placement(fig, ax1, ax2, ref, reqs, names, label, out) -> int:
    reference(
        fig,
        ref,
        [
            (
                "Notation",
                [
                    ("sym", "row", "one conversation, 6 turns;  bar - one request, send to last token"),
                    ("sym", "L", "active history / KV of one replica: 1.95 at the end (measured)"),
                    ("sym", "C1", "KV of one replica: 221,696 tokens (measured)"),
                    ("sym", "full miss", "at 60K: ~8.1 s for the user (first turn, measured)"),
                ],
            ),
            (
                "Formulas and source",
                [
                    ("eq", "fit", "= floor(C1 / largest history) = 3 whole conversations per replica"),
                    ("eq", "no cascade while", "ceil(M / N) x S <= C1 (here ceil(7 / 2) = 4 > 3)"),
                    ("text", "pod of each request: the router's Envoy access log (upstream),"),
                    ("text", "matched by start time and duration; the router does not return it"),
                ],
            ),
            (
                "Colors and markers",
                [
                    ("patch", {"fc": POD_A, "ec": "none"}, f"{label[names[0]]}"),
                    ("patch", {"fc": POD_B, "ec": "none"}, f"{label[names[1]]}"),
                    (
                        "patch",
                        {"fc": POD_B, "hatch": "////", "ec": MISS, "lw": 1.2},
                        "a repeat turn that missed the cache",
                    ),
                    ("mark", {"marker": ">", "color": MISS, "ms": 7}, "the router moved the conversation"),
                    ("line", {"color": MISS, "ls": ":", "lw": 1.0}, "a move, across both panels"),
                    ("line", {"color": MISS, "ls": "--", "lw": 1.1}, "whole conversations one replica's KV holds"),
                ],
            ),
        ],
        widths=[0.33, 0.37, 0.30],
        step=0.15,
    )
    fig.suptitle(
        "llm-d router, two replicas of Qwen3-4B on 2x L40S: 7 conversations with 60K-word documents, "
        "random think time (measured, 2026-12-13)",
        x=0.07,
        ha="left",
        y=0.975,
        fontsize=10,
        color=INK2,
    )
    add_footer(fig)
    fig.savefig(out, dpi=150)
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "hits":
        sys.exit(main(*sys.argv[2:4]))
    if mode == "placement":
        sys.exit(placement(*sys.argv[2:5]))
    print(__doc__, file=sys.stderr)
    sys.exit(2)
