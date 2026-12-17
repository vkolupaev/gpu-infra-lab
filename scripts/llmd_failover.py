#!/usr/bin/env python3
"""What clients see while the llm-d router is down: one short request after another, the gap in answers.

Sends a short chat request every --every seconds, each on its own connection, and prints a line when
answers stop or come back and when another replica answers. Meanwhile remove the router pod by hand:

    python3 scripts/llmd_failover.py --target 10.96.12.34:80 --seconds 90
    kubectl -n llm-d-lab delete pod <router pod>      # in another terminal, after about 15 s

The result is the number of failed requests and the longest gap: from the first failed request to the
next answered one, by send time, so it is exact to --every. On the simulator a reply names its replica,
so the log also shows whether the router still keeps one conversation on one replica (Python 3.12+,
standard library only).
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import llmd_load  # noqa: E402  (path set above)

FAILURES = (OSError, RuntimeError, ValueError, http.client.HTTPException)


def longest_gap(probes: list[dict]) -> float:
    """Seconds from the first failed request of a series to the next answered one; the last probe closes an open gap."""
    worst, since = 0.0, None
    for probe in sorted(probes, key=lambda p: p["t"]):
        if not probe["ok"] and since is None:
            since = probe["t"]
        if since is not None:
            worst = max(worst, probe["t"] - since)
        if probe["ok"]:
            since = None
    return round(worst, 3)


def summary(probes: list[dict]) -> str:
    failed = [p for p in probes if not p["ok"]]
    errors = sorted({p["error"] for p in failed})
    text = f"requests {len(probes)}, failed {len(failed)}, longest gap {longest_gap(probes):.1f} s"
    return text + (f" | {'; '.join(errors)}" if errors else "")


def probe(target: str, timeout: float, t: float, text: str, probes: list[dict], lock: threading.Lock) -> None:
    """One request; its outcome goes to probes."""
    out = {"t": round(t, 2), "ok": True, "replica": None, "error": None}
    try:
        out["replica"] = llmd_load.chat(target, [{"role": "user", "content": text}], 1, timeout).get("pod")
    except FAILURES as err:
        out |= {"ok": False, "error": f"{type(err).__name__}: {err}"[:120]}
    with lock:
        probes.append(out)


def watch(target: str, seconds: float, every: float, timeout: float, text: str) -> list[dict]:
    """Requests at a fixed rate: a slow or hanging one does not delay the next."""
    probes, threads, lock, start = [], [], threading.Lock(), time.perf_counter()
    for n in range(round(seconds / every)):
        time.sleep(max(0.0, n * every - (time.perf_counter() - start)))
        thread = threading.Thread(target=probe, args=(target, timeout, n * every, text, probes, lock), daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join(timeout + 5)
    return sorted(probes, key=lambda p: p["t"])


def changes(probes: list[dict]) -> list[str]:
    """One line for every change: answers stop or return, another replica answers."""
    lines, before = [], None
    for p in probes:
        now = (p["ok"], p["replica"])
        if now != before:
            lines.append(f"{p['t']:7.1f} s  " + (f"ok, {p['replica'] or 'replica unknown'}" if p["ok"] else p["error"]))
        before = now
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--target", required=True, help="host:port of the path under test")
    p.add_argument("--seconds", type=float, default=90.0)
    p.add_argument("--every", type=float, default=0.25)
    p.add_argument("--timeout", type=float, default=5.0, help="a request without an answer by then has failed")
    p.add_argument("--words", type=int, default=400, help="length of the request, the same text every time")
    p.add_argument("--out", type=Path, help="JSONL with every request")
    args = p.parse_args(argv)
    text = " ".join(f"word{n}" for n in range(args.words))
    print(f"{args.target}: a request every {args.every} s for {args.seconds:.0f} s", flush=True)
    probes = watch(args.target, args.seconds, args.every, args.timeout, text)
    print("\n".join(changes(probes)))
    print(summary(probes))
    if args.out:
        args.out.write_text("".join(json.dumps(x) + "\n" for x in probes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
