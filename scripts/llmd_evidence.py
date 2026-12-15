#!/usr/bin/env python3
"""One readable line per request from sources the live view (llmd_demo.py) does not feed.

    router     the router's Envoy access log: the pod it chose (llm-d path only)
    counters   the prefix cache counters of every model server (both paths)

A plain Kubernetes Service keeps no log of its choices: the node forwards each connection by
kernel rules. A request it sent shows up here only in the counters of the replica that served it.

Replica numbers match the page: the pods in name order. scripts/llmd-demo-panes.sh runs both.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

import llmd_load

PODS = 'jsonpath={range .items[*]}{.metadata.name} {.status.podIP} {.metadata.deletionTimestamp}{"\\n"}{end}'


def kubectl(args: argparse.Namespace) -> list[str]:
    return ["kubectl", *(["--context", args.context] if args.context else []), "-n", args.ns]


def fleet(args: argparse.Namespace) -> dict[str, str]:
    """Model server pods as {name: "ip:8000"}, in name order; pods being deleted have a third field."""
    cmd = [*kubectl(args), "get", "pods", "-l", "app=llmd-model", "-o", PODS]
    pairs = [line.split() for line in subprocess.check_output(cmd, text=True).splitlines()]
    return {p[0]: f"{p[1]}:8000" for p in sorted(pairs) if len(p) == 2}


def router_line(raw: str, pods: dict[str, str]) -> str | None:
    """An access log entry as one line, None for anything else in the log."""
    try:
        entry = json.loads(raw[raw.index("{") :])
        start = datetime.fromisoformat(entry["start_time"]).astimezone()
        upstream, status, ms = entry["upstream"], entry["status"], entry["duration_ms"]
    except (ValueError, KeyError, TypeError):
        return None
    number = list(pods.values()).index(upstream) + 1 if upstream in pods.values() else "?"
    return f"{start:%H:%M:%S}  replica {number}  {upstream}  status {status}  {ms / 1000:.2f} s"


def counter_line(number: int, name: str, queries: float, hits: float) -> str:
    share = f"{hits / queries:.0%}" if queries else "n/a"
    return f"{datetime.now():%H:%M:%S}  replica {number}  {name}  +{queries:,.0f} tokens, {share} from cache"


def router(args: argparse.Namespace) -> None:
    cmd = [*kubectl(args), "logs", "-f", "--all-containers", "--tail=0", "deployment/router-epp"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for raw in proc.stdout:
            if router_line(raw, {}):  # read the fleet every time: scaling renumbers the replicas
                print(router_line(raw, fleet(args)), flush=True)


def counters(args: argparse.Namespace) -> None:
    pods, last, checked = {}, {}, 0.0
    while True:
        try:
            if time.monotonic() - checked > 5:
                pods, checked = fleet(args), time.monotonic()
            now = llmd_load.snapshot(pods)
        except (OSError, subprocess.CalledProcessError):  # a pod is starting or going away
            checked = 0.0
            time.sleep(1)
            continue
        for number, name in enumerate(pods, 1):
            if name in last and now[name]["queries"] > last[name]["queries"]:
                delta = {k: now[name][k] - last[name][k] for k in ("queries", "hits")}
                print(counter_line(number, name, **delta), flush=True)
        last = now
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source", choices=("router", "counters"))
    p.add_argument("--context", help="kube context, the current one by default")
    p.add_argument("--ns", default="llm-d-lab")
    args = p.parse_args(argv)
    try:
        {"router": router, "counters": counters}[args.source](args)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
