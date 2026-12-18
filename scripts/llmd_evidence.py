#!/usr/bin/env python3
"""One readable line per request from sources the live view (llmd_demo.py) does not feed.

    router     the router's Envoy access log: the pod it chose (llm-d path only)
    counters   the prefix cache counters of every model server (both paths)
    gpus       one line, then exit: which GPU of this host serves which replica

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
        # Envoy writes UTC with a trailing "Z"; fromisoformat() reads it only from Python 3.11, and the
        # GPU VM (Ubuntu 22.04) has 3.10: every line became None and the pane stayed empty (2026-12-18).
        start = datetime.fromisoformat(entry["start_time"].replace("Z", "+00:00")).astimezone()
        upstream, status, ms = entry["upstream"], entry["status"], entry["duration_ms"]
    except (ValueError, KeyError, TypeError):
        return None
    number = list(pods.values()).index(upstream) + 1 if upstream in pods.values() else "?"
    return f"{start:%H:%M:%S}  replica {number}  {upstream}  status {status}  {ms / 1000:.2f} s"


def counter_line(number: int, name: str, queries: float, hits: float) -> str:
    share = f"{hits / queries:.0%}" if queries else "n/a"
    return f"{datetime.now():%H:%M:%S}  replica {number}  {name}  +{queries:,.0f} tokens, {share} from cache"


def gpu_owners(host: str, pods: list[str]) -> str:
    """host: "index, uuid" lines of nvidia-smi here; pods: what nvidia-smi prints inside each replica."""
    index = {uuid.strip(): number.strip() for number, uuid in (line.split(",") for line in host.splitlines() if line)}
    owners = [(index.get(uuids.strip()), number) for number, uuids in enumerate(pods, 1)]
    if not owners or None in dict(owners):  # no answer from a pod, or a pod that sees several GPUs
        return "GPU of each replica: unknown"
    return ", ".join(f"GPU {gpu} = replica {number}" for gpu, number in sorted(owners))


def gpus(args: argparse.Namespace) -> None:
    smi = ["nvidia-smi", "--format=csv,noheader"]
    host = subprocess.run([*smi, "--query-gpu=index,uuid"], capture_output=True, text=True).stdout
    inside = [
        subprocess.run(
            [*kubectl(args), "exec", pod, "--", *smi, "--query-gpu=uuid"], capture_output=True, text=True, timeout=20
        ).stdout
        for pod in fleet(args)
    ]
    print(gpu_owners(host, inside))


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
        time.sleep(0.2)  # requests a replica takes within one poll share a line: their tokens add up


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source", choices=("router", "counters", "gpus"))
    p.add_argument("--context", help="kube context, the current one by default")
    p.add_argument("--ns", default="llm-d-lab")
    args = p.parse_args(argv)
    try:
        {"router": router, "counters": counters, "gpus": gpus}[args.source](args)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
