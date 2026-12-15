#!/usr/bin/env python3
"""Live view of the llm-d prefix-routing demo: one conversation over two paths, side by side.

Serves one page on localhost. Start runs the same kind of conversation (a long document, then
short questions) through the llm-d router and through a plain Kubernetes Service over the same
replicas. The two paths take turns, never at the same time, so neither waits for the other's
prefill. Nothing is scripted: the Service picks a replica at random on every turn.

TTFT and token counts come from chat() in llmd_load.py, the client of the measured series. The
serving replica and, if the server does not report cached tokens, the cached share come from the
change of each replica's prefix cache counters around a request: run it without other traffic.

Every run is logged to --log-dir; --replay plays a log back with its original timing, and the page
then says RECORDED.

Example (kind host or GPU VM; Python 3.12+, standard library only):
    python3 scripts/llmd_demo.py --hardware "SIMULATOR" --replicas 2,4,8
    python3 scripts/llmd_demo.py --hardware "2x NVIDIA L40S" --lengths 40000,60000,90000
Then open http://127.0.0.1:8090 (from a remote VM: ssh -L 8090:127.0.0.1:8090 <vm>).
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import llmd_load

PATHS = ("router", "bypass")
PAGE = Path(__file__).with_name("llmd_demo.html")
SIMULATOR = "sim"  # the Deployment of deploy/sim/model-servers.yaml, the only one the page may scale


class Bus:
    """Events of the current run; every open page reads them from the start."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.events: list[dict] = []
        self.run = 0
        self.busy = False
        self.log: Path | None = None
        self.t0 = 0.0

    def begin(self, log: Path | None) -> bool:
        """Reserve the bus for a new run; False if one is still going."""
        with self.cond:
            if self.busy:
                return False
            self.busy, self.run, self.events, self.log = True, self.run + 1, [], log
            self.t0 = time.perf_counter()
            self.cond.notify_all()
            return True

    def emit(self, kind: str, **data) -> None:
        with self.cond:
            event = {"t": round(time.perf_counter() - self.t0, 3), "kind": kind, **data}
            self.events.append(event)
            if self.log:
                with open(self.log, "a") as f:
                    f.write(json.dumps(event) + "\n")
            self.cond.notify_all()

    def end(self) -> None:
        with self.cond:
            self.busy = False
            self.cond.notify_all()


def served_by(before: dict, after: dict) -> tuple[str | None, int]:
    """The replica whose prefix cache was queried the most between two snapshots, and its hits."""
    delta = {pod: after[pod]["queries"] - before[pod]["queries"] for pod in before if pod in after}
    pod = max(delta, key=delta.get, default=None)
    if pod is None or delta[pod] <= 0:
        return None, 0
    return pod, int(after[pod]["hits"] - before[pod]["hits"])


def settled(pods: dict[str, str], before: dict, wait: float = 2.0) -> dict:
    """Counters after a request; polls briefly, as a server may update them after the last chunk."""
    deadline = time.monotonic() + wait
    while True:
        after = llmd_load.snapshot(pods)
        if served_by(before, after)[0] or time.monotonic() > deadline:
            return after
        time.sleep(0.1)


def tokenize_ms(addr: str, messages: list[dict[str, str]], timeout: float = 10.0) -> float | None:
    """Time of one /tokenize call to a replica, None if it has no such endpoint.

    Called after the turn, so it never adds to the TTFT; a server that caches tokenized text
    would make it an underestimate.
    """
    host, port = llmd_load.split_addr(addr)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    body = json.dumps({"model": llmd_load.MODEL, "messages": messages})
    try:
        t0 = time.perf_counter()
        conn.request("POST", "/tokenize", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        return round((time.perf_counter() - t0) * 1000, 1) if resp.status == 200 else None
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def log_line(path: str, turn: int, pod: str | None, addr: str | None, result: dict) -> str:
    prompt, cached = result["prompt_tokens"] or 0, result["cached_tokens"] or 0
    share = f"{cached / prompt:.0%}" if prompt else "n/a"
    return (
        f"{datetime.now():%H:%M:%S} {path:6s} turn {turn} -> {pod or 'unknown'} {addr or ''}"
        f"  prompt {prompt:,}  cached {share}  TTFT {(result['ttft_ms'] or 0) / 1000:.2f} s"
    )


def play_turn(bus: Bus, args: argparse.Namespace, path: str, dialog: llmd_load.Dialog, turn: int) -> None:
    pods, target = args.cluster[path]
    before = llmd_load.snapshot(pods)
    t0 = time.perf_counter()
    messages = dialog.request(turn)
    size = len(json.dumps(messages))
    bus.emit("sent", path=path, turn=turn, bytes=size, build_ms=round((time.perf_counter() - t0) * 1000, 1))
    result = llmd_load.chat(
        target,
        messages,
        args.answer_tokens,
        args.timeout,
        on_first=lambda s: bus.emit("first", path=path, turn=turn, ttft_ms=round(s * 1000, 1)),
    )
    dialog.answer(result.pop("text"))
    pod, hits = served_by(before, settled(pods, before))
    if result["cached_tokens"] is None:
        result["cached_tokens"] = hits
    replica = sorted(pods).index(pod) + 1 if pod else None
    result["tokenize_ms"] = tokenize_ms(pods[pod], messages) if pod else None
    bus.emit("done", path=path, turn=turn, replica=replica, **result)
    print(log_line(path, turn, pod, pods.get(pod) if pod else None, result), flush=True)


def discover(args: argparse.Namespace) -> dict:
    return {path: llmd_load.discover(args.ns, path) for path in PATHS}


def scale(args: argparse.Namespace, replicas: int, wait: float = 180.0) -> None:
    """Scale the simulator and wait until exactly that many pods are left and ready."""
    llmd_load.kubectl(args.ns, "scale", f"deployment/{SIMULATOR}", f"--replicas={replicas}")
    llmd_load.kubectl(args.ns, "rollout", "status", f"deployment/{SIMULATOR}", f"--timeout={wait:.0f}s")
    deadline = time.monotonic() + wait
    while len(discover(args)["router"][0]) != replicas:  # pods being deleted are still listed
        if time.monotonic() > deadline:
            raise TimeoutError(f"the fleet did not settle at {replicas} replicas")
        time.sleep(1)
    time.sleep(3)  # the router and the Service learn about the new pods


def play(bus: Bus, args: argparse.Namespace, words: int, turns: int, replicas: int) -> None:
    """One live run: the turns of both paths, one request at a time."""
    try:
        tag = f"demo-{datetime.now(timezone.utc):%H%M%S}"
        if not args.pods:
            args.cluster = discover(args)  # the fleet may have changed since the last run
        now = len(args.cluster["router"][0])
        choice = {"start_words": words, "turns": turns, "replicas": replicas or now}
        bus.emit("start", **page_config(args) | choice)
        if replicas and replicas != now:
            bus.emit("scaling")
            scale(args, replicas)
            args.cluster = discover(args)
        print(f"-- new run: document of about {words:,} tokens, {args.hardware}", flush=True)
        dialogs = {p: llmd_load.Dialog(f"{tag}-{p}", 0, words, args.question_words) for p in PATHS}
        for turn in range(1, turns + 1):
            for path in PATHS:
                play_turn(bus, args, path, dialogs[path], turn)
            if turn < turns:
                bus.emit("pause", seconds=args.pause)
                time.sleep(args.pause)
        bus.emit("end")
    except Exception as err:  # shown on the page: a silent stop would look like a hang
        bus.emit("error", text=f"{type(err).__name__}: {err}")
    finally:
        bus.end()


def replay(bus: Bus, events: list[dict]) -> None:
    """A logged run with its original timing."""
    try:
        start = time.perf_counter()
        for event in events:
            time.sleep(max(0.0, event["t"] - (time.perf_counter() - start)))
            data = {k: v for k, v in event.items() if k not in ("t", "kind")}
            if event["kind"] == "start":
                data["recorded"] = True
            bus.emit(event["kind"], **data)
    finally:
        bus.end()


def page_config(args: argparse.Namespace) -> dict:
    if args.replay:
        first = next(e for e in args.recording if e["kind"] == "start")
        config = {k: v for k, v in first.items() if k not in ("t", "kind")}
        choices = {"lengths": [first["start_words"]], "turn_choices": [first["turns"]], "replica_choices": []}
        return config | {"recorded": True} | choices
    return {
        "hardware": args.hardware,
        "model": llmd_load.MODEL,
        "turns": args.turns[0],
        "turn_choices": args.turns,
        "replica_choices": args.replicas,
        "start_words": args.lengths[0],
        "lengths": args.lengths,
        "slo_ms": [s * 1000 for s in args.slo],
        "c1": args.c1,
        "replicas": len(args.cluster["router"][0]),
        "recorded": False,
    }


def chosen(args: argparse.Namespace, query: str) -> tuple[int, int, int] | None:
    """(words, turns, replicas) of a start request, None unless each is an offered choice; 0 replicas: as is."""
    asked = {k: int(v[0]) for k, v in parse_qs(query).items() if v[0].isdigit()}
    words, turns = asked.get("words", args.lengths[0]), asked.get("turns", args.turns[0])
    replicas = asked.get("replicas", 0)
    known = words in args.lengths and turns in args.turns and (not replicas or replicas in args.replicas)
    return (words, turns, replicas) if known else None


def make_handler(bus: Bus, args: argparse.Namespace, labels: dict) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/config":
                body = json.dumps({**page_config(args), "labels": labels}).encode()
                self.reply(200, body, "application/json")
            elif self.path == "/events":
                self.stream()
            else:
                self.reply(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            path, _, query = self.path.partition("?")
            if path != "/start":
                self.reply(404, b"not found", "text/plain")
                return
            choice = None if args.replay else chosen(args, query)
            if not args.replay and choice is None:
                self.reply(400, b"not one of the offered choices", "text/plain")
                return
            if args.replay:
                log, work = None, (replay, (bus, args.recording))
            else:
                log = args.log_dir / f"llmd-demo-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"
                work = (play, (bus, args, *choice))
            if not bus.begin(log):
                self.reply(409, b"a run is in progress", "text/plain")
                return
            threading.Thread(target=work[0], args=work[1], daemon=True).start()
            self.reply(202, b"started", "text/plain")

        def stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            run, sent = -1, 0
            try:
                while True:
                    with bus.cond:
                        bus.cond.wait_for(lambda r=run, n=sent: bus.run != r or len(bus.events) > n, timeout=15)
                        fresh = bus.run != run
                        if fresh:
                            run, sent = bus.run, 0
                        batch = bus.events[sent:]
                        sent += len(batch)
                    if fresh:
                        self.wfile.write(b'data: {"kind": "reset"}\n\n')
                    for event in batch:
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    if not batch:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except OSError:
                return  # the page was closed

        def log_message(self, *_args) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--hardware", default="", help='shown on the page, e.g. "SIMULATOR" or "2x NVIDIA L40S"')
    p.add_argument("--lengths", default="40000,60000,90000", help="document lengths to choose from, words (~tokens)")
    p.add_argument("--slo", default="2,6", help="TTFT thresholds, s (MLPerf references, as in scripts/plot_llmd.py)")
    p.add_argument("--c1", type=int, default=221696, help="KV capacity of one replica, tokens (vLLM log)")
    p.add_argument("--question-words", type=int, default=30)
    p.add_argument("--answer-tokens", type=int, default=40)
    p.add_argument("--turns", default="6,3,10", help="numbers of turns to choose from; the first is preselected")
    p.add_argument("--replicas", default="", help="simulator only: fleet sizes to choose from, e.g. 2,4,8")
    p.add_argument("--pause", type=float, default=1.0, help="fixed seconds between turns; sets the rhythm only")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--ns", default="llm-d-lab")
    p.add_argument("--labels", type=Path, help="JSON with page texts in another language")
    p.add_argument("--log-dir", type=Path, default=Path("/tmp/llmd-demo"))
    p.add_argument("--replay", type=Path, help="play a logged run instead of a live one")
    p.add_argument("--targets", help="router=host:port,bypass=host:port instead of kubectl (local tests)")
    p.add_argument("--pods", help="name=host:port,... instead of kubectl (local tests)")
    args = p.parse_args(argv)

    if not (args.replay or args.hardware):
        p.error("--hardware is required for a live run: the page must say what it runs on")
    args.slo = [float(s) for s in args.slo.split(",")]
    args.lengths, args.turns, args.replicas = (
        [int(n) for n in text.split(",") if n] for text in (args.lengths, args.turns, args.replicas)
    )
    if args.replay:
        args.recording = [json.loads(line) for line in args.replay.read_text().splitlines()]
    elif args.pods:
        pods = dict(item.split("=", 1) for item in args.pods.split(","))
        targets = dict(item.split("=", 1) for item in args.targets.split(","))
        args.cluster = {path: (pods, targets[path]) for path in PATHS}
    else:
        args.cluster = discover(args)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else {}

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(Bus(), args, labels))
    server.daemon_threads = True
    print(f"open http://127.0.0.1:{args.port}   logs: {args.log_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
