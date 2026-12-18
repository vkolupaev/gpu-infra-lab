#!/usr/bin/env python3
"""Live view of the llm-d prefix-routing demo: the same conversations over two paths, side by side.

Serves one page on localhost. Start runs conversations (a long document, then short questions)
through a plain Kubernetes Service and through the llm-d router over the same replicas. Nothing is
scripted: the Service picks a replica at random on every turn. Two scenes:

    one conversation        Shows a miss by placement: the history is on another replica.
    several at once         First every conversation loads its document, then the questions follow with
                            random pauses. Shows the cache running out: eviction.

In both, one path runs to the end, then the other: the paths have different conversations, and together
they would take each other's KV cache (two histories of 128K do not fit one L40S). A complete run ends
with a decision (decide): a rule written down before the run, not a winner by one metric.

TTFT and token counts come from chat() in llmd_load.py, the client of the measured series. The
serving replica comes from the replicas' prefix cache counters (and, on the simulator, from its
response header): run it without other traffic. What each replica keeps is calculated from the
requests it served (Memory), not read from it: vLLM does not report it per conversation.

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
import random
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from urllib.parse import parse_qs

import llmd_load

PATHS = ("bypass", "router")  # the order on the page and of the runs: the problem, then the solution
PAGE = Path(__file__).with_name("llmd_demo.html")
SIMULATOR = "sim"  # the Deployment of deploy/sim/model-servers.yaml, the only one the page may scale


class Bus:
    """Events of the current run; every open page reads them from the start."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.events: list[dict] = []
        self.run = 0
        self.busy = False
        self.stop = threading.Event()  # set by the Stop button; a run ends after its current requests
        self.log: Path | None = None
        self.t0 = 0.0

    def begin(self, log: Path | None) -> bool:
        """Reserve the bus for a new run; False if one is still going."""
        with self.cond:
            if self.busy:
                return False
            self.busy, self.run, self.events, self.log = True, self.run + 1, [], log
            self.t0 = time.perf_counter()
            self.stop.clear()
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


class Progress:
    """Answer tokens as they stream in, sent to the page at most every `every` seconds.

    A chunk of the stream carries one token in vLLM and in the simulator, so the count of chunks is the
    count of tokens written so far. The page shows it in the grey cell between the first token and the
    end of the answer: decode is running, the replica and the cache are not known yet (2026-12-18).
    """

    def __init__(self, emit, total: int, every: float = 0.4, clock=time.perf_counter) -> None:
        self.emit, self.total, self.every, self.clock = emit, total, every, clock
        self.n, self.last = 0, None

    def __call__(self, _text: str) -> None:
        self.n += 1
        now = self.clock()
        if self.last is None or now - self.last >= self.every:
            self.last = now
            self.emit(self.n, self.total)


def watch_one(pods: dict[str, str], before: dict, over: threading.Event, found, every: float = 0.1) -> None:
    """Name the replica of the one request in flight as soon as its counters move.

    A replica adds the prompt tokens to its counters when it takes the request, at the start of
    prefill, so with one request at a time the first step names the replica while it still reads
    the prompt: the page shows it during a 30 s prefill at 128K, when its card draws power. The end
    of the answer confirms it (served_by, the exact tokens); found(pod, hits, queries) is called once.
    """
    while not over.wait(every):
        try:
            now = llmd_load.snapshot(pods)
        except (OSError, http.client.HTTPException):
            continue
        delta = {pod: now[pod]["queries"] - before[pod]["queries"] for pod in before if pod in now}
        pod = max(delta, key=delta.get, default=None)
        if pod is not None and delta[pod] > 0:
            found(pod, int(now[pod]["hits"] - before[pod]["hits"]), int(delta[pod]))
            return


class Placement:
    """Which replica took each request when several run at once, from the cache counters alone.

    A replica adds a request's prompt tokens to its counters when it takes the request, and the
    client learns the exact prompt and cached tokens at the end of the answer. A step of a counter
    is matched with the finished request, or the few requests, of the same size in the same time.
    """

    def __init__(self) -> None:
        self.steps: list[dict] = []
        self.open: dict[tuple, dict] = {}  # finished requests with no replica yet

    def step(self, t0: float, t1: float, pod: str, queries: int, hits: int) -> None:
        """A counter of `pod` moved between two polls, t0 and t1."""
        self.steps.append({"t0": t0, "t1": t1, "pod": pod, "queries": queries, "hits": hits})

    def finished(self, key: tuple, prompt: int, cached: int | None, sent: float, first: float) -> None:
        self.open[key] = {"prompt": prompt, "cached": cached, "sent": sent, "first": first}

    def resolve(self, slack: float = 0.5) -> dict[tuple, str]:
        """Replicas found since the last call, {request key: pod}."""
        found = {}
        for step in list(self.steps):
            near = [k for k, r in self.open.items() if r["sent"] <= step["t1"] and step["t0"] <= r["first"] + slack]
            fits = [
                keys
                for size in (1, 2, 3)
                for keys in combinations(near, size)
                if sum(self.open[k]["prompt"] for k in keys) == step["queries"]
            ]
            # Equal prompts are told apart by the cached tokens, when the server reports them.
            exact = [f for f in fits if sum(self.open[k]["cached"] or 0 for k in f) == step["hits"]]
            if fits:
                for key in (exact or fits)[0]:
                    found[key] = step["pod"]
                    del self.open[key]
                self.steps.remove(step)
        return found


class Memory:
    """What the KV cache of every replica holds, by conversation: calculated, not measured.

    Least recently used conversations are evicted first, the end of a history before its start, as
    in vLLM. The log keeps the calculated cached tokens next to the measured ones.
    """

    def __init__(self, replicas: int, capacity: int):
        self.capacity = capacity
        self.held: list[dict[int, int]] = [{} for _ in range(replicas)]
        self.seen: set[tuple[int, int]] = set()

    def serve(self, replica: int, dialog: int, tokens: int) -> tuple[int, bool]:
        """A request of `tokens` on replica 1..N: (tokens expected in its cache, has it had this dialog)."""
        cache, been = self.held[replica - 1], (replica, dialog) in self.seen
        expected = min(cache.pop(dialog, 0), tokens)
        cache[dialog] = tokens
        self.seen.add((replica, dialog))
        over = sum(cache.values()) - self.capacity
        for old in list(cache):
            if over <= 0:
                break
            cut = min(over, cache[old])
            cache[old] -= cut
            over -= cut
            if not cache[old]:
                del cache[old]
        return expected, been

    def view(self) -> list[list[list[int]]]:
        """Per replica, [dialog, tokens] pairs, the next to be evicted first."""
        return [[[d, n] for d, n in cache.items()] for cache in self.held]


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
        f"  E2EL {(result.get('e2el_ms') or 0) / 1000:.2f} s"
        + (f"  tokenizing {result['tokenize_ms']:.0f} ms" if result.get("tokenize_ms") else "")
    )


IN_TIME = 0.95  # share of repeat turns that must get the first token within the TTFT threshold
SLOWER = 1.10  # a full answer longer than this many times the Service's is a loss


def p95(values: list[float]) -> float:
    """95th percentile, linear between the two nearest values (the page counts it the same way)."""
    ordered = sorted(values)
    at = (len(ordered) - 1) * 0.95
    low = int(at)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (at - low)


def decide(router: dict, bypass: dict) -> str:
    """The decision of one run, from two questions in this order.

    1. Is the user served? A path holds the threshold when at least IN_TIME of its repeat turns got the
       first token in time ("in_time" of "turns").
    2. Is anyone worse off? The full answer ("e2el_ms") may not get longer than SLOWER times.

    take: only llm-d holds. chat: the same, but the full answer got longer: good for a person who reads
    along, not for an agent that waits for the end. enough: both hold. cards: neither does. avoid: only
    the Service holds. The cache hit rate is not here: it explains a result and does not make it good.
    """
    held, plain = (path["in_time"] >= IN_TIME * path["turns"] for path in (router, bypass))
    if held and plain:
        return "enough"
    if not held:
        return "avoid" if plain else "cards"
    return "chat" if router["e2el_ms"] > SLOWER * bypass["e2el_ms"] else "take"


def decision(events: list[dict], dialogs: int, turns: int, slo_ms: float, simulated: bool) -> dict | None:
    """What the page says after a run; None when a turn is missing (a failure, Stop) or there are no repeat turns.

    Full answers are compared by p95 for several conversations and by the mean for one, as on the page.
    The simulator's seconds are set, not measured, so it gets no decision.
    """
    facts = {}
    for path in PATHS:
        done = [e for e in events if e["kind"] == "done" and e["path"] == path and e["turn"] > 1]
        if not done or len(done) != dialogs * (turns - 1):
            return None
        full = [e["e2el_ms"] for e in done]
        facts[path] = {
            "turns": len(done),
            "in_time": sum(e["ttft_ms"] <= slo_ms for e in done),
            "e2el_ms": round(p95(full) if dialogs > 1 else sum(full) / len(full), 1),
        }
    return {"key": "simulator" if simulated else decide(facts["router"], facts["bypass"]), **facts}


def play_turn(
    bus: Bus, args: argparse.Namespace, path: str, dialog: llmd_load.Dialog, turn: int, answer: int
) -> tuple[float, float]:
    """One request of one conversation: (ms spent building it, ms until the end of the answer)."""
    pods, target = args.cluster[path]
    before = llmd_load.snapshot(pods)
    t0 = time.perf_counter()
    messages = dialog.request(turn)
    size, build = len(json.dumps(messages)), (time.perf_counter() - t0) * 1000
    bus.emit("sent", path=path, turn=turn, bytes=size, build_ms=round(build, 1))
    early: dict = {}

    def found(pod: str, hits: int, queries: int) -> None:
        early["pod"] = pod
        bus.emit("placed", path=path, turn=turn, replica=sorted(pods).index(pod) + 1, hit=hits >= 0.5 * queries)

    over = threading.Event()
    watcher = threading.Thread(target=watch_one, args=(pods, before, over, found), daemon=True)
    watcher.start()
    try:
        result = llmd_load.chat(
            target,
            messages,
            answer,
            args.timeout,
            on_first=lambda s: bus.emit("first", path=path, turn=turn, ttft_ms=round(s * 1000, 1)),
            on_text=Progress(lambda n, m: bus.emit("tokens", path=path, turn=turn, n=n, m=m), answer),
        )
    finally:
        over.set()
        watcher.join()
    dialog.answer(result.pop("text"))
    result.pop("pod", None)
    pod, hits = served_by(before, settled(pods, before))
    if early and early["pod"] != pod:
        print(f"-- early replica {early['pod']} != final {pod}: path {path}, turn {turn}", flush=True)
    if result["cached_tokens"] is None:
        result["cached_tokens"] = hits
    replica = sorted(pods).index(pod) + 1 if pod else None
    result["tokenize_ms"] = tokenize_ms(pods[pod], messages) if pod else None
    bus.emit("done", path=path, turn=turn, replica=replica, **result)
    print(log_line(path, turn, pod, pods.get(pod) if pod else None, result), flush=True)
    return build, result["e2el_ms"]


def discover(args: argparse.Namespace) -> dict:
    return {path: llmd_load.discover(args.ns, path) for path in PATHS}


def check(cluster: dict) -> None:
    """Fail early if this host does not reach the model servers, directly or through the Service."""
    pods, service = cluster["bypass"]
    try:
        llmd_load.snapshot({**pods, "service": service})
    except (OSError, http.client.HTTPException) as err:
        raise ConnectionError(
            f"no model server behind a cluster address ({err}). On kind the route from the host is lost on reboot, "
            "and a VPN can take the addresses over: run the two `ip route` commands of deploy/README.md, Live view"
        ) from err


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


def play_one(bus: Bus, args: argparse.Namespace, tag: str, words: int, turns: int, answer: int) -> None:
    """One conversation per path, one path to the end, then the other, one request at a time."""
    dialogs = {p: llmd_load.Dialog(f"{tag}-{p}", 0, words, args.question_words) for p in PATHS}
    spent = []
    for path in PATHS:
        for turn in range(1, turns + 1):
            if turn > 1:
                bus.emit("pause", seconds=args.pause)
                bus.stop.wait(args.pause)
            if bus.stop.is_set():
                return
            spent.append(play_turn(bus, args, path, dialogs[path], turn, answer))
    build, wait = (sum(column) for column in zip(*spent, strict=True))
    print(f"-- generator: {build:.0f} ms building requests, {wait / 1000:.1f} s waiting for full answers", flush=True)


class Scene:
    """Several conversations at once on one path."""

    def __init__(
        self, bus: Bus, args: argparse.Namespace, path: str, tag: str, words: int, turns: int, dialogs: int, answer: int
    ):
        self.bus, self.args, self.path, self.turns, self.answer_tokens = bus, args, path, turns, answer
        self.pods, self.target = args.cluster[path]
        self.names = sorted(self.pods)
        # Documents differ by a few words, so that the counters tell the requests apart (Placement).
        self.dialogs = [
            llmd_load.Dialog(f"{tag}-{path}", i, words + 7 * i, args.question_words) for i in range(dialogs)
        ]
        self.lock = threading.Lock()
        self.placement, self.memory = Placement(), Memory(len(self.pods), args.c1)
        self.done: dict[tuple, dict] = {}  # finished requests waiting for their replica
        self.checked, self.agreed = 0, 0  # the simulator's header against the counters
        self.over = threading.Event()

    def run(self) -> None:
        started = time.perf_counter()
        self.bus.emit("path_start", path=self.path)
        watch = threading.Thread(target=self.watch, args=(llmd_load.snapshot(self.pods),), daemon=True)
        watch.start()
        try:
            self.together(self.load)  # everyone loads a document; the questions start when all are in
            self.bus.emit("questions", path=self.path)
            self.together(self.ask_all)
        finally:
            self.over.set()
            watch.join()
        self.bus.emit("path_end", path=self.path, seconds=round(time.perf_counter() - started, 1))
        if self.checked:
            print(f"-- replicas by counters = by the simulator's header: {self.agreed} of {self.checked}", flush=True)

    def together(self, work) -> None:
        threads = [threading.Thread(target=work, args=(d,), daemon=True) for d in self.dialogs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def load(self, dialog: llmd_load.Dialog) -> None:
        if not self.bus.stop.wait(dialog.idx * 0.2):
            self.ask(dialog, 1)

    def ask_all(self, dialog: llmd_load.Dialog) -> None:
        rng = random.Random(f"{dialog.tag.rsplit('-', 1)[0]}-{dialog.idx}")  # the same pauses on both paths
        for turn in range(2, self.turns + 1):
            if len(dialog.messages) != 2 * (turn - 1) or self.bus.stop.wait(rng.expovariate(1 / self.args.think)):
                return  # the previous request failed, or Stop
            self.ask(dialog, turn)

    def ask(self, dialog: llmd_load.Dialog, turn: int) -> None:
        about = {"path": self.path, "dialog": dialog.idx + 1, "turn": turn}
        messages = dialog.request(turn)
        sent = time.perf_counter()
        self.bus.emit("sent", **about)
        try:
            result = llmd_load.chat(
                self.target,
                messages,
                self.answer_tokens,
                self.args.timeout,
                on_first=lambda s: self.bus.emit("first", **about, ttft_ms=round(s * 1000, 1)),
                on_text=Progress(lambda n, m: self.bus.emit("tokens", **about, n=n, m=m), self.answer_tokens),
            )
        except (OSError, RuntimeError, ValueError) as err:
            self.bus.emit("failed", **about, text=f"{type(err).__name__}: {err}")
            return
        dialog.answer(result.pop("text"))
        key = (dialog.idx + 1, turn)
        with self.lock:
            self.done[key] = result
            self.placement.finished(
                key, result["prompt_tokens"], result["cached_tokens"], sent, sent + (result["ttft_ms"] or 0) / 1000
            )

    def watch(self, last: dict) -> None:
        """Poll the counters, name the replica of every finished request, report it."""
        t0, quiet = time.perf_counter(), None
        while True:
            time.sleep(0.1)
            try:
                now, t1 = llmd_load.snapshot(self.pods), time.perf_counter()
            except (OSError, http.client.HTTPException):
                continue
            with self.lock:
                for pod in now:
                    queries, hits = (int(now[pod][k] - last[pod][k]) for k in ("queries", "hits"))
                    if queries > 0:
                        self.placement.step(t0, t1, pod, queries, hits)
                last, t0 = now, t1
                for key, pod in self.placement.resolve().items():
                    self.report(key, pod)
                if not self.over.is_set():
                    continue
                quiet = quiet or t1
                if not self.done or t1 - quiet > 3:
                    for key in list(self.done):
                        self.report(key, None)
                    return

    def report(self, key: tuple, pod: str | None) -> None:
        result, (dialog, turn) = self.done.pop(key), key
        own = result.pop("pod", None)  # the simulator names itself; vLLM does not
        if own:
            self.checked, self.agreed = self.checked + 1, self.agreed + (own == pod)
        pod = own if own in self.names else pod
        replica = self.names.index(pod) + 1 if pod else None
        prompt, cached = result["prompt_tokens"] or 0, result["cached_tokens"] or 0
        expected, why = None, None
        if replica:
            expected, been = self.memory.serve(replica, dialog, prompt)
            if turn > 1 and cached < 0.5 * prompt:
                why = "evicted" if been else "moved"
        self.bus.emit(
            "done", path=self.path, dialog=dialog, turn=turn, replica=replica, why=why, **result,
            expected_cached=expected, memory=self.memory.view(),
        )  # fmt: skip
        line = log_line(self.path, turn, pod, self.pods.get(pod) if pod else None, result)
        print(f"{line}  conversation {dialog}{'  ' + why.upper() if why else ''}", flush=True)


def play(
    bus: Bus, args: argparse.Namespace, words: int, turns: int, replicas: int, dialogs: int = 1, answer: int = 0
) -> None:
    """One live run over both paths."""
    try:
        answer = answer or args.answer_tokens[0]
        tag = f"demo-{datetime.now(timezone.utc):%H%M%S}"
        if not args.pods:
            args.cluster = discover(args)  # the fleet may have changed since the last run
            check(args.cluster)
        now = len(args.cluster["router"][0])
        choice = {"start_words": words, "turns": turns, "replicas": replicas or now, "dialogs": dialogs}
        choice["answer_tokens"] = answer
        bus.emit("start", **page_config(args) | choice)
        if replicas and replicas != now:
            bus.emit("scaling")
            scale(args, replicas)
            args.cluster = discover(args)
        print(f"-- new run: document of about {words:,} tokens, {args.hardware}", flush=True)
        if dialogs > 1:
            for path in PATHS:
                if not bus.stop.is_set():
                    Scene(bus, args, path, tag, words, turns, dialogs, answer).run()
        else:
            play_one(bus, args, tag, words, turns, answer)
        facts = None if bus.stop.is_set() else decision(
            bus.events, dialogs, turns, args.slo[-1] * 1000, bool(args.replicas)
        )  # fmt: skip
        if facts:
            bus.emit("decision", **facts)
        bus.emit("end", stopped=bus.stop.is_set())
    except Exception as err:  # shown on the page: a silent stop would look like a hang
        bus.emit("error", text=f"{type(err).__name__}: {err}")
        print(f"-- run failed: {type(err).__name__}: {err}", flush=True)
    finally:
        bus.end()


def replay(bus: Bus, events: list[dict]) -> None:
    """A logged run with its original timing."""
    try:
        start = time.perf_counter()
        for event in events:
            if bus.stop.wait(max(0.0, event["t"] - (time.perf_counter() - start))):
                bus.emit("end", stopped=True)
                return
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
        choices = {
            "lengths": [first["start_words"]],
            "turn_choices": [first["turns"]],
            "dialog_choices": [first.get("dialogs", 1)],
            "replica_choices": [],
            "answer_choices": [first["answer_tokens"]],
        }
        return config | {"recorded": True} | choices
    return {
        "hardware": args.hardware,
        "model": llmd_load.MODEL,
        "turns": args.turns[0],
        "turn_choices": args.turns,
        "replica_choices": args.replicas,
        "dialogs": args.dialogs[0],
        "dialog_choices": args.dialogs,
        "paths": PATHS,
        "question_words": args.question_words,
        "answer_tokens": args.answer_tokens[0],
        "answer_choices": args.answer_tokens,
        "pause_s": args.pause,
        "think_s": args.think,
        "start_words": args.lengths[0],
        "lengths": args.lengths,
        "slo_ms": [s * 1000 for s in args.slo],
        "c1": args.c1,
        "replicas": len(args.cluster["router"][0]),
        "recorded": False,
        "simulated": bool(args.replicas),
    }


def chosen(args: argparse.Namespace, query: str) -> tuple[int, int, int, int, int] | None:
    """(words, turns, replicas, dialogs, answer) of a start request, None unless all are offered; 0 replicas: as is.

    On the simulator (the only setup with a choice of replicas) several conversations at once always get
    the first answer length: it serves one request at a time, so a long answer would hold the replica,
    which it does not on a GPU.
    """
    asked = {k: int(v[0]) for k, v in parse_qs(query).items() if v[0].isdigit()}
    words, turns = asked.get("words", args.lengths[0]), asked.get("turns", args.turns[0])
    replicas, dialogs = asked.get("replicas", 0), asked.get("dialogs", args.dialogs[0])
    fixed = dialogs > 1 and args.replicas
    answer = args.answer_tokens[0] if fixed else asked.get("answer", args.answer_tokens[0])
    known = words in args.lengths and turns in args.turns and dialogs in args.dialogs and answer in args.answer_tokens
    return (words, turns, replicas, dialogs, answer) if known and (not replicas or replicas in args.replicas) else None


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
            if path == "/stop":
                bus.stop.set()
                self.reply(202, b"stopping", "text/plain")
                return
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
    p.add_argument(
        "--lengths", default="40000,60000,90000,128000", help="document lengths to choose from, words (~tokens)"
    )
    p.add_argument("--slo", default="2,6", help="TTFT thresholds, s (MLPerf references, as in scripts/plot_llmd.py)")
    p.add_argument("--c1", type=int, default=221696, help="KV capacity of one replica, tokens (vLLM log)")
    p.add_argument("--question-words", type=int, default=30)
    p.add_argument(
        "--answer-tokens",
        help="answer lengths to choose from, the first is preselected: 150,40,400 (150 as in the series), with --replicas "
        "40,150,400; the simulator uses only the first for several at once",
    )
    p.add_argument("--turns", default="6,4,10", help="numbers of turns to choose from; the first is preselected")
    p.add_argument(
        "--dialogs", default="1,4,8,10", help="conversations at once to choose from; the first is preselected"
    )
    p.add_argument(
        "--think", type=float, default=5.0, help="mean of the random pause before a question, several at once"
    )
    p.add_argument("--replicas", default="", help="simulator only: fleet sizes to choose from, e.g. 2,4,8")
    p.add_argument("--pause", type=float, default=1.0, help="fixed seconds between turns, one conversation")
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
    args.answer_tokens = args.answer_tokens or ("40,150,400" if args.replicas else "150,40,400")
    args.lengths, args.turns, args.replicas, args.dialogs, args.answer_tokens = (
        [int(n) for n in text.split(",") if n]
        for text in (args.lengths, args.turns, args.replicas, args.dialogs, args.answer_tokens)
    )
    if args.replay:
        args.recording = [json.loads(line) for line in args.replay.read_text().splitlines()]
    elif args.pods:
        pods = dict(item.split("=", 1) for item in args.pods.split(","))
        targets = dict(item.split("=", 1) for item in args.targets.split(","))
        args.cluster = {path: (pods, targets[path]) for path in PATHS}
    else:
        args.cluster = discover(args)
        try:
            check(args.cluster)
        except ConnectionError as err:
            p.exit(1, f"{err}\n")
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
