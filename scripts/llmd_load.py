#!/usr/bin/env python3
"""Multi-turn dialog load for the llm-d prefix-routing experiment.

One invocation runs one point: D dialogs at the same time against one path, A (the llm-d
router) or B (bypass: a plain Kubernetes Service). Every dialog opens with a long document
of its own, then adds one question per turn; the model's answer goes back into the history,
so each turn resends the whole dialog. Every request opens a new TCP connection: kube-proxy
picks a pod per connection, so on path B each turn lands on a random replica.

The script has five parts, in the order a request flows through them:

1. Cluster   - pod and Service addresses (kubectl), or given by hand for local tests.
2. Dialogs   - unique long documents, questions, the history of each dialog.
3. Client    - one streamed chat request: TTFT, E2EL, prompt and cached tokens.
4. Counters  - vLLM metrics of every pod: before and after the point, and sampled meanwhile.
5. Recorder  - raw files and one summary line per point.

Writes (paths relative to --out, the repo root by default):
    results/raw/<group>/requests.jsonl   one line per request
    results/raw/<group>/samples.jsonl    per-pod gauges (KV usage, queue) every --sample-every s
    results/raw/<group>/pauses.jsonl     the think time after each turn (order of turns)
    results/raw/<group>/meta.json        arguments, pods, counters before and after, versions
    results/<date>-llmd-prefix-routing/points.jsonl   one summary line per point

Runs on the GPU VM host or on the kind host (Python 3.10+, standard library only).
Example: python3 scripts/llmd_load.py --path router --dialogs 3 --tag x1
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SERVICES = {"router": "router-epp", "bypass": "bypass"}  # --path -> Service name
EXPERIMENT = "llmd-prefix-routing"

# --- 1. Cluster ---------------------------------------------------------------------------


def kubectl(ns: str, *args: str) -> str:
    return subprocess.check_output(["kubectl", "-n", ns, *args], text=True).strip()


def discover(ns: str, path: str) -> tuple[dict[str, str], str]:
    """Model server pods as {name: "ip:8000"} and the target "ip:80" of the chosen path."""
    lines = kubectl(
        ns,
        "get",
        "pods",
        "-l",
        "app=llmd-model",
        "-o",
        'jsonpath={range .items[*]}{.metadata.name} {.status.podIP}{"\\n"}{end}',
    )
    pods = {name: f"{ip}:8000" for name, ip in (line.split() for line in lines.splitlines())}
    svc_ip = kubectl(ns, "get", "svc", SERVICES[path], "-o", "jsonpath={.spec.clusterIP}")
    return pods, f"{svc_ip}:80"


def split_addr(addr: str) -> tuple[str, int]:
    host, port = addr.rsplit(":", 1)
    return host, int(port)


# --- 2. Dialogs ---------------------------------------------------------------------------

# Common English words: most are one token each with a leading space, so the length of a
# document in tokens is close to its length in words. The exact count is measured anyway
# (usage.prompt_tokens of every request).
WORDS = (
    "the of and to in is was for on that with as by at from his her it an were are which this be "
    "or has had not but have one their new first also after who they two its been more other when "
    "time into some only most may over such years many during these about state can three would "
    "while city where between than under then world later them known both used made since part "
    "school high four early united since river north south east west house water light paper "
    "music field power market group table window garden letter number system public forest "
    "island station village summer winter spring morning evening family friend teacher doctor"
).split()


class Dialog:
    """One user: a unique document, then a question per turn; keeps the full history.

    The first words carry the run tag, the path and the dialog number, so no two dialogs, runs
    or paths share a cached prefix beyond the chat template's first few tokens (2026-12-13: with
    the tag alone, a bypass run reused the cache its router twin had left on a pod).
    """

    def __init__(self, tag: str, idx: int, start_words: int, question_words: int):
        self.idx = idx
        self.tag = tag
        self.question_words = question_words
        self.rng = random.Random(f"{tag}-{idx}")
        doc = " ".join(self.rng.choice(WORDS) for _ in range(start_words))
        self.document = f"Dialog {tag}-{idx}. Read the text below.\n{doc}"
        self.messages: list[dict[str, str]] = []

    def request(self, turn: int) -> list[dict[str, str]]:
        """History plus the question of this turn (the document goes with turn 1)."""
        filler = " ".join(self.rng.choice(WORDS) for _ in range(self.question_words))
        question = f"Question {turn}: {filler}. Continue the text in the same words."
        content = f"{self.document}\n{question}" if turn == 1 else question
        self.messages.append({"role": "user", "content": content})
        return list(self.messages)

    def answer(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})


# --- 3. Client ----------------------------------------------------------------------------


def chat(
    addr: str,
    messages: list[dict[str, str]],
    answer_tokens: int,
    timeout: float,
    on_first: Callable[[float], None] | None = None,
    on_text: Callable[[str], None] | None = None,
    ignore_eos: bool = True,
) -> dict:
    """One streamed chat completion over a new TCP connection.

    on_first, if given, is called once with the TTFT in seconds (the live demo stops its timer);
    on_text with every piece of the answer. ignore_eos keeps the answer at exactly answer_tokens.

    TTFT: request sent -> first chunk with answer text. E2EL: request sent -> end of stream.
    Tokens: usage of the last chunk; cached_tokens needs vLLM --enable-prompt-tokens-details.
    pod: the replica's own name, sent by the simulator in a response header; vLLM sends none (None).
    """
    body = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "max_tokens": answer_tokens,
            "ignore_eos": ignore_eos,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    host, port = split_addr(addr)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        t0 = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", "Connection": "close"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read(300)!r}")
        pod = resp.getheader("x-inference-pod")
        ttft = None
        parts: list[str] = []
        usage: dict = {}
        for raw in resp:  # server-sent events, one "data: {...}" line per chunk
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            for choice in event.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                        if on_first:
                            on_first(ttft)
                    parts.append(text)
                    if on_text:
                        on_text(text)
            usage = event.get("usage") or usage
        e2el = time.perf_counter() - t0
    finally:
        conn.close()
    details = usage.get("prompt_tokens_details") or {}
    return {
        "ttft_ms": None if ttft is None else round(ttft * 1000, 1),
        "e2el_ms": round(e2el * 1000, 1),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "pod": pod,
        "text": "".join(parts),
    }


# --- 4. Counters --------------------------------------------------------------------------

COUNTERS = {  # vLLM counters, prefix-cache ones in tokens
    "requests": "vllm:request_success_total",
    "queries": "vllm:prefix_cache_queries_total",
    "hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}
GAUGES = {
    "kv_usage": "vllm:kv_cache_usage_perc",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
}


def parse_metrics(text: str, names: dict[str, str]) -> dict[str, float]:
    """Sum of every series of each metric (label sets differ only by model or engine)."""
    out = dict.fromkeys(names, 0.0)
    for line in text.splitlines():
        for key, name in names.items():
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[key] += float(line.rsplit(" ", 1)[1])
    return out


def scrape(addr: str, names: dict[str, str]) -> dict[str, float]:
    host, port = split_addr(addr)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        text = resp.read().decode(errors="replace")
        if resp.status != 200 or "vllm:" not in text:  # zeros would pass for counters that do not move
            raise ConnectionError(f"{addr}/metrics is not a model server: HTTP {resp.status}")
        return parse_metrics(text, names)
    finally:
        conn.close()


def snapshot(pods: dict[str, str]) -> dict[str, dict[str, float]]:
    return {name: scrape(addr, COUNTERS) for name, addr in pods.items()}


class Sampler(threading.Thread):
    """Per-pod gauges every `every` seconds, so a queue or a full KV cache shows in time."""

    def __init__(self, pods: dict[str, str], every: float, sink: Recorder):
        super().__init__(daemon=True)
        self.pods, self.every, self.sink = pods, every, sink
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(self.every):
            for name, addr in self.pods.items():
                try:
                    self.sink.sample({"t_utc": utc_now(), "pod": name, **scrape(addr, GAUGES)})
                except OSError as err:
                    self.sink.sample({"t_utc": utc_now(), "pod": name, "error": str(err)})


# --- 5. Recorder --------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


class Recorder:
    """Appends raw lines as they come, so an interrupted point keeps what it measured."""

    def __init__(self, raw_dir: Path):
        raw_dir.mkdir(parents=True, exist_ok=False)
        self.raw_dir = raw_dir
        self.lock = threading.Lock()
        self.records: list[dict] = []

    def _append(self, name: str, row: dict) -> None:
        with self.lock, open(self.raw_dir / name, "a") as f:
            f.write(json.dumps(row) + "\n")

    def request(self, row: dict) -> None:
        self._append("requests.jsonl", row)
        with self.lock:
            self.records.append(row)

    def sample(self, row: dict) -> None:
        self._append("samples.jsonl", row)

    def pause(self, dialog: int, turn: int, seconds: float) -> None:
        """The think time after a turn, so the order of turns can be rebuilt from the raw data."""
        self._append("pauses.jsonl", {"dialog": dialog, "after_turn": turn, "pause_s": round(seconds, 3)})


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default method)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


def dist(values: list[float]) -> dict:
    return {"n": len(values), "p50": percentile(values, 50), "p95": percentile(values, 95)}


def summarize(records: list[dict], before: dict, after: dict, c1_tokens: int, dialogs: int) -> dict:
    """One point: latency and hits of first turns and of repeat turns, per pod and in total.

    Turn 1 sends a new document: a miss on both paths by design. Turns 2+ resend a history the
    fleet has already seen: the routing decides whether its KV is still on the chosen pod.
    """
    ok = [r for r in records if not r.get("error")]
    first = [r for r in ok if r["turn"] == 1]
    repeat = [r for r in ok if r["turn"] > 1]

    def hit_share(rows: list[dict]) -> float | None:
        rows = [r for r in rows if r.get("cached_tokens") is not None and r.get("prompt_tokens")]
        total = sum(r["prompt_tokens"] for r in rows)
        return round(sum(r["cached_tokens"] for r in rows) / total, 4) if total else None

    last_prompt: dict[int, int] = {}
    for r in ok:
        if r.get("prompt_tokens"):
            last_prompt[r["dialog"]] = max(last_prompt.get(r["dialog"], 0), r["prompt_tokens"])
    history_tokens = sum(last_prompt.values())

    pods = {}
    for name in after:
        d = {k: after[name][k] - before[name][k] for k in COUNTERS}
        d["hit_share"] = round(d["hits"] / d["queries"], 4) if d["queries"] else None
        pods[name] = d
    queries = sum(p["queries"] for p in pods.values())
    hits = sum(p["hits"] for p in pods.values())
    return {
        "dialogs": dialogs,
        "requests": len(records),
        "errors": len(records) - len(ok),
        "history_tokens_end": history_tokens,
        "load_x_end": round(history_tokens / c1_tokens, 3),  # active history / KV of one replica
        "ttft_ms": {
            "first_turn": dist([r["ttft_ms"] for r in first if r["ttft_ms"] is not None]),
            "repeat_turns": dist([r["ttft_ms"] for r in repeat if r["ttft_ms"] is not None]),
        },
        "e2el_ms": {
            "first_turn": dist([r["e2el_ms"] for r in first]),
            "repeat_turns": dist([r["e2el_ms"] for r in repeat]),
        },
        "hit_share_repeat_turns": hit_share(repeat),  # from usage.cached_tokens of each request
        "recomputed_prompt_tokens": sum(
            r["prompt_tokens"] - (r.get("cached_tokens") or 0) for r in ok if r.get("prompt_tokens")
        ),
        "hit_share_counters": round(hits / queries, 4) if queries else None,  # all turns
        "pods": pods,
    }


# --- Run ----------------------------------------------------------------------------------


def think_time(args: argparse.Namespace, rng: random.Random) -> float:
    """Pause between an answer and the next turn: fixed, or exponential with mean --pause.

    Identical pauses and lengths keep the dialogs in a fixed round-robin order, the worst case
    for an LRU cache (a cycle one longer than the cache never hits); random pauses mix the order
    as independent users would.
    """
    if args.pause <= 0 or args.pause_dist == "fixed":
        return max(args.pause, 0.0)
    return rng.expovariate(1 / args.pause)


def worker(dialog: Dialog, args: argparse.Namespace, target: str, rec: Recorder, t0: float) -> None:
    pause_rng = random.Random(f"{dialog.tag}-{dialog.idx}-pause")  # reproducible per dialog
    time.sleep(dialog.idx * args.stagger)
    for turn in range(1, args.turns + 1):
        row = {"path": args.path, "dialog": dialog.idx, "turn": turn, "t_start_utc": utc_now()}
        try:
            result = chat(target, dialog.request(turn), args.answer_tokens, args.timeout)
        except (OSError, RuntimeError, ValueError) as err:
            rec.request({**row, "error": str(err)})
            print(f"[{time.time() - t0:6.0f} s] d{dialog.idx:02d} t{turn} ERROR {err}", flush=True)
            return  # the history is broken; the dialog stops
        dialog.answer(result.pop("text"))
        rec.request({**row, **result})
        cached, prompt = result["cached_tokens"], result["prompt_tokens"] or 0
        share = f"{cached / prompt:6.1%}" if cached is not None and prompt else "   n/a"
        print(
            f"[{time.time() - t0:6.0f} s] {args.path} d{dialog.idx:02d} t{turn} prompt {prompt:>7,}"
            f" cached {share} TTFT {result['ttft_ms']} ms",
            flush=True,
        )
        if turn < args.turns:
            pause = think_time(args, pause_rng)
            rec.pause(dialog.idx, turn, pause)
            time.sleep(pause)


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_name() -> str | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
        return out.splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--path", choices=sorted(SERVICES), required=True, help="router = path A, bypass = path B")
    p.add_argument("--dialogs", type=int, required=True, help="dialogs running at the same time")
    p.add_argument("--start-words", type=int, default=90000, help="document length, ~tokens")
    p.add_argument("--turns", type=int, default=4, help="requests per dialog, first one included")
    p.add_argument("--question-words", type=int, default=150)
    p.add_argument("--answer-tokens", type=int, default=150, help="fixed answer length (ignore_eos)")
    p.add_argument("--pause", type=float, default=30.0, help="mean seconds between an answer and the next turn")
    p.add_argument("--pause-dist", choices=["exp", "fixed"], default="exp", help="exp: random think time")
    p.add_argument("--stagger", type=float, default=2.0, help="seconds between dialog starts")
    p.add_argument("--c1", type=int, default=221696, help="KV capacity of one replica, tokens (vLLM log)")
    p.add_argument("--tag", required=True, help="run label; makes documents unique per run")
    p.add_argument("--ns", default="llm-d-lab")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--sample-every", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("."), help="repo root")
    p.add_argument("--target", help="host:port instead of the Service (local tests)")
    p.add_argument("--pods", help="name=host:port,... instead of kubectl (local tests)")
    args = p.parse_args(argv)

    if args.pods:
        pods = dict(item.split("=", 1) for item in args.pods.split(","))
        target = args.target
    else:
        pods, target = discover(args.ns, args.path)
        target = args.target or target

    started = datetime.now(timezone.utc)
    group = f"{started:%Y-%m-%d}-llmd-{args.path}-d{args.dialogs}-{args.tag}"
    rec = Recorder(args.out / "results" / "raw" / group)
    run_tag = f"{args.tag}-{args.path}"  # documents differ between the two paths of one point
    dialogs = [Dialog(run_tag, i, args.start_words, args.question_words) for i in range(args.dialogs)]

    before = snapshot(pods)
    sampler = Sampler(pods, args.sample_every, rec)
    sampler.start()
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(d, args, target, rec, t0)) for d in dialogs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    sampler.stop.set()
    after = snapshot(pods)
    duration = round(time.time() - t0, 1)

    meta = {
        "group": group,
        "args": {k: str(v) for k, v in vars(args).items()},
        "pods": pods,
        "target": target,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": duration,
        "counters_before": before,
        "counters_after": after,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "gpu_name": gpu_name(),
        "model": MODEL,
    }
    (rec.raw_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    point = {
        "experiment": EXPERIMENT,
        "group": group,
        "path": args.path,
        "start_words": args.start_words,
        "turns": args.turns,
        "question_words": args.question_words,
        "answer_tokens": args.answer_tokens,
        "pause_s": args.pause,
        "pause_dist": args.pause_dist,
        "c1_tokens": args.c1,
        **summarize(rec.records, before, after, args.c1, args.dialogs),
        "duration_s": duration,
        "gpu_name": meta["gpu_name"],
        "git_commit": meta["git_commit"],
        "git_dirty": meta["git_dirty"],
        "timestamp_utc": meta["started_utc"],
    }
    points = args.out / "results" / f"{started:%Y-%m-%d}-{EXPERIMENT}" / "points.jsonl"
    points.parent.mkdir(parents=True, exist_ok=True)
    with open(points, "a") as f:
        f.write(json.dumps(point) + "\n")

    print(
        f"== {group}: {duration} s, load {point['load_x_end']} x C1, "
        f"hits on repeat turns {point['hit_share_repeat_turns']}, errors {point['errors']}"
    )
    print(
        f"   p50@TTFT repeat turns = {point['ttft_ms']['repeat_turns']['p50']} ms, "
        f"first turns = {point['ttft_ms']['first_turn']['p50']} ms"
    )
    for name, d in point["pods"].items():
        print(
            f"   {name}: requests {d['requests']:.0f}, queried {d['queries']:,.0f}, hit {d['hits']:,.0f} tokens"
            f" ({d['hit_share']}), preemptions {d['preemptions']:.0f}"
        )
    return 1 if point["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
