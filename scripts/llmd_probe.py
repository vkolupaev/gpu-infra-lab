#!/usr/bin/env python3
"""Short probes for the llm-d prefix-routing experiment, beside the load series.

Every mode prints one JSON line per measurement to stdout; the caller saves it under
results/raw/<group>/probe.jsonl (commands in deploy/README.md). No derived numbers here:
the analysis reads the raw lines.

Modes that run inside a vLLM pod (standard library + transformers, which the vLLM image has;
the script is piped in: kubectl exec -i ... -- python3 - <mode> < scripts/llmd_probe.py):
    tokenize  time to tokenize a document of 10K ... 1M words: the tokenizer in Python and
              vLLM's /tokenize endpoint, 3 times each (question: does the CPU cost of a hit
              grow linearly with the history?)
    hit       a cold request, then 3 hits with a new 300-word tail, through 127.0.0.1:8000
              (no network, no router): what a hit costs inside the model server

Modes that run on the VM host (standard library; reuse scripts/llmd_load.py):
    short     router overhead: short unique prompts, one at a time, a new connection each, on
              both paths in turn - requests with nothing to reuse
    same      same answers with and without the cache: one prompt at temperature 0 three times -
              router (cold), router again (a cache hit on the same pod), bypass - and whether the
              answers match
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.error
import urllib.request

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"  # gitleaks:allow (model commit sha)
LOCAL = "http://127.0.0.1:8000"
WORDS = "time people way year day thing man world life hand part child eye woman place work week case point number group problem fact".split()


def emit(row: dict) -> None:
    print(json.dumps(row), flush=True)


def words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def post(url: str, body: dict, timeout: float = 600.0) -> tuple[float, dict]:
    """POST JSON over a new connection; returns (milliseconds, parsed response)."""
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json", "Connection": "close"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return round((time.perf_counter() - t0) * 1000, 1), data


def first_divergence(a: str, b: str) -> int | None:
    """Index of the first differing character, None if the texts are equal."""
    if a == b:
        return None
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


# --- inside a vLLM pod ---------------------------------------------------------------------


def mode_tokenize(sizes: tuple[int, ...] = (10_000, 40_000, 90_000, 128_000, 300_000, 1_000_000)) -> None:
    from transformers import AutoTokenizer  # only in the vLLM image

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rng = random.Random("tokenize")
    for size in sizes:
        doc = f"probe tokenize {size} " + words(rng, size)
        for rep in range(3):
            t0 = time.perf_counter()
            n = len(tok(doc)["input_ids"])
            local_ms = round((time.perf_counter() - t0) * 1000, 1)
            row = {"mode": "tokenize", "words": size, "rep": rep, "chars": len(doc), "tokens": n, "local_ms": local_ms}
            try:
                row["endpoint_ms"], data = post(LOCAL + "/tokenize", {"model": MODEL, "prompt": doc})
                row["endpoint_tokens"] = data.get("count")
            except urllib.error.HTTPError as err:
                row["endpoint_error"] = f"HTTP {err.code}: {err.read(200)!r}"
            emit(row)


def mode_hit(sizes: tuple[int, ...] = (40_000, 90_000, 128_000)) -> None:
    rng = random.Random("hit")
    for size in sizes:
        doc = f"probe hit {size} " + words(rng, size)
        for rep in range(4):  # rep 0 is cold, 1-3 reuse the document with a new tail
            prompt = doc + " " + words(rng, 300)
            ms, data = post(
                LOCAL + "/v1/completions", {"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0}
            )
            usage = data["usage"]
            emit(
                {
                    "mode": "hit",
                    "words": size,
                    "rep": rep,
                    "ms": ms,
                    "prompt_tokens": usage["prompt_tokens"],
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                }
            )


# --- on the VM host ------------------------------------------------------------------------


def targets(ns: str) -> dict[str, str]:
    from llmd_load import discover  # scripts/ is on sys.path when run as scripts/llmd_probe.py

    return {path: discover(ns, path)[1] for path in ("router", "bypass")}


def mode_short(ns: str, n: int = 50, prompt_words: int = 100) -> None:
    from llmd_load import chat

    addr = targets(ns)
    rng = random.Random("short")
    for i in range(n):
        for path in ("router", "bypass") if i % 2 == 0 else ("bypass", "router"):
            msg = [{"role": "user", "content": f"Short {i} {path}: {words(rng, prompt_words)}"}]
            r = chat(addr[path], msg, 8, 60.0)
            r.pop("text")
            emit({"mode": "short", "i": i, "path": path, **r})


def mode_same(ns: str, n: int = 20, doc_words: int = 2000, answer_tokens: int = 150) -> None:
    from llmd_load import chat

    addr = targets(ns)
    rng = random.Random("same")
    for i in range(n):
        msg = [
            {
                "role": "user",
                "content": f"Same {i}. Read the text below.\n{words(rng, doc_words)}\nContinue the text in the same words.",
            }
        ]
        runs = {}
        for label, path in (("router_cold", "router"), ("router_hit", "router"), ("bypass", "bypass")):
            r = chat(addr[path], msg, answer_tokens, 120.0)
            runs[label] = r
            emit({"mode": "same", "i": i, "run": label, **{k: v for k, v in r.items() if k != "text"}})
        base = runs["router_cold"]["text"]
        emit(
            {
                "mode": "same",
                "i": i,
                "run": "compare",
                "chars": len(base),
                "diverge_router_hit": first_divergence(base, runs["router_hit"]["text"]),
                "diverge_bypass": first_divergence(base, runs["bypass"]["text"]),
            }
        )


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("tokenize", "hit", "short", "same"):
        print("usage: llmd_probe.py tokenize|hit|short|same [namespace]", file=sys.stderr)
        return 2
    mode, ns = argv[0], (argv[1] if len(argv) > 1 else "llm-d-lab")
    if mode == "tokenize":
        mode_tokenize()
    elif mode == "hit":
        mode_hit()
    elif mode == "short":
        mode_short(ns)
    else:
        mode_same(ns)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
