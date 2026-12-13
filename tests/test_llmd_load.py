"""Offline tests of scripts/llmd_load.py: a fake vLLM server stands in for the pods."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import llmd_load  # noqa: E402  (path set above)

METRICS = """# HELP vllm:prefix_cache_hits_total Prefix cache hits, in tokens.
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 300.0
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
vllm:request_success_total{finished_reason="length",model_name="m"} 3.0
vllm:request_success_total{finished_reason="stop",model_name="m"} 1.0
vllm:num_preemptions_total{engine="0",model_name="m"} 0.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25
"""


class FakeVllm(BaseHTTPRequestHandler):
    """Streams a fixed answer; caches nothing on turn 1 and all but the new turn later."""

    calls = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = METRICS.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVllm.calls += 1
        prompt = sum(len(m["content"].split()) for m in req["messages"])
        cached = 0 if len(req["messages"]) == 1 else prompt - len(req["messages"][-1]["content"].split())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [{"choices": [{"delta": {"role": "assistant", "content": ""}}]}]
        chunks += [{"choices": [{"delta": {"content": w}}]} for w in ("one", " two")]
        chunks.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"127.0.0.1:{server.server_address[1]}"


def test_percentile_linear():
    assert llmd_load.percentile([1, 2, 3, 4], 50) == 2.5
    assert llmd_load.percentile([10, 20, 30, 40, 50], 95) == 48.0
    assert llmd_load.percentile([], 50) is None


def test_parse_metrics_sums_series():
    got = llmd_load.parse_metrics(METRICS, llmd_load.COUNTERS)
    assert got == {"requests": 4.0, "queries": 1000.0, "hits": 300.0, "preemptions": 0.0}


def test_chat_reads_stream():
    server, addr = serve()
    try:
        r = llmd_load.chat(addr, [{"role": "user", "content": "a b c"}], 2, timeout=5)
    finally:
        server.shutdown()
    assert r["text"] == "one two"
    assert (r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"]) == (3, 0, 2)
    assert 0 <= r["ttft_ms"] <= r["e2el_ms"]


def test_summarize_splits_first_and_repeat_turns():
    recs = [
        {"dialog": 0, "turn": 1, "ttft_ms": 900.0, "e2el_ms": 1000.0, "prompt_tokens": 1000, "cached_tokens": 0},
        {"dialog": 0, "turn": 2, "ttft_ms": 90.0, "e2el_ms": 200.0, "prompt_tokens": 1100, "cached_tokens": 990},
        {"dialog": 1, "turn": 1, "ttft_ms": 950.0, "e2el_ms": 1050.0, "prompt_tokens": 1000, "cached_tokens": 0},
        {"dialog": 1, "turn": 2, "error": "timeout"},
    ]
    zero = {k: 0.0 for k in llmd_load.COUNTERS}
    after = {"p0": {**zero, "queries": 3100.0, "hits": 990.0, "requests": 3.0}}
    s = llmd_load.summarize(recs, {"p0": zero}, after, c1_tokens=2000, dialogs=2)
    assert s["errors"] == 1
    assert s["history_tokens_end"] == 2100 and s["load_x_end"] == 1.05
    assert s["hit_share_repeat_turns"] == 0.9
    assert s["ttft_ms"]["first_turn"] == {"n": 2, "p50": 925.0, "p95": 947.5}
    assert s["recomputed_prompt_tokens"] == 1000 + 110 + 1000
    assert s["hit_share_counters"] == round(990 / 3100, 4)


def test_main_end_to_end(tmp_path):
    server, addr = serve()
    try:
        rc = llmd_load.main(
            [
                "--path",
                "bypass",
                "--dialogs",
                "2",
                "--turns",
                "3",
                "--start-words",
                "50",
                "--question-words",
                "5",
                "--pause",
                "0",
                "--stagger",
                "0",
                "--sample-every",
                "0.05",
                "--tag",
                "t",
                "--target",
                addr,
                "--pods",
                f"p0={addr}",
                "--out",
                str(tmp_path),
            ]
        )
    finally:
        server.shutdown()
    assert rc == 0
    raw = next((tmp_path / "results" / "raw").iterdir())
    rows = [json.loads(line) for line in (raw / "requests.jsonl").read_text().splitlines()]
    assert sorted((r["dialog"], r["turn"]) for r in rows) == [(d, t) for d in (0, 1) for t in (1, 2, 3)]
    point = json.loads(next((tmp_path / "results").glob("*-llmd-prefix-routing/points.jsonl")).read_text())
    assert point["requests"] == 6 and point["errors"] == 0
    assert 0 < point["hit_share_repeat_turns"] < 1


def test_think_time_fixed_and_exponential():
    import argparse
    import random

    fixed = argparse.Namespace(pause=2.0, pause_dist="fixed")
    assert llmd_load.think_time(fixed, random.Random(0)) == 2.0
    exp = argparse.Namespace(pause=30.0, pause_dist="exp")
    draws = [llmd_load.think_time(exp, random.Random(i)) for i in range(4000)]
    assert min(draws) > 0
    assert 28 < sum(draws) / len(draws) < 32  # mean 30 s within sampling noise
