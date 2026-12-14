"""Pod matching of scripts/plot_llmd.py on committed raw data of the llm-d series (2026-12-13)."""

import json
from pathlib import Path

import plot_llmd

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
GROUP = RAW / "2026-12-13-llmd-router-d7-cap60k-m7-r1"
ACCESS_LOG = RAW / "2026-12-13-llmd-router-access-log" / "envoy-access.jsonl"


def test_every_request_gets_the_pod_the_counters_saw():
    meta = json.loads((GROUP / "meta.json").read_text())
    requests = [json.loads(line) for line in open(GROUP / "requests.jsonl")]
    matched = plot_llmd.match_pods(requests, str(ACCESS_LOG), meta["pods"])
    assert all(r["pod"] for r in matched)
    per_pod = {name: sum(r["pod"] == name for r in matched) for name in meta["pods"]}
    after, before = meta["counters_after"], meta["counters_before"]
    assert per_pod == {name: int(after[name]["requests"] - before[name]["requests"]) for name in meta["pods"]}
