"""Offline tests of scripts/llmd_failover.py (no network, no cluster)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import llmd_failover  # noqa: E402  (path set above)


def probes(pattern: str, every: float = 0.5) -> list[dict]:
    """'a' and 'b': answered by that replica; '.': failed."""
    return [
        {"t": i * every, "ok": c != ".", "replica": None if c == "." else c, "error": "down" if c == "." else None}
        for i, c in enumerate(pattern)
    ]


def test_longest_gap_runs_to_the_next_answer():
    assert llmd_failover.longest_gap(probes("aaaa")) == 0
    assert llmd_failover.longest_gap(probes("aa.a")) == 0.5
    assert llmd_failover.longest_gap(probes("a.a...ab")) == 1.5
    assert llmd_failover.longest_gap(probes("aa...")) == 1.0  # never came back: up to the last request


def test_summary_and_changes():
    seen = probes("aa..bb")
    assert llmd_failover.summary(seen) == "requests 6, failed 2, longest gap 1.0 s | down"
    assert [line.split("s  ")[1] for line in llmd_failover.changes(seen)] == ["ok, a", "down", "ok, b"]


def test_a_closed_port_is_a_failure_not_a_crash():
    seen = llmd_failover.watch("127.0.0.1:9", seconds=0.2, every=0.1, timeout=1, text="hello")
    assert [p["ok"] for p in seen] == [False, False]
    assert "refused" in seen[0]["error"]
