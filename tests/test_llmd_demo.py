"""Offline tests of scripts/llmd_demo.py (no network, no GPU)."""

import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import llmd_demo  # noqa: E402  (path set above)
import llmd_evidence  # noqa: E402


def counters(queries: float, hits: float) -> dict[str, float]:
    return {"requests": 0.0, "queries": queries, "hits": hits, "preemptions": 0.0}


def test_served_by_is_the_replica_whose_counters_moved():
    before = {"a": counters(100, 50), "b": counters(200, 0)}
    after = {"a": counters(100, 50), "b": counters(1200, 900)}
    assert llmd_demo.served_by(before, after) == ("b", 900)


def test_served_by_without_traffic():
    before = {"a": counters(100, 50)}
    assert llmd_demo.served_by(before, before) == (None, 0)


def test_bus_runs_one_at_a_time_and_logs(tmp_path):
    bus, log = llmd_demo.Bus(), tmp_path / "run.jsonl"
    assert bus.begin(log)
    assert not bus.begin(log)
    bus.emit("sent", path="router", turn=1)
    bus.end()
    assert [e["kind"] for e in bus.events] == ["sent"]
    assert log.read_text().count("\n") == 1
    assert bus.begin(None)
    assert bus.events == []


def test_log_line():
    result = {"prompt_tokens": 41000, "cached_tokens": 40590, "ttft_ms": 191.0}
    line = llmd_demo.log_line("router", 2, "sim-a", "10.0.0.1:8000", result)
    assert "turn 2 -> sim-a 10.0.0.1:8000" in line
    assert "cached 99%" in line and "TTFT 0.19 s" in line


def test_replay_marks_the_run_as_recorded():
    bus = llmd_demo.Bus()
    bus.begin(None)
    llmd_demo.replay(bus, [{"t": 0, "kind": "start", "recorded": False}, {"t": 0.01, "kind": "end"}])
    assert [e["kind"] for e in bus.events] == ["start", "end"]
    assert bus.events[0]["recorded"] is True
    assert not bus.busy


def test_chosen_accepts_only_offered_choices():
    args = Namespace(lengths=[40000, 90000], turns=[6, 3], replicas=[2, 8])
    assert llmd_demo.chosen(args, "words=90000&turns=3&replicas=8") == (90000, 3, 8)
    assert llmd_demo.chosen(args, "") == (40000, 6, 0)
    assert llmd_demo.chosen(args, "words=40000&replicas=500") is None
    assert llmd_demo.chosen(args, "turns=99") is None


def test_router_line_names_the_replica_by_number():
    pods = {"sim-a": "10.244.0.5:8000", "sim-b": "10.244.0.4:8000"}
    raw = (
        '{"bytes_sent":10246,"duration_ms":9994,"method":"POST",'
        '"start_time":"2026-12-15T13:52:50.099Z","status":200,"upstream":"10.244.0.4:8000"}'
    )
    line = llmd_evidence.router_line(raw, pods)
    assert "replica 2  10.244.0.4:8000  status 200  9.99 s" in line
    assert "replica ?" in llmd_evidence.router_line(raw, {})
    assert llmd_evidence.router_line("[warning] no configured limit", pods) is None


def test_counter_line():
    line = llmd_evidence.counter_line(3, "sim-c", 90300, 0)
    assert "replica 3  sim-c  +90,300 tokens, 0% from cache" in line
