"""Offline tests of scripts/llmd_demo.py (no network, no GPU)."""

import json
import sys
import threading
import time
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import llmd_ask  # noqa: E402  (path set above)
import llmd_demo  # noqa: E402
import llmd_evidence  # noqa: E402
import llmd_load  # noqa: E402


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
    result = {"prompt_tokens": 41000, "cached_tokens": 40590, "ttft_ms": 191.0, "e2el_ms": 602.0}
    line = llmd_demo.log_line("router", 2, "sim-a", "10.0.0.1:8000", result)
    assert "turn 2 -> sim-a 10.0.0.1:8000" in line
    assert "cached 99%" in line and "TTFT 0.19 s  E2EL 0.60 s" in line


def test_replay_marks_the_run_as_recorded():
    bus = llmd_demo.Bus()
    bus.begin(None)
    llmd_demo.replay(bus, [{"t": 0, "kind": "start", "recorded": False}, {"t": 0.01, "kind": "end"}])
    assert [e["kind"] for e in bus.events] == ["start", "end"]
    assert bus.events[0]["recorded"] is True
    assert not bus.busy


def test_chosen_accepts_only_offered_choices():
    args = Namespace(lengths=[40000, 90000], turns=[6, 3], replicas=[2, 8], dialogs=[1, 8], answer_tokens=[40, 400])
    assert llmd_demo.chosen(args, "words=90000&turns=3&replicas=8&dialogs=8") == (90000, 3, 8, 8, 40)
    assert llmd_demo.chosen(args, "") == (40000, 6, 0, 1, 40)
    assert llmd_demo.chosen(args, "answer=400") == (40000, 6, 0, 1, 400)
    assert llmd_demo.chosen(args, "answer=400&dialogs=8") == (40000, 6, 0, 8, 40)  # the simulator: one length
    gpu = Namespace(**vars(args) | {"replicas": []})
    assert llmd_demo.chosen(gpu, "answer=400&dialogs=8") == (40000, 6, 0, 8, 400)
    assert llmd_demo.chosen(gpu, "dialogs=8") == (40000, 6, 0, 8, 40)
    assert llmd_demo.chosen(args, "answer=77") is None
    assert llmd_demo.chosen(args, "words=40000&replicas=500") is None
    assert llmd_demo.chosen(args, "turns=99") is None
    assert llmd_demo.chosen(args, "dialogs=100") is None


def test_placement_names_the_replica_of_concurrent_requests():
    p = llmd_demo.Placement()
    p.step(0.0, 0.1, "a", 40_012, 0)
    p.step(0.0, 0.1, "b", 80_050, 40_000)  # two requests in one poll
    p.finished(("d1", 1), 40_012, 0, sent=0.0, first=4.2)
    p.finished(("d2", 1), 40_020, 0, sent=0.0, first=4.2)
    assert p.resolve() == {("d1", 1): "a"}
    p.finished(("d3", 2), 40_030, 40_000, sent=0.05, first=0.3)
    assert p.resolve() == {("d2", 1): "b", ("d3", 2): "b"}
    assert not p.steps and not p.open


def test_placement_ignores_a_step_outside_the_request():
    p = llmd_demo.Placement()
    p.step(10.0, 10.1, "a", 500, 0)
    p.finished(("d1", 1), 500, 0, sent=0.0, first=1.0)
    assert p.resolve() == {}


def test_memory_evicts_the_least_recently_used_conversation():
    m = llmd_demo.Memory(replicas=2, capacity=100)
    assert m.serve(1, 1, 40) == (0, False)
    assert m.serve(1, 2, 40) == (0, False)
    assert m.serve(1, 1, 45) == (40, True)
    assert m.serve(1, 3, 40) == (0, False)  # 125 tokens: the end of conversation 2 goes first
    assert m.view() == [[[2, 15], [1, 45], [3, 40]], []]
    assert m.serve(1, 2, 50) == (15, True)
    assert m.serve(2, 2, 50) == (0, False)  # a copy on the other replica


def path_facts(in_time: int, e2el_ms: float, turns: int = 40) -> dict:
    return {"turns": turns, "in_time": in_time, "e2el_ms": e2el_ms}


@pytest.mark.parametrize(
    ("router", "bypass", "key"),
    [
        (path_facts(40, 4100), path_facts(22, 26500), "take"),
        (path_facts(38, 4100), path_facts(37, 26500), "take"),  # 95% of 40 turns is 38
        (path_facts(40, 8800), path_facts(22, 8000), "take"),  # 10% longer is still allowed
        (path_facts(40, 8900), path_facts(22, 8000), "chat"),
        (path_facts(40, 4100), path_facts(38, 5000), "enough"),
        (path_facts(37, 4100), path_facts(40, 4000), "avoid"),
        (path_facts(37, 100), path_facts(0, 90000), "cards"),
        # 2026-12-16, 10 conversations of 90K: llm-d 1.8 times sooner to the first token, yet nobody is served.
        (path_facts(3, 60000, 90), path_facts(7, 100000, 90), "cards"),
    ],
)
def test_decision_follows_the_rule(router, bypass, key):
    assert llmd_demo.decide(router, bypass) == key


def finished(path: str, dialog: int, turn: int, ttft: float, e2el: float) -> dict:
    return {"kind": "done", "path": path, "dialog": dialog, "turn": turn, "ttft_ms": ttft, "e2el_ms": e2el}


def test_decision_counts_repeat_turns_only():
    events = [finished(p, 1, 1, 30800, 33000) for p in llmd_demo.PATHS]  # turn 1: the same on both paths
    events += [finished("router", 1, t, 500, 3500) for t in (2, 3)]
    events += [finished("bypass", 1, 2, 500, 3500), finished("bypass", 1, 3, 30800, 33800)]
    said = llmd_demo.decision(events, dialogs=1, turns=3, slo_ms=6000, simulated=False)
    assert said["key"] == "take"
    assert said["router"] == {"turns": 2, "in_time": 2, "e2el_ms": 3500}
    assert said["bypass"] == {"turns": 2, "in_time": 1, "e2el_ms": 18650}
    assert llmd_demo.decision(events, 1, 3, 6000, simulated=True)["key"] == "simulator"
    assert llmd_demo.decision(events[:-1], 1, 3, 6000, simulated=False) is None  # a turn is missing


def test_p95_is_linear():
    assert llmd_demo.p95([5.0]) == 5.0
    assert llmd_demo.p95([float(n) for n in range(1, 22)]) == pytest.approx(20.0)
    assert llmd_demo.p95([0.0, 10.0]) == pytest.approx(9.5)


class FakeReplica(BaseHTTPRequestHandler):
    """One model server: remembers the last `keep` conversations, one request at a time."""

    keep = 2

    def log_message(self, *_args):
        pass

    def send(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        names = llmd_load.COUNTERS
        self.send("".join(f"{names[k]} {v}\n" for k, v in self.server.counters.items()).encode())

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        asked = json.loads(raw)
        messages = asked["messages"]
        prompt = sum(len(m["content"].split()) for m in messages)
        if self.path == "/tokenize":
            self.send(json.dumps({"count": prompt}).encode())
            return
        self.server.answers = getattr(self.server, "answers", set()) | {asked["max_tokens"]}
        who = messages[0]["content"].split()[1]
        with self.server.one_at_a_time:
            hit = min(self.server.cache.pop(who, 0), prompt)
            self.server.cache[who] = prompt
            if len(self.server.cache) > self.keep:
                del self.server.cache[next(iter(self.server.cache))]
            self.server.counters["queries"] += prompt
            self.server.counters["hits"] += hit
            time.sleep(0.12)
        usage = {"prompt_tokens": prompt, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": hit}}
        chunks = ({"choices": [{"delta": {"content": "ok"}}]}, {"choices": [], "usage": usage})
        self.send("".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n")


class Stranger(FakeReplica):
    """Something else that answers at the address, such as a gateway of another network."""

    def do_GET(self):
        self.send_response(403)
        self.send_header("Content-Length", "0")
        self.end_headers()


def test_check_stops_before_a_run_when_another_host_answers():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stranger)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"127.0.0.1:{server.server_port}"
    with pytest.raises(ConnectionError, match="HTTP 403"):
        llmd_demo.check({"bypass": ({"sim-a": address}, address)})
    server.shutdown()


def test_several_conversations_end_to_end(tmp_path):
    servers = []
    for _ in range(2):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeReplica)
        server.counters = dict.fromkeys(llmd_load.COUNTERS, 0)
        server.cache, server.one_at_a_time = {}, threading.Lock()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    pods = {f"pod-{i}": f"127.0.0.1:{s.server_port}" for i, s in enumerate(servers)}
    # Both paths go to the first replica: three conversations where two fit.
    args = Namespace(
        cluster={path: (pods, pods["pod-0"]) for path in llmd_demo.PATHS},
        pods=True, recording=None, replay=None, hardware="TEST", lengths=[300], turns=[3], replicas=[], dialogs=[3],
        slo=[2.0], c1=700, question_words=5, answer_tokens=[1], think=0.01, pause=0, timeout=5,
    )  # fmt: skip
    bus = llmd_demo.Bus()
    bus.begin(tmp_path / "run.jsonl")
    llmd_demo.play(bus, args, 300, 3, 0, 3, 2)
    for server in servers:
        server.shutdown()
    assert not [e for e in bus.events if e["kind"] in ("error", "failed")]
    done = [e for e in bus.events if e["kind"] == "done"]
    assert len(done) == 2 * 3 * 3
    assert servers[0].answers == {2}  # the answer length of the run, not the first on offer
    assert {e["replica"] for e in done} == {1}
    assert {e["why"] for e in done if e["turn"] > 1} <= {None, "evicted"}
    assert any(e["why"] == "evicted" for e in done)
    assert [e["kind"] for e in bus.events[-2:]] == ["decision", "end"]
    assert bus.events[-2]["key"] == "enough"


def test_one_conversation_runs_the_paths_one_after_the_other():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeReplica)
    server.counters = dict.fromkeys(llmd_load.COUNTERS, 0)
    server.cache, server.one_at_a_time = {}, threading.Lock()
    server.RequestHandlerClass = type("OneHistory", (FakeReplica,), {"keep": 1})  # as 128K on an L40S
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pods = {"pod-0": f"127.0.0.1:{server.server_port}"}
    args = Namespace(
        cluster={path: (pods, pods["pod-0"]) for path in llmd_demo.PATHS}, question_words=5, pause=0, timeout=5
    )
    bus = llmd_demo.Bus()
    bus.begin(None)
    llmd_demo.play_one(bus, args, "t", 300, 3, 2)
    server.shutdown()
    done = [e for e in bus.events if e["kind"] == "done"]
    assert [(e["path"], e["turn"]) for e in done] == [(p, t) for p in llmd_demo.PATHS for t in (1, 2, 3)]
    assert all(e["cached_tokens"] > 0.9 * e["prompt_tokens"] for e in done if e["turn"] > 1)  # nobody evicts the other
    # The replica is named while the request is still in flight, before its end, and the end agrees.
    for path in llmd_demo.PATHS:
        for turn in (1, 2, 3):
            kinds = [e["kind"] for e in bus.events if e.get("path") == path and e.get("turn") == turn]
            assert kinds.index("placed") < kinds.index("done")
    placed = [e for e in bus.events if e["kind"] == "placed"]
    assert [(e["replica"], e["hit"]) for e in placed] == [(1, False), (1, True), (1, True)] * 2


def test_progress_reports_tokens_at_most_every_interval():
    sent, now = [], iter([0.0, 0.1, 0.2, 0.5, 0.6, 1.0])
    progress = llmd_demo.Progress(lambda n, m: sent.append((n, m)), 150, every=0.4, clock=lambda: next(now))
    for _ in range(6):
        progress("x")
    assert sent == [(1, 150), (4, 150), (6, 150)]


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


def test_gpu_owners_maps_cards_to_replicas():
    host = "0, GPU-aa\n1, GPU-bb\n"
    assert llmd_evidence.gpu_owners(host, ["GPU-bb\n", "GPU-aa\n"]) == "GPU 0 = replica 2, GPU 1 = replica 1"
    assert llmd_evidence.gpu_owners(host, ["GPU-aa\nGPU-bb\n", "GPU-aa\n"]).endswith("unknown")
    assert llmd_evidence.gpu_owners(host, ["", "GPU-aa\n"]).endswith("unknown")
    assert llmd_evidence.gpu_owners("", []).endswith("unknown")


def test_a_question_keeps_the_conversation_and_names_the_replica(capsys):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeReplica)
    server.counters = dict.fromkeys(llmd_load.COUNTERS, 0)
    server.cache, server.one_at_a_time = {}, threading.Lock()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"127.0.0.1:{server.server_port}"
    talk = llmd_ask.Talk("a b c " * 50, "120000")
    first = llmd_ask.ask(talk, {"pod-0": address}, address, "why?", 10, 5)
    second = llmd_ask.ask(talk, {"pod-0": address}, address, "and then?", 10, 5)
    server.shutdown()
    assert "replica 1" in first and " 0% from cache" in first
    assert "replica 1" in second and " 0% from cache" not in second
    size = len(talk.start.split())
    assert f"prompt {size + 1:,} tokens = document {size:,} + history 0 + question 1 |" in first
    assert f"prompt {size + 4:,} tokens = document {size:,} + history 2 + question 2 |" in second
    assert "TTFT" in second and "decode" in second
    assert [m["role"] for m in talk.messages] == ["user", "assistant"] * 2
    assert talk.messages[2]["content"] == "and then?"  # the document goes only with the first question
    assert capsys.readouterr().out == "okok"


def test_a_failed_question_is_not_in_the_history():
    talk = llmd_ask.Talk("text", "120000")
    talk.request("lost")
    assert talk.messages == []


def test_clean_drops_terminal_controls():
    assert llmd_ask.clean("да\x1b[31m\n") == "да[31m\n"


def test_question_summary_adds_up():
    result = {"prompt_tokens": 100, "cached_tokens": 90, "completion_tokens": 11, "ttft_ms": 200.0, "e2el_ms": 400.0}
    talk = llmd_ask.Talk("text", "120000")
    assert talk.parts(100) == "document and question 100"  # the server did not count the document
    line = llmd_ask.summary(2, result, talk.parts(100))
    assert "TTFT 0.20 s + decode 0.20 s = 0.40 s | answer 11 tokens, 20 ms per token" in line
