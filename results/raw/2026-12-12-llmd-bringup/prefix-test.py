#!/usr/bin/env python3
"""Shared-prefix check on both paths: N requests with one long common prefix, then per-pod
deltas of vLLM counters (requests, prefix-cache queries and hits, in tokens)."""
import json, subprocess, urllib.request

NS, MODEL, N = "llm-d-lab", "Qwen/Qwen3-4B-Instruct-2507", 10

def kubectl(*args):
    return subprocess.check_output(["kubectl", "-n", NS, *args], text=True).strip()

pods = dict(line.split() for line in kubectl(
    "get", "pods", "-l", "app=llmd-model", "-o",
    "jsonpath={range .items[*]}{.metadata.name} {.status.podIP}{\"\\n\"}{end}").splitlines())
svc = {name: kubectl("get", "svc", name, "-o", "jsonpath={.spec.clusterIP}") for name in ("router-epp", "bypass")}

def counters(ip):
    text = urllib.request.urlopen(f"http://{ip}:8000/metrics", timeout=10).read().decode()
    out = {"req": 0.0, "q": 0.0, "hit": 0.0}
    for line in text.splitlines():
        for key, name in (("req", "vllm:request_success_total"), ("q", "vllm:prefix_cache_queries_total"),
                          ("hit", "vllm:prefix_cache_hits_total")):
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[key] += float(line.rsplit(" ", 1)[1])
    return out

def run(path, tag):
    prefix = f"Document {tag}. " + " ".join(f"item{tag}{i}" for i in range(700))
    before = {p: counters(ip) for p, ip in pods.items()}
    for i in range(N):  # urllib opens a new TCP connection per request
        body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": 8,
                           "messages": [{"role": "user", "content": f"{prefix}\nQuestion {i}: what is {i} plus {i}?"}]})
        req = urllib.request.Request(f"http://{svc[path]}/v1/chat/completions", body.encode(),
                                     {"Content-Type": "application/json"})
        usage = json.load(urllib.request.urlopen(req, timeout=120))["usage"]
    after = {p: counters(ip) for p, ip in pods.items()}
    print(f"== {path} (prompt ~{usage['prompt_tokens']} tokens, {N} requests)")
    tq = th = 0
    for p in pods:
        d = {k: after[p][k] - before[p][k] for k in after[p]}
        tq += d["q"]; th += d["hit"]
        rate = d["hit"] / d["q"] if d["q"] else 0
        print(f"  {p}: requests {d['req']:.0f}, queried {d['q']:.0f}, hit {d['hit']:.0f} tokens ({rate:.1%})")
    print(f"  fleet hit rate {th / tq:.1%}")

run("router-epp", "A")
run("bypass", "B")
