# deploy/

Kubernetes manifests and Helm values for the llm-d prefix-routing experiment
([approach](../notes/llmd-prefix-routing.md)). The llm-d guides are referenced at a pinned
tag, not copied.

## Layout

| # | Path | What it is |
|---|---|---|
| 1 | `kind/cluster.yaml` | local single-node cluster, no GPU |
| 2 | `sim/render.yaml` | tokenizer service (vLLM render, CPU) shared by the simulators |
| 3 | `sim/model-servers.yaml` | two `llm-d-inference-sim` replicas with simulated KV cache |
| 4 | `bypass/service.yaml` | path B: a plain Service over the same model server pods (kind and GPU) |
| 5 | `values/router-kind.values.yaml` | router overrides for a laptop, layered after the guide's values |
| 6 | `gpu/model-servers.yaml` | two vLLM replicas of the same model, one GPU each, pinned image and model revision |
| 7 | `values/router-gpu.values.yaml` | router calibration for the GPU VM (`peakPrefillThroughput`) |

## Local stack (kind, no GPU)

Tested with kind v0.33.0 (node image `kindest/node:v1.37.0`), kubectl v1.37.4, helm v4.3.3
and Docker 29.10.2 on Debian 13. Router chart `llm-d-router-standalone` v1.1.0, digest
`sha256:e9ed08d7d645b4339b2d71b940cfd8515cd8d7db15df34b9f6c77b0717ed80ad`.

```bash
bash scripts/llmd-up-kind.sh
```

The first run pulls a multi-GB CPU image of vLLM for the tokenizer service; on a home
connection it took about 30 minutes, and the other pods wait behind it (kubelet pulls
images one at a time).

The script creates the cluster `llmd-lab`, installs the Gateway API Inference Extension
CRDs (v1.6.2), the simulators, the bypass Service and the router (chart
`llm-d-router-standalone` v1.1.0 with the Optimized Baseline values of llm-d v1.1.0), and
prints the bring-up time. The simulators start after the tokenizer service is ready:
they tokenize a warm-up dataset through it at start and exit if it is down. The tokenizer
service reads its files from the kind node, where the script puts them, and needs no network.

Smoke test, from a pod inside the cluster (path A, then path B):

```bash
kubectl -n llm-d-lab run curl --rm -i --restart=Never --image=curlimages/curl:8.11.1 -- \
  sh -c 'for u in http://router-epp/v1/completions http://bypass/v1/completions; do
    curl -sS "$u" -H "Content-Type: application/json" \
      -d "{\"model\":\"Qwen/Qwen3-4B-Instruct-2507\",\"prompt\":\"hi\",\"max_tokens\":8}"; echo; done'
```

### Live view

`scripts/llmd_demo.py` serves one page that runs the same conversations over both paths and shows TTFT,
latency (the full answer, E2EL), the cache hit rate, the serving replica and the reason of every miss. One
conversation: all turns through the Service, then all turns through llm-d, one request at a time. Several at
once: also one path to the end, then the other, with the KV cache of every replica by conversation; 8 conversations of 40K words on 2 replicas take about 3 minutes. The host has no route
to the addresses inside kind, so add one first (lost on reboot):

```bash
NODE=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' llmd-lab-control-plane)
sudo ip route replace 10.96.0.0/16 via "$NODE"
sudo ip route replace 10.244.0.0/16 via "$NODE"
python3 scripts/llmd_demo.py --hardware SIMULATOR --replicas 2,4,8   # http://127.0.0.1:8090
```

The page offers numbers of conversations, document lengths, numbers of turns, answer lengths (with several
conversations only on a GPU) and, with `--replicas`, fleet sizes: it then scales the simulator (`deployment/sim`) itself. Leave `--replicas` out on the GPU VM.
Stop ends a run after the requests in flight. A run on GPUs ends with a decision by a fixed rule (`decide()`,
`notes/llmd-prefix-routing.md`, decision 40); a run on the simulator does not.
The simulator is set to the L40S measurement at 40K words (`sim/model-servers.yaml`); at 60K and 90K
its seconds are too low (linear prefill). On the GPU VM no route is needed: run it there and open the page
through `ssh -L 8090:127.0.0.1:8090 <vm>`. The terminal prints one line per turn and, on the
simulator, how often the replica found from the counters is the one the simulator names itself.
`scripts/llmd-demo-panes.sh [kube context]` opens titled tmux panes of evidence that the page does not feed:
the replicas' cache counters, the router's access log, on a GPU host also the load and power of every GPU,
and a pane for questions from the audience (`scripts/llmd_ask.py`): the model answers from this repository's
report, `notes/llmd-prefix-routing.md`. Ask between the scenes, not during one.
`scripts/llmd_failover.py` sends one short request after another while the router pod is removed by hand, and
prints the failed requests and the longest gap.
A plain Service keeps no log: its choices show only in the replicas' own cache counters.

Remove: `kind delete cluster --name llmd-lab`.

## GPU VM (k3s)

Tested on 2026-12-12 on a rented VM with 2x NVIDIA L40 (Ubuntu 22.04.5, kernel 6.8, driver
580.95.05, CUDA 13.0 as reported by `nvidia-smi`). The script installs NVIDIA Container
Toolkit 1.20.2, k3s v1.37.3+k3s1, helm v4.3.3 and the NVIDIA device plugin chart 0.20.2, then
deploys two vLLM replicas (`vllm/vllm-openai:v0.34.0`, pinned by digest), the bypass Service and
the router with the calibrated values.

```bash
git clone https://github.com/vkolupaev/gpu-infra-lab.git && cd gpu-infra-lab
git checkout <commit>
bash scripts/llmd-up-gpu.sh 2>&1 | tee bringup.log
```

Needs root and an NVIDIA driver on the host. Two details of a single-node GPU cluster:

1. k3s registers the NVIDIA runtime and the `nvidia` RuntimeClass by itself when the toolkit
   is installed first.
2. The device plugin chart schedules only on nodes labeled by Node Feature Discovery or with
   `nvidia.com/gpu.present=true`; with no NFD the script sets that label. Without it the
   DaemonSet wants zero pods and `helm --wait` still succeeds: check
   `allocatable nvidia.com/gpu`, not the Helm status.

Measured on that VM: KV cache memory 31.34 GiB per replica, so 221,696 tokens (vLLM startup
log); the stack came up in 392 s after the node was ready (image pull and weights download
included). Repeated on 2026-12-13 on a fresh VM with 2x NVIDIA L40S (same 46068 MiB per GPU,
driver 580.95.05, 350 W): the same 221,696 tokens; the script took 344 s for steps 2-6 on its
second run (image pull and weights download included), after its first run stopped on the
`nvidia` RuntimeClass, which k3s created a few seconds after the node was Ready (the script now
waits for it); the VM was reachable over SSH 13 minutes after it was created.

Calibration on another GPU type (18247 tokens/s on one L40S, 10658 on one L40), model, TP or
chunk size (the guide's Job; `CHUNK_SIZE` must equal `--max-num-batched-tokens`), then put the
value into `values/router-gpu.values.yaml`:

```bash
B=https://raw.githubusercontent.com/llm-d/llm-d/v1.1.0/guides/recipes/router/calibration
curl -fsSLO $B/calibrate.sh && curl -fsSLO $B/calibration-peak-throughput.yaml
GUIDE_NAME=router NAMESPACE=llm-d-lab MODEL_NAME=Qwen/Qwen3-4B-Instruct-2507 CHUNK_SIZE=8192 \
  bash calibrate.sh
```

Short probes beside the series (`scripts/llmd_probe.py`; one JSON line per measurement, saved
as raw data). Two run inside a model server pod, two on the host:

```bash
G=results/raw/$(date -u +%F)-llmd-probe; mkdir -p $G
kubectl -n llm-d-lab exec -i deploy/vllm -c vllm -- python3 - tokenize < scripts/llmd_probe.py | tee $G/tokenize.jsonl
kubectl -n llm-d-lab exec -i deploy/vllm -c vllm -- python3 - hit < scripts/llmd_probe.py | tee $G/hit.jsonl
python3 scripts/llmd_probe.py short | tee $G/short.jsonl
python3 scripts/llmd_probe.py same | tee $G/same.jsonl
kubectl -n llm-d-lab get pods -o json > $G/pods.json   # resource requests and limits of every pod
```

Remove: `k3s-uninstall.sh` (the weights stay in `/var/lib/hf-cache`); destroy the VM after the
raw data is copied off.
