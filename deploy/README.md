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
| 4 | `bypass/service.yaml` | path B: a plain Service over the same model server pods |
| 5 | `values/router-kind.values.yaml` | router overrides for a laptop, layered after the guide's values |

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
they tokenize a warm-up dataset through it at start and exit if it is down.

Smoke test, from a pod inside the cluster (path A, then path B):

```bash
kubectl -n llm-d-lab run curl --rm -i --restart=Never --image=curlimages/curl:8.11.1 -- \
  sh -c 'for u in http://router-epp/v1/completions http://bypass/v1/completions; do
    curl -sS "$u" -H "Content-Type: application/json" \
      -d "{\"model\":\"Qwen/Qwen3-4B-Instruct-2507\",\"prompt\":\"hi\",\"max_tokens\":8}"; echo; done'
```

Remove: `kind delete cluster --name llmd-lab`.

## GPU VM (k3s)

To be added with the GPU setup: the same manifests with vLLM replicas instead of the
simulators.
