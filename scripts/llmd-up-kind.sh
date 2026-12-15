#!/usr/bin/env bash
# Bring up the llm-d prefix-routing stack on a local kind cluster (no GPU): two simulated
# vLLM replicas, the llm-d router (Standalone Mode, Optimized Baseline values of llm-d
# v1.1.0, referenced by URL, not copied) and the bypass Service over the same pods.
#
# Usage: scripts/llmd-up-kind.sh        (idempotent: re-running reuses the cluster)
# Needs: docker, kind, kubectl, helm, curl.
# The tokenizer files are downloaded once to ~/.cache/llmd-lab and copied to the kind node, so
# the pods need no network to start; the first run does.
set -euo pipefail

CLUSTER=llmd-lab
NS=llm-d-lab
RELEASE=router
LLMD_TAG=v1.1.0           # llm-d guides
ROUTER_CHART_VERSION=v1.1.0
GAIE_VERSION=v1.6.2       # Gateway API Inference Extension CRDs used by llm-d v1.1.0
GUIDES="https://raw.githubusercontent.com/llm-d/llm-d/${LLMD_TAG}/guides"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODEL=Qwen/Qwen3-4B-Instruct-2507
NODE_DIR=/var/lib/llmd-lab/tokenizer   # hostPath in deploy/sim/render.yaml

for cmd in docker kind kubectl helm curl; do
  command -v "$cmd" >/dev/null || { echo "missing: $cmd" >&2; exit 1; }
done

start=$(date +%s)

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  echo "cluster $CLUSTER exists, reusing"
else
  kind create cluster --config "$HERE/deploy/kind/cluster.yaml"
fi
kubectl config use-context "kind-$CLUSTER"

kubectl apply -f "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/${GAIE_VERSION}/v1-manifests.yaml"
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -

# The same model revision as on the GPU setup.
REV=$(sed -n 's/.*--revision=\([0-9a-f]\{40\}\).*/\1/p' "$HERE/deploy/gpu/model-servers.yaml" | head -n 1)
[ -n "$REV" ] || { echo "no --revision in deploy/gpu/model-servers.yaml" >&2; exit 1; }
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/llmd-lab/tokenizer-$REV"
mkdir -p "$CACHE"
for f in config.json generation_config.json tokenizer_config.json tokenizer.json; do
  [ -s "$CACHE/$f" ] && continue
  echo "downloading $f"
  curl -fL --retry 3 --connect-timeout 15 -o "$CACHE/$f.part" "https://huggingface.co/$MODEL/resolve/$REV/$f"
  mv "$CACHE/$f.part" "$CACHE/$f"
done
docker exec "$CLUSTER-control-plane" mkdir -p "$NODE_DIR"
docker cp "$CACHE/." "$CLUSTER-control-plane:$NODE_DIR/"

# A Deployment's selector is immutable: a simulator Deployment from before app=llmd-model
# (2026-12-12) cannot be updated in place.
old=$(kubectl -n "$NS" get deployment sim -o jsonpath='{.spec.selector.matchLabels.app}' --ignore-not-found)
if [ -n "$old" ] && [ "$old" != llmd-model ]; then
  kubectl -n "$NS" delete deployment sim --wait=true
fi

# The simulators tokenize a warm-up dataset through render at start and exit if it is not up,
# so render goes first and must be ready before they start.
kubectl -n "$NS" apply -f "$HERE/deploy/sim/render.yaml"
kubectl -n "$NS" rollout status deployment/render --timeout=1800s
kubectl -n "$NS" apply -f "$HERE/deploy/sim/model-servers.yaml"
kubectl -n "$NS" apply -f "$HERE/deploy/bypass/service.yaml"

helm upgrade --install "$RELEASE" oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
  --version "$ROUTER_CHART_VERSION" -n "$NS" \
  -f "$GUIDES/recipes/router/base.values.yaml" \
  -f "$GUIDES/optimized-baseline/router/optimized-baseline.values.yaml" \
  -f "$HERE/deploy/values/router-kind.values.yaml"

kubectl -n "$NS" rollout status deployment/sim --timeout=300s
kubectl -n "$NS" wait --for=condition=Available deployment --all --timeout=300s

echo "stack up in $(( $(date +%s) - start )) s"
kubectl -n "$NS" get pods -o wide
kubectl -n "$NS" get svc
