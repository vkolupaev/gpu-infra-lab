#!/usr/bin/env bash
# Bring up the llm-d prefix-routing stack on a local kind cluster (no GPU): two simulated
# vLLM replicas, the llm-d router (Standalone Mode, Optimized Baseline values of llm-d
# v1.1.0, referenced by URL, not copied) and the bypass Service over the same pods.
#
# Usage: scripts/llmd-up-kind.sh        (idempotent: re-running reuses the cluster)
# Needs: docker, kind, kubectl, helm.
set -euo pipefail

CLUSTER=llmd-lab
NS=llm-d-lab
RELEASE=router
LLMD_TAG=v1.1.0           # llm-d guides
ROUTER_CHART_VERSION=v1.1.0
GAIE_VERSION=v1.6.2       # Gateway API Inference Extension CRDs used by llm-d v1.1.0
GUIDES="https://raw.githubusercontent.com/llm-d/llm-d/${LLMD_TAG}/guides"
HERE="$(cd "$(dirname "$0")/.." && pwd)"

for cmd in docker kind kubectl helm; do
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
