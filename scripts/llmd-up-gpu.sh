#!/usr/bin/env bash
# Bring up the llm-d prefix-routing stack on a fresh single-node GPU VM (Ubuntu 22.04, NVIDIA
# driver preinstalled, run as root): NVIDIA Container Toolkit, k3s, NVIDIA device plugin, two vLLM
# replicas (one GPU each), the bypass Service and the llm-d router (Standalone Mode, Optimized
# Baseline values of llm-d v1.1.0, referenced by URL, not copied). Prints the time of each step.
#
# Usage: bash scripts/llmd-up-gpu.sh     (from the repo root; re-running is safe)
# The router gets deploy/values/router-gpu.values.yaml, calibrated for one L40 (see that file);
# on another GPU type, re-run the calibration (deploy/README.md) and update the value.
set -euo pipefail

NCT_VERSION=1.20.2-1           # NVIDIA Container Toolkit
K3S_VERSION=v1.37.3+k3s1
HELM_VERSION=v4.3.3
NVDP_VERSION=0.20.2            # NVIDIA k8s-device-plugin chart
NS=llm-d-lab
RELEASE=router
LLMD_TAG=v1.1.0                # llm-d guides
ROUTER_CHART_VERSION=v1.1.0
GAIE_VERSION=v1.6.2            # Gateway API Inference Extension CRDs used by llm-d v1.1.0
GUIDES="https://raw.githubusercontent.com/llm-d/llm-d/${LLMD_TAG}/guides"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

start=$(date +%s)
t() { echo "[$(( $(date +%s) - start )) s] $*"; }

t "1/6 NVIDIA Container Toolkit"
# A fresh Ubuntu VM runs unattended-upgrades in the background: it holds the dpkg lock (2026-12-13: a
# re-run stopped on it) and could upgrade packages, the NVIDIA driver among them, under a
# running stack. Switch the automatic runs off for the life of this VM and wait for the lock.
systemctl disable --now apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
APT=(apt-get -o DPkg::Lock::Timeout=900)
# An upgrade that ran before us can leave packages half-configured (2026-12-13: a new kernel whose
# NVIDIA DKMS build failed); every apt-get install would then fail midway. Stop here instead.
if [ -n "$(dpkg --audit)" ]; then
  dpkg --audit >&2
  echo "dpkg has half-configured packages; fix them first (deploy/README.md, GPU VM)" >&2
  exit 1
fi
"${APT[@]}" update -qq
"${APT[@]}" install -y -qq --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list
"${APT[@]}" update -qq
"${APT[@]}" install -y -qq nvidia-container-toolkit="$NCT_VERSION" nvidia-container-toolkit-base="$NCT_VERSION" \
  libnvidia-container-tools="$NCT_VERSION" libnvidia-container1="$NCT_VERSION"
nvidia-ctk --version
command -v nvidia-container-runtime

# k3s goes after the toolkit: it registers the NVIDIA runtime in its containerd config at start.
t "2/6 k3s"
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION="$K3S_VERSION" sh -s - --write-kubeconfig-mode 644
# The node object appears a few seconds after the service starts; `kubectl wait` fails on none.
until kubectl get node -o name 2>/dev/null | grep -q .; do sleep 2; done
kubectl wait --for=condition=Ready node --all --timeout=300s
grep -rlq nvidia /var/lib/rancher/k3s/agent/etc/containerd/ || { echo "k3s: no nvidia runtime" >&2; exit 1; }
# The RuntimeClass comes from a k3s addon manifest applied a few seconds after the node is Ready
# (2026-12-13: not there yet on the first check); wait for the object, as for the node above.
for _ in $(seq 30); do kubectl get runtimeclass nvidia >/dev/null 2>&1 && break; sleep 2; done
kubectl get runtimeclass nvidia

t "3/6 helm"
if ! helm version --short 2>/dev/null | grep -q "^${HELM_VERSION}"; then
  curl -fsSL "https://get.helm.sh/helm-${HELM_VERSION}-linux-amd64.tar.gz" | tar -xz -C /tmp linux-amd64/helm
  install /tmp/linux-amd64/helm /usr/local/bin/helm
fi
helm version --short

# The chart schedules the plugin only on nodes labeled by Node Feature Discovery or with
# nvidia.com/gpu.present=true. There is no NFD on this single node, so the label is set by hand;
# without it the DaemonSet wants 0 pods and `helm --wait` still reports success.
t "4/6 NVIDIA device plugin"
kubectl label node --all nvidia.com/gpu.present=true --overwrite
helm upgrade --install nvdp nvidia-device-plugin --repo https://nvidia.github.io/k8s-device-plugin \
  --version "$NVDP_VERSION" -n nvidia-device-plugin --create-namespace --set runtimeClassName=nvidia --wait
gpus=0
for _ in $(seq 60); do
  gpus=$(kubectl get node -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')
  [ "${gpus:-0}" -ge 2 ] && break
  sleep 5
done
echo "allocatable nvidia.com/gpu: ${gpus:-0}"
[ "${gpus:-0}" -ge 2 ] || { echo "expected 2 GPUs on the node" >&2; exit 1; }

t "5/6 CRDs, namespace, model servers, bypass, router"
kubectl apply -f "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/${GAIE_VERSION}/v1-manifests.yaml"
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" apply -f "$HERE/deploy/gpu/model-servers.yaml" -f "$HERE/deploy/bypass/service.yaml"
helm upgrade --install "$RELEASE" oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
  --version "$ROUTER_CHART_VERSION" -n "$NS" \
  -f "$GUIDES/recipes/router/base.values.yaml" \
  -f "$GUIDES/optimized-baseline/router/optimized-baseline.values.yaml" \
  -f "$HERE/deploy/values/router-gpu.values.yaml"

t "6/6 waiting for vLLM (image pull, weights, compile)"
kubectl -n "$NS" rollout status deployment/vllm --timeout=1800s
kubectl -n "$NS" wait --for=condition=Available deployment --all --timeout=600s

t "stack up"
kubectl -n "$NS" get pods -o wide
kubectl -n "$NS" get svc
