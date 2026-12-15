#!/usr/bin/env bash
# GPU node prep for the llm-d experiment on a fresh Ubuntu 22.04 VM (run as root):
# NVIDIA Container Toolkit, k3s, helm, NVIDIA device plugin.
set -euo pipefail
NCT_VERSION=1.20.2-1      # NVIDIA Container Toolkit
K3S_CHANNEL=stable        # exact version is printed below and pinned after the first run
HELM_VERSION=v4.3.3
NVDP_VERSION=0.20.2       # NVIDIA k8s-device-plugin chart
start=$(date +%s); t() { echo "[$(( $(date +%s) - start )) s] $*"; }

t "1/4 NVIDIA Container Toolkit"
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt-get update -qq
apt-get install -y -qq nvidia-container-toolkit=$NCT_VERSION nvidia-container-toolkit-base=$NCT_VERSION \
  libnvidia-container-tools=$NCT_VERSION libnvidia-container1=$NCT_VERSION
nvidia-ctk --version; command -v nvidia-container-runtime

t "2/4 k3s"
curl -sfL https://get.k3s.io | INSTALL_K3S_CHANNEL=$K3S_CHANNEL sh -s - --write-kubeconfig-mode 644
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
k3s --version
until kubectl get node -o name 2>/dev/null | grep -q .; do sleep 2; done
kubectl wait --for=condition=Ready node --all --timeout=300s
grep -rl nvidia /var/lib/rancher/k3s/agent/etc/containerd/ && echo "k3s: nvidia runtime registered"
kubectl get runtimeclass nvidia

t "3/4 helm"
curl -fsSL "https://get.helm.sh/helm-${HELM_VERSION}-linux-amd64.tar.gz" | tar -xz -C /tmp linux-amd64/helm
install /tmp/linux-amd64/helm /usr/local/bin/helm; helm version --short

t "4/4 NVIDIA device plugin"
helm upgrade --install nvdp nvidia-device-plugin --repo https://nvidia.github.io/k8s-device-plugin \
  --version $NVDP_VERSION -n nvidia-device-plugin --create-namespace --set runtimeClassName=nvidia --wait
for i in $(seq 60); do
  n=$(kubectl get node -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')
  [ "${n:-0}" -ge 2 ] && break; sleep 5
done
echo "allocatable nvidia.com/gpu: ${n:-0}"
t "node ready"
