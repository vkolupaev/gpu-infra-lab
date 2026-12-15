#!/usr/bin/env bash
# llm-d prefix-routing stack on the k3s GPU node: two vLLM replicas, bypass Service,
# router (Standalone Mode, Optimized Baseline values of llm-d v1.1.0, default calibration).
set -euo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
NS=llm-d-lab; RELEASE=router; LLMD_TAG=v1.1.0; ROUTER_CHART_VERSION=v1.1.0; GAIE_VERSION=v1.6.2
GUIDES="https://raw.githubusercontent.com/llm-d/llm-d/${LLMD_TAG}/guides"
start=$(date +%s); t() { echo "[$(( $(date +%s) - start )) s] $*"; }
mkdir -p ~/deploy
cat > ~/deploy/model-servers.yaml <<'YAML'
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm
  labels:
    app: llmd-model
spec:
  replicas: 2
  progressDeadlineSeconds: 1800
  selector:
    matchLabels:
      app: llmd-model
  template:
    metadata:
      labels:
        app: llmd-model
        llm-d.ai/guide: optimized-baseline
    spec:
      runtimeClassName: nvidia
      containers:
        - name: vllm
          image: docker.io/vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
          command: ["vllm", "serve"]
          args:
            - Qwen/Qwen3-4B-Instruct-2507
            - --revision=cdbee75f17c01a7cc42f958dc650907174af0554
            - --tokenizer-revision=cdbee75f17c01a7cc42f958dc650907174af0554
            - --port=8000
            - --max-model-len=139264
            - --max-num-batched-tokens=8192
            - --enable-prefix-caching
            - --gpu-memory-utilization=0.9
          env:
            - name: HF_HOME
              value: /hf-cache
          ports:
            - name: http
              containerPort: 8000
          startupProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 10
            failureThreshold: 120
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 5
          resources:
            requests:
              cpu: "8"
              memory: 32Gi
              nvidia.com/gpu: 1
            limits:
              memory: 64Gi
              nvidia.com/gpu: 1
          volumeMounts:
            - name: hf-cache
              mountPath: /hf-cache
            - name: shm
              mountPath: /dev/shm
      volumes:
        - name: hf-cache
          hostPath:
            path: /var/lib/hf-cache
            type: DirectoryOrCreate
        - name: shm
          emptyDir:
            medium: Memory
            sizeLimit: 8Gi
YAML
cat > ~/deploy/bypass.yaml <<'YAML'
apiVersion: v1
kind: Service
metadata:
  name: bypass
spec:
  selector:
    app: llmd-model
  ports:
    - name: http
      port: 80
      targetPort: 8000
YAML
t "1/3 CRDs, namespace, model servers, bypass"
kubectl apply -f "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/${GAIE_VERSION}/v1-manifests.yaml"
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" apply -f ~/deploy/model-servers.yaml -f ~/deploy/bypass.yaml
t "2/3 router"
helm upgrade --install "$RELEASE" oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
  --version "$ROUTER_CHART_VERSION" -n "$NS" \
  -f "$GUIDES/recipes/router/base.values.yaml" \
  -f "$GUIDES/optimized-baseline/router/optimized-baseline.values.yaml"
t "3/3 waiting for vLLM (image pull, weights, compile)"
kubectl -n "$NS" rollout status deployment/vllm --timeout=1800s
kubectl -n "$NS" wait --for=condition=Available deployment --all --timeout=600s
t "stack up"
kubectl -n "$NS" get pods -o wide; kubectl -n "$NS" get svc
