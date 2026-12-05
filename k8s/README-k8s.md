# Kubernetes deployment (kind, context `kind-mlops`, namespace `nvda`)

```bash
docker build -t nvda-app:k8s .
kind load docker-image nvda-app:k8s --name mlops      # locally built image only
kubectl apply -k k8s/
kubectl -n nvda rollout status deploy/nvda-app
kubectl -n nvda get pods,svc,hpa
kubectl -n nvda port-forward svc/nvda-app 18000:8000   # then curl localhost:18000/health /ready /metrics
```

Secrets (replay mode only) are never stored in git. `secret.example.yaml` is a placeholder template; create the
real one with `kubectl -n nvda create secret generic nvda-secrets --from-literal=MARKET_API_TOKEN=... --from-literal=SLACK_WEBHOOK_URL=...`.
The Deployment reads it as an optional `secretRef`. Non-secret settings live in `configmap.yaml`
(`DATA_MODE=offline`, `MLFLOW_TRACKING_URI` empty so a local file store is used).

## Scaling
`kubectl -n nvda scale deploy/nvda-app --replicas=3` (manual) and `hpa.yaml` (autoscaling/v2, CPU 50%, 1 to 3 replicas;
needs metrics-server, installed with `--kubelet-insecure-tls` for kind). `bash scripts/k8s_scale_demo.sh` reproduces the
demo and writes `evidence/k8s/05_manual_scale.txt` and `06_hpa_demo.txt`.

Scaling is demonstrated in **offline mode**: the read endpoints (/health, /ready, /prediction/latest, /metrics) are
stateless, so extra replicas are safe. `/evidence` and `/models` are per-pod `emptyDir` volumes.

## Replay mode: leader / singleton note
The replay agent polls the market API and submits predictions and agent events. Two replicas would submit the same event
twice (duplicates, 409 conflicts, divergent evidence). In replay mode run **exactly one pod**: keep `replicas: 1`, delete
`hpa.yaml` from `kustomization.yaml` (or set `maxReplicas: 1`), and use a single PVC for `/evidence` and `/models` with
`strategy: Recreate`. A multi-replica replay setup would need leader election (e.g. a Lease) so only the leader runs the
agent loop while followers serve read-only endpoints; this is out of scope here.
