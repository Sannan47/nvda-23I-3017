#!/usr/bin/env bash
# Scaling demo for the nvda namespace (offline mode; stateless read endpoints).
# Usage: bash scripts/k8s_scale_demo.sh [outdir]
set -u
export MSYS_NO_PATHCONV=1  # Git Bash would rewrite /bin/sh
OUT=${1:-evidence/k8s}; mkdir -p "$OUT"; N="kubectl -n nvda"
echo "== manual scale to 3 =="  | tee "$OUT/05_manual_scale.txt"
$N scale deploy/nvda-app --replicas=3 | tee -a "$OUT/05_manual_scale.txt"
$N rollout status deploy/nvda-app --timeout=300s | tee -a "$OUT/05_manual_scale.txt"
$N get pods -o wide | tee -a "$OUT/05_manual_scale.txt"
$N scale deploy/nvda-app --replicas=1 >/dev/null
$N wait --for=delete pod -l app=nvda-app --timeout=120s >/dev/null 2>&1 || true
echo "== HPA load test ==" | tee "$OUT/06_hpa_demo.txt"
$N run loadgen --image=busybox:1.36 --restart=Never -- /bin/sh -c \
  'for i in 1 2 3 4 5 6; do (while true; do wget -q -O /dev/null http://nvda-app.nvda:8000/metrics; done) & done; wait' \
  | tee -a "$OUT/06_hpa_demo.txt"
for i in $(seq 1 24); do
  echo "--- t=$((i*15))s $(date +%T)" | tee -a "$OUT/06_hpa_demo.txt"
  $N get hpa nvda-app | tee -a "$OUT/06_hpa_demo.txt"
  sleep 15
done
$N get pods -o wide | tee -a "$OUT/06_hpa_demo.txt"
$N describe hpa nvda-app | tail -20 | tee -a "$OUT/06_hpa_demo.txt"
$N delete pod loadgen --now | tee -a "$OUT/06_hpa_demo.txt"
