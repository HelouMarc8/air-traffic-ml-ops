#!/usr/bin/env bash
# Deploy the project to a local kind cluster, train a model there, and check the forecast and
# the monitoring.
# Safe to run again: it reuses the cluster, trains again and reloads the service.
#
# Usage: k8s/smoke.sh     (needs docker, kind, kubectl and data/curated/, see docs/REPRODUCE.md)
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=airspace
PORT="${FORECAST_PORT:-8080}"
GRAFANA_PORT="${GRAFANA_PORT:-3000}"
# The cluster gets its own kubeconfig, so these commands can never reach another cluster and
# your current kubectl context stays as it is.
export KUBECONFIG="$PWD/k8s/.kubeconfig"

step() { printf '\n==> %s\n' "$*"; }
k() { kubectl --context "kind-$CLUSTER" -n airspace "$@"; }

if [ ! -f data/curated/airborne_15min.parquet ]; then
  echo "data/curated/ is missing: run 'docker compose run --rm curate' first." >&2
  exit 1
fi

# Checked first, and so that the last step can never test some other server on these ports.
for port in "$PORT" "$GRAFANA_PORT"; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "Port $port is in use: choose others with FORECAST_PORT=8081 GRAFANA_PORT=3001" >&2
    exit 1
  fi
done

commit="$(git rev-parse HEAD)"
tag="${commit:0:12}"
[ -z "$(git status --porcelain -- airspace Dockerfile pyproject.toml uv.lock)" ] || tag="$tag-dirty"
image="air-traffic:$tag"
# The manifests say air-traffic:local; put the real tag in on the way to the cluster.
render() { kubectl kustomize "$1" | sed "s|image: air-traffic:local|image: $image|"; }

step "Build $image"
docker build --quiet --build-arg GIT_COMMIT="$commit" --tag "$image" .

if grep -qx "$CLUSTER" <<<"$(kind get clusters 2>/dev/null)"; then
  step "Reuse the kind cluster $CLUSTER"
  kind export kubeconfig --name "$CLUSTER"
else
  step "Create the kind cluster $CLUSTER"
  kind create cluster --config k8s/kind-config.yaml --wait 120s
fi

step "Load the image into the cluster"
kind load docker-image "$image" --name "$CLUSTER"

step "Deploy MLflow, the forecast service and the monitoring"
render k8s/base | k apply -f -
render k8s/monitoring | k apply -f -
k rollout status deployment/mlflow --timeout=300s

step "Train and register a model"
k delete job train --ignore-not-found
render k8s/train | k apply -f -
for _ in $(seq 120); do
  state="$(k get job train -o jsonpath='{.status.conditions[?(@.status=="True")].type}')"
  case "$state" in *Complete* | *Failed*) break ;; esac
  sleep 5
done
case "$state" in
  *Complete*) k logs job/train | grep -E '^(Train rows|persistence|linear|random|gbt|Best|No model)' ;;
  *) k logs job/train --tail=40 || true; echo "Training did not complete." >&2; exit 1 ;;
esac

step "Restart the forecast service, so that it loads the new model"
k rollout restart deployment/forecast
k rollout status deployment/forecast --timeout=300s
k rollout status deployment/prometheus --timeout=300s
k rollout status deployment/grafana --timeout=300s
k get pods

step "Call the service"
# kubectl directly, not k: killing the function's subshell would leave kubectl running.
kubectl --context "kind-$CLUSTER" -n airspace port-forward service/forecast "$PORT:8000" >/dev/null &
forwards=$!
kubectl --context "kind-$CLUSTER" -n airspace port-forward service/grafana "$GRAFANA_PORT:3000" >/dev/null &
forwards="$forwards $!"
# shellcheck disable=SC2086 # two process ids, split on purpose
trap 'kill $forwards 2>/dev/null || true' EXIT
for _ in $(seq 20); do
  curl -fs "http://127.0.0.1:$PORT/health" >/dev/null && break
  sleep 1
done
for path in health forecast; do
  echo "GET /$path"
  curl -fsS "http://127.0.0.1:$PORT/$path"
  echo
done
echo "POST /predict"
curl -fsS "http://127.0.0.1:$PORT/predict" -H 'Content-Type: application/json' \
  -d '{"time": "2026-12-18T19:45:00Z", "airborne": [609, 581, 565, 542, 556]}'
echo

step "Read the model's error through Grafana"
query="http://127.0.0.1:$GRAFANA_PORT/api/datasources/proxy/uid/prometheus/api/v1/query"
for _ in $(seq 30); do
  answer="$(curl -fsS --get "$query" --data-urlencode 'query=airspace_model_mae_24h' || true)"
  [[ "$answer" == *'"value"'* ]] && break
  sleep 3
done
echo "$answer"
[[ "$answer" == *'"value"'* ]] || { echo "Grafana has no model metrics." >&2; exit 1; }

cat <<MESSAGE

Smoke test passed. The cluster is still running. To use it:
  export KUBECONFIG=$KUBECONFIG
  kubectl -n airspace get pods
  kubectl -n airspace port-forward service/forecast $PORT:8000
  kubectl -n airspace port-forward service/grafana $GRAFANA_PORT:3000   # the dashboard
To delete it, with its models:
  kind delete cluster --name $CLUSTER
MESSAGE
