# Air-Traffic--ML-Ops
Air Traffic Predictor.

## Development

Requirements: [uv](https://docs.astral.sh/uv/) and Java 17 (pyspark runs in local mode).

```bash
uv sync --locked --all-groups     # create .venv from uv.lock (Python 3.12)
uv run pre-commit install         # Ruff + Gitleaks on every commit
```

Run the same checks as CI:

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov
uv run --locked pip-audit --strict --ignore-vuln CVE-2026-137940
```

The ignored advisory is an accepted finding; the reason, and when to remove it, are in
[docs/CI_SECURITY_PLAN.md](docs/CI_SECURITY_PLAN.md#dependency-audit-findings).

CI (`.github/workflows/ci.yml`) runs lint, tests, the dependency audit and a Gitleaks secret
scan on every pull request and push to `main`. See [docs/CI_SECURITY_PLAN.md](docs/CI_SECURITY_PLAN.md).

## Curate the collected snapshots

```bash
uv run --locked python -m airspace.curate --raw opensky_dataset   # default --raw: data/raw
```

This writes `data/curated/airborne_15min.parquet`, a 15-minute series of airborne aircraft, and
`airborne_15min.manifest.json`, which records the SHA-256 of every raw file and of the output.
Paths can also come from `DATA_DIR` and `RAW_DIR`, which is how a container passes them.
Starting on model training? Read [docs/TRAINING_HANDOFF.md](docs/TRAINING_HANDOFF.md) first.

## Train the 30-minute forecaster

```bash
uv run mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts   # terminal 1
uv run --locked python -m airspace.train                                         # terminal 2
uv run --locked python -m airspace.predict                                       # loads the model
```

`airspace.train` reads the curated series, builds lag and time-of-day features and splits by time
(first 80% to train, the rest to validate). It compares linear regression, a random forest and
gradient-boosted trees with the persistence baseline on the same validation rows. Each candidate
is one run in the `airborne-forecast` experiment (http://127.0.0.1:5001) with:

- **parameters:** model type and hyperparameters;
- **metrics:** `val_mae`, `val_rmse`, `val_r2`, and `persistence_mae`;
- **tags:** git commit and data SHA-256;
- **datasets:** training and validation;
- **artifacts:** `provenance.json`, the data manifest and the fitted pipeline.

The model with the lowest `val_mae` that beats persistence is registered as
`airborne-forecaster` with the alias `candidate`. `airspace.predict` loads it by that alias in a
new process, without training.

### Recreate the models on another computer

As in the TPs, `mlflow.db` and `mlartifacts/` are not in Git. To rebuild the same models:

1. Install Java 17, clone the repo and run `uv sync --locked --all-groups`.
2. Copy the raw snapshots (929 files) into `opensky_dataset/` and run the curation command above.
   It should print the content SHA-256 `9522e304...8db7c`, which means you have the same data.
3. Start the MLflow server and run `airspace.train`, then `airspace.predict`.

You should get the same results:

| Model | val_mae | val_rmse | val_r2 |
|---|---:|---:|---:|
| Persistence (baseline) | 30.2 | 44.0 | 0.895 |
| Linear regression | 27.3 | 32.5 | 0.943 |
| **Random forest (selected)** | **23.0** | **26.2** | **0.963** |
| GBT | 26.7 | 30.4 | 0.950 |

The metadata is in `mlflow.db` and the model files are in `mlartifacts/`. Keep both: you
need the two of them to load a saved model. Restart the server from the same folder with the same
command to find your runs again. Settings come from `DATA_DIR`
and `MLFLOW_TRACKING_URI`. MLflow records the git commit of each run by itself.

There is no separate test set yet: with 231 usable rows, the validation rows are also the ones used
to choose the model, so the scores are a little optimistic. Keep a test set once there is a full
week of data.

## Serve forecasts

With the MLflow server running and a model registered (above):

```bash
uv run --locked python -m airspace.serve          # http://127.0.0.1:8000
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/forecast
```

- `GET /health` returns 200 and the model's name, version and run once the model is loaded, and
  503 before that, with the last loading error. Use it as the readiness probe.
- `POST /predict` forecasts from five counts you send, 15 minutes apart, oldest first. An invalid
  request gets a 422 that says which field is wrong.

  ```bash
  curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
    -d '{"time": "2026-12-18T19:45:00Z", "airborne": [609, 581, 565, 542, 556]}'
  ```

- `GET /metrics` gives model scores, data age and request counts to Prometheus (see Monitoring).
- `GET /forecast` forecasts from the latest bucket of `data/curated/airborne_15min.parquet` that
  has a full hour of history:

  ```json
  {"based_on_bucket": "2026-12-18T19:45:00Z", "forecast_for": "2026-12-18T20:15:00Z",
   "horizon_minutes": 30, "current_airborne": 556.3, "forecast_airborne": 537.6,
   "data_age_minutes": 12899.1, "stale": true,
   "model": {"name": "airborne-forecaster", "version": "1", "run_id": "b010faa2..."}}
  ```

  `stale` is true when that bucket is more than 45 minutes old, as above, because collection
  stopped on 20 December. It returns 503 until there is a model and a bucket with an hour of
  history.

Every request except `/health` and `/metrics` writes one JSON line to stdout: request ID (also in the
`X-Request-ID` response header), path, status, duration, and the reason if it failed. The payload is
never logged.

The model is loaded once at startup from `models:/airborne-forecaster@candidate`, in the
background. If MLflow is not reachable yet, the service keeps retrying and becomes ready a few
seconds after MLflow is. The curated file is read on every request, so re-running
`airspace.curate` updates the forecast without a restart. To use a new model, move the alias and
restart the service.

Settings: `MLFLOW_TRACKING_URI`, `MODEL_NAME`, `MODEL_ALIAS`, `DATA_DIR`, `HOST` (default
`127.0.0.1`; use `0.0.0.0` in a container), `PORT` (8000), `FORECAST_STALE_MINUTES` (45),
`MODEL_RETRY_SECONDS` (10) and `METRICS_REFRESH_SECONDS` (60).

## Run with Docker

`compose.yaml` runs MLflow and the forecast service, with no need for Java or uv on your machine.
**New to the project? Follow [docs/REPRODUCE.md](docs/REPRODUCE.md)**, which also covers getting the
data and checking your results. Stop any local MLflow server and forecast service first, or choose
other ports (below).

```bash
export GIT_COMMIT=$(git rev-parse HEAD)     # optional: recorded on every MLflow run
docker compose build forecast               # one image for every step
docker compose run --rm curate              # opensky_dataset/ -> data/curated/
docker compose up -d                        # MLflow on :5001, forecast service on :8000
docker compose run --rm train               # first time only: train and register a model
curl http://127.0.0.1:8000/forecast
```

Until a model is registered, `/health` and `/forecast` return 503 and `docker compose ps` shows
the service as starting, then unhealthy. It becomes ready a few seconds after training ends.

- **MLflow data** is in the `air-traffic_mlflow` volume, separate from the local `mlflow.db` and
  `mlartifacts/`. `docker compose down` keeps it; `docker compose down -v` deletes the models.
- **After a code change,** run `docker compose up -d --build` before training again.
- **After training a new model,** run `docker compose restart forecast` to load it.
- **Other ports:** `MLFLOW_PORT=5002 FORECAST_PORT=8001 docker compose up -d`.

The image (`Dockerfile`) is used for curation, training and the service. It runs as a non-root user
(except for the one-off `curate` job, which writes to `data/`) and contains no data, model or credentials. It is about 2.3 GB, mostly PySpark, Java and MLflow.

## Deploy to Kubernetes

`k8s/smoke.sh` runs the same stack on a local [kind](https://kind.sigs.k8s.io) cluster, inside
Docker. You need Docker with about 6 GB of free memory, `kind`, `kubectl` and `data/curated/` (steps
1 to 3 of [docs/REPRODUCE.md](docs/REPRODUCE.md)). Stop the Compose stack first to free memory.

```bash
k8s/smoke.sh
```

It builds the image, creates the cluster, deploys MLflow, two forecast pods, Prometheus and Grafana,
trains a model as a Kubernetes Job, calls `/health` and `/forecast`, and reads the model's error
through Grafana. Allow about 5 minutes the first time. It uses ports 8080 and 3000; choose others
with `FORECAST_PORT=8081 GRAFANA_PORT=3001 k8s/smoke.sh`.

The cluster keeps running afterwards. It has its own kubeconfig file, so your other clusters are not
affected:

```bash
export KUBECONFIG=$PWD/k8s/.kubeconfig
kubectl -n airspace get pods
kubectl -n airspace port-forward service/forecast 8080:8000   # http://127.0.0.1:8080/forecast
kubectl -n airspace port-forward service/mlflow 5002:5000     # http://127.0.0.1:5002
kubectl -n airspace port-forward service/grafana 3000:3000    # http://127.0.0.1:3000
kubectl -n airspace rollout restart deployment/forecast       # load a newly registered model
kind delete cluster --name airspace                           # also deletes its models
```

- **`k8s/base/`**: MLflow (one pod, with its data on a persistent volume) and the forecast service
  (two pods, updated one at a time).
- **`k8s/train/`**: the training Job. Running `k8s/smoke.sh` again trains again and loads the result.
- **`k8s/monitoring/`**: Prometheus and Grafana (below).
- Every pod runs as a non-root user, with a read-only file system and no extra privileges.

### Monitoring

Grafana opens on the **Airborne forecaster** dashboard, read-only and without a login. The numbers
come from the forecast service's `GET /metrics`, which Prometheus collects every 5 seconds and keeps
for 30 days.

| On the dashboard | Meaning |
|---|---|
| Average error, Bias | Over the last 24 hours of data, in aircraft. The loaded model forecasts each 15-minute bucket again, and the result is compared with the count 30 minutes later. |
| Gain on no change | How much smaller the error is than assuming that nothing changes. Below 0%, the model is worse than no model: retrain. |
| Scored | Buckets behind those scores. A full day is 96; with few, do not trust them. |
| Age of the data | Red after 45 minutes: collection or curation has stopped. |
| Prediction error rates (%) | Share of requests that were rejected (`422`) or failed (`5xx`). Empty when there is no traffic. |
| Successful prediction latency (ms) | p50 and p95 of requests answered with 200. |

The scores change when `airspace.curate` writes a new series. With the frozen December data they stay
flat, and because the model was selected on that same day they are a little optimistic. To change the
dashboard, edit `k8s/monitoring/model-dashboard.json` and run `k8s/smoke.sh` again.

### Practise an incident

`k8s/traffic.py` sends test traffic, so that you can see a problem on the dashboard and explain it from
the logs. Keep the port-forwards of `service/forecast` (8080) and `service/grafana` (3000) open.

```bash
python3 k8s/traffic.py baseline    # valid requests
python3 k8s/traffic.py mixed       # one in four is invalid: 422
python3 k8s/traffic.py slow        # many clients at once: 200, but slow
```

Each phase lasts 75 seconds and ends with one request ID per status. Find it in the logs:

```bash
kubectl --context kind-airspace -n airspace logs -l app=forecast --tail=-1 --prefix | grep -F <request ID>
```

Run `baseline` again afterwards to show the recovery: without traffic the error rate is empty, not
zero. [reports/observability.md](reports/observability.md) is a worked example.

## Notebooks

`notebooks/01_opensky_eda.ipynb` explores the collected snapshots: coverage and gaps, data
quality, the airborne-count target series and the persistence baseline. It reads
`opensky_dataset/` (or `data/raw/`), needs the `ml` and `notebooks` dependency groups
(`uv sync --locked --all-groups`) and runs on the `.venv` kernel.
