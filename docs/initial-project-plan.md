# MLOps Final Project Plan: Airspace Monitor

Steps for reusing the airspace monitor as the final project of the ESILV MLOps course. Each
phase applies one course TP (TP01 to TP05) to this repository. Tick the boxes as you go.

**Scope:** everything in this plan runs on a laptop or in GitHub Actions. None of it needs the
Azure VMs. Spark runs in local mode (`pyspark`, `local[*]`), MLflow runs locally, and data is
collected locally. The Kubernetes deployment (section 8) uses a local kind cluster, not a cloud
one. The Azure cluster belongs to the Big Data course only.

**From the brief:** a Docker image is required (section 7). Deploying to Kubernetes earns extra
marks (section 8). Still not known: the final demo date, and how the image is handed in (a
registry link, or a Dockerfile we build at the demo). Ask before section 7.2 is finished.

## 0. Before anything else

- [ ] Pull `main` so the local checkout contains `ml/` and `dashboard/` from PR #5.
- [ ] Settle `spark/` (deployed) vs `jobs/` (PR #3, not deployed). Test and run CI only on the
      code that is used.
- [ ] Install Java 17 on each laptop (needed by `pyspark` in local mode).
- [ ] Start local data collection (section 1). The only local data today is one small file,
      `data/raw/date=2026-11-08/states.jsonl` (about 200 KB), which is not enough to train on.

## 1. Data collection and reproducible project (TP01)

- [ ] Run the producer and `consumer/archive_consumer.py` on one laptop with the local Kafka
      from `docker-compose.yml`. They write `data/raw/date=YYYY-MM-DD/states.jsonl`.
- [ ] OpenSky credits: if the cluster producer is also running, use a **separate OpenSky
      account** for the laptop, or poll every 150 s (about 1,725 credits a day) instead of 75 s.
- [ ] Expect gaps when the laptop sleeps or goes offline. Record them; section 2 handles them.
- [ ] Aim for at least 5 to 7 days. The MLOps course grades the process, not forecast accuracy;
      say in the summary how much data the results rest on.
- [ ] Give `ml/` its own `pyproject.toml` and `uv.lock` (replace `requirements.txt` for it).
      Pin `pyspark==4.0.3`, the version used by the `spark/` jobs, so the same code runs in both
      courses. Note that the local Docker stack (`compose.local.yml`) uses Spark 3.5.3.
- [ ] Do the same for `dashboard/`, or one root project with dependency groups. Pick one.
- [ ] Write `docs/DATA_SOURCE.md`: OpenSky endpoint, bounding box, polling interval, licence,
      citation (Schäfer et al., IPSN 2014) and where the local archive lives.
- [ ] Keep raw data out of Git. Identify each collected day by its SHA-256 instead.
- [ ] `.gitignore`: `.venv/`, `.env`, `mlflow.db`, `mlartifacts/`, `data/`, exported datasets.
- [ ] README section: collect, train, forecast, run tests. A teammate follows it from a clean
      clone.
- [ ] Recreate the environment with `uv sync --locked` and record that it still runs.

## 2. Training pipeline (TP02)

- [ ] Curate the local archive with the **same functions** as `spark/curate.py` (stale filter,
      deduplication, ground filter), run in local-mode Spark. Share the code rather than copy it,
      so the tests in section 4 protect both courses.
- [x] `airspace/curate.py`: export the curated airborne series to one small Parquet file plus a
      manifest (SHA-256 of every raw file, of the output file and of its content, row counts).
      The grid is **15 minutes** (96 rows per day), not 5: the first days were collected every
      15 minutes (see `notebooks/01_opensky_eda.ipynb`). Use `content_sha256` to check that a
      re-run reproduced the data; the Parquet bytes themselves can differ between runs.
- [ ] The target is the mean of the per-snapshot counts in each bucket, not the number of
      distinct aircraft seen in the bucket, which would grow with the polling cadence.
- [ ] Train from that frozen file, so a run can be repeated later.
- [ ] Build features with a Spark ML `Pipeline` (the MLlib equivalent of the TP02 scikit-learn
      Pipeline). Lags and rolling stats for window *t* use only windows up to *t*; the target
      is the window 2 steps (30 min) ahead.
- [ ] Handle gaps: drop rows whose lag windows are missing instead of computing lags from the
      wrong rows.
- [ ] Chronological split 80/20 with a 30-minute gap at the boundary, so no training target
      falls in the test period.
- [ ] Persistence baseline (forecast = current count). Candidates: linear regression (L2),
      random forest. Select on MAE; the simplest model that beats persistence wins.
- [ ] Save the `PipelineModel` with a metadata JSON: data hash, git commit, package versions,
      split boundaries, metrics.
- [ ] `ml/forecast.py` only loads the model and predicts; it never refits.
- [ ] Write curation, training and forecasting so they run unchanged in a container: follow the
      rules in 7.1 from the first line of code, not as a retrofit.

## 3. Experiment tracking and registry (TP03)

- [ ] Run the MLflow server on the laptop: SQLite backend and local artifacts, port 5001
      (5000 is taken by macOS AirPlay).
- [ ] One MLflow run per candidate: params, MAE/RMSE/R², dataset input (the exported file and
      its hash), git commit tag, the model (`mlflow.spark.log_model`).
- [ ] Register the selected model as `airborne-forecaster` with an alias; `forecast.py` loads
      `models:/airborne-forecaster@<alias>`.
- [ ] Export one comparison table from MLflow and document how to recover the model after a
      server restart, and what a teammate needs to see your runs (`mlflow.db` and artifacts).
- [ ] The scaling experiment (1, 2, 4 executors) and the framework comparison are Big Data
      requirements that need the cluster. They are not part of this plan.

## 4. Tests and code quality (TP04)

Use small synthetic snapshots and a local `SparkSession` fixture (`local[1]`). No Kafka,
OpenSky or MLflow server in tests.

- [x] Parsing: one 17-field OpenSky state array (with `null` callsign and altitude) becomes the
      right typed row (`tests/test_curate.py`).
- [x] Stale filter: a position 61 s older than its snapshot is dropped, 59 s and 60 s are kept.
- [x] Deduplication: an aircraft listed twice in one snapshot, or a snapshot saved twice, is
      counted once. An aircraft in two snapshots is counted in both, because it is in the air
      at both times.
- [x] Ground traffic: `on_ground = true` is excluded from the airborne count.
- [x] Gaps in curation: a bucket without snapshots stays in the series with a null count.
- [ ] No future data: features for window *t* never read a later window; the target is exactly
      2 windows ahead.
- [ ] Gaps: missing windows do not produce wrong lag values.
- [ ] Paris time: the hour feature is correct across the DST change (29 March 2026).
- [ ] Forecast output: one message per 5 minutes with the fields the dashboard reads.
- [ ] Save/reload: a reloaded `PipelineModel` gives the same forecasts.
- [ ] Ruff (lint and format) and pytest-cov configured in `pyproject.toml`.
- [ ] pre-commit with Ruff pinned to the dev dependency version.
- [ ] Regression demo: remove the 60 s stale filter, show the failing test, restore it.

## 5. CI and security (TP05)

- [ ] `.github/workflows/ci.yml` on `pull_request` and `push` to `main`, `contents: read`.
      Actions pinned by commit SHA: `actions/checkout`, `actions/setup-java` (Java 17),
      `astral-sh/setup-uv`.
- [ ] Named steps: `uv sync --locked`, Ruff check, Ruff format check, pytest.
- [ ] Dependency audit step: `uv run --locked pip-audit`. Record any finding and its fix.
- [ ] Separate Gitleaks job on a clean checkout (pinned release, checksum verified):
      `gitleaks dir --redact --exit-code 1 .`
- [ ] Run `gitleaks git` once locally over the **full history**. The OpenSky client secret and
      InfluxDB token must never be committed; if one was, rotate it.
- [ ] `.github/dependabot.yml`: one `uv` entry per project directory and one `github-actions`
      entry. Add an `ignore` rule for pyspark minor/major updates, to stay on the version the
      `spark/` jobs use.
- [ ] Red/green PR demo: push the regression from section 4, save the failed and fixed run
      links.
- [x] Image job: on every PR, lint the Dockerfile with Hadolint, build the image without
      pushing, and scan it with Trivy (pinned binary, fail on fixable CRITICAL and HIGH, except
      the jars bundled with PySpark).
- [ ] Push the image to GHCR on `main` only, tagged with the commit SHA. Grant
      `packages: write` to that job alone; every other job keeps `contents: read`.
- [x] `.github/dependabot.yml`: add a `docker` entry so base-image digests get update PRs.

## 6. Monitoring and retraining (local)

- [ ] Run the forecast service (with `docker compose`, or in kind once section 8 is done), fed
      by local collection or by `local/replay.py` at higher speed.
- [x] Report MAE of the model and of persistence over the last 24 h of data. The forecast
      service scores its own model (`airspace/metrics.py`, `GET /metrics`); Prometheus and
      Grafana (`k8s/monitoring/`) keep and show the results.
- [ ] Alert when the model is worse than persistence over 24 h.
- [ ] Alert when the last snapshot is more than 5 minutes old (collection stopped).
- [ ] Document the retraining trigger: either alert fires, or each new full week of data.

## 7. Containers (required by the brief)

The model artifact is never copied into an image. It lives in MLflow, and the forecast service
downloads it from the registry (`models:/airborne-forecaster@candidate`) when it starts. A new
model therefore needs a restart, not a rebuild.

### 7.1 Container-ready code (applies from section 2 onwards)

- [ ] Every path, URI and secret comes from an environment variable with a local default:
      `DATA_DIR`, `MLFLOW_TRACKING_URI`, `MODEL_NAME`, `MODEL_ALIAS`, `SPARK_DRIVER_MEMORY`.
      No `localhost` and no absolute paths in code.
- [ ] `collect_opensky.py`: read the OpenSky credentials from `OPENSKY_CLIENT_ID` /
      `OPENSKY_CLIENT_SECRET`, falling back to `credentials.json`, so a container gets them
      from a Secret instead of a file in the image. Write snapshots under `DATA_DIR`.
- [x] The forecast service is a small HTTP app (`airspace/serve.py`, FastAPI and uvicorn in the
      `serve` dependency group): `GET /health` returns 200 only once the model is loaded,
      `GET /forecast` returns the forecast from the latest bucket with an hour of history. The
      model loads once at startup, in the background, retrying until MLflow answers. Listens on
      `HOST`/`PORT`; set `HOST=0.0.0.0` in a container.
- [x] Add `mlflow` to the `ml` group, pinned to the same version as the MLflow server image.
- [x] Log to stdout and stop cleanly on SIGTERM (Docker and Kubernetes send it before a kill).
- [x] Inside a container, Spark runs in `local[*]` mode, with `SPARK_HOME` unset and
      `PYSPARK_PYTHON` set to the image's Python (as in `tests/conftest.py`).

### 7.2 Images and the local stack

- [x] `.dockerignore` **before the first build**: `.git`, `.venv`, `data/`, `opensky_dataset/`,
      `notebooks/`, `mlflow.db`, `mlartifacts/`, `mlruns/`, `.env*` and `credentials.json`.
      The OpenSky credentials sit in the repository root, so without this a `COPY . .` would
      put the secret into the image.
- [x] One multi-stage `Dockerfile`, with base images pinned by digest:
  - Build stage: copy `uv` from `ghcr.io/astral-sh/uv` (the same version as CI), then run
    `uv sync --locked --no-dev --group ml --group serve`. No dev tools in the image.
  - Runtime stage: Python 3.12 slim plus a headless Java 17 JRE, the `.venv` and the source
    only.
  - One image with several commands: the forecast service (the default), curation and training.
    That is one image to build, scan and version. `collect` joins it once `collect_opensky.py` reads its
    credentials from the environment (7.1).
- [x] Run as a non-root user with a fixed UID. Put no secrets in the image or in build
      arguments. Add a `HEALTHCHECK` that calls `/health`.
- [ ] Tag published images with the commit SHA (locally the tag is `air-traffic:local`, and the
      commit is recorded on the MLflow runs). Image size: 2.3 GB on disk, 0.74 GB compressed.
      Java, PySpark and MLflow make it large, so explain that in the summary rather than spend time shrinking it.
- [x] MLflow server: the official `ghcr.io/mlflow/mlflow` image, pinned by digest, at the same
      version as the client in `uv.lock`.
- [x] Write `compose.yaml` for the local stack. It replaces the uncommitted
      `compose.local.yml`.
  - `mlflow`: SQLite and artifacts on one named volume, `--serve-artifacts` (so clients upload
    through the server, not to a path that only exists inside the container), host port 5001.
  - `forecast`: `MLFLOW_TRACKING_URI=http://mlflow:5000`, `HOST=0.0.0.0`, and `./data` mounted
    read-only, because it reads the curated series. It can start before a model exists: it
    stays not-ready and retries until training has registered one.
  - `train`: a one-off service, run with `docker compose run --rm train`. It reads `./data`
    from a bind mount.
  - `curate`: a one-off service that turns `./opensky_dataset` into `./data/curated`.
  - `collector` (optional, not done): credentials from `.env`, which Git ignores; writes to `./data`.
- [x] Smoke test: `docker compose up`, train once, then `curl` `/health` and `/forecast`.
      On 27 December: same scores as the local run (random forest MAE 23.0) and the same
      forecast (537.57). Both endpoints stayed at 200 with MLflow stopped, and the model was
      still there after `docker compose down` and `up`.
- [ ] Scan with Trivy (`trivy image --severity HIGH,CRITICAL`). Record the findings, and what
      was fixed or accepted and why.

## 8. Kubernetes deployment (extra marks)

Target a local **kind** cluster. It runs inside Docker on the laptop, and also in GitHub
Actions, so the deployment can be tested in CI. Use Kustomize (built into `kubectl`) rather
than Helm; it is enough for one application. Do this section once section 7.2 works with
`docker compose`.

- [x] `k8s/kind-config.yaml`: one node, with an `extraMounts` entry mapping `./data` into the
      node so the training Job can read the frozen dataset.
- [x] `k8s/base/`, with one file per component, and `k8s/train/` for the Job, so that deploying
      does not start a training run:
  - `Namespace` `airspace`.
  - MLflow: a `Deployment` with 1 replica and the `Recreate` strategy, a `Service` on port
    5000, and a `PersistentVolumeClaim` for `mlflow.db` and the artifacts. SQLite and a
    ReadWriteOnce volume cannot be shared by two pods, so no rolling updates for this one.
  - Forecast: a `Deployment` with 2 replicas, a `Service` and a `ConfigMap`
    (`MLFLOW_TRACKING_URI=http://mlflow:5000`, `MODEL_NAME`, `MODEL_ALIAS`, `HOST=0.0.0.0`).
    The curated series mounted read-only from the node (same `extraMounts`). Readiness probe on
    `/health` (a pod gets traffic only once its model is loaded). The liveness probe must
    **not** use `/health`: it returns 503 until the first model load succeeds, so Kubernetes
    would keep restarting a pod that is only waiting for MLflow or for a registered model. Once
    loaded, the model stays in memory and `/health` stays 200 even if MLflow stops. Use a
    `tcpSocket` probe on the port. Resource requests and limits sized for the Spark JVM.
  - Training: a `Job` that runs the image's `train` command on the mounted dataset and logs to
    the in-cluster MLflow.
  - Collector (optional, not done): a `Deployment` with 1 replica. The OpenSky credentials come from a
    `Secret` created on the command line (`kubectl create secret generic opensky
    --from-env-file=.env`) and never committed.
- [x] Pod security on every workload: `runAsNonRoot`, `allowPrivilegeEscalation: false`, all
      capabilities dropped, `readOnlyRootFilesystem` with an `emptyDir` on `/tmp` (Spark
      writes scratch files there).
- [x] Load our image with `kind load docker-image`, so no registry is needed locally (the node
      pulls the MLflow image itself). Use the
      commit-SHA tag with `imagePullPolicy: IfNotPresent`, never `latest`.
- [x] Model update without a rebuild: move the `candidate` alias in MLflow, then
      `kubectl -n airspace rollout restart deployment/forecast`. Show this in the demo.
- [x] `k8s/smoke.sh`: create the cluster, load the image, apply the manifests, run the training
      Job, wait for the rollout, port-forward, then `curl` `/health` and `/forecast`.
- [ ] Optional: a CI job that runs `k8s/smoke.sh` on kind (pinned `helm/kind-action`), on
      `main` only because it is slow.

## 9. Final runs and handover

- [ ] Freeze the final dataset from local collection, retrain, select, register.
- [ ] Write `reports/mlops_summary.md`:
  - the data snapshot hash and how many days it covers;
  - the selected model against persistence, and its registry version;
  - CI links, and the pip-audit and Trivy results;
  - the image tag and digest;
  - the Kubernetes smoke-test output;
  - the Dependabot review procedure.
- [ ] A teammate, from the README alone, reproduces training, starts the stack with
      `docker compose up`, and runs `k8s/smoke.sh`.

## Order of work

| When | Phases | Needs collected data? |
|---|---|---|
| Now | 0, start collection (1), follow 7.1 in all new code | No |
| Week 1 | rest of 1, 4, 5 | No (synthetic fixtures) |
| Week 2 | 2, 3 on the days collected so far, then 7.2 once training and forecasting run locally | Yes, a few days |
| Week 3 | 8 on kind, the image jobs in 5 | No new data: reuses the frozen dataset |
| After 5 to 7 days of data | 2, 3 final runs, 6 | Yes |
| Before the demo | 9 | Yes |