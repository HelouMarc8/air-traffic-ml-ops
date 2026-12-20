# MLOps Final Project Plan: Airspace Monitor

Steps for reusing the airspace monitor as the final project of the ESILV MLOps course. Each
phase applies one course TP (TP01 to TP05) to this repository. Tick the boxes as you go.

**Scope:** everything in this plan runs on a laptop or in GitHub Actions. None of it needs the
Azure VMs. Spark runs in local mode (`pyspark`, `local[*]`), MLflow runs locally, and data is
collected locally. The cluster belongs to the Big Data course only.

Not yet known: the MLOps final-project brief itself and the final demo date. Check this plan
against the brief once it is published.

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
- [ ] Export the curated 5-minute airborne series to one small file (about 288 rows per day).
      Record its SHA-256, row count and the raw files it came from.
- [ ] Train from that frozen file, so a run can be repeated later.
- [ ] Build features with a Spark ML `Pipeline` (the MLlib equivalent of the TP02 scikit-learn
      Pipeline). Lags and rolling stats for window *t* use only windows up to *t*; the target
      is the window 6 steps (30 min) ahead.
- [ ] Handle gaps: drop rows whose lag windows are missing instead of computing lags from the
      wrong rows.
- [ ] Chronological split 80/20 with a 30-minute gap at the boundary, so no training target
      falls in the test period.
- [ ] Persistence baseline (forecast = current count). Candidates: linear regression (L2),
      random forest. Select on MAE; the simplest model that beats persistence wins.
- [ ] Save the `PipelineModel` with a metadata JSON: data hash, git commit, package versions,
      split boundaries, metrics.
- [ ] `ml/forecast.py` only loads the model and predicts; it never refits.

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

- [ ] Producer parsing: one 17-field OpenSky state array (with `null` callsign and altitude)
      becomes the right typed row.
- [ ] Stale filter: a position 61 s older than its snapshot is dropped, 59 s is kept.
- [ ] Deduplication: the same `(icao24, time_position)` in two snapshots is counted once.
- [ ] Ground traffic: `on_ground = true` is excluded from the airborne count.
- [ ] No future data: features for window *t* never read a later window; the target is exactly
      6 windows ahead.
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

## 6. Monitoring and retraining (local)

- [ ] Run the forecast service on the laptop, fed by local collection or by `local/replay.py`
      at higher speed.
- [ ] Record forecast vs actual as the real counts arrive. Report MAE of the model and of
      persistence over the last 24 h.
- [ ] Alert when the model is worse than persistence over 24 h.
- [ ] Alert when the last snapshot is more than 5 minutes old (collection stopped).
- [ ] Document the retraining trigger: either alert fires, or each new full week of data.

## 7. Containers (only if the MLOps brief requires it)

- [ ] Build an image for the forecast service (and the dashboard) on the laptop. The local stack
      in `compose.local.yml` is a starting point, but it is excluded from Git; commit a clean
      Dockerfile if it becomes a deliverable.
- [ ] Scan the image with Trivy and record the result.

## 8. Final runs and handover

- [ ] Freeze the final dataset from local collection, retrain, select, register.
- [ ] Write `reports/mlops_summary.md`: data snapshot hash and how many days it covers, selected
      model vs persistence, registry version, CI links, audit and scan results, Dependabot
      review procedure.
- [ ] A teammate reproduces training and forecasting from the README alone, on their laptop.

## Order of work

| When | Phases | Needs collected data? |
|---|---|---|
| Now | 0, start collection (1) | No |
| Week 1 | rest of 1, 4, 5 | No (synthetic fixtures) |
| Week 2 | 2, 3 on the days collected so far | Yes, a few days |
| After 5 to 7 days of data | 2, 3 final runs, 6 | Yes |
| Before the demo | 7 if required, 8 | Yes |