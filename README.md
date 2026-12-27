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

## Notebooks

`notebooks/01_opensky_eda.ipynb` explores the collected snapshots: coverage and gaps, data
quality, the airborne-count target series and the persistence baseline. It reads
`opensky_dataset/` (or `data/raw/`), needs the `ml` and `notebooks` dependency groups
(`uv sync --locked --all-groups`) and runs on the `.venv` kernel.
