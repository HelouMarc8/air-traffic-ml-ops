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
uv run --locked pip-audit
```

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
uv run mlflow server --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts --port 5001        # in another terminal
uv run --locked python -m airspace.train                   # add --no-mlflow to skip logging
```

This reads the curated series, builds lag and time-of-day features, splits by time (first 80% to
train), and compares linear regression, a random forest and gradient-boosted trees with the
persistence baseline on the same test rows. Each candidate is one MLflow run in the
`airborne-forecast` experiment, tagged with the data's `content_sha256` and the git commit. The
best candidate that beats persistence on MAE is registered as `airborne-forecaster@champion`.
Settings come from `DATA_DIR`, `MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5001`) and
`GIT_COMMIT` (for images without `.git`).

## Notebooks

`notebooks/01_opensky_eda.ipynb` explores the collected snapshots: coverage and gaps, data
quality, the airborne-count target series and the persistence baseline. It reads
`opensky_dataset/` (or `data/raw/`), needs the `ml` and `notebooks` dependency groups
(`uv sync --locked --all-groups`) and runs on the `.venv` kernel.
