# Handoff: initial model training

Data cleaning is done (`airspace/curate.py`). The next step is `airspace/train.py`: build
features from the curated series, compare a few Spark MLlib models with the persistence
baseline, and log everything to MLflow. This page has what you need to start. The background
is in `notebooks/01_opensky_eda.ipynb` (section 8, findings) and in sections 2 to 4 and 7.1 of
`docs/initial-project-plan.md`.

## 1. Set up

```bash
git pull && uv sync --locked --all-groups
uv run --locked pytest      # 17 tests, about 15 s
```

You need Java 17 (21 also works). Start Spark with `airspace.spark.get_spark()`, not your own
`SparkSession.builder`. It sets UTC as the session time zone, and it ignores any `SPARK_HOME` or
`PYSPARK_PYTHON` your shell exports. Those two variables made Spark run a different version
from the one in `uv.lock`, and they broke the Python workers.

## 2. Get the data

The raw snapshots are not in Git. Download the shared folder into `data/raw/`:

**Shared folder:** <link to the shared folder>

Then build the training file:

```bash
uv run --locked python -m airspace.curate --raw data/raw
```

This writes `data/curated/airborne_15min.parquet` and `airborne_15min.manifest.json`. To check
that you have the same data as everyone else, compare `output.content_sha256` in the manifest:

```bash
python3 -c "import json; print(json.load(open('data/curated/airborne_15min.manifest.json'))['output']['content_sha256'])"
```

For the 929 snapshots collected up to 20 December it is
`9522e304b608cc830e9c976e7375845465a46398457a9d266d2f2046d2b8db7c`. If more snapshots were
added since then, the hash changes. Ignore `output.sha256` for this check: it is the hash of the
Parquet file's bytes, and Spark does not write those identically on every run.

## 3. The input file

One row per 15-minute bucket, on a complete grid: 903 rows from 2026-12-10 14:45 UTC to
2026-12-20 00:15 UTC, 319 of them with data.

| Column | Type | Meaning |
|---|---|---|
| `bucket_start` | timestamp (UTC) | Start of the bucket, aligned to :00, :15, :30 and :45 |
| `airborne` | double, nullable | Mean number of airborne aircraft over the snapshots in the bucket. Null means no snapshot was taken (a collection gap), not zero traffic |
| `n_snapshots` | int | Snapshots in the bucket: 1 on 10–13 December (polled every 15 min), about 6 from 14 December (every 2.5 min), 0 in a gap |

"Airborne" means `on_ground = false` and a position at most 60 s old at snapshot time, counted
once per aircraft per snapshot.

Read the file with `spark.read.parquet(...)`. Keep time logic in Spark. If you `collect()`
timestamps, PySpark turns them into naive datetimes in your machine's local time zone; cast
them to `long` (epoch seconds) first if you need them in Python.

## 4. What `train.py` should do

1. **Features.** Use a `Window` ordered by `bucket_start`. Every bucket is a row, gaps
   included, so `F.lag(col, k)` is exactly k × 15 minutes earlier.
   - current value, `lag` 1 to 4 (one hour of history);
   - differences: current minus lag 1, current minus lag 2;
   - time of day in Paris as `sin` and `cos` of `hour + minute / 60`. Convert with
     `from_utc_timestamp(bucket_start, "Europe/Paris")`, which handles the DST change;
   - target: `F.lead("airborne", 2)`, 30 minutes ahead.

   Drop every row with a null feature or target. Never fill a gap: a filled value would make
   lags read the wrong time. This leaves about 231 rows.

   Leave out day of week and "same time yesterday" for now. There is no complete week yet, and
   every Sunday bucket is at night, so the model would learn the hour, not the day.

2. **Split by time.** First 80% of the rows for training, the rest for testing. The target of
   the last training row is 30 minutes after it, so start the test set at least 2 buckets
   after the last training bucket. Expect about 46 test rows.

   Do not use `randomSplit`, `CrossValidator` or `TrainValidationSplit`. They shuffle rows,
   which puts future rows in the training set. If you tune anything, hold out the end of the
   training period as a validation set.

3. **Baseline.** Persistence: the forecast is the current value. Over all 280 pairs in the
   series it scores MAE 36.9 and RMSE 50.7 aircraft (the mean level is about 463). Compute it
   again on your test rows, so the models and the baseline are scored on the same rows.

4. **Models.** Build an MLlib `Pipeline`: `VectorAssembler`, then `StandardScaler`, then one
   of:
   - `LinearRegression` (with a small `regParam`);
   - `RandomForestRegressor(seed=42)`;
   - `GBTRegressor(seed=42)` (optional).

   Consider predicting the change (`target − current`) and adding it back to the current
   value. That way the model only has to learn what persistence gets wrong.

5. **Evaluate** with `RegressionEvaluator`: MAE, RMSE and R². Select on MAE: the simplest model
   that beats persistence wins. With about 230 rows, linear regression on lags and time of day
   is the likely winner; random forests overfit at this size.

6. **Log to MLflow.** Add `mlflow` to the `ml` dependency group, pinned to an exact version.
   Run the server locally (port 5000 is taken by AirPlay on macOS):

   ```bash
   uv run mlflow server --backend-store-uri sqlite:///mlflow.db \
     --artifacts-destination ./mlartifacts --port 5001
   ```

   Log one run per candidate, with:
   - parameters and metrics, including the persistence MAE on the same test rows;
   - the manifest's `content_sha256` and `inputs_sha256` as tags, and the manifest file as an
     artifact;
   - the git commit and the split boundaries (first and last bucket of each set);
   - the fitted `PipelineModel` (`mlflow.spark.log_model`).

   Register the selected model as `airborne-forecaster` with the alias `candidate`.

7. **Container rules** (plan section 7.1). Take every path and URI from an environment variable
   with a local default: `DATA_DIR`, `MLFLOW_TRACKING_URI`. Run it as
   `python -m airspace.train`, the way `airspace.curate` runs. Training will later run
   unchanged in a container and as a Kubernetes Job.

## 5. Tests to add (`tests/test_train.py`)

Use the `spark` fixture from `tests/conftest.py` and small synthetic series, as in
`tests/test_curate.py`.

- The target is exactly 2 buckets ahead, and lags only read earlier buckets.
- A row whose lag or target falls in a gap is dropped.
- No test bucket comes before the target time of the last training row.
- The Paris time-of-day feature is right on both sides of the DST change (29 March 2026).
- A saved and reloaded `PipelineModel` gives the same predictions.

## 6. What to say about the results

The data covers 73 hours of unbroken collection out of 225, with no complete week. The test
set is about 46 rows from one or two days. This first run shows that the pipeline works, but
it is not enough to choose a model with confidence. Say so when reporting metrics. Final model
selection waits until at least 7 days have been collected without long gaps.
