"""Train 30-minute forecasts of airborne aircraft and log them to MLflow.

Steps, each a function that is tested on its own:

1. ``build_features``: lags, differences and Paris time of day for every bucket of the curated
   series, with the value 2 buckets (30 minutes) ahead as the target. Rows with a null feature or
   target are dropped, so a gap is never filled or skipped over.
2. ``time_split``: the first 80% of rows for training, the rest for testing. The test set starts
   no earlier than the target time of the last training row, so no training target lies in it.
3. ``fit_and_evaluate``: each candidate is an MLlib ``Pipeline`` that predicts the change from the
   current value and adds it back. Every candidate and the persistence baseline are scored on the
   same test rows.
4. ``select``: the simplest candidate with the lowest MAE, if it beats persistence.
5. ``log_to_mlflow``: one run per candidate; the selected model is registered as
   ``airborne-forecaster`` with the alias ``champion``.

Run ``python -m airspace.train --help`` for the command line. Paths and the tracking URI come
from ``DATA_DIR`` and ``MLFLOW_TRACKING_URI``, so the same command runs in a container.
"""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import SQLTransformer, StandardScaler, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from airspace.spark import get_spark

GRID_SECONDS = 15 * 60
HORIZON = 2  # buckets ahead: 30 minutes
N_LAGS = 4  # one hour of history
TRAIN_FRACTION = 0.8
LOCAL_TZ = "Europe/Paris"
SEED = 42
MODEL_NAME = "airborne-forecaster"
MODEL_ALIAS = "champion"
EXPERIMENT = "airborne-forecast"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"

FEATURES = [
    "current",
    *(f"lag_{k}" for k in range(1, N_LAGS + 1)),
    "diff_1",
    "diff_2",
    "tod_sin",
    "tod_cos",
]
METRICS = ("mae", "rmse", "r2")


def build_features(series: DataFrame, horizon: int = HORIZON) -> DataFrame:
    """Feature rows from the curated series (``bucket_start``, ``airborne``, ``n_snapshots``).

    The series must be on a complete grid, gaps included as null rows: ``lag(k)`` is then exactly
    ``k`` buckets earlier. Columns: ``bucket_start``, ``t`` (epoch seconds), the ``FEATURES``,
    ``target`` (``airborne`` ``horizon`` buckets ahead) and ``delta`` (``target - current``).
    """
    # One partition, in time order: the series is small (one row per 15 minutes).
    w = Window.orderBy("bucket_start")
    local = F.from_utc_timestamp("bucket_start", LOCAL_TZ)
    hour = F.hour(local) + F.minute(local) / 60.0
    angle = 2 * 3.141592653589793 * hour / 24.0

    df = series.select(
        "bucket_start",
        F.col("bucket_start").cast("long").alias("t"),
        F.col("airborne").alias("current"),
        *(F.lag("airborne", k).over(w).alias(f"lag_{k}") for k in range(1, N_LAGS + 1)),
        F.lead("airborne", horizon).over(w).alias("target"),
    )
    return (
        df.withColumn("diff_1", F.col("current") - F.col("lag_1"))
        .withColumn("diff_2", F.col("current") - F.col("lag_2"))
        .withColumn("tod_sin", F.sin(angle))
        .withColumn("tod_cos", F.cos(angle))
        .withColumn("delta", F.col("target") - F.col("current"))
        .dropna(subset=[*FEATURES, "target"])
        .select("bucket_start", "t", *FEATURES, "target", "delta")
        .orderBy("t")
    )


@dataclass
class Split:
    train: DataFrame
    test: DataFrame
    bounds: dict = field(default_factory=dict)


def time_split(
    features: DataFrame, train_fraction: float = TRAIN_FRACTION, horizon: int = HORIZON
) -> Split:
    """First ``train_fraction`` of the rows for training, later rows for testing.

    Test rows start at the target time of the last training row or later (``horizon`` buckets
    after it), so no bucket whose value is a training target is ever predicted in the test set.
    """
    times = sorted(r["t"] for r in features.select("t").collect())
    n_train = int(len(times) * train_fraction)
    if n_train == 0 or n_train == len(times):
        raise ValueError(f"Cannot split {len(times)} rows with train_fraction={train_fraction}")
    last_train = times[n_train - 1]
    test_start = last_train + horizon * GRID_SECONDS
    test_times = [t for t in times if t >= test_start]
    if not test_times:
        raise ValueError("No test rows left after the gap that follows the training set")

    bounds = {
        "train_first": utc_iso(times[0]),
        "train_last": utc_iso(last_train),
        "test_first": utc_iso(test_times[0]),
        "test_last": utc_iso(test_times[-1]),
        "train_rows": n_train,
        "test_rows": len(test_times),
    }
    return Split(
        train=features.where(F.col("t") <= last_train),
        test=features.where(F.col("t") >= test_start),
        bounds=bounds,
    )


def candidates() -> dict[str, object]:
    """Regressors to compare, simplest first: ``select`` breaks ties in this order."""
    common = {"featuresCol": "scaled", "labelCol": "delta", "predictionCol": "pred_delta"}
    return {
        "linear_regression": LinearRegression(regParam=0.1, elasticNetParam=0.0, **common),
        "random_forest": RandomForestRegressor(
            numTrees=100, maxDepth=4, minInstancesPerNode=5, seed=SEED, **common
        ),
        "gbt": GBTRegressor(maxIter=50, maxDepth=3, stepSize=0.05, seed=SEED, **common),
    }


def make_pipeline(regressor) -> Pipeline:
    """Assemble and scale the features, predict the change, then add back the current value.

    The last stage puts the forecast itself in ``prediction``, so a saved ``PipelineModel`` is a
    complete forecaster: it needs only the feature columns.
    """
    return Pipeline(
        stages=[
            VectorAssembler(inputCols=FEATURES, outputCol="features"),
            StandardScaler(inputCol="features", outputCol="scaled", withMean=True, withStd=True),
            regressor,
            SQLTransformer(statement="SELECT *, current + pred_delta AS prediction FROM __THIS__"),
        ]
    )


def evaluate(predictions: DataFrame) -> dict[str, float]:
    """MAE, RMSE and R² of ``prediction`` against ``target``."""
    return {
        name: RegressionEvaluator(
            labelCol="target", predictionCol="prediction", metricName=name
        ).evaluate(predictions)
        for name in METRICS
    }


def persistence(test: DataFrame) -> dict[str, float]:
    """The baseline: the forecast is the current value."""
    return evaluate(test.withColumn("prediction", F.col("current")))


@dataclass
class Result:
    name: str
    model: PipelineModel
    params: dict
    metrics: dict


def fit_and_evaluate(split: Split, regressors: dict | None = None) -> list[Result]:
    results = []
    for name, regressor in (regressors or candidates()).items():
        model = make_pipeline(regressor).fit(split.train)
        params = {p.name: v for p, v in regressor.extractParamMap().items()}
        results.append(Result(name, model, params, evaluate(model.transform(split.test))))
    return results


def select(results: list[Result], baseline_mae: float) -> Result | None:
    """The candidate with the lowest test MAE, if it beats persistence; ``None`` otherwise.

    ``results`` are in order of simplicity, and ``min`` keeps the first of equal values.
    """
    best = min(results, key=lambda r: r.metrics["mae"])
    return best if best.metrics["mae"] < baseline_mae else None


def git_commit() -> str:
    """The commit being trained: ``$GIT_COMMIT`` (set in an image), else ``git rev-parse``."""
    if commit := os.environ.get("GIT_COMMIT"):
        return commit
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 # git from PATH, fixed arguments
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def log_to_mlflow(
    results: list[Result],
    baseline: dict[str, float],
    split: Split,
    manifest: dict,
    manifest_file: Path,
    selected: Result | None,
) -> str | None:
    """One MLflow run per candidate; register ``selected``. Returns its version, if any."""
    import mlflow
    import mlflow.spark
    from mlflow import MlflowClient

    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", EXPERIMENT))
    tags = {
        "git_commit": git_commit(),
        "data_content_sha256": manifest["output"]["content_sha256"],
        "data_inputs_sha256": manifest["inputs_sha256"],
    }
    version = None
    for result in results:
        with mlflow.start_run(run_name=result.name) as run:
            mlflow.set_tags({**tags, "candidate": result.name})
            mlflow.set_tag("selected", str(result is selected).lower())
            mlflow.log_params(
                {
                    "model": result.name,
                    "horizon_minutes": HORIZON * GRID_SECONDS // 60,
                    "features": ",".join(FEATURES),
                    "label": "delta (target - current)",
                    **{f"split_{k}": v for k, v in split.bounds.items()},
                    **{f"model_{k}": v for k, v in result.params.items()},
                }
            )
            mlflow.log_metrics({f"test_{k}": v for k, v in result.metrics.items()})
            mlflow.log_metrics({f"persistence_{k}": v for k, v in baseline.items()})
            mlflow.log_metric("mae_gain_vs_persistence", baseline["mae"] - result.metrics["mae"])
            mlflow.log_artifact(str(manifest_file), artifact_path="data")
            mlflow.spark.log_model(
                result.model,
                artifact_path="model",
                registered_model_name=MODEL_NAME if result is selected else None,
            )
            if result is selected:
                client = MlflowClient()
                (latest,) = client.search_model_versions(
                    f"name='{MODEL_NAME}' and run_id='{run.info.run_id}'"
                )
                version = latest.version
                client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)
    return version


def utc_iso(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds, UTC).isoformat().replace("+00:00", "Z")


def report(results: list[Result], baseline: dict, split: Split, selected: Result | None) -> str:
    b = split.bounds
    lines = [
        f"Train {b['train_rows']} rows ({b['train_first']} to {b['train_last']}),"
        f" test {b['test_rows']} rows ({b['test_first']} to {b['test_last']}).",
        f"{'model':<20}{'MAE':>8}{'RMSE':>8}{'R2':>8}",
        f"{'persistence':<20}{baseline['mae']:>8.1f}{baseline['rmse']:>8.1f}{baseline['r2']:>8.3f}",
    ]
    for r in results:
        m = r.metrics
        lines.append(f"{r.name:<20}{m['mae']:>8.1f}{m['rmse']:>8.1f}{m['r2']:>8.3f}")
    lines.append(
        f"Selected: {selected.name}." if selected else "No candidate beats persistence on MAE."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data",
        type=Path,
        default=data_dir / "curated" / "airborne_15min.parquet",
        help="Curated series (default: $DATA_DIR/curated/airborne_15min.parquet).",
    )
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Train and report without logging to MLflow."
    )
    args = parser.parse_args(argv)
    manifest_file = args.data.with_suffix(".manifest.json")
    if not args.data.exists() or not manifest_file.exists():
        raise SystemExit(
            f"Missing {args.data} or its manifest: run `python -m airspace.curate` first."
        )
    manifest = json.loads(manifest_file.read_text())

    spark = get_spark("airspace-train")
    try:
        features = build_features(spark.read.parquet(str(args.data))).cache()
        split = time_split(features)
        baseline = persistence(split.test)
        results = fit_and_evaluate(split)
        selected = select(results, baseline["mae"])
        print(report(results, baseline, split, selected))
        if not args.no_mlflow:
            import mlflow

            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
            version = log_to_mlflow(results, baseline, split, manifest, manifest_file, selected)
            if version:
                print(f"Registered {MODEL_NAME} version {version} as @{MODEL_ALIAS}.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
