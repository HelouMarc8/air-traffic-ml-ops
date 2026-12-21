"""Train a model that predicts the number of airborne aircraft 30 minutes ahead.

Usage: python -m airspace.train   (start the MLflow server first, see README)
"""

import json
import math
import os
import subprocess
from pathlib import Path

import mlflow
import mlflow.spark
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import SQLTransformer, StandardScaler, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import Window
from pyspark.sql import functions as F

from airspace.spark import get_spark

HORIZON = 2  # 2 buckets of 15 minutes = 30 minutes
FEATURES = ["current", "lag_1", "lag_2", "lag_3", "lag_4", "diff_1", "diff_2", "tod_sin", "tod_cos"]
MODEL_NAME = "airborne-forecaster"


def build_features(series):
    """Add lag, difference and time-of-day features, and the target 30 minutes ahead."""
    w = Window.orderBy("bucket_start")
    paris = F.from_utc_timestamp("bucket_start", "Europe/Paris")
    hour = F.hour(paris) + F.minute(paris) / 60
    df = (
        series.withColumn("t", F.col("bucket_start").cast("long"))
        .withColumn("current", F.col("airborne"))
        .withColumn("lag_1", F.lag("airborne", 1).over(w))
        .withColumn("lag_2", F.lag("airborne", 2).over(w))
        .withColumn("lag_3", F.lag("airborne", 3).over(w))
        .withColumn("lag_4", F.lag("airborne", 4).over(w))
        .withColumn("diff_1", F.col("current") - F.col("lag_1"))
        .withColumn("diff_2", F.col("current") - F.col("lag_2"))
        .withColumn("tod_sin", F.sin(2 * math.pi * hour / 24))
        .withColumn("tod_cos", F.cos(2 * math.pi * hour / 24))
        .withColumn("target", F.lead("airborne", HORIZON).over(w))
        .withColumn("delta", F.col("target") - F.col("current"))
    )
    # Gaps are null: never fill them, just drop the rows that touch one.
    return df.dropna(subset=FEATURES + ["target"]).orderBy("t")


def time_split(df, train_fraction=0.8):
    """First 80% of rows to train. The test set starts after the last training target."""
    times = [row["t"] for row in df.select("t").collect()]
    last_train = times[int(len(times) * train_fraction) - 1]
    train = df.filter(F.col("t") <= last_train)
    test = df.filter(F.col("t") >= last_train + HORIZON * 15 * 60)
    return train, test


def make_pipeline(model):
    """The model learns the change (delta); the last step adds it back to the current value."""
    return Pipeline(
        stages=[
            VectorAssembler(inputCols=FEATURES, outputCol="features"),
            StandardScaler(inputCol="features", outputCol="scaled", withMean=True),
            model,
            SQLTransformer(statement="SELECT *, current + pred_delta AS prediction FROM __THIS__"),
        ]
    )


def evaluate(predictions):
    scores = {}
    for metric in ["mae", "rmse", "r2"]:
        evaluator = RegressionEvaluator(labelCol="target", predictionCol="prediction")
        scores[metric] = evaluator.setMetricName(metric).evaluate(predictions)
    return scores


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)  # noqa: S603, S607
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main():
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    data_file = data_dir / "curated" / "airborne_15min.parquet"
    manifest_file = data_dir / "curated" / "airborne_15min.manifest.json"
    manifest = json.loads(manifest_file.read_text())

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment("airborne-forecast")

    spark = get_spark("airspace-train")
    df = build_features(spark.read.parquet(str(data_file))).cache()
    train, test = time_split(df)
    print(f"Train rows: {train.count()}, test rows: {test.count()}")

    # Baseline: the forecast is the current value.
    baseline = evaluate(test.withColumn("prediction", F.col("current")))
    print(f"persistence      MAE {baseline['mae']:.1f}")

    args = {"featuresCol": "scaled", "labelCol": "delta", "predictionCol": "pred_delta"}
    models = {
        "linear_regression": LinearRegression(regParam=0.1, **args),
        "random_forest": RandomForestRegressor(numTrees=100, maxDepth=4, seed=42, **args),
        "gbt": GBTRegressor(maxIter=50, maxDepth=3, seed=42, **args),
    }

    best_name, best_mae, best_run = None, baseline["mae"], None
    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            fitted = make_pipeline(model).fit(train)
            scores = evaluate(fitted.transform(test))
            print(f"{name:<16} MAE {scores['mae']:.1f}")

            mlflow.set_tag("git_commit", os.environ.get("GIT_COMMIT") or git_commit())
            mlflow.set_tag("data_content_sha256", manifest["output"]["content_sha256"])
            mlflow.set_tag("data_inputs_sha256", manifest["inputs_sha256"])
            mlflow.log_param("model", name)
            mlflow.log_param("train_first", train.agg(F.min("bucket_start")).first()[0])
            mlflow.log_param("train_last", train.agg(F.max("bucket_start")).first()[0])
            mlflow.log_param("test_first", test.agg(F.min("bucket_start")).first()[0])
            mlflow.log_param("test_last", test.agg(F.max("bucket_start")).first()[0])
            mlflow.log_metrics({f"test_{k}": v for k, v in scores.items()})
            mlflow.log_metric("persistence_mae", baseline["mae"])
            mlflow.log_artifact(str(manifest_file))
            mlflow.spark.log_model(fitted, artifact_path="model")

            # Models are listed simplest first, so a tie keeps the simpler one.
            if scores["mae"] < best_mae:
                best_name, best_mae, best_run = name, scores["mae"], run.info.run_id

    if best_run is None:
        print("No model beats persistence, nothing registered.")
    else:
        version = mlflow.register_model(f"runs:/{best_run}/model", MODEL_NAME)
        mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version.version)
        print(f"Best model: {best_name}, registered as {MODEL_NAME}@champion")

    spark.stop()


if __name__ == "__main__":
    main()
