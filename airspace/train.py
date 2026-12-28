"""Train a model that predicts the number of airborne aircraft 30 minutes ahead.

Usage: python -m airspace.train   (start the MLflow server first, see README)
"""

import json
import math
import os
from pathlib import Path

import mlflow
import mlflow.spark
from mlflow.models import infer_signature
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
ALIAS = "candidate"
SEED = 42
TRAIN_FRACTION = 0.8


def add_features(series):
    """Add lag, difference and time-of-day features, and the target 30 minutes ahead.

    Keeps every row, including those with a null feature or target. Training wants only rows
    with both (build_features); forecasting wants the latest row, whose target is in the future.
    """
    w = Window.orderBy("bucket_start")
    paris = F.from_utc_timestamp("bucket_start", "Europe/Paris")
    hour = F.hour(paris) + F.minute(paris) / 60
    return (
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


def build_features(series):
    """Training rows: every feature and the target present."""
    # Gaps are null: never fill them, just drop the rows that touch one.
    return add_features(series).dropna(subset=FEATURES + ["target"]).orderBy("t")


def time_split(df, train_fraction=TRAIN_FRACTION):
    """First 80% of rows to train. Validation starts after the last training target."""
    times = [row["t"] for row in df.select("t").collect()]
    last_train = times[int(len(times) * train_fraction) - 1]
    train = df.filter(F.col("t") <= last_train)
    valid = df.filter(F.col("t") >= last_train + HORIZON * 15 * 60)
    return train, valid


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
        scores[f"val_{metric}"] = evaluator.setMetricName(metric).evaluate(predictions)
    return scores


def period(df):
    """First and last bucket (UTC) and number of rows of a split."""
    row = df.agg(
        F.date_format(F.min("bucket_start"), "yyyy-MM-dd HH:mm").alias("first"),
        F.date_format(F.max("bucket_start"), "yyyy-MM-dd HH:mm").alias("last"),
        F.count("*").alias("rows"),
    ).first()
    return {"first_utc": row["first"], "last_utc": row["last"], "rows": row["rows"]}


def select_best(maes, persistence_mae):
    """Name of the model to register, or None if no model beats persistence.

    maes maps each model name to its val_mae, simplest model first, so a tie
    keeps the simpler one.
    """
    best_name, best_mae = None, persistence_mae
    for name, mae in maes.items():
        if mae < best_mae:
            best_name, best_mae = name, mae
    return best_name


def main():
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    data_file = data_dir / "curated" / "airborne_15min.parquet"
    manifest_file = data_dir / "curated" / "airborne_15min.manifest.json"
    manifest = json.loads(manifest_file.read_text())

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment("airborne-forecast")

    spark = get_spark("airspace-train")
    df = build_features(spark.read.parquet(str(data_file))).cache()
    train, valid = time_split(df)
    print(f"Train rows: {train.count()}, validation rows: {valid.count()}")

    # Baseline: the forecast is the current value.
    baseline = evaluate(valid.withColumn("prediction", F.col("current")))
    print(f"persistence      MAE {baseline['val_mae']:.1f}")

    # What produced the results: saved as provenance.json in every run.
    provenance = {
        "data_sha256": manifest["output"]["content_sha256"],
        "raw_inputs_sha256": manifest["inputs_sha256"],
        "features": FEATURES,
        "target": "airborne aircraft 30 minutes ahead",
        "train": period(train),
        "validation": period(valid),
        "selection": "lowest val_mae, and it must beat persistence",
        "persistence": baseline,
    }
    columns = ["bucket_start", *FEATURES, "target"]
    train_dataset = mlflow.data.from_pandas(
        train.select(columns).toPandas(), name="airborne_train", targets="target"
    )
    valid_dataset = mlflow.data.from_pandas(
        valid.select(columns).toPandas(), name="airborne_validation", targets="target"
    )

    args = {"featuresCol": "scaled", "labelCol": "delta", "predictionCol": "pred_delta"}
    settings = {
        "linear_regression": {"regParam": 0.1},
        "random_forest": {"numTrees": 100, "maxDepth": 4, "seed": SEED},
        "gbt": {"maxIter": 50, "maxDepth": 3, "seed": SEED},
    }
    models = {
        "linear_regression": LinearRegression(**settings["linear_regression"], **args),
        "random_forest": RandomForestRegressor(**settings["random_forest"], **args),
        "gbt": GBTRegressor(**settings["gbt"], **args),
    }

    maes, model_uris = {}, {}
    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"model_type": name, **settings[name]})
            mlflow.log_params({"horizon_minutes": 30, "train_fraction": TRAIN_FRACTION})
            # MLflow logs the git commit itself (mlflow.source.git.commit).
            mlflow.set_tag("data_sha256", manifest["output"]["content_sha256"])
            mlflow.log_input(train_dataset, context="training")
            mlflow.log_input(valid_dataset, context="validation")

            fitted = make_pipeline(model).fit(train)
            predictions = fitted.transform(valid)
            scores = evaluate(predictions)
            mlflow.log_metrics({**scores, "persistence_mae": baseline["val_mae"]})
            mlflow.log_dict(provenance, "provenance.json")
            mlflow.log_artifact(str(manifest_file))

            # The whole fitted pipeline is saved: scaling, model and adding the change back.
            signature = infer_signature(
                train.select(FEATURES).toPandas(), predictions.select("prediction").toPandas()
            )
            info = mlflow.spark.log_model(fitted, artifact_path="model", signature=signature)
            print(f"{name:<16} MAE {scores['val_mae']:.1f}  run {run.info.run_id}")
            maes[name], model_uris[name] = scores["val_mae"], info.model_uri

    best_name = select_best(maes, baseline["val_mae"])
    if best_name is None:
        print("No model beats persistence, nothing registered.")
    else:
        version = mlflow.register_model(model_uris[best_name], MODEL_NAME)
        mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
        print(f"Best model: {best_name}, registered as {MODEL_NAME} v{version.version} @{ALIAS}")

    spark.stop()


if __name__ == "__main__":
    main()
