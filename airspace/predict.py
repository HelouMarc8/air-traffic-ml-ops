"""Load the selected model from MLflow and forecast airborne aircraft 30 minutes ahead.

Usage: python -m airspace.predict   (no training here, the model comes from the registry)
"""

import os
from pathlib import Path

import mlflow
import mlflow.spark

from airspace.spark import get_spark
from airspace.train import ALIAS, MODEL_NAME, build_features, evaluate, time_split


def main():
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))

    spark = get_spark("airspace-predict")
    model = mlflow.spark.load_model(f"models:/{MODEL_NAME}@{ALIAS}")

    series = spark.read.parquet(str(data_dir / "curated" / "airborne_15min.parquet"))
    _, valid = time_split(build_features(series))
    predictions = model.transform(valid)

    predictions.select("bucket_start", "current", "prediction", "target").show(5, truncate=False)
    # Same rows as in training, so this must match val_mae of the selected run.
    print(f"Validation MAE of the loaded model: {evaluate(predictions)['val_mae']:.3f}")
    spark.stop()


if __name__ == "__main__":
    main()
