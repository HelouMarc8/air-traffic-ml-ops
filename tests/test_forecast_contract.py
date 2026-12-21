"""What the forecast pipeline must do with good, incomplete and bad input.

Every test uses the real build_features and make_pipeline on 20 made-up counts, so nothing here
needs the collected data, a download or an MLflow server.
"""

import math
import os
import sys

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("mlflow")

from py4j.protocol import Py4JJavaError  # noqa: E402
from pyspark.errors import IllegalArgumentException  # noqa: E402
from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.ml.regression import LinearRegression  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from airspace import train  # noqa: E402

T0 = 1_797_000_300  # 2026-12-11T14:45:00Z

# Spark writes files through Hadoop, which needs winutils.exe on Windows. CI runs on Linux.
needs_spark_writes = pytest.mark.skipif(
    sys.platform == "win32" and not os.environ.get("HADOOP_HOME"),
    reason="Spark cannot write files on Windows without HADOOP_HOME; runs on Linux and in CI",
)


def make_series(spark, values):
    """One count per 15-minute bucket, in the format build_features reads."""
    rows = [(T0 + i * 900, value) for i, value in enumerate(values)]
    df = spark.createDataFrame(rows, "t long, airborne double")
    return df.selectExpr("timestamp_seconds(t) AS bucket_start", "airborne")


@pytest.fixture(scope="module")
def sample_features(spark):
    """14 usable rows: 20 counts, less 4 without full history and 2 without a target."""
    counts = [200.0 + (i * 37) % 23 for i in range(20)]
    return train.build_features(make_series(spark, counts)).cache()


@pytest.fixture(scope="module")
def fitted_pipeline(sample_features):
    model = LinearRegression(
        regParam=0.1, featuresCol="scaled", labelCol="delta", predictionCol="pred_delta"
    )
    return train.make_pipeline(model).fit(sample_features)


def predictions_by_time(model, features):
    return {row["t"]: row["prediction"] for row in model.transform(features).collect()}


def test_missing_feature_is_rejected_by_name(fitted_pipeline, sample_features):
    with pytest.raises(IllegalArgumentException, match="lag_1"):
        fitted_pipeline.transform(sample_features.drop("lag_1"))


def test_gap_removes_every_row_that_would_use_it(spark):
    counts = [float(i) for i in range(12)]
    counts[6] = None
    rows = train.build_features(make_series(spark, counts)).collect()
    # Rows 0-3 lack history, 4 has its target in the gap, 6-10 read the gap, 10-11 lack a target.
    assert [row["current"] for row in rows] == [5.0]


def test_null_feature_is_rejected_not_guessed(fitted_pipeline, sample_features):
    with_null = sample_features.withColumn("lag_1", F.lit(None).cast("double"))
    with pytest.raises(Py4JJavaError, match="Encountered null while assembling a row"):
        fitted_pipeline.transform(with_null).collect()


def test_one_finite_forecast_per_input_row(fitted_pipeline, sample_features):
    rows = fitted_pipeline.transform(sample_features).collect()
    assert len(rows) == sample_features.count() == 14
    for row in rows:
        assert math.isfinite(row["prediction"])
        # The model learns the change; the forecast must be a number of aircraft.
        assert row["prediction"] == pytest.approx(row["current"] + row["pred_delta"])


@needs_spark_writes
def test_saved_pipeline_gives_the_same_forecasts(fitted_pipeline, sample_features, tmp_path):
    path = (tmp_path / "model").as_uri()
    fitted_pipeline.write().overwrite().save(path)
    reloaded = PipelineModel.load(path)

    before = predictions_by_time(fitted_pipeline, sample_features)
    after = predictions_by_time(reloaded, sample_features)
    assert len(before) == 14
    assert after == pytest.approx(before)
