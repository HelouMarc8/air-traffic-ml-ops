"""Tests for the forecast service, with a small fitted pipeline instead of the MLflow registry."""

import time

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("mlflow")
pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient  # noqa: E402
from pyspark.ml.regression import LinearRegression  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from airspace import curate, serve, train  # noqa: E402

T0 = 1_797_000_300  # 2026-12-11T14:45:00Z
STEP = 900  # one 15-minute bucket


def make_series(spark, values):
    """A curated series: one row per bucket, null where nothing was collected."""
    rows = [(T0 + i * STEP, v, 0 if v is None else 1) for i, v in enumerate(values)]
    df = spark.createDataFrame(rows, "t long, airborne double, n_snapshots int")
    return df.selectExpr("timestamp_seconds(t) AS bucket_start", "airborne", "n_snapshots")


def counts(n):
    return [200.0 + (i * 37) % 23 for i in range(n)]


@pytest.fixture(scope="module")
def model(spark):
    stages = LinearRegression(featuresCol="scaled", labelCol="delta", predictionCol="pred_delta")
    return train.make_pipeline(stages).fit(train.build_features(make_series(spark, counts(30))))


@pytest.fixture
def data_dir(tmp_path, needs_spark_writes):
    """For tests that write a series; the others use tmp_path, so they also run on Windows."""
    return tmp_path


def write_series(spark, data_dir, values):
    curate.write_single_parquet(make_series(spark, values), data_dir / serve.SERIES_FILE)


def make_client(spark, model, data_dir, **kwargs):
    loader = kwargs.pop("load_model", lambda: serve.LoadedModel(model, "test-model", "7", "run1"))
    app = serve.create_app(load_model=loader, spark=spark, data_dir=data_dir, **kwargs)
    return TestClient(app)


def wait_for(client, condition, timeout=30):
    """Poll /health until condition(response) holds; the model loads in a background thread."""
    deadline = time.monotonic() + timeout
    while True:
        response = client.get("/health")
        if condition(response) or time.monotonic() > deadline:
            return response
        time.sleep(0.05)


def test_health_reports_the_loaded_model(spark, model, tmp_path):
    with make_client(spark, model, tmp_path) as client:
        response = wait_for(client, lambda r: r.status_code == 200)

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": {"name": "test-model", "version": "7", "run_id": "run1"},
    }


def test_not_ready_while_the_model_cannot_be_loaded(spark, model, tmp_path):
    def registry_down():
        raise ConnectionError("MLflow is not reachable")

    with make_client(spark, model, tmp_path, load_model=registry_down, retry_seconds=60) as client:
        health = wait_for(client, lambda r: r.json()["error"] is not None)
        forecast = client.get("/forecast")

    assert health.status_code == 503
    assert health.json() == {
        "status": "loading",
        "error": "ConnectionError: MLflow is not reachable",
    }
    assert forecast.status_code == 503
    assert "model is not loaded" in forecast.json()["detail"]


def test_forecast_uses_the_latest_bucket_even_without_a_target(spark, model, data_dir):
    values = counts(20)
    write_series(spark, data_dir, values)
    latest = T0 + 19 * STEP
    expected = model.transform(
        train.add_features(make_series(spark, values)).where(F.col("t") == latest)
    ).first()["prediction"]

    with make_client(spark, model, data_dir, now=lambda: latest + 10 * 60) as client:
        wait_for(client, lambda r: r.status_code == 200)
        body = client.get("/forecast").json()

    assert body["based_on_bucket"] == serve.utc_iso(latest)
    assert body["forecast_for"] == serve.utc_iso(latest + 30 * 60)
    assert body["horizon_minutes"] == 30
    assert body["current_airborne"] == values[19]
    assert body["forecast_airborne"] == pytest.approx(expected)
    assert body["data_age_minutes"] == 10.0
    assert body["stale"] is False
    assert body["model"]["version"] == "7"


def test_forecast_skips_a_trailing_gap_and_flags_old_data(spark, model, data_dir):
    values = [*counts(18), None, None]  # collection stopped after bucket 17
    write_series(spark, data_dir, values)
    latest = T0 + 17 * STEP

    with make_client(spark, model, data_dir, now=lambda: latest + 60 * 60) as client:
        wait_for(client, lambda r: r.status_code == 200)
        body = client.get("/forecast").json()

    assert body["based_on_bucket"] == serve.utc_iso(latest)
    assert body["data_age_minutes"] == 60.0
    assert body["stale"] is True


def test_forecast_unavailable_without_an_hour_of_history(spark, model, data_dir):
    write_series(spark, data_dir, [*counts(3), None, 210.0])  # no bucket has lags 1 to 4

    with make_client(spark, model, data_dir) as client:
        wait_for(client, lambda r: r.status_code == 200)
        response = client.get("/forecast")

    assert response.status_code == 503
    assert "full hour of history" in response.json()["detail"]


def test_forecast_unavailable_without_a_curated_series(spark, model, tmp_path):
    with make_client(spark, model, tmp_path) as client:
        wait_for(client, lambda r: r.status_code == 200)
        response = client.get("/forecast")

    assert response.status_code == 503
    assert "airspace.curate" in response.json()["detail"]


def metric(client, name):
    """Value of the sample whose name and labels start with ``name``, or None."""
    lines = client.get("/metrics").text.splitlines()
    return next((float(x.rsplit(" ", 1)[1]) for x in lines if x.startswith(name)), None)


def wait_for_metric(client, name, condition=lambda v: v is not None, timeout=30):
    deadline = time.monotonic() + timeout
    while not condition(value := metric(client, name)) and time.monotonic() < deadline:
        time.sleep(0.05)
    return value


def test_metrics_score_the_last_day_against_what_happened(spark, model, data_dir):
    values = counts(130)  # more than a day, so the first buckets must be left out
    write_series(spark, data_dir, values)
    last_known = 127  # the newest bucket whose count 30 minutes later is known
    scored = range(last_known - 95, last_known + 1)  # 96 buckets of 15 minutes
    predictions = {
        (row["t"] - T0) // STEP: row["prediction"]
        for row in model.transform(train.build_features(make_series(spark, values))).collect()
    }
    errors = [predictions[i] - values[i + 2] for i in scored]
    no_change = [abs(values[i] - values[i + 2]) for i in scored]

    with make_client(spark, model, data_dir) as client:
        label = '{version="7"}'
        count = wait_for_metric(client, "airspace_scored_forecasts_24h" + label)
        mae = metric(client, "airspace_model_mae_24h" + label)
        bias = metric(client, "airspace_model_bias_24h" + label)
        persistence = metric(client, "airspace_persistence_mae_24h" + label)
        data_time = metric(client, "airspace_data_timestamp_seconds" + label)
        loaded = metric(client, "airspace_model_loaded")

    assert count == 96
    assert mae == pytest.approx(sum(abs(e) for e in errors) / 96)
    assert bias == pytest.approx(sum(errors) / 96)
    assert persistence == pytest.approx(sum(no_change) / 96)
    assert data_time == T0 + 129 * STEP
    assert loaded == 1


def test_metrics_follow_a_new_curated_file(spark, model, data_dir):
    write_series(spark, data_dir, counts(20))
    name = 'airspace_data_timestamp_seconds{version="7"}'
    with make_client(spark, model, data_dir, metrics_seconds=0.1) as client:
        before = wait_for_metric(client, name)
        write_series(spark, data_dir, counts(25))
        after = wait_for_metric(client, name, lambda v: v != before)

    assert before == T0 + 19 * STEP
    assert after == T0 + 24 * STEP


def test_metrics_without_a_model_give_no_scores_and_count_requests(spark, model, data_dir):
    def registry_down():
        raise ConnectionError("MLflow is not reachable")

    with make_client(spark, model, data_dir, load_model=registry_down, retry_seconds=60) as client:
        client.get("/forecast")
        client.get("/some/unknown/path")
        loaded = metric(client, "airspace_model_loaded")
        mae = metric(client, "airspace_model_mae_24h{")
        unavailable = metric(client, 'airspace_http_requests_total{path="/forecast",status="503"}')
        other = metric(client, 'airspace_http_requests_total{path="other",status="404"}')

    assert loaded == 0
    assert mae is None  # not 0, which would look like a perfect model
    assert unavailable == 1
    assert other == 1
