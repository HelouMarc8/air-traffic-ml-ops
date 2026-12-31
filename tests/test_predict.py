"""Tests for POST /predict, and for the log line and metrics of each request."""

import json
import logging
import time

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("mlflow")
pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient  # noqa: E402
from pyspark.ml.regression import LinearRegression  # noqa: E402

from airspace import serve, train  # noqa: E402

T0 = 1_797_000_300  # 2026-12-11T14:45:00Z
COUNTS = [609.0, 581.0, 565.0, 542.0, 556.0]
VALID = {"time": "2026-12-11T15:45:00Z", "airborne": COUNTS}  # the last count is an hour after T0


def make_series(spark, values):
    return serve.series_from_counts(spark, T0 + (len(values) - 1) * 900, values)


@pytest.fixture(scope="module")
def model(spark):
    values = [500.0 + (i * 37) % 23 for i in range(30)]
    stages = LinearRegression(featuresCol="scaled", labelCol="delta", predictionCol="pred_delta")
    return train.make_pipeline(stages).fit(train.build_features(make_series(spark, values)))


def make_client(spark, tmp_path, load_model, **kwargs):
    app = serve.create_app(load_model=load_model, spark=spark, data_dir=tmp_path, retry_seconds=60)
    return TestClient(app, **kwargs)


@pytest.fixture
def client(spark, model, tmp_path):
    loaded = serve.LoadedModel(model, "test-model", "7", "run1")
    with make_client(spark, tmp_path, lambda: loaded) as client:
        deadline = time.monotonic() + 30
        while client.get("/health").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.05)
        yield client


@pytest.fixture
def log_lines(caplog):
    caplog.set_level(logging.INFO, logger="airspace.access")
    return lambda: [json.loads(r.message) for r in caplog.records if r.name == "airspace.access"]


def test_predict_uses_the_counts_that_were_sent(spark, model, client):
    row = model.transform(serve.latest_features(make_series(spark, COUNTS))).first()

    response = client.post("/predict", json=VALID)

    assert response.status_code == 200
    body = response.json()
    assert (row["lag_4"], row["current"]) == (609.0, 556.0)  # oldest first
    assert body["forecast_airborne"] == pytest.approx(row["prediction"])
    assert body["current_airborne"] == 556.0
    assert body["forecast_for"] == "2026-12-11T16:15:00Z"
    assert body["model"]["version"] == "7"


def test_predict_accepts_any_time_zone(client):
    paris = client.post("/predict", json={**VALID, "time": "2026-12-11T16:45:00+01:00"})

    assert paris.json() == client.post("/predict", json=VALID).json()


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"time": VALID["time"]}, "body.airborne: missing"),
        ({"airborne": COUNTS}, "body.time: missing"),
        ({**VALID, "airborne": COUNTS[1:]}, "body.airborne: too_short"),
        ({**VALID, "airborne": [*COUNTS, 1]}, "body.airborne: too_long"),
        ({**VALID, "airborne": [*COUNTS[:4], -1]}, "body.airborne.4: greater_than_equal"),
        ({**VALID, "airborne": [*COUNTS[:4], None]}, "body.airborne.4: float_type"),
        ({**VALID, "time": "2026-12-11T15:45:00"}, "body.time: timezone_aware"),
    ],
)
def test_invalid_input_is_rejected_and_the_log_says_why(client, log_lines, payload, reason):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    line = log_lines()[-1]
    assert line["status"] == 422
    assert line["reason"] == reason
    assert line["request_id"] == response.headers["X-Request-ID"]


def test_log_lines_identify_the_request_without_its_payload(client, log_lines):
    first = client.post("/predict", json=VALID)
    second = client.post("/predict", json={"time": "609.581", "airborne": "609.581"})
    client.get("/health")
    client.get("/metrics")

    lines = log_lines()
    assert [line["request_id"] for line in lines] == [
        first.headers["X-Request-ID"],
        second.headers["X-Request-ID"],
    ]
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]
    assert lines[0]["method"] == "POST"
    assert lines[0]["path"] == "/predict"
    assert lines[0]["duration_ms"] > 0
    assert lines[0]["reason"] is None
    assert "609" not in lines[1]["reason"]


def test_predict_without_a_model_is_a_server_error(spark, tmp_path, log_lines):
    def registry_down():
        raise ConnectionError("MLflow is not reachable")

    with make_client(spark, tmp_path, registry_down) as client:
        response = client.post("/predict", json=VALID)

    assert response.status_code == 503
    assert log_lines()[-1]["reason"] == "The model is not loaded yet; see /health."


def test_a_crash_is_logged_and_counted_as_500(spark, tmp_path, log_lines):
    class BrokenModel:
        def transform(self, _):
            raise RuntimeError("secret detail")

    loaded = serve.LoadedModel(BrokenModel(), "test-model", "7", "run1")
    with make_client(spark, tmp_path, lambda: loaded, raise_server_exceptions=False) as client:
        deadline = time.monotonic() + 30
        while client.get("/health").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.05)
        response = client.post("/predict", json=VALID)
        metrics = client.get("/metrics").text

    assert response.status_code == 500
    assert log_lines()[-1]["status"] == 500
    assert log_lines()[-1]["reason"] == "RuntimeError"
    assert 'airspace_http_requests_total{path="/predict",status="500"} 1.0' in metrics


def test_response_time_is_split_by_status(client):
    client.post("/predict", json=VALID)
    client.post("/predict", json={})
    metrics = client.get("/metrics").text

    for status in ("200", "422"):
        sample = f'airspace_http_request_seconds_count{{path="/predict",status="{status}"}} 1.0'
        assert sample in metrics
