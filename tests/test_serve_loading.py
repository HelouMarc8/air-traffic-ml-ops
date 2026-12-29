"""How the forecast service loads its model and decides that data is stale.

MLflow is replaced by fakes and the curated series stays in memory, so nothing
here needs a server, a network or Parquet writes.
"""

import time
from types import SimpleNamespace

import pytest

for module in ("pyspark", "mlflow", "fastapi", "httpx2"):
    pytest.importorskip(module)

from fastapi.testclient import TestClient  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from airspace import serve, train  # noqa: E402

T0 = 1_797_000_300  # 2026-12-11T14:45:00Z
STEP = 900
LATEST = T0 + 7 * STEP
SETTINGS = (
    "MLFLOW_TRACKING_URI",
    "MODEL_NAME",
    "MODEL_ALIAS",
    "FORECAST_STALE_MINUTES",
    "MODEL_RETRY_SECONDS",
)


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    """Ignore settings of the machine running the tests, and undo the one serve.py sets."""
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def registry(monkeypatch):
    """A fake MLflow registry holding version 7. Records what the service asks for."""
    calls = {}

    def get_model_version_by_alias(name, alias):
        calls["lookup"] = (name, alias)
        return SimpleNamespace(version=7, run_id="run1")

    def load_model(uri):
        calls["model_uri"] = uri
        return "the model"

    client = SimpleNamespace(get_model_version_by_alias=get_model_version_by_alias)
    monkeypatch.setattr(
        serve.mlflow, "set_tracking_uri", lambda uri: calls.update(tracking_uri=uri)
    )
    monkeypatch.setattr(serve.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(serve.mlflow.spark, "load_model", load_model)
    return calls


def test_loads_the_version_behind_the_alias(registry):
    loaded = serve.load_registered_model()

    assert registry == {
        "tracking_uri": "http://127.0.0.1:5001",
        "lookup": (train.MODEL_NAME, train.ALIAS),
        "model_uri": f"models:/{train.MODEL_NAME}/7",
    }
    assert loaded.model == "the model"
    assert loaded.info() == {"name": train.MODEL_NAME, "version": "7", "run_id": "run1"}


def test_registry_settings_come_from_the_environment(registry, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test:5001")
    monkeypatch.setenv("MODEL_NAME", "other-model")
    monkeypatch.setenv("MODEL_ALIAS", "champion")

    serve.load_registered_model()

    assert registry == {
        "tracking_uri": "http://mlflow.test:5001",
        "lookup": ("other-model", "champion"),
        "model_uri": "models:/other-model/7",
    }


def fake_model():
    """Always forecasts one aircraft more than now."""

    def transform(rows):
        return rows.withColumn("prediction", F.col("current") + 1)

    return serve.LoadedModel(SimpleNamespace(transform=transform), "test-model", "7", "run1")


def wait_until_ready(client, timeout=10):
    deadline = time.monotonic() + timeout
    while (response := client.get("/health")).status_code != 200:
        assert time.monotonic() < deadline, f"not ready: {response.json()}"
        time.sleep(0.02)
    return response


def test_becomes_ready_after_a_failed_first_load(monkeypatch):
    monkeypatch.setenv("MODEL_RETRY_SECONDS", "0.05")
    attempts = []

    def fails_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("MLflow is not reachable")
        return fake_model()

    # The Spark session is never used before a forecast, so a placeholder is enough.
    app = serve.create_app(load_model=fails_once, spark=object())
    with TestClient(app) as client:
        response = wait_until_ready(client)

    assert len(attempts) == 2
    assert response.json()["status"] == "ok"
    assert response.json()["model"]["version"] == "7"


@pytest.mark.parametrize(
    ("limit", "age_minutes", "stale"),
    [
        (None, 45, False),  # exactly at the default limit is still fresh
        (None, 45.5, True),
        ("20", 20, False),
        ("20", 20.5, True),
    ],
)
def test_stale_limit(spark, tmp_path, monkeypatch, limit, age_minutes, stale):
    if limit is not None:
        monkeypatch.setenv("FORECAST_STALE_MINUTES", limit)
    rows = [(T0 + i * STEP, 200.0 + i, 1) for i in range(8)]
    series = spark.createDataFrame(rows, "t long, airborne double, n_snapshots int").selectExpr(
        "timestamp_seconds(t) AS bucket_start", "airborne", "n_snapshots"
    )
    reader = SimpleNamespace(read=SimpleNamespace(parquet=lambda path: series))
    series_file = tmp_path / serve.SERIES_FILE
    series_file.parent.mkdir(parents=True, exist_ok=True)
    series_file.touch()  # the service checks that the file exists; the reader above fills it

    app = serve.create_app(
        load_model=fake_model,
        spark=reader,
        data_dir=tmp_path,
        now=lambda: LATEST + age_minutes * 60,
    )
    with TestClient(app) as client:
        wait_until_ready(client)
        body = client.get("/forecast").json()

    assert body["based_on_bucket"] == serve.utc_iso(LATEST)
    assert body["data_age_minutes"] == age_minutes
    assert body["stale"] is stale
