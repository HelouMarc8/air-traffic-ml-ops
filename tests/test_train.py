"""Tests for airspace.train, on small synthetic curated series."""

import json
import math
from datetime import UTC, datetime

import pytest

pytest.importorskip("pyspark")

from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.ml.regression import LinearRegression  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from airspace import train  # noqa: E402

STEP = train.GRID_SECONDS
T0 = 1_797_000_300  # 2026-12-11T14:45:00Z, a multiple of 15 minutes


def make_series(spark, values, start=T0):
    """A curated series on a complete 15-minute grid; ``None`` is a collection gap."""
    rows = [
        (start + i * STEP, None if v is None else float(v), 0 if v is None else 1)
        for i, v in enumerate(values)
    ]
    return spark.createDataFrame(rows, "t long, airborne double, n_snapshots int").select(
        F.timestamp_seconds("t").alias("bucket_start"), "airborne", "n_snapshots"
    )


def by_index(features, start=T0):
    return {(r["t"] - start) // STEP: r for r in features.collect()}


def wavy(n, start=T0):
    """A smooth daily-looking signal, so models have something to learn."""
    return [
        400 + 150 * math.sin(2 * math.pi * ((start + i * STEP) % 86400) / 86400) + (i % 3)
        for i in range(n)
    ]


def test_target_is_two_buckets_ahead_and_lags_read_earlier_buckets(spark):
    values = [10 * i + 1 for i in range(12)]
    rows = by_index(train.build_features(make_series(spark, values)))

    assert sorted(rows) == list(range(train.N_LAGS, len(values) - train.HORIZON))
    for i, r in rows.items():
        assert r["current"] == values[i]
        assert r["target"] == values[i + 2]
        assert r["delta"] == values[i + 2] - values[i]
        for k in range(1, train.N_LAGS + 1):
            assert r[f"lag_{k}"] == values[i - k]
        assert r["diff_1"] == values[i] - values[i - 1]
        assert r["diff_2"] == values[i] - values[i - 2]


def test_rows_whose_lag_current_or_target_fall_in_a_gap_are_dropped(spark):
    values = [100 + i for i in range(16)]
    values[8] = None
    rows = by_index(train.build_features(make_series(spark, values)))

    # Gap at 8: index 6 needs it as target, 8 as current, 9..12 as a lag.
    assert sorted(rows) == [4, 5, 7, 13]
    assert all(r[c] is not None for r in rows.values() for c in [*train.FEATURES, "target"])


def test_no_test_bucket_comes_before_the_last_training_target(spark):
    features = train.build_features(make_series(spark, wavy(60)))
    split = train.time_split(features)

    train_t = [r["t"] for r in split.train.collect()]
    test_t = [r["t"] for r in split.test.collect()]
    last_target = max(train_t) + train.HORIZON * STEP
    assert min(test_t) >= last_target
    assert len(train_t) == int(features.count() * train.TRAIN_FRACTION)
    # The rows between the sets are left out, not moved into either.
    assert len(train_t) + len(test_t) == features.count() - (train.HORIZON - 1)
    assert split.bounds["test_first"] == train.utc_iso(min(test_t))
    assert split.bounds["train_last"] == train.utc_iso(max(train_t))


def test_split_refuses_a_set_too_small_to_split(spark):
    features = train.build_features(make_series(spark, wavy(8)))
    with pytest.raises(ValueError):
        train.time_split(features)


@pytest.mark.parametrize(
    ("utc", "paris_hour"),
    [
        ("2026-03-29T00:45:00", 1.75),  # 01:45 CET, before the change
        ("2026-03-29T01:00:00", 3.0),  # 03:00 CEST: clocks jumped from 02:00
        ("2026-03-29T12:30:00", 14.5),
        ("2026-12-11T14:45:00", 15.75),  # winter: UTC+1
    ],
)
def test_paris_time_of_day_across_the_dst_change(spark, utc, paris_hour):
    t = int(datetime.fromisoformat(utc).replace(tzinfo=UTC).timestamp())
    start = t - train.N_LAGS * STEP
    rows = by_index(train.build_features(make_series(spark, range(10), start)), start)
    r = rows[train.N_LAGS]
    angle = 2 * math.pi * paris_hour / 24
    assert r["tod_sin"] == pytest.approx(math.sin(angle))
    assert r["tod_cos"] == pytest.approx(math.cos(angle))


def test_saved_and_reloaded_pipeline_gives_the_same_predictions(spark, tmp_path):
    split = train.time_split(train.build_features(make_series(spark, wavy(80))))
    regressor = train.candidates()["linear_regression"]
    model = train.make_pipeline(regressor).fit(split.train)
    model.write().overwrite().save(str(tmp_path / "model"))
    reloaded = PipelineModel.load(str(tmp_path / "model"))

    def predictions(m):
        return [(r["t"], r["prediction"]) for r in m.transform(split.test).orderBy("t").collect()]

    assert predictions(reloaded) == predictions(model)


def test_prediction_is_current_plus_predicted_change(spark):
    split = train.time_split(train.build_features(make_series(spark, wavy(60))))
    model = train.make_pipeline(train.candidates()["linear_regression"]).fit(split.train)
    for r in model.transform(split.test).collect():
        assert r["prediction"] == pytest.approx(r["current"] + r["pred_delta"])


def test_select_prefers_the_simplest_of_equal_maes_and_needs_to_beat_persistence():
    def result(name, mae):
        return train.Result(name, None, {}, {"mae": mae, "rmse": 0.0, "r2": 0.0})

    results = [result("linear_regression", 5.0), result("random_forest", 5.0)]
    assert train.select(results, baseline_mae=6.0).name == "linear_regression"
    assert train.select(results, baseline_mae=5.0) is None


def test_main_logs_every_candidate_and_registers_the_champion(spark, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    data = tmp_path / "curated" / "airborne_15min.parquet"
    make_series(spark, wavy(120)).coalesce(1).write.parquet(str(data))
    manifest = {"output": {"content_sha256": "c" * 64}, "inputs_sha256": "i" * 64}
    data.with_suffix(".manifest.json").write_text(json.dumps(manifest))

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.chdir(tmp_path)  # local artifacts land in tmp_path/mlruns
    monkeypatch.setattr(train, "get_spark", lambda _name: spark)
    monkeypatch.setattr(spark, "stop", lambda: None)
    # Two cheap candidates keep the test fast; one of them always beats persistence here.
    monkeypatch.setattr(
        train,
        "candidates",
        lambda: {
            "linear_regression": LinearRegression(
                regParam=0.1, featuresCol="scaled", labelCol="delta", predictionCol="pred_delta"
            ),
            "linear_regression_strong": LinearRegression(
                regParam=10.0, featuresCol="scaled", labelCol="delta", predictionCol="pred_delta"
            ),
        },
    )

    train.main(["--data", str(data)])

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=[train.EXPERIMENT])
    assert sorted(runs["tags.candidate"]) == ["linear_regression", "linear_regression_strong"]
    assert set(runs["tags.git_commit"]) == {"abc123"}
    assert set(runs["tags.data_content_sha256"]) == {"c" * 64}
    assert (runs["tags.selected"] == "true").sum() == 1
    assert runs["metrics.persistence_mae"].nunique() == 1

    champion = mlflow.MlflowClient().get_model_version_by_alias(train.MODEL_NAME, "champion")
    selected_run = runs.loc[runs["tags.selected"] == "true", "run_id"].item()
    assert champion.run_id == selected_run
