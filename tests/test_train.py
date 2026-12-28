"""A few simple tests for airspace.train."""

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("mlflow")

from airspace import train  # noqa: E402

T0 = 1_797_000_300  # 2026-12-11T14:45:00Z


def make_series(spark, values):
    rows = [(T0 + i * 900, v) for i, v in enumerate(values)]
    df = spark.createDataFrame(rows, "t long, airborne double")
    return df.selectExpr("timestamp_seconds(t) AS bucket_start", "airborne")


def test_target_is_30_minutes_ahead(spark):
    values = [float(i) for i in range(10)]
    rows = train.build_features(make_series(spark, values)).collect()
    # Four lags are needed before a bucket and two buckets after it.
    assert [row["current"] for row in rows] == [4.0, 5.0, 6.0, 7.0]
    for row in rows:
        assert row["target"] == row["current"] + 2
        assert row["lag_1"] == row["current"] - 1


def test_rows_next_to_a_gap_are_dropped(spark):
    values = [float(i) for i in range(12)]
    values[6] = None
    rows = train.build_features(make_series(spark, values)).collect()
    # Only bucket 5 has its four lags before the gap and its target after it.
    assert [row["current"] for row in rows] == [5.0]
    for row in rows:
        assert None not in [row[c] for c in train.FEATURES + ["target"]]


def test_test_set_starts_after_last_training_target(spark):
    values = [float(i % 7) for i in range(50)]
    train_df, test_df = train.time_split(train.build_features(make_series(spark, values)))
    last_train = max(r["t"] for r in train_df.collect())
    first_test = min(r["t"] for r in test_df.collect())
    assert first_test >= last_train + 2 * 900


@pytest.mark.parametrize(
    ("maes", "expected"),
    [
        ({"linear": 9.0, "forest": 7.0, "gbt": 8.0}, "forest"),
        ({"linear": 7.0, "forest": 7.0}, "linear"),  # tie: the simpler model stays
        ({"linear": 10.0, "forest": 12.0}, None),  # equal to persistence is not better
        ({"linear": float("nan"), "forest": 9.0}, "forest"),
        ({}, None),
    ],
    ids=["lowest-error", "tie", "none-beats-persistence", "nan", "no-models"],
)
def test_select_best_keeps_the_lowest_error_below_persistence(maes, expected):
    assert train.select_best(maes, persistence_mae=10.0) == expected
