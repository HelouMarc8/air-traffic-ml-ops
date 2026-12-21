"""Tests for airspace.curate, on small synthetic snapshots written as OpenSky JSON files."""

import json
from datetime import UTC, datetime

import pytest

pytest.importorskip("pyspark")

from airspace import curate  # noqa: E402

T0 = 1_797_000_300  # 2026-12-11T14:45:00Z, a multiple of 15 minutes (900 s)


def state(icao24, time_position, *, on_ground=False, callsign="AFR123  ", baro_altitude=11000.0):
    """One 17-field OpenSky state vector, with mixed JSON types as the API returns them."""
    return [
        icao24,
        callsign,
        "France",
        time_position,
        time_position,
        2.35,
        48.85,
        baro_altitude,
        on_ground,
        230.5,
        90.0,
        0.0,
        None,
        11100.0,
        "1000",
        False,
        0,
    ]


@pytest.fixture
def raw_dir(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    return folder


def write_snapshot(folder, time, states, name=None):
    stamp = datetime.fromtimestamp(time, UTC)
    path = folder / (name or f"opensky_fr_{stamp:%Y%m%dT%H%M%SZ}.json")
    path.write_text(json.dumps({"time": time, "states": states}))
    return path


def load(spark, folder):
    return curate.read_snapshots(spark, sorted(folder.glob(curate.RAW_PATTERN)))


def counts(spark, folder, max_age_s=curate.DEFAULT_MAX_AGE_S):
    snapshots = load(spark, folder)
    airborne = curate.current_airborne(curate.parse_states(snapshots), max_age_s)
    rows = curate.count_per_snapshot(snapshots, airborne).collect()
    return {r["snapshot_time"]: r["airborne"] for r in rows}


# --- parse_states ---------------------------------------------------------------------------


def test_parse_types_a_state_with_null_callsign_and_altitude(spark, raw_dir):
    write_snapshot(raw_dir, T0, [state("abc123", T0 - 5, callsign=None, baro_altitude=None)])

    (row,) = curate.parse_states(load(spark, raw_dir)).collect()

    assert row["icao24"] == "abc123"
    assert row["callsign"] is None
    assert row["baro_altitude"] is None
    assert row["time_position"] == T0 - 5
    assert row["on_ground"] is False
    assert row["velocity"] == pytest.approx(230.5)
    assert row["position_source"] == 0
    assert row["pos_age_s"] == 5
    assert row["source_file"].startswith("opensky_fr_")


def test_parse_trims_callsign_and_turns_blank_into_null(spark, raw_dir):
    write_snapshot(raw_dir, T0, [state("a", T0, callsign="EZY12  "), state("b", T0, callsign="  ")])

    rows = {r["icao24"]: r["callsign"] for r in curate.parse_states(load(spark, raw_dir)).collect()}

    assert rows == {"a": "EZY12", "b": None}


def test_parse_tolerates_short_and_extended_state_vectors(spark, raw_dir):
    short = state("short", T0)[:16]  # no position_source
    extended = [*state("long", T0), 3]  # extended=1 adds an 18th field, "category"
    write_snapshot(raw_dir, T0, [short, extended])

    rows = {r["icao24"]: r for r in curate.parse_states(load(spark, raw_dir)).collect()}

    assert rows["short"]["position_source"] is None
    assert rows["long"]["position_source"] == 0


# --- filters and counting -------------------------------------------------------------------


def test_stale_positions_are_dropped(spark, raw_dir):
    write_snapshot(
        raw_dir,
        T0,
        [state("age59", T0 - 59), state("age60", T0 - 60), state("age61", T0 - 61)],
    )

    snapshots = load(spark, raw_dir)
    kept = curate.current_airborne(curate.parse_states(snapshots)).select("icao24").collect()

    assert sorted(r["icao24"] for r in kept) == ["age59", "age60"]


def test_state_without_position_time_is_dropped(spark, raw_dir):
    write_snapshot(raw_dir, T0, [state("nopos", None), state("ok", T0)])

    assert counts(spark, raw_dir) == {T0: 1}


def test_ground_traffic_is_excluded(spark, raw_dir):
    write_snapshot(raw_dir, T0, [state("air", T0), state("taxi", T0, on_ground=True)])

    assert counts(spark, raw_dir) == {T0: 1}


def test_aircraft_listed_twice_in_one_snapshot_counts_once(spark, raw_dir):
    write_snapshot(raw_dir, T0, [state("dup", T0), state("dup", T0 - 1), state("other", T0)])

    assert counts(spark, raw_dir) == {T0: 2}


def test_same_snapshot_in_two_files_counts_once(spark, raw_dir):
    states = [state("a", T0), state("b", T0)]
    write_snapshot(raw_dir, T0, states)
    write_snapshot(raw_dir, T0, states, name="opensky_fr_copy.json")

    assert counts(spark, raw_dir) == {T0: 2}


def test_aircraft_in_two_close_snapshots_counts_in_both(spark, raw_dir):
    # Snapshots 40 s apart, no new position in between: still in the air at both times.
    write_snapshot(raw_dir, T0, [state("a", T0)])
    write_snapshot(raw_dir, T0 + 40, [state("a", T0)])

    assert counts(spark, raw_dir) == {T0: 1, T0 + 40: 1}


def test_snapshot_without_aircraft_counts_zero(spark, raw_dir):
    write_snapshot(raw_dir, T0, None)  # OpenSky returns "states": null when the box is empty
    write_snapshot(raw_dir, T0 + 150, [state("taxi", T0 + 150, on_ground=True)])

    assert counts(spark, raw_dir) == {T0: 0, T0 + 150: 0}


# --- resample -------------------------------------------------------------------------------


def test_resample_averages_snapshots_and_keeps_empty_buckets(spark):
    counts_df = spark.createDataFrame(
        [
            (T0 + 0, 10),
            (T0 + 300, 20),  # same 15-minute bucket as T0
            (T0 + 899, 30),  # last second of that bucket
            (T0 + 2 * 900 + 60, 40),  # third bucket; the second has no snapshot
        ],
        ["snapshot_time", "airborne"],
    )

    rows = curate.resample(counts_df, grid_minutes=15).collect()

    assert [r["bucket_start"].timestamp() for r in rows] == [T0, T0 + 900, T0 + 1800]
    assert [r["airborne"] for r in rows] == [pytest.approx(20.0), None, pytest.approx(40.0)]
    assert [r["n_snapshots"] for r in rows] == [3, 0, 1]


def test_resample_aligns_buckets_to_the_grid(spark):
    counts_df = spark.createDataFrame([(T0 + 7 * 60, 5)], ["snapshot_time", "airborne"])

    (row,) = curate.resample(counts_df, grid_minutes=15).collect()

    assert row["bucket_start"].timestamp() == T0


# --- end to end -----------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_spark_writes")
def test_run_writes_parquet_and_manifest_and_is_deterministic(spark, raw_dir, tmp_path):
    write_snapshot(raw_dir, T0, [state("a", T0), state("b", T0 - 120)])
    write_snapshot(raw_dir, T0 + 150, [state("a", T0 + 150), state("c", T0 + 140)])
    write_snapshot(raw_dir, T0 + 1900, [state("a", T0 + 1900)])
    output = tmp_path / "curated" / "series.parquet"

    manifest = curate.run(spark, raw_dir, output)

    assert output.is_file()
    assert not list(output.parent.glob(".*staging"))
    assert manifest["output"]["sha256"] == curate.sha256(output)
    assert manifest["output"]["rows"] == 3
    assert manifest["output"]["rows_with_data"] == 2
    # UTC whatever the machine's time zone (collect() would give local, naive datetimes).
    assert manifest["output"]["first_bucket"] == "2026-12-11T14:45:00Z"
    assert manifest["output"]["last_bucket"] == "2026-12-11T15:15:00Z"
    assert manifest["params"] == {"grid_minutes": 15, "max_age_s": 60}
    assert [i["file"] for i in manifest["inputs"]] == sorted(p.name for p in raw_dir.iterdir())
    assert json.loads(curate.manifest_path(output).read_text()) == manifest

    series = spark.read.parquet(str(output)).orderBy("bucket_start").collect()
    assert [r["airborne"] for r in series] == [pytest.approx(1.5), None, pytest.approx(1.0)]

    again = curate.run(spark, raw_dir, tmp_path / "again.parquet")
    assert again["output"]["content_sha256"] == manifest["output"]["content_sha256"]
    assert again["inputs_sha256"] == manifest["inputs_sha256"]


def test_content_hash_changes_with_the_data():
    rows = [(0, 10.0, 1), (900, None, 0)]

    assert curate.content_sha256(rows) == curate.content_sha256(list(rows))
    assert curate.content_sha256(rows) != curate.content_sha256([(0, 10.0, 1), (900, 0.0, 0)])
    assert curate.content_sha256(rows) != curate.content_sha256([(0, 10.5, 1), (900, None, 0)])


def test_run_without_snapshots_raises(spark, raw_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="No opensky_fr_"):
        curate.run(spark, raw_dir, tmp_path / "out.parquet")


def test_main_exits_cleanly_without_snapshots(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(curate, "get_spark", lambda *_: FakeSpark())

    with pytest.raises(SystemExit, match="No opensky_fr_"):
        curate.main(["--raw", str(raw_dir), "--out", str(tmp_path / "out.parquet")])


class FakeSpark:
    def stop(self):
        pass
