"""Turn raw OpenSky snapshots into a regular time series of airborne aircraft.

Steps, each a function that is tested on its own:

1. ``read_snapshots``: one row per snapshot file (time, raw state arrays, file name).
2. ``parse_states``: one typed row per aircraft state.
3. ``current_airborne``: keep aircraft in the air whose position is at most ``max_age_s`` old.
4. ``count_per_snapshot``: distinct aircraft per snapshot; a snapshot with none counts as 0.
5. ``resample``: mean count per fixed-width bucket on a complete grid. Buckets without any
   snapshot stay in the grid with a null count, so lag features never skip over a gap.

The target is the mean *instantaneous* count, not the number of distinct aircraft seen during a
bucket. The latter grows with the number of snapshots per bucket, and the archive mixes a
15-minute and a 2.5-minute cadence. An aircraft seen in two snapshots is therefore counted in
both: it really is in the air at both times.

Run ``python -m airspace.curate --help`` for the command line. The output is one Parquet file
plus a JSON manifest with the SHA-256 of every input file and of the output.
"""

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pyspark
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from airspace.spark import get_spark

DEFAULT_GRID_MINUTES = 15
DEFAULT_MAX_AGE_S = 60
RAW_PATTERN = "opensky_fr_*.json"

# Field order of an OpenSky /states/all state vector.
STATE_FIELDS = [
    ("icao24", T.StringType()),
    ("callsign", T.StringType()),
    ("origin_country", T.StringType()),
    ("time_position", T.LongType()),
    ("last_contact", T.LongType()),
    ("longitude", T.DoubleType()),
    ("latitude", T.DoubleType()),
    ("baro_altitude", T.DoubleType()),
    ("on_ground", T.BooleanType()),
    ("velocity", T.DoubleType()),
    ("true_track", T.DoubleType()),
    ("vertical_rate", T.DoubleType()),
    ("sensors", T.StringType()),
    ("geo_altitude", T.DoubleType()),
    ("squawk", T.StringType()),
    ("spi", T.BooleanType()),
    ("position_source", T.IntegerType()),
]

# A state vector mixes strings, numbers, booleans and nulls. Reading every element as a string
# keeps its JSON text, and parse_states casts it by position.
RAW_SCHEMA = T.StructType(
    [
        T.StructField("time", T.LongType()),
        T.StructField("states", T.ArrayType(T.ArrayType(T.StringType()))),
    ]
)


def read_snapshots(spark: SparkSession, files: list[Path]) -> DataFrame:
    """One row per snapshot: ``snapshot_time``, raw ``states`` and ``source_file``."""
    return (
        spark.read.schema(RAW_SCHEMA)
        .json([str(f) for f in files])
        .select(
            F.col("time").alias("snapshot_time"),
            "states",
            F.col("_metadata.file_name").alias("source_file"),
        )
    )


def parse_states(snapshots: DataFrame) -> DataFrame:
    """One typed row per aircraft state, plus ``pos_age_s`` (seconds since the last position).

    ``get`` and ``try_cast`` turn a missing element or an unexpected value into null instead of
    failing the job. Callsigns are trimmed and an empty callsign becomes null.
    """
    columns = [
        F.get("s", i).try_cast(dtype).alias(name) for i, (name, dtype) in enumerate(STATE_FIELDS)
    ]
    return (
        snapshots.select("snapshot_time", "source_file", F.explode("states").alias("s"))
        .select("snapshot_time", "source_file", *columns)
        .withColumn("callsign", F.nullif(F.trim("callsign"), F.lit("")))
        .withColumn("pos_age_s", F.col("snapshot_time") - F.col("time_position"))
    )


def is_current_airborne(max_age_s: int = DEFAULT_MAX_AGE_S) -> Column:
    """True for an aircraft in the air whose position is at most ``max_age_s`` seconds old.

    Rows with an unknown ``on_ground`` or no position time are excluded.
    """
    return (F.col("on_ground") == F.lit(False)) & (F.col("pos_age_s") <= max_age_s)


def current_airborne(states: DataFrame, max_age_s: int = DEFAULT_MAX_AGE_S) -> DataFrame:
    """Keep only aircraft in the air with a position at most ``max_age_s`` seconds old."""
    return states.where(F.coalesce(is_current_airborne(max_age_s), F.lit(False)))


def count_per_snapshot(snapshots: DataFrame, airborne: DataFrame) -> DataFrame:
    """Distinct ``icao24`` per snapshot time. Every snapshot appears, with 0 if it has none.

    Counting distinct aircraft also absorbs duplicate rows, and two files that hold the same
    snapshot.
    """
    counts = airborne.groupBy("snapshot_time").agg(F.countDistinct("icao24").alias("airborne"))
    return (
        snapshots.select("snapshot_time")
        .distinct()
        .join(counts, "snapshot_time", "left")
        .select("snapshot_time", F.coalesce("airborne", F.lit(0)).alias("airborne"))
    )


def resample(counts: DataFrame, grid_minutes: int = DEFAULT_GRID_MINUTES) -> DataFrame:
    """Mean count per ``grid_minutes`` bucket, on a complete grid from the first to last bucket.

    Buckets are aligned to the epoch in UTC (for 15 minutes: :00, :15, :30, :45). Columns:
    ``bucket_start`` (UTC timestamp), ``airborne`` (mean, null when the bucket has no snapshot)
    and ``n_snapshots``.
    """
    step = grid_minutes * 60
    observed = (
        counts.withColumn("bucket", F.floor(F.col("snapshot_time") / step) * step)
        .groupBy("bucket")
        .agg(F.avg("airborne").alias("airborne"), F.count("*").alias("n_snapshots"))
    )
    grid = observed.agg(F.min("bucket").alias("lo"), F.max("bucket").alias("hi")).select(
        F.explode(F.sequence("lo", "hi", F.lit(step).cast("long"))).alias("bucket")
    )
    return (
        grid.join(observed, "bucket", "left")
        .select(
            F.timestamp_seconds("bucket").alias("bucket_start"),
            "airborne",
            F.coalesce("n_snapshots", F.lit(0)).cast("int").alias("n_snapshots"),
        )
        .orderBy("bucket_start")
    )


def curate(
    snapshots: DataFrame,
    grid_minutes: int = DEFAULT_GRID_MINUTES,
    max_age_s: int = DEFAULT_MAX_AGE_S,
) -> DataFrame:
    """Raw snapshots in, regular airborne-count series out (steps 2 to 5)."""
    airborne = current_airborne(parse_states(snapshots), max_age_s)
    return resample(count_per_snapshot(snapshots, airborne), grid_minutes)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_single_parquet(df: DataFrame, path: Path) -> None:
    """Write ``df`` as one Parquet file at ``path`` (Spark itself writes a directory)."""
    staging = path.with_name(f".{path.name}.staging")
    df.repartition(1).sortWithinPartitions("bucket_start").write.mode("overwrite").parquet(
        str(staging)
    )
    (part,) = staging.glob("part-*.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    part.replace(path)
    shutil.rmtree(staging)


def run(
    spark: SparkSession,
    raw_dir: Path,
    output: Path,
    grid_minutes: int = DEFAULT_GRID_MINUTES,
    max_age_s: int = DEFAULT_MAX_AGE_S,
) -> dict:
    """Curate every snapshot in ``raw_dir`` into ``output`` and write its manifest beside it.

    Returns the manifest.
    """
    files = sorted(raw_dir.glob(RAW_PATTERN))
    if not files:
        raise FileNotFoundError(f"No {RAW_PATTERN} files in {raw_dir}")

    # Hash first: the manifest then describes exactly the files Spark is given.
    inputs = [{"file": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)} for f in files]
    series = curate(read_snapshots(spark, files), grid_minutes, max_age_s).cache()
    write_single_parquet(series, output)

    rows = series_rows(series)
    series.unpersist()

    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pyspark": pyspark.__version__,
        "params": {"grid_minutes": grid_minutes, "max_age_s": max_age_s},
        "output": {
            "file": output.name,
            # Identifies this exact file, e.g. as the dataset logged with a training run.
            "sha256": sha256(output),
            # Identifies the data. Use this to check that a re-run reproduced the series: the
            # Parquet bytes can differ between runs (Spark does not fix the order of some
            # footer metadata) even when every row is identical.
            "content_sha256": content_sha256(rows),
            "rows": len(rows),
            "rows_with_data": sum(airborne is not None for _, airborne, _ in rows),
            "first_bucket": utc_iso(rows[0][0]),
            "last_bucket": utc_iso(rows[-1][0]),
        },
        # One identifier for the whole raw set: the hash of the sorted per-file hashes.
        "inputs_sha256": hashlib.sha256(
            "\n".join(f"{i['file']} {i['sha256']}" for i in inputs).encode()
        ).hexdigest(),
        "inputs": inputs,
    }
    manifest_path(output).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def series_rows(series: DataFrame) -> list[tuple[int, float | None, int]]:
    """The series as ``(epoch_seconds, airborne, n_snapshots)`` tuples, in time order.

    Bucket starts are taken as epoch seconds: ``collect()`` would turn timestamps into naive
    datetimes in the machine's local time zone, which differs between a laptop and a container.
    """
    collected = series.select(
        F.col("bucket_start").cast("long").alias("t"), "airborne", "n_snapshots"
    ).collect()
    return sorted((r["t"], r["airborne"], r["n_snapshots"]) for r in collected)


def content_sha256(rows: list[tuple[int, float | None, int]]) -> str:
    """SHA-256 of the rows in a fixed text form, independent of the file format's bytes."""
    lines = (f"{t},{'' if a is None else repr(a)},{n}" for t, a, n in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def utc_iso(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds, UTC).isoformat().replace("+00:00", "Z")


def manifest_path(output: Path) -> Path:
    return output.with_suffix(".manifest.json")


def main(argv: list[str] | None = None) -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path(os.environ.get("RAW_DIR", data_dir / "raw")),
        help="Folder of opensky_fr_*.json snapshots (default: $RAW_DIR or $DATA_DIR/raw).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output Parquet file (default: $DATA_DIR/curated/airborne_<grid>min.parquet).",
    )
    parser.add_argument("--grid-minutes", type=int, default=DEFAULT_GRID_MINUTES)
    parser.add_argument("--max-age", type=int, default=DEFAULT_MAX_AGE_S, dest="max_age_s")
    args = parser.parse_args(argv)
    output = args.out or data_dir / "curated" / f"airborne_{args.grid_minutes}min.parquet"

    spark = get_spark("airspace-curate")
    try:
        manifest = run(spark, args.raw, output, args.grid_minutes, args.max_age_s)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
    finally:
        spark.stop()

    out = manifest["output"]
    print(
        f"Curated {len(manifest['inputs'])} snapshots into {output}: {out['rows']} buckets of"
        f" {args.grid_minutes} min, {out['rows_with_data']} with data"
        f" ({out['first_bucket']} to {out['last_bucket']})."
    )
    print(f"Content sha256 {out['content_sha256']} | manifest {manifest_path(output)}")


if __name__ == "__main__":
    main()
