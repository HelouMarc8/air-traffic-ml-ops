"""Shared pytest fixtures.

Tests use small synthetic data and a local SparkSession only: no Kafka, OpenSky or MLflow server.
"""

import pytest


@pytest.fixture(scope="session")
def spark():
    """A single-threaded local SparkSession shared by the whole test run."""
    pyspark_sql = pytest.importorskip("pyspark.sql")

    session = (
        pyspark_sql.SparkSession.builder.master("local[1]")
        .appName("airspace-monitor-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()
