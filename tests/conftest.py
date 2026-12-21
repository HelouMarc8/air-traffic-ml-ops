"""Shared pytest fixtures.

Tests use small synthetic data and a local SparkSession only: no Kafka, OpenSky or MLflow server.
"""

import os
import sys

import pytest


@pytest.fixture(scope="session")
def spark():
    """A single-threaded local SparkSession shared by the whole test run."""
    pyspark_sql = pytest.importorskip("pyspark.sql")
    # Use the locked pyspark and this interpreter, whatever the shell exports: a global SPARK_HOME
    # or PYSPARK_PYTHON would run another Spark build or a Python worker of a different version.
    os.environ.pop("SPARK_HOME", None)
    os.environ["PYSPARK_PYTHON"] = sys.executable

    # Run Spark workers with the project's Python. Otherwise Spark looks up "python3" on PATH,
    # which on Windows is the Microsoft Store alias, and the worker never connects back.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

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
