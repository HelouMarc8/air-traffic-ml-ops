"""One way to start Spark, shared by curation, training and forecasting."""

import os
import sys

from pyspark.sql import SparkSession


def get_spark(app_name: str = "airspace", master: str | None = None) -> SparkSession:
    """Return a local SparkSession that uses the locked pyspark and this Python interpreter.

    A global SPARK_HOME or PYSPARK_PYTHON in the shell would start another Spark build, or Python
    workers of another version, so both are overridden. Settings that differ between a laptop and
    a container come from environment variables.
    """
    os.environ.pop("SPARK_HOME", None)
    os.environ["PYSPARK_PYTHON"] = sys.executable

    session = (
        SparkSession.builder.master(master or os.environ.get("SPARK_MASTER", "local[*]"))
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "8"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g"))
        # Standard Parquet timestamps (not the legacy INT96), readable by pandas and pyarrow.
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel(os.environ.get("SPARK_LOG_LEVEL", "WARN"))
    return session
