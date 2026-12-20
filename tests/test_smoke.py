"""Placeholder tests that keep CI meaningful before the application code exists.

Delete this file once real tests cover the producer, curation and forecasting code.
"""


def test_spark_session_runs_locally(spark):
    """Java 17 and pyspark are installed and a local job runs end to end."""
    df = spark.createDataFrame([("abc123", False), ("def456", True)], ["icao24", "on_ground"])

    assert df.filter(~df.on_ground).count() == 1
