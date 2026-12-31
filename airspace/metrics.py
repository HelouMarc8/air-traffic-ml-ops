"""Prometheus metrics of the forecast service: model quality, data freshness and requests.

Quality is measured by forecasting every bucket of the last 24 hours of the series again with the
loaded model, and comparing with the counts that followed. Persistence ("no change") is scored on
the same buckets. "Last 24 hours" counts back from the newest bucket whose outcome is known, so
the scores still mean something when collection has stopped; the data timestamp shows how old they
are.
"""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from airspace import train

SCORE_WINDOW_SECONDS = 24 * 60 * 60
# Closer together than the defaults around 0.1 to 1 s, where a forecast normally falls: percentiles
# are estimated within one bucket.
LATENCY_BUCKETS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 5, 10)


def score_last_day(model: PipelineModel, series: DataFrame) -> dict | None:
    """Errors over the last 24 hours, or None if no bucket has both features and an outcome."""
    rows = train.build_features(series)
    newest = rows.agg(F.max("t")).first()[0]
    if newest is None:
        return None
    error = F.col("prediction") - F.col("target")
    return (
        model.transform(rows.where(F.col("t") > newest - SCORE_WINDOW_SECONDS))
        .agg(
            F.avg(F.abs(error)).alias("model_mae"),
            F.avg(error).alias("model_bias"),
            F.avg(F.abs(F.col("current") - F.col("target"))).alias("persistence_mae"),
            F.count("*").alias("scored_forecasts"),
        )
        .first()
        .asDict()
    )


class Metrics:
    """One registry per app, so that several apps can live in one process (the tests do)."""

    def __init__(self):
        self.registry = CollectorRegistry()

        def gauge(name, text, labels=("version",)):
            return Gauge(f"airspace_{name}", text, labels, registry=self.registry)

        # The version label also keeps a gauge out of the output until it has a real value.
        self.gauges = {
            "model_mae": gauge("model_mae_24h", "Mean absolute error, last 24 h of data"),
            "model_bias": gauge("model_bias_24h", "Mean of forecast minus actual, last 24 h"),
            "persistence_mae": gauge("persistence_mae_24h", "MAE of 'no change', same buckets"),
            "scored_forecasts": gauge("scored_forecasts_24h", "Buckets behind the 24 h scores"),
            "current": gauge("current_airborne", "Aircraft airborne in the latest usable bucket"),
            "prediction": gauge("forecast_airborne", "Forecast made from that bucket"),
            "t": gauge("data_timestamp_seconds", "Start of that bucket, in epoch seconds"),
        }
        self.model_loaded = gauge("model_loaded", "1 once the model is loaded", labels=())
        self.model_info = gauge("model_info", "The loaded model", ("name", "version", "run_id"))
        self.refresh_errors = Counter(
            "airspace_metrics_refresh_errors", "Failed score updates", registry=self.registry
        )
        self.requests = Counter(
            "airspace_http_requests",
            "Requests by path and status",
            ("path", "status"),
            registry=self.registry,
        )
        self.latency = Histogram(
            "airspace_http_request_seconds",
            "Response time by path and status",
            ("path", "status"),
            registry=self.registry,
            buckets=LATENCY_BUCKETS,
        )

    def set(self, version: str, values: dict) -> None:
        for name, value in values.items():
            self.gauges[name].labels(version).set(value)

    def render(self) -> bytes:
        return generate_latest(self.registry)
