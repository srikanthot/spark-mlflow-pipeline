"""End-to-end run: generate (optional) -> bronze -> silver -> gold -> train -> score."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from meterflow import layers


@dataclass(frozen=True)
class Paths:
    data: Path  # landing/ and reference/
    lake: Path  # bronze/, silver/, quarantine/, gold/, forecasts/

    @property
    def landing(self) -> Path:
        return self.data / "landing"


def reference(spark: SparkSession, data: Path) -> tuple[DataFrame, DataFrame]:
    meters = spark.read.option("header", True).option("inferSchema", True).csv(str(data / "reference" / "meters.csv"))
    weather = (
        spark.read.option("header", True)
        .csv(str(data / "reference" / "weather.csv"))
        .select(
            F.to_timestamp("ts_hour", "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("ts_hour"),
            F.col("temp_c").cast("double").alias("temp_c"),
        )
    )
    return meters, weather


def build_layers(spark: SparkSession, paths: Paths) -> tuple[DataFrame, dict, dict]:
    timings = {}
    t = time.perf_counter()
    meters, weather = reference(spark, paths.data)
    b = layers.bronze(spark, paths.landing, paths.lake / "bronze")
    timings["bronze_s"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    s = layers.silver(spark, b, meters, paths.lake / "silver", paths.lake / "quarantine")
    timings["silver_s"] = round(time.perf_counter() - t, 1)
    quality = layers.quality_report(b, s, spark.read.parquet(str(paths.lake / "quarantine")))
    t = time.perf_counter()
    g = layers.gold(spark, s, meters, weather, paths.lake / "gold")
    timings["gold_s"] = round(time.perf_counter() - t, 1)
    quality["gold_rows"] = g.count()
    (paths.lake / "quality.json").write_text(json.dumps({**quality, "timings": timings}, indent=2))
    return g, quality, timings
