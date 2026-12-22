"""Bronze, silver and gold layers.

bronze  raw readings as delivered, typed, with the source file and load time kept
silver  one row per meter and 15-minute interval: the latest delivery wins, and rows
        that fail validation go to a quarantine table with the reason
gold    hourly load per feeder with weather and lagged features for forecasting

Every write overwrites only the date partitions it touches, so re-running a day
(or receiving a corrected file) is safe.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

MAX_KWH_PER_INTERVAL = 50.0  # anything above this from a revenue meter is a fault, not load

READING_SCHEMA = T.StructType(
    [
        T.StructField("meter_id", T.StringType()),
        T.StructField("reading_ts", T.StringType()),
        T.StructField("kwh", T.StringType()),
    ]
)


def bronze(spark: SparkSession, landing: Path, out: Path) -> DataFrame:
    raw = (
        spark.read.option("header", True)
        .schema(READING_SCHEMA)
        .csv(str(landing / "*" / "*.csv"))
        .withColumn("source_file", F.input_file_name())
        .withColumn("ingested_at", F.current_timestamp())
    )
    df = (
        raw.withColumn("reading_ts", F.to_timestamp("reading_ts", "yyyy-MM-dd'T'HH:mm:ss'Z'"))
        .withColumn("kwh_raw", F.col("kwh"))
        .withColumn("kwh", F.col("kwh").try_cast("double"))
        # files delivered later for the same day sort after the original (resend suffix)
        .withColumn("delivery_rank", F.when(F.col("source_file").contains("_resend"), 1).otherwise(0))
        .withColumn("reading_date", F.to_date("reading_ts"))
    )
    df.write.mode("overwrite").partitionBy("reading_date").parquet(str(out))
    return spark.read.parquet(str(out))


def silver(spark: SparkSession, bronze_df: DataFrame, meters: DataFrame, out: Path, quarantine: Path) -> DataFrame:
    latest = Window.partitionBy("meter_id", "reading_ts").orderBy(
        F.col("delivery_rank").desc(), F.col("source_file").desc()
    )
    deduped = bronze_df.withColumn("_n", F.row_number().over(latest)).filter("_n = 1").drop("_n")
    known = meters.select("meter_id", "feeder_id").withColumn("_known", F.lit(True))
    checked = (
        deduped.join(known, "meter_id", "left")
        .withColumn(
            "reject_reason",
            F.when(F.col("reading_ts").isNull(), "bad timestamp")
            .when(F.col("_known").isNull(), "meter not in register")
            .when(F.col("kwh").isNull(), "missing reading")
            .when(F.col("kwh") < 0, "negative reading")
            .when(F.col("kwh") > MAX_KWH_PER_INTERVAL, "implausible spike"),
        )
        .drop("_known")
    )
    good = checked.filter(F.col("reject_reason").isNull()).select(
        "meter_id", "feeder_id", "reading_ts", "kwh", "reading_date", "source_file"
    )
    bad = checked.filter(F.col("reject_reason").isNotNull()).select(
        "meter_id", "reading_ts", "kwh_raw", "reject_reason", "reading_date", "source_file"
    )
    good.write.mode("overwrite").partitionBy("reading_date").parquet(str(out))
    bad.write.mode("overwrite").partitionBy("reading_date").parquet(str(quarantine))
    return spark.read.parquet(str(out))


def gold(spark: SparkSession, silver_df: DataFrame, meters: DataFrame, weather: DataFrame, out: Path) -> DataFrame:
    """Hourly kWh per feeder, scaled up for intervals that were rejected or missing, plus features.

    Lag features only look backwards (24 h and 168 h earlier, and the previous
    calendar day's mean), so all of them are known at midnight when a day-ahead
    forecast is made. ``temp_c`` is the observed temperature, standing in for the
    weather forecast a production system would use."""
    expected = meters.groupBy("feeder_id").agg(F.count("*").alias("meters"))
    hourly = (
        silver_df.withColumn("ts_hour", F.date_trunc("hour", "reading_ts"))
        .groupBy("feeder_id", "ts_hour")
        .agg(F.sum("kwh").alias("kwh_reported"), F.count("*").alias("intervals"))
        .join(expected, "feeder_id")
        .withColumn("coverage", F.col("intervals") / (F.col("meters") * 4))
        .withColumn("load_kwh", F.col("kwh_reported") / F.col("coverage"))
        .join(weather, "ts_hour", "left")
    )
    w = Window.partitionBy("feeder_id").orderBy("ts_hour")
    daily = (
        hourly.groupBy("feeder_id", F.to_date("ts_hour").alias("d"))
        .agg(F.avg("load_kwh").alias("prev_day_mean"))
        .withColumn("date", F.date_add("d", 1))
        .drop("d")
    )
    feats = (
        hourly.withColumn("date", F.to_date("ts_hour"))
        .join(daily, ["feeder_id", "date"], "left")
        .withColumn("lag_24h", F.lag("load_kwh", 24).over(w))
        .withColumn("lag_168h", F.lag("load_kwh", 168).over(w))
        .withColumn("temp_lag_24h", F.lag("temp_c", 24).over(w))
        .withColumn("hour", F.hour("ts_hour"))
        .withColumn("dow", F.dayofweek("ts_hour"))
        .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
        .withColumn("cooling_degrees", F.greatest(F.col("temp_c") - 21, F.lit(0.0)))
        .dropna(subset=["lag_168h", "prev_day_mean"])
    )
    feats.write.mode("overwrite").partitionBy("date").parquet(str(out))
    return spark.read.parquet(str(out))


def quality_report(bronze_df: DataFrame, silver_df: DataFrame, quarantine_df: DataFrame) -> dict:
    total = bronze_df.count()
    kept = silver_df.count()
    reasons = {r["reject_reason"]: r["count"] for r in quarantine_df.groupBy("reject_reason").count().collect()}
    distinct = bronze_df.select("meter_id", "reading_ts").distinct().count()
    return {
        "bronze_rows": total,
        "duplicates_removed": total - distinct,
        "silver_rows": kept,
        "quarantined": int(sum(reasons.values())),
        "quarantine_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "kept_share": round(kept / distinct, 4) if distinct else 0.0,
    }
