"""One place to build the Spark session, so tests, the CLI and the UI agree on settings."""

from __future__ import annotations

import os

from pyspark.sql import SparkSession


def session(app: str = "meterflow", cores: int | None = None) -> SparkSession:
    cores = cores or int(os.environ.get("SPARK_CORES", "2"))
    spark = (
        SparkSession.builder.appName(app)
        .master(os.environ.get("SPARK_MASTER", f"local[{cores}]"))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.shuffle.partitions", str(cores * 2))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g"))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
