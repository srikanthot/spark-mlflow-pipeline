import pandas as pd
from pyspark.sql import functions as F

from meterflow.layers import MAX_KWH_PER_INTERVAL


def test_generator_writes_daily_drops_and_a_resend(data):
    root, info = data
    days = sorted(p.name for p in (root / "landing").iterdir())
    assert len(days) == 24 and (root / "landing" / info["resent_day"] / "readings_resend.csv").exists()
    meters = pd.read_csv(root / "reference" / "meters.csv")
    assert len(meters) == 24 and meters["meter_id"].is_unique


def test_bronze_keeps_everything_with_lineage(spark, built):
    paths, _, quality = built
    b = spark.read.parquet(str(paths.lake / "bronze"))
    assert quality["bronze_rows"] == b.count()
    assert {"source_file", "ingested_at", "kwh_raw", "delivery_rank", "reading_date"} <= set(b.columns)
    assert b.filter(F.col("kwh_raw").isNotNull() & F.col("kwh").isNull()).count() == 0


def test_silver_is_unique_valid_and_known(spark, built):
    paths, _, _ = built
    s = spark.read.parquet(str(paths.lake / "silver"))
    assert s.count() == s.select("meter_id", "reading_ts").distinct().count()
    assert s.filter((F.col("kwh") < 0) | (F.col("kwh") > MAX_KWH_PER_INTERVAL) | F.col("kwh").isNull()).count() == 0
    assert s.filter(~F.col("meter_id").startswith("M")).count() == 0


def test_quarantine_has_a_reason_for_every_row(spark, built):
    paths, _, quality = built
    q = spark.read.parquet(str(paths.lake / "quarantine"))
    reasons = {r[0] for r in q.select("reject_reason").distinct().collect()}
    assert reasons <= {"meter not in register", "missing reading", "negative reading", "implausible spike"}
    assert "meter not in register" in reasons and "missing reading" in reasons
    assert quality["quarantined"] == q.count() and quality["duplicates_removed"] > 0


def test_resent_file_wins(spark, built, data):
    paths, _, _ = built
    root, info = data
    resend = pd.read_csv(root / "landing" / info["resent_day"] / "readings_resend.csv").dropna()
    row = resend.iloc[0]
    s = spark.read.parquet(str(paths.lake / "silver"))
    got = s.filter(
        (F.col("meter_id") == row["meter_id"])
        & (F.col("reading_ts") == F.to_timestamp(F.lit(row["reading_ts"]), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
    )
    hit = got.select("kwh", "source_file").first()
    assert hit is not None and "_resend" in hit["source_file"] and abs(hit["kwh"] - row["kwh"]) < 1e-9


def test_gold_features_look_backwards(built):
    paths, _, _ = built
    g = pd.read_parquet(paths.lake / "gold").sort_values(["feeder_id", "ts_hour"])
    one = g[g.feeder_id == "F00"].set_index("ts_hour")
    t = one.index[30]
    assert abs(one.loc[t, "lag_24h"] - one.loc[t - pd.Timedelta(hours=24), "load_kwh"]) < 1e-6
    day = t.normalize()
    prev = one[(one.index >= day - pd.Timedelta(days=1)) & (one.index < day)]["load_kwh"]
    if len(prev) == 24:  # the previous day is fully inside the gold table
        assert abs(one.loc[t, "prev_day_mean"] - prev.mean()) < 1e-6
    assert g["coverage"].between(0.5, 1.0).all()
    assert g[["lag_24h", "lag_168h", "prev_day_mean"]].notna().all().all()


def test_rerun_is_idempotent(spark, built):
    from meterflow.pipeline import build_layers

    paths, _, quality = built
    _, again, _ = build_layers(spark, paths)
    assert again["silver_rows"] == quality["silver_rows"] and again["gold_rows"] == quality["gold_rows"]
