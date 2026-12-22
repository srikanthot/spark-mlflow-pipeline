"""Day-ahead hourly load forecast per feeder, trained with Spark ML and tracked in MLflow.

Each run logs its parameters, data window, data-quality summary, metrics for the
model and two naive baselines, per-feeder errors, a forecast chart, and the Spark
model itself, then registers the model. The new version becomes the ``champion``
only if it beats the current champion on the same test days.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.spark  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from pyspark.ml import Pipeline, PipelineModel  # noqa: E402
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler  # noqa: E402
from pyspark.ml.regression import GBTRegressor  # noqa: E402
from pyspark.sql import DataFrame  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

MODEL_NAME = "feeder-load-forecast"
CHAMPION = "champion"
NUMERIC = [
    "lag_24h",
    "lag_168h",
    "prev_day_mean",
    "temp_c",
    "temp_lag_24h",
    "cooling_degrees",
    "hour",
    "dow",
    "is_weekend",
]


@dataclass(frozen=True)
class TrainConfig:
    test_days: int = 14
    max_iter: int = 60
    max_depth: int = 5
    step_size: float = 0.1
    seed: int = 7


def split(gold: DataFrame, test_days: int) -> tuple[DataFrame, DataFrame, str]:
    last = gold.agg(F.max("date")).first()[0]
    cutoff = gold.select(F.date_sub(F.lit(last), test_days - 1).alias("c")).first()["c"]
    train = gold.filter(F.col("date") < cutoff)
    test = gold.filter(F.col("date") >= cutoff)
    return train, test, str(cutoff)


def pipeline(cfg: TrainConfig) -> Pipeline:
    return Pipeline(
        stages=[
            StringIndexer(inputCol="feeder_id", outputCol="feeder_idx", handleInvalid="keep"),
            OneHotEncoder(inputCols=["feeder_idx"], outputCols=["feeder_vec"]),
            VectorAssembler(inputCols=[*NUMERIC, "feeder_vec"], outputCol="features", handleInvalid="skip"),
            GBTRegressor(
                featuresCol="features",
                labelCol="load_kwh",
                maxIter=cfg.max_iter,
                maxDepth=cfg.max_depth,
                stepSize=cfg.step_size,
                seed=cfg.seed,
            ),
        ]
    )


def errors(df: DataFrame, pred: str, by: str | None = None) -> DataFrame:
    keys = [by] if by else []
    return df.groupBy(*keys).agg(
        F.avg(F.abs(F.col(pred) - F.col("load_kwh"))).alias("mae"),
        F.sqrt(F.avg((F.col(pred) - F.col("load_kwh")) ** 2)).alias("rmse"),
        (F.avg(F.abs(F.col(pred) - F.col("load_kwh")) / F.col("load_kwh")) * 100).alias("mape"),
    )


def metrics(df: DataFrame, pred: str) -> dict:
    row = errors(df, pred).first()
    return {k: round(float(row[k]), 4) for k in ("mae", "rmse", "mape")}


def _chart(pdf, path: Path) -> None:
    feeders = sorted(pdf["feeder_id"].unique())[:4]
    fig, axes = plt.subplots(len(feeders), 1, figsize=(9, 2.2 * len(feeders)), dpi=120, sharex=True)
    for ax, feeder in zip(axes, feeders, strict=False):
        sub = pdf[pdf["feeder_id"] == feeder].sort_values("ts_hour")
        ax.plot(sub["ts_hour"], sub["load_kwh"], label="actual", linewidth=1.2, color="black")
        ax.plot(sub["ts_hour"], sub["prediction"], label="model", linewidth=1.2)
        ax.plot(sub["ts_hour"], sub["lag_168h"], label="same hour last week", linewidth=0.9, alpha=0.6)
        ax.set_ylabel(f"{feeder} kWh")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    axes[0].set_title("Test period: hourly feeder load")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def champion_mape(client: MlflowClient, test: DataFrame) -> float | None:
    """Score the current champion on this run's test days, so the comparison is like for like."""
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    except MlflowException:
        return None
    model: PipelineModel = mlflow.spark.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    return metrics(model.transform(test), "prediction")["mape"] if version else None


def train(gold: DataFrame, cfg: TrainConfig, quality: dict | None = None, experiment: str = "meterflow") -> dict:
    mlflow.set_experiment(experiment)
    client = MlflowClient()
    train_df, test_df, cutoff = split(gold, cfg.test_days)
    train_df.cache()
    test_df.cache()
    with mlflow.start_run(run_name=f"gbt-depth{cfg.max_depth}-iter{cfg.max_iter}") as run:
        mlflow.log_params(
            {
                **cfg.__dict__,
                "features": ",".join(NUMERIC + ["feeder_id"]),
                "test_from": cutoff,
                "train_rows": train_df.count(),
                "test_rows": test_df.count(),
            }
        )
        if quality:
            mlflow.log_dict(quality, "data_quality.json")
            mlflow.log_metric("dq_kept_share", quality["kept_share"])
        model = pipeline(cfg).fit(train_df)
        scored = model.transform(test_df).cache()
        result = {
            "model": metrics(scored, "prediction"),
            "baseline_same_hour_last_week": metrics(scored, "lag_168h"),
            "baseline_same_hour_yesterday": metrics(scored, "lag_24h"),
        }
        for name, vals in result.items():
            prefix = "test" if name == "model" else name
            mlflow.log_metrics({f"{prefix}_{k}": v for k, v in vals.items()})
        by_feeder = errors(scored, "prediction", "feeder_id").orderBy("feeder_id").toPandas().round(3)
        pdf = scored.select("feeder_id", "ts_hour", "load_kwh", "prediction", "lag_168h").toPandas()
        with tempfile.TemporaryDirectory() as tmp:
            by_feeder.to_csv(Path(tmp) / "errors_by_feeder.csv", index=False)
            _chart(pdf, Path(tmp) / "forecast.png")
            mlflow.log_artifacts(tmp)

        previous = champion_mape(client, test_df)
        info = mlflow.spark.log_model(model, artifact_path="model", registered_model_name=MODEL_NAME)
        version = info.registered_model_version
        promoted = previous is None or result["model"]["mape"] < previous
        if promoted:
            client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
        mlflow.set_tags({"promoted": str(promoted), "champion_mape_before": str(previous)})
        result.update(
            run_id=run.info.run_id,
            model_version=version,
            promoted=promoted,
            champion_mape_before=previous,
            test_from=cutoff,
            errors_by_feeder=by_feeder.to_dict("records"),
        )
    train_df.unpersist()
    test_df.unpersist()
    return result


def score_latest(spark, gold: DataFrame, out: Path) -> DataFrame:
    """Batch scoring with whatever version holds the champion alias."""
    model: PipelineModel = mlflow.spark.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    last = gold.agg(F.max("date")).first()[0]
    preds = model.transform(gold.filter(F.col("date") == last)).select(
        "feeder_id", "ts_hour", "load_kwh", F.col("prediction").alias("forecast_kwh")
    )
    preds.write.mode("overwrite").parquet(str(out))
    return preds


def save_summary(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=str))
