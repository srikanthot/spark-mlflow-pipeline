# Smart-meter pipeline on Spark with an MLflow-tracked load forecast

This repo takes raw 15-minute smart-meter readings and turns them into a day-ahead feeder load forecast. The readings pass through bronze, silver and gold layers in PySpark, with a data-quality quarantine and idempotent re-runs. Training runs in Spark ML and every run is tracked in MLflow. A new model version replaces the current one only if it beats it on the same test days (champion/challenger).

[![ci](https://github.com/srikanthot/spark-mlflow-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/srikanthot/spark-mlflow-pipeline/actions/workflows/ci.yml)
![spark](https://img.shields.io/badge/PySpark-4.x-E25A1C) ![mlflow](https://img.shields.io/badge/MLflow-3.x-0194E2) ![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

![Pipeline](docs/pipeline.png)

## Pipeline

```mermaid
flowchart LR
  L[landing/<date>/readings*.csv<br/>daily drops + re-sends] --> B[bronze<br/>typed, source file and load time kept]
  B --> S[silver<br/>latest delivery wins<br/>validated]
  B -. rejects .-> Q[quarantine<br/>row + reason]
  S --> G[gold<br/>hourly load per feeder<br/>weather + lag features]
  G --> T[Spark ML GBT<br/>MLflow run]
  T --> R{beats champion<br/>on same test days?}
  R -- yes --> C[registry alias: champion]
  R -- no --> K[kept as a version, not promoted]
  C --> F[batch scoring]
```

| Layer | What happens |
|---|---|
| Bronze | CSVs read with an explicit schema; `kwh` cast with `try_cast`, so bad values become nulls and the raw text stays in `kwh_raw`; the source file and load time are kept; partitioned by reading date |
| Silver | Deduplicated on meter and interval, with a re-sent file winning over the original. A row is rejected if the meter is not in the register, or the reading is missing, negative, or above 50 kWh per 15 minutes. Rejected rows go to `quarantine/` with the reason |
| Gold | kWh per feeder and hour, scaled up for intervals that never arrived (`coverage`), joined to hourly weather. Lags of 24 and 168 hours and the previous day's mean are all known at midnight, when a day-ahead forecast is made |

All writes use dynamic partition overwrite. Re-running a day, or receiving a corrected file, replaces only the partitions it touches, and a test checks that a second run gives identical counts.

The bundled generator writes 75 days for 480 meters on 8 feeders: 3.5 million rows. It includes the problems a head-end system actually sends: re-sent duplicates, missing, negative and spiking readings, meters missing from the register, and one day re-delivered with corrections.

| | Rows |
|---|---|
| Bronze | 3,503,293 |
| Duplicates removed | 40,393 |
| Quarantined | 25,919 (missing 13,766 · unknown meter 6,900 · negative 3,481 · spike 1,772) |
| Silver | 3,436,981 (99.3% of distinct readings kept) |
| Gold | 13,056 feeder-hours |

On two local cores: bronze 25 s, silver 31 s, gold 7 s.

## Forecast and MLflow

Spark ML pipeline: `StringIndexer` → `OneHotEncoder` (feeder) → `VectorAssembler` → `GBTRegressor`. Test set: the last 14 days.

| Forecast | MAE (kWh) | RMSE | MAPE |
|---|---|---|---|
| Same hour last week | 9.79 | 14.79 | 9.9% |
| Same hour yesterday | 5.89 | 8.40 | 6.3% |
| **Gradient-boosted trees** | **3.54** | **5.40** | **3.7%** |

![Forecast](docs/forecast.png)

Each MLflow run logs:

- **Parameters**: the data window and row counts.
- **Metrics**: for the model and both baselines.
- **Data quality**: the data-quality summary, as `data_quality.json`.
- **Files**: per-feeder errors and the forecast chart.
- **Model**: the Spark model itself, registered as `feeder-load-forecast`.

Before a new version gets the `champion` alias, the current champion is loaded from the registry and scored on the *same* test days, so the comparison is fair. Batch scoring always loads `models:/feeder-load-forecast@champion`.

![MLflow runs](docs/mlflow_runs.png)

The second run above (depth 3, 20 trees, MAPE 6.4%) was registered as version 2 but not promoted.

## Run it

Needs Java 17+.

```bash
pip install -e ".[ui,dev]"
python -m meterflow generate --data data                 # 75 days of synthetic drops (~8 s)
python -m meterflow run --data data --lake lake          # layers, train, register, score (~2 min)
python -m meterflow train --lake lake --max-depth 3      # a challenger on the existing gold table
python -m meterflow score --lake lake                    # score the latest day with the champion
streamlit run ui/app.py                                  # pipeline health, runs, forecast
mlflow ui --backend-store-uri sqlite:///mlflow.db        # the full MLflow UI
pytest --cov                                             # 97% coverage, local Spark
```

MLflow writes to `sqlite:///mlflow.db` unless `MLFLOW_TRACKING_URI` is set, so the same code runs against a Databricks or remote tracking server. `SPARK_MASTER`, `SPARK_CORES` and `SPARK_DRIVER_MEMORY` configure the session.

CI runs lint and tests on Python 3.11 and 3.12 with a local Spark. It then runs the full pipeline end to end, trains a weaker challenger, and fails if the model stops beating the naive baselines, if fewer than 98% of readings survive validation, or if the weaker challenger gets promoted.

## Layout

```
meterflow/
  generate.py   synthetic meter drops, register and weather
  layers.py     bronze, silver (dedupe + quarantine), gold (hourly features), quality report
  pipeline.py   wiring for the layers
  train.py      Spark ML pipeline, MLflow tracking, registry, champion/challenger, batch scoring
  spark.py      session settings
ui/app.py       Streamlit dashboard
reports/        summary of the last full run
```

## Notes

- `temp_c` is the observed temperature, standing in for the weather forecast a production model would use. Using observed weather flatters the model slightly.
- Parquet keeps the project runnable anywhere. On Databricks the same layers would be Delta tables, and `MERGE` would replace the partition overwrite.
