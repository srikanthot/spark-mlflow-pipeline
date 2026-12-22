"""Streamlit: pipeline health, MLflow runs and the champion model, latest forecast.

    MLFLOW_TRACKING_URI=sqlite:///mlflow.db streamlit run ui/app.py

Reads the lake with pandas (no Spark needed) and MLflow through its client.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

LAKE = Path(os.environ.get("METERFLOW_LAKE", "lake"))
MODEL_NAME, CHAMPION = "feeder-load-forecast", "champion"

st.set_page_config(page_title="Meter pipeline and load forecast", layout="wide")
st.title("Smart-meter pipeline and feeder load forecast")

if not (LAKE / "quality.json").exists():
    st.info("No pipeline run found. Run `python -m meterflow generate` and `python -m meterflow run` first.")
    st.stop()

quality = json.loads((LAKE / "quality.json").read_text())
pipeline_tab, runs_tab, forecast_tab = st.tabs(["Pipeline", "MLflow runs", "Forecast"])

with pipeline_tab:
    c = st.columns(5)
    c[0].metric("Bronze rows", f"{quality['bronze_rows']:,}")
    c[1].metric("Duplicates removed", f"{quality['duplicates_removed']:,}")
    c[2].metric("Quarantined", f"{quality['quarantined']:,}")
    c[3].metric("Silver rows", f"{quality['silver_rows']:,}")
    c[4].metric("Gold feeder-hours", f"{quality['gold_rows']:,}")
    left, right = st.columns(2)
    left.subheader("Quarantine reasons")
    left.bar_chart(pd.Series(quality["quarantine_reasons"], name="rows"))
    bad = pd.read_parquet(LAKE / "quarantine", columns=["reading_date", "reject_reason"])
    right.subheader("Quarantined rows by day")
    right.bar_chart(bad.groupby(["reading_date", "reject_reason"]).size().unstack(fill_value=0))
    st.caption(f"Stage timings (s): {quality.get('timings', {})}")

client = MlflowClient()
with runs_tab:
    try:
        exp = client.get_experiment_by_name("meterflow")
        runs = mlflow.search_runs([exp.experiment_id], order_by=["start_time DESC"]) if exp else pd.DataFrame()
    except MlflowException as exc:
        runs = pd.DataFrame()
        st.error(str(exc))
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
        st.success(f"Champion: {MODEL_NAME} version {champion.version} (run {champion.run_id[:8]})")
    except MlflowException:
        champion = None
        st.warning("No champion model registered yet.")
    if not runs.empty:
        cols = {
            "tags.mlflow.runName": "run",
            "start_time": "started",
            "params.max_depth": "depth",
            "params.max_iter": "trees",
            "metrics.test_mape": "MAPE %",
            "metrics.test_mae": "MAE kWh",
            "metrics.baseline_same_hour_yesterday_mape": "yesterday MAPE %",
            "metrics.baseline_same_hour_last_week_mape": "last week MAPE %",
            "tags.promoted": "promoted",
        }
        st.dataframe(
            runs[[c for c in cols if c in runs]].rename(columns=cols), hide_index=True, use_container_width=True
        )

with forecast_tab:
    if champion is not None:
        local = mlflow.artifacts.download_artifacts(run_id=champion.run_id)
        st.image(str(Path(local) / "forecast.png"))
        st.subheader("Champion error by feeder (test period)")
        st.dataframe(pd.read_csv(Path(local) / "errors_by_feeder.csv"), hide_index=True)
    if (LAKE / "forecasts").exists():
        st.subheader("Latest scored day")
        fc = pd.read_parquet(LAKE / "forecasts")
        feeder = st.selectbox("Feeder", sorted(fc["feeder_id"].unique()))
        st.line_chart(fc[fc["feeder_id"] == feeder].set_index("ts_hour")[["load_kwh", "forecast_kwh"]])
