"""Synthetic smart-meter drops: one CSV of 15-minute readings per day, plus a meter
register and hourly weather. The daily files contain the problems a real head-end
system sends: re-sent duplicates, missing and negative readings, meter spikes,
readings from meters missing from the register, and a file that arrives late and
is re-delivered with corrections. All values are generated."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-05-01")


@dataclass(frozen=True)
class GenConfig:
    feeders: int = 8
    meters_per_feeder: int = 60
    days: int = 75
    seed: int = 21
    duplicate_rate: float = 0.01
    missing_rate: float = 0.004
    negative_rate: float = 0.001
    spike_rate: float = 0.0005
    unknown_meter_rate: float = 0.002


def weather(cfg: GenConfig, rng: np.random.Generator) -> pd.DataFrame:
    hours = pd.date_range(START, periods=cfg.days * 24, freq="h")
    day = np.arange(len(hours)) / 24
    daily = 7 * np.sin(2 * np.pi * (hours.hour.to_numpy() - 9) / 24)
    trend = 22 + 6 * np.sin(2 * np.pi * (day - 10) / 120)
    fronts = np.convolve(rng.normal(0, 1.2, len(hours)), np.ones(36) / 6, mode="same")
    return pd.DataFrame({"ts_hour": hours, "temp_c": np.round(trend + daily + fronts, 1)})


def meters(cfg: GenConfig, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for f in range(cfg.feeders):
        commercial = rng.uniform(0.1, 0.5)
        for m in range(cfg.meters_per_feeder):
            rows.append(
                {
                    "meter_id": f"M{f:02d}{m:03d}",
                    "feeder_id": f"F{f:02d}",
                    "customer_class": "commercial" if rng.random() < commercial else "residential",
                    "base_kw": round(float(rng.lognormal(0.2, 0.4)), 3),
                    "cooling_kw_per_c": round(float(rng.uniform(0.05, 0.25)), 3),
                }
            )
    return pd.DataFrame(rows)


def _day_readings(day: int, reg: pd.DataFrame, wx: pd.DataFrame, cfg: GenConfig, rng) -> pd.DataFrame:
    ts = pd.date_range(START + pd.Timedelta(days=day), periods=96, freq="15min")
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60
    temp = np.interp(np.arange(96) / 4, np.arange(24), wx["temp_c"].to_numpy()[day * 24 : day * 24 + 24])
    weekend = ts[0].dayofweek >= 5
    res_shape = 0.6 + 0.5 * np.exp(-((hour - 19) ** 2) / 8) + 0.25 * np.exp(-((hour - 7.5) ** 2) / 3)
    com_shape = np.where((hour >= 8) & (hour <= 18), 1.4, 0.5) * (0.6 if weekend else 1.0)
    n = len(reg)
    shape = np.where(reg["customer_class"].to_numpy()[:, None] == "commercial", com_shape, res_shape)
    cooling = reg["cooling_kw_per_c"].to_numpy()[:, None] * np.clip(temp - 21, 0, None)
    kw = reg["base_kw"].to_numpy()[:, None] * shape + cooling
    kwh = kw * 0.25 * rng.lognormal(0, 0.15, (n, 96))
    out = pd.DataFrame(
        {
            "meter_id": np.repeat(reg["meter_id"].to_numpy(), 96),
            "reading_ts": np.tile(ts.strftime("%Y-%m-%dT%H:%M:%SZ"), n),
            "kwh": np.round(kwh.ravel(), 4).astype(object),
        }
    )
    k = len(out)
    out.loc[rng.random(k) < cfg.missing_rate, "kwh"] = None
    neg = rng.random(k) < cfg.negative_rate
    out.loc[neg, "kwh"] = -np.round(rng.uniform(0.1, 2, neg.sum()), 4)
    spike = rng.random(k) < cfg.spike_rate
    out.loc[spike, "kwh"] = np.round(rng.uniform(80, 500, spike.sum()), 4)
    unknown = out.sample(frac=cfg.unknown_meter_rate, random_state=int(rng.integers(1e9))).copy()
    unknown["meter_id"] = "X" + unknown["meter_id"].str[1:]
    dupes = out.sample(frac=cfg.duplicate_rate, random_state=int(rng.integers(1e9)))
    return pd.concat([out, unknown, dupes], ignore_index=True).sample(frac=1, random_state=day)


def generate(root: Path, cfg: GenConfig | None = None) -> dict:
    """Write landing/<date>/readings.csv, reference/meters.csv and reference/weather.csv."""
    cfg = cfg or GenConfig()
    rng = np.random.default_rng(cfg.seed)
    wx = weather(cfg, rng)
    reg = meters(cfg, rng)
    (root / "reference").mkdir(parents=True, exist_ok=True)
    reg.to_csv(root / "reference" / "meters.csv", index=False)
    wx.assign(ts_hour=wx["ts_hour"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_csv(
        root / "reference" / "weather.csv", index=False
    )
    rows = 0
    for day in range(cfg.days):
        date = (START + pd.Timedelta(days=day)).strftime("%Y-%m-%d")
        folder = root / "landing" / date
        folder.mkdir(parents=True, exist_ok=True)
        readings = _day_readings(day, reg, wx, cfg, rng)
        readings.to_csv(folder / "readings.csv", index=False)
        rows += len(readings)
    # a day re-delivered later with corrected values for one feeder (same keys, new file)
    redo_day = (START + pd.Timedelta(days=cfg.days // 2)).strftime("%Y-%m-%d")
    first = pd.read_csv(root / "landing" / redo_day / "readings.csv")
    fix = first[first["meter_id"].str.startswith("M00")].copy()
    fix["kwh"] = pd.to_numeric(fix["kwh"], errors="coerce").abs().round(4)
    fix.to_csv(root / "landing" / redo_day / "readings_resend.csv", index=False)
    return {"meters": len(reg), "days": cfg.days, "raw_rows": rows + len(fix), "resent_day": redo_day}
