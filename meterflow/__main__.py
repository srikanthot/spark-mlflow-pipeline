"""Command line.

    python -m meterflow generate --data data/
    python -m meterflow run --data data/ --lake lake/          # layers + train + register + score
    python -m meterflow train --lake lake/ --max-depth 3         # challenger on the existing gold table
    python -m meterflow score --lake lake/                      # re-score with the current champion

MLflow settings come from the environment (MLFLOW_TRACKING_URI); the default is a
SQLite database ./mlflow.db with artifacts in ./mlartifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _mlflow_defaults() -> None:
    os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="meterflow")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write synthetic meter drops and reference data")
    g.add_argument("--data", type=Path, default=Path("data"))
    g.add_argument("--days", type=int, default=75)
    g.add_argument("--feeders", type=int, default=8)
    r = sub.add_parser("run", help="build bronze/silver/gold, train, register and score")
    r.add_argument("--data", type=Path, default=Path("data"))
    r.add_argument("--lake", type=Path, default=Path("lake"))
    r.add_argument("--max-iter", type=int, default=60)
    r.add_argument("--max-depth", type=int, default=5)
    r.add_argument("--test-days", type=int, default=14)
    r.add_argument("--summary", type=Path, default=Path("reports/last_run.json"))
    t = sub.add_parser("train", help="train on the existing gold table (champion/challenger)")
    t.add_argument("--lake", type=Path, default=Path("lake"))
    t.add_argument("--max-iter", type=int, default=60)
    t.add_argument("--max-depth", type=int, default=5)
    t.add_argument("--test-days", type=int, default=14)
    t.add_argument("--summary", type=Path, default=None)
    s = sub.add_parser("score", help="score the latest day with the champion model")
    s.add_argument("--lake", type=Path, default=Path("lake"))
    args = parser.parse_args(argv)

    if args.command == "generate":
        from meterflow.generate import GenConfig, generate

        print(json.dumps(generate(args.data, GenConfig(days=args.days, feeders=args.feeders)), indent=2))
        return 0

    _mlflow_defaults()
    from meterflow.spark import session
    from meterflow.train import TrainConfig, save_summary, score_latest, train

    spark = session()
    if args.command == "run":
        from meterflow.pipeline import Paths, build_layers

        gold, quality, timings = build_layers(spark, Paths(args.data, args.lake))
        result = train(
            gold, TrainConfig(test_days=args.test_days, max_iter=args.max_iter, max_depth=args.max_depth), quality
        )
        score_latest(spark, gold, args.lake / "forecasts")
        save_summary({"quality": quality, "timings": timings, **result}, args.summary)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "model",
                        "baseline_same_hour_last_week",
                        "baseline_same_hour_yesterday",
                        "model_version",
                        "promoted",
                    )
                },
                indent=2,
            )
        )
        return 0

    gold = spark.read.parquet(str(args.lake / "gold"))
    if args.command == "train":
        quality_file = args.lake / "quality.json"
        quality = json.loads(quality_file.read_text()) if quality_file.exists() else None
        result = train(
            gold, TrainConfig(test_days=args.test_days, max_iter=args.max_iter, max_depth=args.max_depth), quality
        )
        short = {k: result[k] for k in ("model", "model_version", "promoted", "champion_mape_before")}
        if args.summary:
            save_summary(short, args.summary)
        print(json.dumps(short, indent=2))
        return 0
    preds = score_latest(spark, gold, args.lake / "forecasts")
    print(f"{preds.count()} hourly forecasts written to {args.lake / 'forecasts'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
