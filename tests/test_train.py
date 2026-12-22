import json

from mlflow.tracking import MlflowClient

from meterflow.train import CHAMPION, MODEL_NAME, TrainConfig, score_latest, train


def test_champion_challenger(spark, built, mlflow_uri, tmp_path):
    paths, _, quality = built
    gold = spark.read.parquet(str(paths.lake / "gold"))  # fresh read: another test rewrites the lake
    first = train(gold, TrainConfig(test_days=3, max_iter=25, max_depth=4), quality, experiment="t")
    assert first["promoted"] and first["model_version"] == 1
    assert first["model"]["mape"] < first["baseline_same_hour_last_week"]["mape"]

    weak = train(gold, TrainConfig(test_days=3, max_iter=1, max_depth=1, step_size=0.01), quality, experiment="t")
    assert not weak["promoted"] and weak["champion_mape_before"] == first["model"]["mape"]

    client = MlflowClient()
    assert str(client.get_model_version_by_alias(MODEL_NAME, CHAMPION).version) == "1"
    run = client.get_run(first["run_id"])
    assert run.data.params["max_depth"] == "4" and "test_mape" in run.data.metrics
    names = {a.path for a in client.list_artifacts(first["run_id"])}
    assert {"forecast.png", "errors_by_feeder.csv", "data_quality.json"} <= names

    preds = score_latest(spark, gold, tmp_path / "forecasts")
    assert preds.count() == 2 * 24 and preds.filter("forecast_kwh <= 0").count() == 0


def test_cli_train_and_score(built, mlflow_uri, capsys):
    from meterflow.__main__ import main

    paths, _, _ = built
    lake = str(paths.lake)
    summary = paths.lake / "challenger.json"
    assert (
        main(
            [
                "train",
                "--lake",
                lake,
                "--test-days",
                "3",
                "--max-iter",
                "10",
                "--max-depth",
                "3",
                "--summary",
                str(summary),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["promoted"] is True
    assert json.loads(summary.read_text())["promoted"] is True
    assert main(["score", "--lake", lake]) == 0
    assert "hourly forecasts" in capsys.readouterr().out


def test_cli_generate(tmp_path, capsys):
    from meterflow.__main__ import main

    assert main(["generate", "--data", str(tmp_path), "--days", "2", "--feeders", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["days"] == 2
