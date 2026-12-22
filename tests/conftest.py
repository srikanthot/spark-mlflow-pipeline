import os

import pytest

from meterflow.generate import GenConfig, generate

SMALL = GenConfig(feeders=2, meters_per_feeder=12, days=24, seed=4, duplicate_rate=0.02)


@pytest.fixture(scope="session")
def spark():
    from meterflow.spark import session

    s = session("meterflow-tests", cores=2)
    yield s
    s.stop()


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    info = generate(root, SMALL)
    return root, info


@pytest.fixture(scope="session")
def built(spark, data, tmp_path_factory):
    from meterflow.pipeline import Paths, build_layers

    root, _ = data
    paths = Paths(root, tmp_path_factory.mktemp("lake"))
    gold, quality, _ = build_layers(spark, paths)
    return paths, gold, quality


@pytest.fixture()
def mlflow_uri(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.chdir(tmp_path)  # artifacts land under the test's own folder
    import mlflow

    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", ""))
