"""Run all the stages on the 100 articles of data/sample/."""

import json

import mlflow
import pytest

import evaluate
import features
import prepare
import train

MODELS = ["logreg", "naive_bayes", "lstm"]


@pytest.fixture
def overrides(tmp_path):
    return [
        "data.raw=data/sample/bbc-sample.csv",
        f"paths.processed_dir={tmp_path}/processed",
        f"paths.features_dir={tmp_path}/features",
        f"paths.models_dir={tmp_path}/models",
        f"paths.reports_dir={tmp_path}/reports",
        "mlflow.tracking_uri=http://127.0.0.1:9",  # no server here: tests the fallback
        f"mlflow.fallback_uri=sqlite:///{tmp_path}/mlflow.db",
    ]


def test_pipeline(make_cfg, overrides, tmp_path):
    prepare.prepare(make_cfg(*overrides))
    features.features(make_cfg(*overrides))
    for model in MODELS:
        small = ["model.epochs=2", "model.hidden=8"] if model == "lstm" else []
        train.run(make_cfg(*overrides, f"model={model}", *small))
    evaluate.main.__wrapped__(make_cfg(*overrides))

    metrics = json.loads((tmp_path / "reports/metrics.json").read_text())
    assert list(metrics) == MODELS
    for _, run in mlflow.search_runs(experiment_names=["bbc-news"]).iterrows():
        assert run["metrics.accuracy"] == metrics[run["tags.model"]]["accuracy"]
    assert (tmp_path / "reports/plots/confusion_lstm.png").exists()
    assert len(list((tmp_path / "reports/plots/wordclouds").glob("*.png"))) == 5
    assert (tmp_path / "models/logreg/model.joblib").exists()
    assert (tmp_path / "mlflow.db").exists()
