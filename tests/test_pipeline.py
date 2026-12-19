"""End-to-end smoke test: prepare -> features -> train -> evaluate on a small sample."""

import json

import pandas as pd
import pytest

import evaluate
import features
import prepare
import quality_gate
import train

LABELS = ["business", "entertainment", "politics", "sport", "tech"]


@pytest.fixture
def cfg(make_cfg, tmp_path):
    raw = pd.read_csv("data/sample/bbc-sample.csv")  # committed sample: no DVC needed
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    return make_cfg(
        f"data.raw={raw_path}",
        f"paths.processed_dir={tmp_path}/processed",
        f"paths.features_dir={tmp_path}/features",
        f"paths.models_dir={tmp_path}/models",
        f"paths.reports_dir={tmp_path}/reports",
        "mlflow.tracking_uri=http://127.0.0.1:9",  # unreachable on purpose: tests the fallback
        f"mlflow.fallback_uri=sqlite:///{tmp_path}/mlflow.db",
        "evaluate.models=[logreg,naive_bayes]",
        "selection.cv_folds=3",
        "selection.n_jobs=1",
        "quality_gate.min_accuracy=0.0",  # 100 articles: the real threshold is not the point
    )


def test_pipeline_runs_end_to_end(cfg, make_cfg, tmp_path):
    prepare.prepare(cfg)
    features.features(cfg)
    for model in ("logreg", "naive_bayes"):
        cfg.model = make_cfg(f"model={model}").model
        metrics = train.run(cfg)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["cv_accuracy"] <= 1.0  # selection score from the train set
        assert (tmp_path / "models" / model / "model.joblib").exists()

    evaluate.main.__wrapped__(cfg)
    summary = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert set(summary) == {"logreg", "naive_bayes"}
    plots = tmp_path / "reports" / "plots"
    assert (plots / "confusion_logreg.png").exists()
    assert len(list((plots / "wordclouds").glob("*.png"))) == 5

    quality_gate.main.__wrapped__(cfg)
    gate = json.loads((tmp_path / "reports" / "quality_gate.json").read_text())
    assert gate["passed"] is True

    assert (tmp_path / "mlflow.db").exists()  # the fallback store was used
