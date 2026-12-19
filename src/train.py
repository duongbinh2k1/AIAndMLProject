"""Stage `train`: fit one model, score it, log the run to MLflow.

Two kinds of scores are kept apart:
- selection scores, computed on the training set only (cross-validation for the TF-IDF
  models, the held-out validation split for the LSTM). Hyperparameters are chosen on them.
- test scores, on the test set, reported for the chosen configuration.

Usage:
    python src/train.py model=logreg model.C=2
    python src/train.py --multirun model=logreg model.C=0.5,2,8
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import hydra
import joblib
import mlflow
import numpy as np
import pandas as pd
import scipy.sparse as sp
from hydra.core.hydra_config import HydraConfig
from mlflow.models import infer_signature
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from common import LABEL, TEXT, load_split, model_dir, processed_path, report_dir, set_seed
from features import build_vectorizer
from metrics import compute_metrics, save_confusion_matrix, save_json, save_wordclouds
from tracking import flatten, run_tags, setup_mlflow

# Types skops (MLflow's default sklearn format) must be told to trust when loading the model.
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "builtins.dict"]


def build_classifier(p, seed: int):
    if p.name == "logreg":
        return LogisticRegression(C=p.C, max_iter=p.max_iter, random_state=seed)
    if p.name == "naive_bayes":
        return MultinomialNB(alpha=p.alpha)
    raise ValueError(f"No TF-IDF classifier named {p.name!r}")


def cross_validation(cfg: DictConfig, train: pd.DataFrame) -> dict[str, float]:
    """k-fold CV on the training texts. The TF-IDF is refitted inside each fold, so the
    held-out fold never influences the vocabulary or the IDF weights."""
    pipeline = Pipeline(
        [("tfidf", build_vectorizer(cfg.features)), ("clf", build_classifier(cfg.model, cfg.seed))]
    )
    folds = StratifiedKFold(cfg.selection.cv_folds, shuffle=True, random_state=cfg.seed)
    scores = cross_validate(
        pipeline,
        train[TEXT],
        train[LABEL],
        cv=folds,
        scoring=["accuracy", "f1_macro"],
        n_jobs=cfg.selection.n_jobs,
    )
    return {
        "cv_accuracy": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
        "cv_f1_macro": float(scores["test_f1_macro"].mean()),
    }


def train_tfidf(cfg: DictConfig, train: pd.DataFrame, test: pd.DataFrame):
    selection = cross_validation(cfg, train)
    feat = Path(cfg.paths.features_dir)
    vectorizer = joblib.load(feat / "tfidf.joblib")
    x_train, x_test = sp.load_npz(feat / "x_train.npz"), sp.load_npz(feat / "x_test.npz")

    clf = build_classifier(cfg.model, cfg.seed).fit(x_train, train[LABEL])
    y_pred = clf.predict(x_test)

    # Vectorizer + classifier in one object: the saved model takes cleaned text as input.
    pipeline = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / "model.joblib")

    texts = test[TEXT].head(5).to_numpy()
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        signature=infer_signature(texts, pipeline.predict(texts)),
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )
    return y_pred, selection


def train_lstm(cfg: DictConfig, train: pd.DataFrame, test: pd.DataFrame):
    import torch

    from lstm_model import BiLSTMClassifier, Vocabulary, fit, pick_device, predict

    p, labels = cfg.model, list(cfg.data.labels)
    label_id = {label: i for i, label in enumerate(labels)}
    fit_df, val_df = train_test_split(
        train, test_size=p.val_size, random_state=cfg.seed, stratify=train[LABEL]
    )
    vocab = Vocabulary(p.vocab_size).fit(fit_df[TEXT])

    def tensors(df):
        ids = vocab.encode(df[TEXT].tolist(), p.max_len)
        return torch.from_numpy(ids), torch.tensor(df[LABEL].map(label_id).to_numpy())

    def log_epoch(epoch, train_loss, train_acc, val_loss, val_acc):
        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
            step=epoch,
        )
        print(f"epoch {epoch + 1}: val_acc={val_acc:.4f} val_loss={val_loss:.4f}")

    torch.set_num_threads(p.threads)
    device = pick_device(p.device)
    mlflow.set_tag("device", str(device))
    model = BiLSTMClassifier(p, len(labels))
    model, val_acc = fit(model, tensors(fit_df), tensors(val_df), p, device, cfg.seed, log_epoch)
    y_pred = np.array(labels)[predict(model, tensors(test)[0], p.batch_size, device)]

    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "vocab.json").write_text(json.dumps(vocab.index))
    (out / "labels.json").write_text(json.dumps(labels))
    mlflow.log_artifacts(str(out), "model")
    return y_pred, {"val_accuracy": float(val_acc)}


TRAINERS = {"tfidf": train_tfidf, "sequence": train_lstm}


def write_reports(cfg, test, y_pred, selection: dict[str, float]) -> dict[str, float]:
    """Pipeline outputs: metrics and predictions (the plots are drawn by `evaluate`)."""
    metrics = {**selection, **compute_metrics(test[LABEL], y_pred)}
    rep = report_dir(cfg, cfg.model.name)
    save_json(metrics, rep / "metrics.json")
    test.assign(pred=y_pred).to_csv(rep / "predictions.csv", index=False)
    return metrics


def log_plots(cfg, train, test, y_pred, title: str | None = None) -> None:
    """Confusion matrix and word clouds of this run, logged to MLflow only."""
    with tempfile.TemporaryDirectory() as tmp:
        title = title or f"{cfg.model.name} ({cfg.preprocess.name})"
        cm = Path(tmp) / "confusion_matrix.png"
        save_confusion_matrix(test[LABEL], y_pred, list(cfg.data.labels), cm, title)
        save_wordclouds(train, TEXT, LABEL, Path(tmp) / "wordclouds", cfg.seed)
        mlflow.log_artifacts(tmp, "plots")


def run(cfg: DictConfig) -> dict[str, float]:
    set_seed(cfg.seed)
    train, test = load_split(cfg)
    setup_mlflow(cfg)
    with mlflow.start_run(run_name=f"{cfg.model.name}-{cfg.preprocess.name}"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tags(run_tags(cfg, processed_path(cfg, "train"), processed_path(cfg, "test")))
        y_pred, selection = TRAINERS[cfg.model.input](cfg, train, test)
        metrics = write_reports(cfg, test, y_pred, selection)
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(report_dir(cfg, cfg.model.name)), "reports")
        log_plots(cfg, train, test, y_pred)
        if HydraConfig.initialized():  # False when called from tests via the compose API
            # The resolved Hydra config of this run, kept next to its results.
            hydra_dir = Path(HydraConfig.get().runtime.output_dir) / ".hydra"
            mlflow.log_artifacts(str(hydra_dir), "hydra")
    print(f"train {cfg.model.name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> float:
    return run(cfg)["accuracy"]


if __name__ == "__main__":
    main()
