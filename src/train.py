"""Stage `train`: fit one model, score it on the test set, log the run to MLflow.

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
import scipy.sparse as sp
from hydra.core.hydra_config import HydraConfig
from mlflow.models import infer_signature
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from common import LABEL, TEXT, load_split, model_dir, report_dir, save_json, set_seed
from metrics import compute_metrics, save_confusion_matrix, save_wordclouds
from tracking import flatten, run_tags, setup_mlflow


def train_tfidf(cfg: DictConfig, train, test) -> np.ndarray:
    """Logistic Regression or Naive Bayes on the TF-IDF matrices of the features stage."""
    p = cfg.model
    if p.name == "logreg":
        clf = LogisticRegression(C=p.C, max_iter=p.max_iter, random_state=cfg.seed)
    else:
        clf = MultinomialNB(alpha=p.alpha)
    feat = Path(cfg.paths.features_dir)
    clf.fit(sp.load_npz(feat / "x_train.npz"), train[LABEL])
    y_pred = clf.predict(sp.load_npz(feat / "x_test.npz"))

    # Vectorizer + classifier in one object: the saved model takes cleaned text as input.
    model = Pipeline([("tfidf", joblib.load(feat / "tfidf.joblib")), ("clf", clf)])
    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    # skops (MLflow's sklearn format) must be told which extra types it may load.
    texts = test[TEXT].head(3).to_numpy()
    mlflow.sklearn.log_model(
        model,
        name="model",
        signature=infer_signature(texts, model.predict(texts)),
        skops_trusted_types=["numpy.dtype", "builtins.dict"],
    )
    return y_pred


def train_lstm(cfg: DictConfig, train, test) -> np.ndarray:
    """Bidirectional LSTM; early stopping on a validation split taken from the train set."""
    import torch
    from sklearn.model_selection import train_test_split

    from lstm_model import BiLSTMClassifier, Vocabulary, fit, predict

    p, labels = cfg.model, list(cfg.data.labels)
    label_id = {label: i for i, label in enumerate(labels)}
    fit_df, val_df = train_test_split(
        train, test_size=p.val_size, random_state=cfg.seed, stratify=train[LABEL]
    )
    vocab = Vocabulary(p.vocab_size).fit(fit_df[TEXT])

    def tensors(df):
        ids = vocab.encode(df[TEXT].tolist(), p.max_len)
        return torch.from_numpy(ids), torch.tensor(df[LABEL].map(label_id).to_numpy())

    def log_epoch(epoch, metrics):
        mlflow.log_metrics(metrics, step=epoch)  # training curves in the MLflow UI
        print(f"epoch {epoch + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    torch.set_num_threads(p.threads)
    device = torch.device(p.device)
    model = BiLSTMClassifier(p, len(labels))
    model = fit(model, tensors(fit_df), tensors(val_df), p, device, cfg.seed, log_epoch)
    y_pred = np.array(labels)[predict(model, tensors(test)[0], p.batch_size, device)]

    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "vocab.json").write_text(json.dumps(vocab.index))
    mlflow.log_artifacts(str(out), "model")
    return y_pred


def log_plots(cfg, train, test, y_pred, title: str) -> None:
    """Confusion matrix and word clouds of this run, logged to MLflow."""
    with tempfile.TemporaryDirectory() as tmp:
        labels = list(cfg.data.labels)
        save_confusion_matrix(test[LABEL], y_pred, labels, Path(tmp) / "confusion.png", title)
        save_wordclouds(train, TEXT, LABEL, Path(tmp) / "wordclouds", cfg.seed)
        mlflow.log_artifacts(tmp, "plots")


def run(cfg: DictConfig) -> dict[str, float]:
    set_seed(cfg.seed)
    train, test = load_split(cfg)
    setup_mlflow(cfg)
    name = cfg.model.name
    with mlflow.start_run(run_name=f"{name}-{cfg.preprocess.name}"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tags(run_tags(cfg))
        trainer = train_lstm if cfg.model.input == "sequence" else train_tfidf
        y_pred = trainer(cfg, train, test)

        metrics = compute_metrics(test[LABEL], y_pred)
        mlflow.log_metrics(metrics)
        save_json(metrics, report_dir(cfg, name) / "metrics.json")
        test.assign(pred=y_pred).to_csv(report_dir(cfg, name) / "predictions.csv", index=False)
        log_plots(cfg, train, test, y_pred, f"{name} ({cfg.preprocess.name})")
        if HydraConfig.initialized():  # False when called from the tests
            # The resolved Hydra config of this run, kept with its results.
            hydra_dir = Path(HydraConfig.get().runtime.output_dir) / ".hydra"
            mlflow.log_artifacts(str(hydra_dir), "hydra")
    print(f"train {name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
