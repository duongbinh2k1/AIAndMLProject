"""Stage train: train one model, test it and log the run to MLflow.

python src/train.py model=logreg model.C=2
python src/train.py --multirun model=logreg model.C=0.5,2,8
"""

import sys
import tempfile
from pathlib import Path

import hydra
import joblib
import mlflow
import numpy as np
import scipy.sparse as sp
from hydra.core.hydra_config import HydraConfig
from mlflow.models import infer_signature
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from common import LABEL, TEXT, load_split, save_json
from metrics import compute_metrics, save_confusion_matrix, save_wordclouds
from tracking import flatten, run_tags, setup_mlflow


def train_tfidf(cfg, train, test, out: Path):
    p = cfg.model
    if p.name == "logreg":
        clf = LogisticRegression(C=p.C, max_iter=p.max_iter, random_state=cfg.seed)
    else:
        clf = MultinomialNB(alpha=p.alpha)
    features = Path(cfg.paths.features_dir)
    clf.fit(sp.load_npz(features / "x_train.npz"), train[LABEL])
    y_pred = clf.predict(sp.load_npz(features / "x_test.npz"))

    # Save the vectorizer with the classifier, so the model can be used on texts.
    model = make_pipeline(joblib.load(features / "tfidf.joblib"), clf)
    joblib.dump(model, out / "model.joblib")
    texts = test[TEXT].head(3).to_numpy()
    mlflow.sklearn.log_model(
        model,
        name="model",
        signature=infer_signature(texts, model.predict(texts)),
        skops_trusted_types=["numpy.dtype", "builtins.dict"],
    )
    return y_pred


def train_lstm(cfg, train, test, out: Path):
    import keras
    import tensorflow as tf

    from lstm_model import build_model

    keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()

    p, labels = cfg.model, list(cfg.data.labels)
    # Early stopping needs a validation set: take it from train, never from test.
    fit, val = train_test_split(
        train, test_size=p.val_size, random_state=cfg.seed, stratify=train[LABEL]
    )

    def to_xy(df):
        return tf.constant(df[TEXT].tolist()), df[LABEL].map(labels.index).to_numpy()

    x_fit, y_fit = to_xy(fit)
    model = build_model(p, x_fit, len(labels))
    model.fit(
        x_fit,
        y_fit,
        validation_data=to_xy(val),
        epochs=p.epochs,
        batch_size=p.batch_size,
        verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(
                "val_accuracy", mode="max", patience=p.patience, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                "val_loss", factor=p.lr_factor, patience=p.lr_patience
            ),
            keras.callbacks.LambdaCallback(
                # prefix: "accuracy" is the name of the test score
                on_epoch_end=lambda epoch, logs: mlflow.log_metrics(
                    {f"epoch_{name}": value for name, value in logs.items()}, step=epoch
                )
            ),
        ],
    )
    model.save(out / "model.keras")
    mlflow.log_artifact(out / "model.keras", "model")
    return np.array(labels)[model.predict(to_xy(test)[0], verbose=0).argmax(axis=1)]


def log_results(cfg, train, test, y_pred) -> dict[str, float]:
    """Metrics to reports/ and MLflow, plots to MLflow."""
    metrics = compute_metrics(test[LABEL], y_pred)
    mlflow.log_metrics(metrics)
    save_json(metrics, Path(cfg.paths.reports_dir) / cfg.model.name / "metrics.json")
    with tempfile.TemporaryDirectory() as tmp:
        save_confusion_matrix(test[LABEL], y_pred, cfg.model.name, Path(tmp) / "confusion.png")
        save_wordclouds(train, Path(tmp) / "wordclouds", cfg.seed)
        mlflow.log_artifacts(tmp, "plots")
    if HydraConfig.initialized():
        hydra_output = Path(HydraConfig.get().runtime.output_dir)
        mlflow.log_artifacts(hydra_output / ".hydra", "hydra")
    print(f"{cfg.model.name}: {metrics}")
    return metrics


def check_overrides(cfg, overrides: list[str]) -> None:
    """The data is already prepared, so only the model can be changed here."""
    allowed = ("model", "mlflow", "preprocess=")
    wrong = [o for o in overrides if not o.startswith(allowed)]
    if wrong or cfg.preprocess.name != OmegaConf.load("conf/pipeline.yaml").preprocess:
        sys.exit("Change the data, features or preprocessing in conf/, then run: dvc repro")


def run(cfg) -> dict[str, float]:
    train, test = load_split(cfg)
    out = Path(cfg.paths.models_dir) / cfg.model.name
    out.mkdir(parents=True, exist_ok=True)

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=f"{cfg.model.name}-{cfg.preprocess.name}"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tags(run_tags(cfg))
        train_model = train_lstm if cfg.model.name == "lstm" else train_tfidf
        y_pred = train_model(cfg, train, test, out)
        metrics = log_results(cfg, train, test, y_pred)

    predictions = Path(cfg.paths.reports_dir) / cfg.model.name / "predictions.csv"
    test.assign(pred=y_pred).to_csv(predictions, index=False)
    return metrics


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    check_overrides(cfg, HydraConfig.get().overrides.task)
    run(cfg)


if __name__ == "__main__":
    main()
