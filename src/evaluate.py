"""Stage `evaluate`: metrics table, confusion matrices, word clouds and errors of all models.

Usage: python src/evaluate.py
"""

from __future__ import annotations

from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import pandas as pd
from omegaconf import DictConfig

from common import LABEL, TEXT, load_split, report_dir
from metrics import save_confusion_matrix, save_json, save_wordclouds


def predictions(cfg, name: str) -> pd.DataFrame:
    path = report_dir(cfg, name) / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python src/train.py model={name}`")
    return pd.read_csv(path, keep_default_na=False)


def collect(cfg) -> pd.DataFrame:
    """One row per model: selection scores (train set) and test scores."""
    rows = {
        name: pd.read_json(report_dir(cfg, name) / "metrics.json", typ="series")
        for name in cfg.evaluate.models
    }
    return pd.DataFrame(rows).T


def errors(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every misclassified test article, for every model."""
    frames = [p[p[LABEL] != p["pred"]].assign(model=name) for name, p in preds.items()]
    return pd.concat(frames, ignore_index=True)


def plot_comparison(table: pd.DataFrame, path: Path) -> None:
    ax = table[["accuracy", "f1_macro"]].plot.bar(figsize=(6, 4), ylim=(0.8, 1.0), rot=0)
    ax.set_title("Test scores per model")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=120)
    plt.close(ax.figure)


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.paths.reports_dir)
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    preds = {name: predictions(cfg, name) for name in cfg.evaluate.models}

    table = collect(cfg)
    # Each model has its own selection score (cv_* or val_accuracy): drop the empty cells.
    summary = {name: row.dropna().round(4).to_dict() for name, row in table.iterrows()}
    save_json(summary, out / "metrics.json")
    plot_comparison(table, plots / "comparison.png")
    for name, pred in preds.items():
        title = f"{name} ({cfg.preprocess.name})"
        save_confusion_matrix(
            pred[LABEL], pred["pred"], list(cfg.data.labels), plots / f"confusion_{name}.png", title
        )
    train, _ = load_split(cfg)
    save_wordclouds(train, TEXT, LABEL, plots / "wordclouds", cfg.seed)

    errs = errors(preds)
    errs.to_csv(out / "errors.csv", index=False)
    pairs = errs.groupby(["model", LABEL, "pred"]).size().rename("count").reset_index()
    pairs.sort_values("count", ascending=False).to_csv(out / "error_pairs.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
