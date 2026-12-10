"""Metrics and plots shared by the train and evaluate stages."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed: plots are written to files
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro")),
    }


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def save_confusion_matrix(y_true, y_pred, labels: list[str], path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_wordclouds(df: pd.DataFrame, text_col: str, label_col: str, out_dir: Path, seed: int):
    """One word cloud per class, from the cleaned texts. Returns the written paths."""
    from wordcloud import WordCloud

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for label, group in df.groupby(label_col):
        cloud = WordCloud(width=800, height=400, background_color="white", random_state=seed)
        cloud.generate(" ".join(group[text_col]))
        path = out_dir / f"{label}.png"
        cloud.to_file(str(path))
        paths.append(path)
    return paths
