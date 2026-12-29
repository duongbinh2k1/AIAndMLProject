"""Metrics and plots used by train and evaluate."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from wordcloud import WordCloud

from common import LABEL, TEXT


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def save_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_wordclouds(df, folder: Path, seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for label, group in df.groupby(LABEL):
        cloud = WordCloud(width=800, height=400, background_color="white", random_state=seed)
        cloud.generate(" ".join(group[TEXT])).to_file(folder / f"{label}.png")
