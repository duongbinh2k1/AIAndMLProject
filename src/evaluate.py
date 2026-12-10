"""Stage `evaluate`: compare the trained models and list their errors.

Usage: python src/evaluate.py
"""

from __future__ import annotations

from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import pandas as pd
from omegaconf import DictConfig

from common import LABEL, report_dir
from metrics import save_json


def collect(cfg) -> pd.DataFrame:
    rows = {}
    for name in cfg.evaluate.models:
        path = report_dir(cfg, name) / "metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `python src/train.py model={name}`")
        rows[name] = pd.read_json(path, typ="series")
    return pd.DataFrame(rows).T


def errors(cfg) -> pd.DataFrame:
    """Every misclassified test article, for every model."""
    frames = []
    for name in cfg.evaluate.models:
        pred = pd.read_csv(report_dir(cfg, name) / "predictions.csv", keep_default_na=False)
        wrong = pred[pred[LABEL] != pred["pred"]]
        frames.append(wrong.assign(model=name))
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
    table = collect(cfg)
    save_json(table.round(4).to_dict(orient="index"), out / "metrics.json")
    plot_comparison(table, out / "comparison.png")
    errs = errors(cfg)
    errs.to_csv(out / "errors.csv", index=False)
    pairs = errs.groupby(["model", LABEL, "pred"]).size().rename("count").reset_index()
    pairs.sort_values("count", ascending=False).to_csv(out / "error_pairs.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
