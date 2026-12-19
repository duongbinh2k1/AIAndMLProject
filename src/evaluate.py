"""Stage `evaluate`: metrics table, confusion matrices, word clouds and errors of all models.

Usage: python src/evaluate.py
"""

from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from common import LABEL, TEXT, load_split, report_dir, save_json
from metrics import save_confusion_matrix, save_wordclouds


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.paths.reports_dir)
    plots = out / "plots"
    summary, errors = {}, []
    for name in cfg.evaluate.models:
        metrics = pd.read_json(report_dir(cfg, name) / "metrics.json", typ="series")
        summary[name] = metrics.round(4).to_dict()
        pred = pd.read_csv(report_dir(cfg, name) / "predictions.csv", keep_default_na=False)
        title = f"{name} ({cfg.preprocess.name})"
        labels = list(cfg.data.labels)
        save_confusion_matrix(
            pred[LABEL], pred["pred"], labels, plots / f"confusion_{name}.png", title
        )
        errors.append(pred[pred[LABEL] != pred["pred"]].assign(model=name))

    save_json(summary, out / "metrics.json")
    train, _ = load_split(cfg)
    save_wordclouds(train, TEXT, LABEL, plots / "wordclouds", cfg.seed)
    # Every misclassified test article, for every model: input of the error analysis.
    pd.concat(errors, ignore_index=True).to_csv(out / "errors.csv", index=False)
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
