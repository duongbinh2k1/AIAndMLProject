"""Stage evaluate: metrics, confusion matrices and errors of all the models, word clouds."""

import json
from pathlib import Path

import hydra
import pandas as pd

from common import LABEL, load_split, save_json
from metrics import save_confusion_matrix, save_wordclouds


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    reports = Path(cfg.paths.reports_dir)
    summary, errors = {}, []
    for name in cfg.evaluate.models:
        summary[name] = json.loads((reports / name / "metrics.json").read_text())
        pred = pd.read_csv(reports / name / "predictions.csv", keep_default_na=False)
        save_confusion_matrix(
            pred[LABEL], pred["pred"], name, reports / "plots" / f"confusion_{name}.png"
        )
        errors.append(pred[pred[LABEL] != pred["pred"]].assign(model=name))

    save_json(summary, reports / "metrics.json")
    pd.concat(errors).to_csv(reports / "errors.csv", index=False)
    train, _ = load_split(cfg)
    save_wordclouds(train, reports / "plots" / "wordclouds", cfg.seed)
    print(pd.DataFrame(summary).T.round(4))


if __name__ == "__main__":
    main()
