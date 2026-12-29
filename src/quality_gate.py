"""Stage quality_gate: fail if the best accuracy is under quality_gate.min_accuracy."""

import json
import sys
from pathlib import Path

import hydra

from common import save_json


def check(metrics: dict, min_accuracy: float) -> dict:
    best = max(metrics, key=lambda name: metrics[name]["accuracy"])
    accuracy = metrics[best]["accuracy"]
    return {"best_model": best, "accuracy": accuracy, "passed": accuracy >= min_accuracy}


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    reports = Path(cfg.paths.reports_dir)
    metrics = json.loads((reports / "metrics.json").read_text())
    result = check(metrics, cfg.quality_gate.min_accuracy)
    save_json(result, reports / "quality_gate.json")
    print(f"quality gate: {result}")
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
