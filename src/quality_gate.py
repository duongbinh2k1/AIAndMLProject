"""Stage `quality_gate`: fail the pipeline when the best model is below the threshold.

The threshold (quality_gate.min_accuracy in conf/config.yaml) is justified there.
Usage: python src/quality_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

from metrics import save_json


def check(table: dict[str, dict[str, float]], min_accuracy: float) -> dict:
    best = max(table, key=lambda name: table[name]["accuracy"])
    accuracy = table[best]["accuracy"]
    return {
        "best_model": best,
        "best_accuracy": accuracy,
        "min_accuracy": min_accuracy,
        "passed": accuracy >= min_accuracy,
    }


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.paths.reports_dir)
    table = json.loads((out / "metrics.json").read_text())
    result = check(table, cfg.quality_gate.min_accuracy)
    save_json(result, out / "quality_gate.json")
    verdict = "passed" if result["passed"] else "FAILED"
    print(
        f"quality gate {verdict}: best {result['best_model']} "
        f"{result['best_accuracy']:.4f} (min {result['min_accuracy']})"
    )
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
