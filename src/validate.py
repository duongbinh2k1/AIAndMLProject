"""Stage `validate`: check the raw data against a Pandera schema before anything else runs.

On failure the report lists every failing row and the script exits with code 1,
so `dvc repro` stops and no model is trained on bad data.

Usage: python src/validate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
import pandas as pd
import pandera.pandas as pa
from omegaconf import DictConfig

from common import LABEL, TEXT, read_raw
from metrics import save_json


def build_schema(labels: list[str]) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            TEXT: pa.Column(
                str,
                checks=pa.Check(lambda s: s.str.strip().str.len() > 0, error="text is empty"),
                nullable=False,
            ),
            LABEL: pa.Column(str, checks=pa.Check.isin(labels), nullable=False),
        },
        strict=True,  # no unexpected columns
    )


def validate(df: pd.DataFrame, labels: list[str]) -> dict:
    """Return a JSON-friendly report; `report["valid"]` says whether the data passed."""
    report = {
        "rows": len(df),
        "duplicated_texts": int(df[TEXT].duplicated().sum()),  # reported, not an error
        "class_counts": df[LABEL].value_counts().sort_index().to_dict(),
    }
    try:
        build_schema(labels).validate(df, lazy=True)  # lazy: collect every failure
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases[["column", "check", "index", "failure_case"]]
        report.update(valid=False, failures=cases.astype(str).to_dict(orient="records"))
        return report
    report.update(valid=True, failures=[])
    return report


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    report = validate(read_raw(cfg), list(cfg.data.labels))
    path = Path(cfg.paths.reports_dir) / "validation.json"
    save_json(report, path)
    if not report["valid"]:
        print(f"validate: {len(report['failures'])} failure(s), see {path}", file=sys.stderr)
        sys.exit(1)
    print(f"validate: {report['rows']} rows OK ({report['duplicated_texts']} duplicated texts)")


if __name__ == "__main__":
    main()
