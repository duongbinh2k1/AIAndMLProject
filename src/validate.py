"""Stage validate: check the raw data with Pandera and stop the pipeline if a rule fails."""

import sys
from pathlib import Path

import hydra
import pandas as pd
import pandera.pandas as pa

from common import LABEL, TEXT, read_raw, save_json


def validate(df: pd.DataFrame, labels: list[str]) -> dict:
    not_empty = pa.Check(lambda s: s.str.strip() != "", error="text is empty")
    schema = pa.DataFrameSchema(
        {
            TEXT: pa.Column(str, not_empty, nullable=False),
            LABEL: pa.Column(str, pa.Check.isin(labels), nullable=False),
        }
    )
    report = {
        "rows": len(df),
        "duplicated_texts": int(df[TEXT].duplicated().sum()),
        "failures": [],
    }
    try:
        schema.validate(df, lazy=True)  # lazy: report all the failures, not only the first
    except pa.errors.SchemaErrors as err:
        columns = ["column", "check", "index", "failure_case"]
        report["failures"] = err.failure_cases[columns].astype(str).to_dict(orient="records")
    report["valid"] = not report["failures"]
    return report


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    report = validate(read_raw(cfg), list(cfg.data.labels))
    path = Path(cfg.paths.reports_dir) / "validation.json"
    save_json(report, path)
    print(f"validate: {report['rows']} rows, {len(report['failures'])} failure(s), see {path}")
    if not report["valid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
