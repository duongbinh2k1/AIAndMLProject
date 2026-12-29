"""Helpers shared by the stages."""

import json
from pathlib import Path

import pandas as pd

TEXT = "text"
LABEL = "label"


def read_raw(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg.data.raw)
    return df.rename(columns={cfg.data.text_col: TEXT, cfg.data.label_col: LABEL})[[TEXT, LABEL]]


def load_split(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = Path(cfg.paths.processed_dir)
    train = pd.read_csv(folder / "train.csv", keep_default_na=False)
    test = pd.read_csv(folder / "test.csv", keep_default_na=False)
    return train, test


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
