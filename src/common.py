"""Helpers shared by every stage: seeding, data loading, paths, JSON output."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TEXT = "text"
LABEL = "label"


def set_seed(seed: int) -> None:
    """Seed every random generator we use, so a run can be replayed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_raw(cfg) -> pd.DataFrame:
    """Load the raw CSV and rename its columns to the internal names `text` and `label`."""
    df = pd.read_csv(cfg.data.raw, encoding="utf-8")
    return df.rename(columns={cfg.data.text_col: TEXT, cfg.data.label_col: LABEL})[[TEXT, LABEL]]


def processed_path(cfg, split: str) -> Path:
    return Path(cfg.paths.processed_dir) / f"{split}.csv"


def load_split(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the train and test sets written by the prepare stage."""
    train = pd.read_csv(processed_path(cfg, "train"), keep_default_na=False)
    test = pd.read_csv(processed_path(cfg, "test"), keep_default_na=False)
    return train, test


def model_dir(cfg) -> Path:
    return Path(cfg.paths.models_dir) / cfg.model.name


def report_dir(cfg, name: str) -> Path:
    return Path(cfg.paths.reports_dir) / name


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
