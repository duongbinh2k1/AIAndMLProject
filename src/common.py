"""Helpers shared by every stage: seeding, data loading, paths."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

TEXT = "text"
LABEL = "label"


def set_seed(seed: int) -> None:
    """Seed every random generator we use, so a run can be replayed."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def read_raw(cfg) -> pd.DataFrame:
    """Load the raw CSV and rename its columns to the internal names `text` and `label`."""
    df = pd.read_csv(cfg.data.raw, encoding="utf-8")
    missing = {cfg.data.text_col, cfg.data.label_col} - set(df.columns)
    if missing:
        raise ValueError(f"{cfg.data.raw} is missing columns: {sorted(missing)}")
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
