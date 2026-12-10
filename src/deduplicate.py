"""Build data v2: drop the articles whose text appears more than once (keep the first one).

The raw file is rewritten in place; DVC keeps the previous version (tag `data-v1`).
Usage: python src/deduplicate.py && dvc add data/raw/bbc-text.csv
"""

from __future__ import annotations

import hydra
import pandas as pd
from omegaconf import DictConfig


def deduplicate(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    return df.drop_duplicates(subset=text_col, keep="first").reset_index(drop=True)


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    df = pd.read_csv(cfg.data.raw, encoding="utf-8")
    clean = deduplicate(df, cfg.data.text_col)
    clean.to_csv(cfg.data.raw, index=False)
    print(f"deduplicate: {len(df)} -> {len(clean)} rows ({len(df) - len(clean)} duplicates)")


if __name__ == "__main__":
    main()
