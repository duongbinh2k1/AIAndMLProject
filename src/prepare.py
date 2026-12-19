"""Stage `prepare`: clean the raw texts and split them into train and test sets.

Usage: python src/prepare.py [preprocess=stem] [split.test_size=0.2]
"""

from __future__ import annotations

import hydra
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from common import LABEL, TEXT, processed_path, read_raw, set_seed
from text_cleaning import build_cleaner


def split(df: pd.DataFrame, cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The train/test split of the project. Also used by train_bert.py on the raw texts, so
    that every model, inside or outside the pipeline, is tested on the same articles."""
    return train_test_split(
        df,
        test_size=cfg.split.test_size,
        random_state=cfg.seed,
        stratify=df[LABEL] if cfg.split.stratify else None,
    )


def prepare(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    df = read_raw(cfg)
    df[TEXT] = df[TEXT].fillna("")
    df[TEXT] = df[TEXT].map(build_cleaner(cfg.preprocess, cfg.paths.nltk_data))

    train, test = split(df, cfg)
    for name, part in (("train", train), ("test", test)):
        path = processed_path(cfg, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(path, index=False)
    print(f"prepare: {len(train)} train / {len(test)} test rows, preprocess={cfg.preprocess.name}")


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    prepare(cfg)


if __name__ == "__main__":
    main()
