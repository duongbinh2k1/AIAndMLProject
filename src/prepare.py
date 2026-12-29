"""Stage prepare: clean the texts and split them into train and test sets."""

from pathlib import Path

import hydra
from sklearn.model_selection import train_test_split

from common import LABEL, TEXT, read_raw
from text_cleaning import build_cleaner


def split(df, cfg):
    stratify = df[LABEL] if cfg.split.stratify else None
    return train_test_split(
        df, test_size=cfg.split.test_size, random_state=cfg.seed, stratify=stratify
    )


def prepare(cfg) -> None:
    df = read_raw(cfg)
    df[TEXT] = df[TEXT].map(build_cleaner(cfg.preprocess, cfg.paths.nltk_data))
    train, test = split(df, cfg)

    out = Path(cfg.paths.processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"prepare: {len(train)} train rows, {len(test)} test rows")


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    prepare(cfg)


if __name__ == "__main__":
    main()
