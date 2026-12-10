"""Stage `features`: fit TF-IDF on the train set and transform both sets.

Usage: python src/features.py [features.ngram_max=1]
"""

from __future__ import annotations

from pathlib import Path

import hydra
import joblib
import scipy.sparse as sp
from omegaconf import DictConfig
from sklearn.feature_extraction.text import TfidfVectorizer

from common import TEXT, load_split


def build_vectorizer(opts) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(opts.ngram_min, opts.ngram_max),
        sublinear_tf=opts.sublinear_tf,
        norm=opts.norm,
        min_df=opts.min_df,
        max_features=opts.max_features,
    )


def features(cfg: DictConfig) -> None:
    train, test = load_split(cfg)
    vectorizer = build_vectorizer(cfg.features)
    x_train = vectorizer.fit_transform(train[TEXT])  # fit on train only: no leakage
    x_test = vectorizer.transform(test[TEXT])

    out = Path(cfg.paths.features_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out / "tfidf.joblib")
    sp.save_npz(out / "x_train.npz", x_train)
    sp.save_npz(out / "x_test.npz", x_test)
    print(f"features: train {x_train.shape}, test {x_test.shape}")


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    features(cfg)


if __name__ == "__main__":
    main()
