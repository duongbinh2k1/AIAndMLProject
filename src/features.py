"""Stage features: TF-IDF fitted on the train set only."""

from pathlib import Path

import hydra
import joblib
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from common import TEXT, load_split


def features(cfg) -> None:
    train, test = load_split(cfg)
    p = cfg.features
    vectorizer = TfidfVectorizer(
        ngram_range=(p.ngram_min, p.ngram_max),
        sublinear_tf=p.sublinear_tf,
        norm=p.norm,
        min_df=p.min_df,
    )
    x_train = vectorizer.fit_transform(train[TEXT])
    x_test = vectorizer.transform(test[TEXT])

    out = Path(cfg.paths.features_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out / "tfidf.joblib")
    sp.save_npz(out / "x_train.npz", x_train)
    sp.save_npz(out / "x_test.npz", x_test)
    print(f"features: train {x_train.shape}, test {x_test.shape}")


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    features(cfg)


if __name__ == "__main__":
    main()
