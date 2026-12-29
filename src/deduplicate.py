"""Build data v2: remove the duplicated texts from the raw file.

python src/deduplicate.py && dvc add data/raw/bbc-text.csv
"""

import hydra
import pandas as pd


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    df = pd.read_csv(cfg.data.raw)
    clean = df.drop_duplicates(subset=cfg.data.text_col)
    clean.to_csv(cfg.data.raw, index=False)
    print(f"deduplicate: {len(df)} -> {len(clean)} rows")


if __name__ == "__main__":
    main()
