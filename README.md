# BBC news classification: an MLOps chain

Classify BBC news articles (2,225 texts) into five topics: business, entertainment, politics,
sport, tech. The models are simple on purpose. The point of this repository is the chain around
them: every run is configured by Hydra, recorded in MLflow, and can be rebuilt from Git + data.

## Layout

```text
conf/                 Hydra configuration (the only place where parameters live)
  config.yaml         seed, paths, split, MLflow, models compared by `evaluate`
  preprocess/         lemma (default), stem, raw
  features/tfidf.yaml TF-IDF settings
  model/              logreg, naive_bayes, lstm
src/                  pipeline stages, each one a Hydra app
  prepare.py          clean the texts, stratified train/test split -> data/processed/
  features.py         fit TF-IDF on train -> data/features/
  train.py            fit one model, evaluate, log to MLflow -> models/<name>/, reports/<name>/
  evaluate.py         compare models, list errors -> reports/
tests/                unit tests and an end-to-end smoke test on data/sample/
data/raw/             bbc-text.csv (not in Git)
data/sample/          100-article sample committed for the tests
legacy/               the original scripts, kept unchanged for reference
```

## Install

```bash
conda create -n mlops python=3.11 -y
conda activate mlops
pip install -r requirements.txt
```

NLTK resources (stop words, WordNet) are downloaded on first use into `.cache/nltk_data/`.

## Run

```bash
python src/prepare.py                 # preprocess=lemma by default
python src/features.py
python src/train.py model=logreg
python src/train.py model=naive_bayes
python src/train.py model=lstm        # ~4 min on CPU
python src/evaluate.py
```

Change any parameter from the command line, or sweep several values:

```bash
python src/prepare.py preprocess=stem
python src/train.py model=logreg model.C=0.5
python src/train.py --multirun model=logreg model.C=0.5,2,8
```

Each run writes its resolved configuration to `outputs/<date>/<time>/.hydra/` (or
`multirun/...`), and the same files are logged with the run in MLflow under `hydra/`.

## MLflow

Runs go to the server at `MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5001`):

```bash
mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri sqlite:///.mlflow/mlflow.db \
  --artifacts-destination .mlflow/artifacts --serve-artifacts
```

If the server is not reachable, the stages log to `sqlite:///mlflow.db` in the project instead,
so the pipeline never fails because of tracking. Browse it with `mlflow ui --backend-store-uri
sqlite:///mlflow.db`.

Each run records its parameters, accuracy and macro F1 (plus macro precision and recall), the
confusion matrix, word clouds per class, the predictions, the model, and the tags `git_sha`,
`git_dirty` and `data_hash` that tie it to the exact code and data.

## Tests

```bash
pytest
ruff check src tests
```

## Results so far (seed 42, 25% stratified test set)

| Model               | Accuracy | Macro F1 | Reference |
| ------------------- | -------- | -------- | --------- |
| Logistic Regression | 97.13%   | 97.06%   | 96.58%    |
| Multinomial NB      | 96.23%   | 96.04%   | 94.97%    |
| BiLSTM              | 94.97%   | 94.77%   | 99.22%    |

The legacy LSTM used the test set for early stopping, which inflates its score. Here early
stopping uses 10% of the training set, and the test set is only used once, at the end.

## Changes from the legacy scripts

- All parameters moved to `conf/`; nothing is hard-coded.
- TF-IDF and the LSTM vocabulary are fitted on the training set only (the legacy LSTM
  tokenizer saw the test texts).
- The legacy ML cleaning computed a letters-only, link-free text and then tokenized the
  unfiltered lowercase text instead; here links are removed first, then non-letters.
- The legacy DL script mapped capitalised labels (`'Sport'`, ...) that do not exist in the
  data (they are lowercase), so its label column was empty.
- The LSTM is a PyTorch port with Keras' initialisation, smaller default sizes (CPU friendly),
  padding at the end and the forward state read at the last real word.
