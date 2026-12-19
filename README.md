# BBC news classification: an MLOps chain

Classify BBC news articles (2,225 texts) into five topics: business, entertainment, politics,
sport, tech. The models are simple on purpose. The point of this repository is the chain around
them: every run is configured by Hydra, recorded in MLflow, and can be rebuilt from Git + data.

## Rebuild everything

```bash
# 1. clone and install
git clone <repo-url> bbc-mlops && cd bbc-mlops
conda create -n mlops python=3.11 -y && conda activate mlops
pip install -r requirements.txt

# 2. start MLflow (optional: without it, runs go to ./mlflow.db)
mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri sqlite:///.mlflow/mlflow.db \
  --artifacts-destination .mlflow/artifacts --serve-artifacts &

# 3. restore the data: point DVC at the unzipped remote folder, then pull
dvc remote add --local -d storage /path/to/bbc-dvc-storage
dvc pull

# 4. rebuild the models
dvc repro
```

After `dvc pull`, `dvc repro` finds every stage up to date. To force a full retraining, run
`dvc repro --force` (about 5 minutes on a laptop CPU, the LSTM takes most of it).

## Layout

```text
dvc.yaml, dvc.lock    the pipeline and the exact hashes of its last run
conf/                 Hydra configuration (the only place where parameters live)
  config.yaml         seed, paths, split, MLflow, models compared by `evaluate`
  pipeline.yaml       pipeline-level choices read by dvc.yaml: preprocessing, models
  preprocess/         lemma (default), stem, raw
  features/tfidf.yaml TF-IDF settings
  model/              logreg, naive_bayes, lstm, bert (bert: outside the pipeline)
src/                  pipeline stages, each one a Hydra app
  validate.py         Pandera schema on the raw data; stops the pipeline on failure
  prepare.py          clean the texts, stratified train/test split -> data/processed/
  features.py         fit TF-IDF on train -> data/features/
  train.py            selection score (CV or validation), fit, test scores, MLflow run
                      -> models/<name>/, reports/<name>/
  evaluate.py         metrics table, confusion matrices, word clouds, errors -> reports/
  quality_gate.py     fails the pipeline if the best model is below the threshold
  train_bert.py       DistilBERT fine-tuning, run once outside the pipeline
  deduplicate.py      builds data v2 (not a pipeline stage)
  trace_run.py        from an MLflow run back to its code, data and parameters
scripts/              run_experiments.sh: every experiment of the report
reports/              metrics (in Git) and plots (in DVC, reports/plots/)
docs/evidence/        command logs used in the report
tests/                unit tests and an end-to-end smoke test on data/sample/
data/raw/             bbc-text.csv, versioned by DVC (`bbc-text.csv.dvc` is in Git)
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

## Run one stage by hand

Every stage also runs on its own, outside DVC:

```bash
python src/validate.py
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

Each run records its parameters, its selection score (`cv_accuracy` or `val_accuracy`), its
test accuracy and macro F1 (plus macro precision and recall), the confusion matrix and word
clouds per class (`plots/`), the predictions, the model, its resolved Hydra
config (`hydra/`), and tags that tie it to the exact code and data: `git_sha`, `git_dirty`,
`data_hash` (the md5 DVC stores in `data/raw/bbc-text.csv.dvc`), `train_md5`, `test_md5`, and
`dvc_exp` / `dvc_stage` when it runs inside DVC. LSTM runs also log their training curves.

Going back from a run to its code and data:

```bash
python src/trace_run.py <run_id>          # or: --best logreg
```

It finds the commit whose `.dvc` file records the run's data hash and prints the commands
that rebuild the run, with every parameter written explicitly (`docs/evidence/09`).

## Pipeline (DVC)

```text
data/raw/bbc-text.csv.dvc -> validate -> prepare -> features -> train@logreg      -> evaluate -> quality_gate
                                                \           -> train@naive_bayes ->
                                                 \--------> -> train@lstm        ->
```

`dvc dag` draws it (`docs/evidence/00_dvc_dag.txt`, with a Mermaid version). `dvc repro` runs only the stages whose inputs changed:
see `docs/evidence/01..03` (an unchanged pipeline is skipped, a change of
`conf/model/naive_bayes.yaml:alpha` reruns only `train@naive_bayes` and `evaluate`, and going
back to the old value restores the outputs from the DVC run-cache without training).

### How Hydra and DVC are connected

- Each stage is a Hydra app and reads its parameters from `conf/` only.
- Each stage lists in `dvc.yaml` the code it imports (`deps`) and the config keys or files it
  reads (`params`): `prepare` depends on `conf/config.yaml:[seed, data, split]` and on the
  selected `conf/preprocess/<name>.yaml`, `features` on `conf/features/tfidf.yaml`, each
  `train@<model>` on `conf/model/<model>.yaml`, `conf/config.yaml:[seed, data, selection]` and,
  for the TF-IDF models, on `conf/features/tfidf.yaml` too (the vectorizer is refitted inside
  the cross-validation folds). DVC stores their values in `dvc.lock`, so a change in one file
  reruns only the stages that read it. MLflow settings and paths are not listed: changing the
  tracking server does not retrain anything.
- `foreach` cannot take a list per model from `vars`, so each model in `conf/pipeline.yaml`
  names one extra dependency and one extra params file.
- Choices that select a Hydra config group (which preprocessing, which models) live in
  `conf/pipeline.yaml`. `dvc.yaml` reads it with `vars` and passes the values to the Hydra apps
  as command-line overrides, e.g. `python src/train.py model=${key} preprocess=${preprocess}`.

### Validation

`validate` checks that every text is a non-empty string, every label is one of the five
classes, there are no missing values and no extra columns. On failure it writes the failing rows
to `reports/validation.json` and exits with code 1, so `dvc repro` stops before training
(`docs/evidence/04`). Duplicated texts are counted in the report but are not an error.

### Quality gate

The last stage fails when the best model's test accuracy is below
`quality_gate.min_accuracy` (0.95): the weakest reference score of the legacy scripts (Naive
Bayes, 94.97%). A change that makes every model worse than what we inherited stops the
pipeline. The result is in `reports/quality_gate.json`.

## Data versions

| Tag       | Rows  | Content                                                     |
| --------- | ----- | ----------------------------------------------------------- |
| `data-v1` | 2,225 | the dataset as provided                                     |
| `data-v2` | 2,126 | 99 duplicated articles removed (`python src/deduplicate.py`) |

```bash
git checkout data-v1 && dvc checkout       # data v1
git checkout main && dvc checkout                # back to the latest version
```

To use the old data with the current code, restore only the pointer:
`git checkout data-v1 -- data/raw/bbc-text.csv.dvc && dvc checkout`.
Restoring after deleting the local copies: `docs/evidence/06`.

In v1 some duplicates fall on both sides of the train/test split, so part of the test set was
seen during training. Comparison of the two versions: `docs/evidence/05`.

## Experiments

`bash scripts/run_experiments.sh` runs all the experiments of the report (about 50 minutes)
and prints the comparison table (`docs/evidence/08`).

Hyperparameters are **chosen on the training set only**: 5-fold cross-validation accuracy
(`cv_accuracy`) for the TF-IDF models, accuracy on a validation split of the training set
(`val_accuracy`) for the LSTM. The test scores are reported, never used to choose.
One experiment by hand:

```bash
dvc exp run -S conf/model/logreg.yaml:C=8              # change one parameter
dvc exp run -S conf/pipeline.yaml:preprocess=stem      # change the preprocessing
dvc exp show --only-changed
```

Hydra sweeps work too, outside DVC: `python src/train.py --multirun model=logreg model.C=0.5,2,8`.

## Tests

```bash
pytest
ruff check src tests
```

## Results (committed configuration, data v2)

| Model                             | Selection score (train) | Test accuracy | Test macro F1 | Reference |
| --------------------------------- | ----------------------- | ------------- | ------------- | --------- |
| Logistic Regression (C=32)        | CV 97.99%               | 98.12%        | 98.10%        | 96.58%    |
| Multinomial NB (alpha=0.01)       | CV 97.55%               | 96.62%        | 96.47%        | 94.97%    |
| BiLSTM                            | val 96.88%              | 95.68%        | 95.46%        | 99.22%    |
| DistilBERT (outside the pipeline) | val 98.12%              | 98.87%        | 98.87%        | 99.60%    |

Protocol, experiments, preprocessing and data versions, error analysis and limits:
[docs/results.md](docs/results.md).

The legacy LSTM used the test set for early stopping, which inflates its score. Here early
stopping uses 10% of the training set, and the test set is only used once, at the end.

## BERT (outside the pipeline)

```bash
pip install -r requirements-bert.txt
python src/train_bert.py model=bert      # about 11 minutes on an 8-core CPU
```

DistilBERT is fine-tuned once, by hand, on the same split as the pipeline, and recorded in
MLflow (tag `pipeline=outside dvc`) and in `reports/bert/`. It is not a DVC stage: it would
double the time of every `dvc repro`, make the pipeline download weights from the Hugging Face
Hub, and its 255 MB model would bloat the DVC remote (the model stays in `models/bert/`,
outside Git and DVC). Pretrained weights are cached in `.cache/huggingface/`.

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
