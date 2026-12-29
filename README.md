# BBC news classification: an MLOps chain

Classify BBC news articles into five topics (business, entertainment, politics, sport, tech).
The models are simple on purpose: the point is the chain around them. Every run is configured
by Hydra, recorded in MLflow, and can be rebuilt from Git + DVC.

## Rebuild everything

```bash
# 1. clone and install
git clone <repo-url> bbc-mlops && cd bbc-mlops
conda create -n mlops python=3.11 -y && conda activate mlops
pip install -r requirements.txt

# 2. start MLflow (optional: without it, runs go to ./mlflow.db)
mkdir -p .mlflow
mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri sqlite:///.mlflow/mlflow.db \
  --artifacts-destination .mlflow/artifacts --serve-artifacts &

# 3. restore the data: point DVC at the unzipped remote folder, then pull
dvc remote add --local -d storage /path/to/bbc-dvc-storage
dvc pull

# 4. rebuild the models
dvc repro
```

After `dvc pull`, `dvc repro` finds every stage up to date. `dvc repro --force` retrains
everything (about 5 minutes on a laptop CPU, mostly the LSTM).

## Layout

```text
conf/                 Hydra configuration: the only place where parameters live
  config.yaml         seed, paths, split, MLflow, quality gate
  pipeline.yaml       read by dvc.yaml: preprocessing choice, list of models
  preprocess/         lemma (default), stem, raw
  features/tfidf.yaml TF-IDF settings
  model/              logreg, naive_bayes, lstm, bert
src/
  validate.py         Pandera schema on the raw data; stops the pipeline on failure
  prepare.py          clean the texts, stratified train/test split -> data/processed/
  features.py         TF-IDF fitted on train -> data/features/
  train.py            train one model, test it, log the run to MLflow -> models/, reports/<model>/
  evaluate.py         metrics table, confusion matrices, word clouds, errors -> reports/
  quality_gate.py     fails the pipeline if the best model is below the threshold
  train_bert.py       DistilBERT, run once outside the pipeline
  deduplicate.py      builds data v2
  trace_run.py        from an MLflow run back to its commit and data version
dvc.yaml, dvc.lock    the pipeline and the hashes of its last run
data/raw/             bbc-text.csv, versioned by DVC (bbc-text.csv.dvc is in Git)
data/sample/          100 articles committed for the tests
scripts/              run_experiments.sh: every experiment of the report
docs/                 results.md (analysis) and evidence/ (command logs for the report)
legacy/               the original scripts, unchanged
```

## Hydra: run a stage by hand

Each stage is a Hydra app and also runs outside DVC. Any value can be changed on the command
line, and `--multirun` sweeps several values:

```bash
python src/train.py model=logreg model.C=2
python src/train.py --multirun model=logreg model.C=0.5,2,8
python src/prepare.py preprocess=stem
```

A sweep is shown in `docs/evidence/07`. These commands overwrite the outputs of the pipeline;
`dvc repro` puts the committed ones back.

Each run writes its resolved configuration to `outputs/<date>/<time>/.hydra/` (or
`multirun/...`); the same files are logged with the run in MLflow under `hydra/`.

## DVC pipeline

```text
bbc-text.csv.dvc -> validate -> prepare -> features -> train@logreg      -> evaluate -> quality_gate
                                       \            -> train@naive_bayes ->
                                        \---------> -> train@lstm        ->
```

`dvc dag` draws it (`docs/evidence/00_dvc_dag.txt`). `dvc repro` reruns only the stages whose
inputs changed (`docs/evidence/01-03`).

**How Hydra and DVC are connected.** Each stage reads its parameters from `conf/` through
Hydra, and `dvc.yaml` lists, under `params`, the config keys or files the stage reads:
`prepare` reads `seed`, `data`, `split` and the chosen `conf/preprocess/<name>.yaml`;
`features` reads `conf/features/tfidf.yaml`; `train@<model>` reads `seed`, `data` and
`conf/model/<model>.yaml`. DVC stores these values in `dvc.lock`, so changing
`conf/model/naive_bayes.yaml:alpha` reruns only `train@naive_bayes` and what comes after.
Choices that pick a config group (which preprocessing, which models) are in
`conf/pipeline.yaml`; `dvc.yaml` reads it with `vars` and passes them as command-line
overrides: `python src/train.py model=${key} preprocess=${preprocess}`.

**Validation (Pandera).** `validate` checks that texts are non-empty strings, labels are one
of the five classes, and nothing is missing. On failure it writes the failing rows to
`reports/validation.json` and exits with code 1, so `dvc repro` stops before training
(`docs/evidence/04`).

**Quality gate.** The last stage fails when the best test accuracy is below 0.95, the weakest
reference score of the legacy scripts (Naive Bayes, 94.97%): a change must not make us worse
than what we inherited.

## MLflow

Runs go to `MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5001`). If the server is not
reachable, they go to `sqlite:///mlflow.db` in the project, so the pipeline still runs
(`mlflow ui --backend-store-uri sqlite:///mlflow.db` to browse it).

Each training run logs its parameters, accuracy and macro F1, the confusion matrix and word
clouds (`plots/`), the model, its Hydra config (`hydra/`), and the LSTM training curves. Its
tags link it to the code and the data: `git_sha` and `data_hash` (the md5 DVC writes in
`data/raw/bbc-text.csv.dvc`), plus `git_dirty` (true if code or configuration had uncommitted
changes) and `dvc_exp` inside `dvc exp run`.

Way back from a run to its code and data (`docs/evidence/09`):

```bash
python src/trace_run.py <run_id>          # or: --best logreg
```

## Data versions

| Tag       | Rows  | Content                                                       |
| --------- | ----- | ------------------------------------------------------------- |
| `data-v1` | 2,225 | the dataset as provided                                       |
| `data-v2` | 2,126 | 99 duplicated articles removed (`python src/deduplicate.py`)  |

```bash
git checkout data-v1 && dvc checkout     # go back to v1
git checkout main && dvc checkout        # back to the latest version
```

Restoring from the remote after deleting the local copies: `docs/evidence/06`.

## Experiments

`bash scripts/run_experiments.sh` runs every experiment of the report with `dvc exp run -S`
and prints the `dvc exp show` table (`docs/evidence/08`). One experiment by hand:

```bash
dvc exp run -S conf/model/logreg.yaml:C=2
dvc exp show --only-changed
```

## BERT (outside the pipeline)

```bash
pip install -r requirements-bert.txt
python src/train_bert.py model=bert
```

DistilBERT is fine-tuned once, on the same split as the pipeline, and recorded in MLflow (tag
`pipeline=outside dvc`) and in `reports/bert/metrics.json`. It is not a DVC stage: it would
double the time of every `dvc repro`, make the pipeline download weights from the Hugging Face
Hub, and its 255 MB model would bloat the DVC remote. The model stays in `models/bert/`, which
is neither in Git nor in the DVC remote.

## Tests

```bash
pytest              # unit tests + an end-to-end run on data/sample/
ruff check src tests
```

## Results (data v2, test set of 532 articles)

| Model                             | Accuracy | Macro F1 | Legacy reference |
| --------------------------------- | -------- | -------- | ---------------- |
| Logistic Regression (C=8)         | 97.93%   | 97.85%   | 96.58%           |
| Multinomial NB (alpha=0.01)       | 97.93%   | 97.82%   | 94.97%           |
| BiLSTM                            | 95.68%   | 95.46%   | 99.22%           |
| DistilBERT (outside the pipeline) | 98.50%   | 98.50%   | 99.60%           |

Analysis, experiments, error analysis and limits: [docs/results.md](docs/results.md).

## Changes from the legacy scripts

- Every parameter is in `conf/`; nothing is hard-coded.
- TF-IDF and the LSTM vocabulary are fitted on the training set only (the legacy LSTM
  tokenizer saw the test texts), and the LSTM stops early on a validation split of the
  training set (the legacy script used the test set, which inflates its 99.22%).
- The LSTM is a PyTorch port of the Keras model, with smaller default sizes to run on a CPU.
