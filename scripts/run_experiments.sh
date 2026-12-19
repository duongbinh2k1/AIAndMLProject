#!/usr/bin/env bash
# Run the experiments of the report with `dvc exp run`, then print the comparison table.
# Each experiment starts from the committed state and changes only what it names.
# Runs are also in MLflow, tagged with the experiment name (tag `dvc_exp`).
#
# Usage: bash scripts/run_experiments.sh      (about 40 minutes on a laptop CPU)
set -euo pipefail
cd "$(dirname "$0")/.."

experiment() {  # experiment <name> [dvc exp run options...]
  git restore --source=HEAD --staged --worktree conf data/raw/bbc-text.csv.dvc dvc.lock reports
  dvc checkout -q --force
  dvc exp remove "$1" >/dev/null 2>&1 || true
  echo "=== $*"
  dvc exp run -n "$@"
}

# Hyperparameters (the committed values are C=8, alpha=0.01, hidden=128, spatial_dropout=0.5).
for c in 0.5 2 32; do experiment "logreg-C$c" -S "conf/model/logreg.yaml:C=$c"; done
for a in 0.1 0.3 1.0; do experiment "nb-alpha$a" -S "conf/model/naive_bayes.yaml:alpha=$a"; done
experiment lstm-hidden64 -S conf/model/lstm.yaml:hidden=64
experiment lstm-sdrop0.8 -S conf/model/lstm.yaml:spatial_dropout=0.8

# Features and preprocessing.
experiment tfidf-unigram -S conf/features/tfidf.yaml:ngram_max=1
experiment prep-stem -S conf/pipeline.yaml:preprocess=stem
experiment prep-raw -S conf/pipeline.yaml:preprocess=raw

# Data version: the same code on data v1 (with duplicates).
git checkout data-v1 -- data/raw/bbc-text.csv.dvc
dvc pull -q --force data/raw/bbc-text.csv.dvc  # v1 may only be on the remote
dvc exp remove data-v1 >/dev/null 2>&1 || true
echo "=== data-v1"
dvc exp run -n data-v1

git restore --source=HEAD --staged --worktree conf data/raw/bbc-text.csv.dvc dvc.lock reports
dvc checkout -q --force
dvc exp show --md --drop '.*' \
  --keep 'Experiment|\.(accuracy|f1_macro)$|^(C|alpha|hidden|spatial_dropout|ngram_max|preprocess)$'
