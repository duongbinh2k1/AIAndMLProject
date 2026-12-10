#!/usr/bin/env bash
# Run the experiments of the report with `dvc exp run`, then print the comparison table.
# Every experiment starts from the committed state, so each one changes only what it names.
# Runs are also logged to MLflow, tagged with the experiment name (tag `dvc_exp`).
#
# Usage: bash scripts/run_experiments.sh            (about 30 minutes on a laptop CPU)
set -euo pipefail
cd "$(dirname "$0")/.."

reset() {
  git restore --source=HEAD --staged --worktree conf data/raw/bbc-text.csv.dvc dvc.lock reports
  dvc checkout -q --force  # outputs are always rebuildable
}

experiment() {  # experiment <name> [dvc exp run options...]
  local name=$1
  shift
  reset
  dvc exp remove "$name" >/dev/null 2>&1 || true
  echo "=== $name: $*"
  dvc exp run -n "$name" "$@"
}

# Classical models: 3 values of their main hyperparameter (the committed value is the 4th).
for c in 0.5 8 32; do experiment "logreg-C$c" -S "conf/model/logreg.yaml:C=$c"; done
for a in 0.01 0.1 0.3; do experiment "nb-alpha$a" -S "conf/model/naive_bayes.yaml:alpha=$a"; done

# LSTM: two hyperparameters, hidden size and spatial dropout.
experiment lstm-h64 -S conf/model/lstm.yaml:hidden=64
experiment lstm-sd0.5 -S conf/model/lstm.yaml:spatial_dropout=0.5
experiment lstm-h64-sd0.5 -S conf/model/lstm.yaml:hidden=64 -S conf/model/lstm.yaml:spatial_dropout=0.5

# Features and preprocessing.
experiment tfidf-unigram -S conf/features/tfidf.yaml:ngram_max=1
experiment prep-stem -S conf/pipeline.yaml:preprocess=stem
experiment prep-raw -S conf/pipeline.yaml:preprocess=raw

# Data version: the same code on data v1 (with duplicates).
reset
dvc exp remove data-v1 >/dev/null 2>&1 || true
git checkout data-v1 -- data/raw/bbc-text.csv.dvc
dvc pull -q --force data/raw/bbc-text.csv.dvc  # v1 may only be on the remote
echo "=== data-v1"
dvc exp run -n data-v1

reset
dvc exp show --md --drop '.*' \
  --keep 'Experiment|^(logreg|naive_bayes|lstm)\.(accuracy|f1_macro)$|^(C|alpha|hidden|spatial_dropout|ngram_max|preprocess)$'
