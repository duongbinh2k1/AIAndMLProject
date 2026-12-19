#!/usr/bin/env bash
# Run the experiments of the report with `dvc exp run`, then print the comparison table.
# Every experiment starts from the committed state, so each one changes only what it names.
# Runs are also logged to MLflow, tagged with the experiment name (tag `dvc_exp`).
#
# Usage: bash scripts/run_experiments.sh            (about 50 minutes on a laptop CPU)
set -euo pipefail
cd "$(dirname "$0")/.."

reset() {
  git restore --source=HEAD --staged --worktree conf data/raw/bbc-text.csv.dvc dvc.lock reports
  dvc checkout -q --force  # outputs are always rebuildable
}

# Columns of the final table: selection scores, test scores, and the parameters we vary.
COLUMNS_KEPT='Experiment|^(logreg|naive_bayes|lstm)\.(cv_accuracy|val_accuracy|accuracy|f1_macro)$'
COLUMNS_KEPT+='|^(C|alpha|hidden|spatial_dropout|ngram_max|preprocess)$'

experiment() {  # experiment <name> [dvc exp run options...]
  local name=$1
  shift
  reset
  dvc exp remove "$name" >/dev/null 2>&1 || true
  echo "=== $name: $*"
  dvc exp run -n "$name" "$@"
}

# Hyperparameters are compared on their selection score, computed on the training set only:
# cv_accuracy (5-fold CV) for the TF-IDF models, val_accuracy for the LSTM. The committed
# value is part of each grid; DVC reuses its cached results.
for c in 0.5 2 8 32; do experiment "logreg-C$c" -S "conf/model/logreg.yaml:C=$c"; done
for a in 0.01 0.1 0.3 1.0; do experiment "nb-alpha$a" -S "conf/model/naive_bayes.yaml:alpha=$a"; done

# LSTM: two hyperparameters, hidden size x spatial dropout.
for h in 64 128; do
  for sd in 0.5 0.8; do
    experiment "lstm-h$h-sd$sd" -S "conf/model/lstm.yaml:hidden=$h" \
      -S "conf/model/lstm.yaml:spatial_dropout=$sd"
  done
done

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
dvc exp show --md --drop '.*' --keep "$COLUMNS_KEPT"
