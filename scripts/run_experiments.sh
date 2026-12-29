#!/usr/bin/env bash
# Run all the experiments of the report (about 35 minutes on a CPU).
# They start from the configuration of commit c689219: git checkout c689219 first.
set -euo pipefail

reset() {
  git restore --source=HEAD --staged --worktree conf data/raw/bbc-text.csv.dvc dvc.lock reports
  dvc checkout -q --force
}

experiment() {
  reset
  echo "=== $*"
  dvc exp run -n "$@"
}

for c in 0.5 2 32; do experiment "logreg-C$c" -S "conf/model/logreg.yaml:C=$c"; done
for a in 0.1 0.3 1.0; do experiment "nb-alpha$a" -S "conf/model/naive_bayes.yaml:alpha=$a"; done
experiment lstm-hidden128 -S conf/model/lstm.yaml:hidden=128
experiment lstm-sdrop0.8 -S conf/model/lstm.yaml:spatial_dropout=0.8
experiment tfidf-unigram -S conf/features/tfidf.yaml:ngram_max=1
experiment prep-stem -S conf/pipeline.yaml:preprocess=stem
experiment prep-raw -S conf/pipeline.yaml:preprocess=raw

# Same code on data v1
reset
git checkout data-v1 -- data/raw/bbc-text.csv.dvc
dvc pull -q --force data/raw/bbc-text.csv.dvc
dvc exp run -n data-v1

reset
dvc exp show --md --drop '.*' \
  --keep 'Experiment|.*\.(accuracy|f1_macro)|^(C|alpha|hidden|spatial_dropout|ngram_max|preprocess)$'
