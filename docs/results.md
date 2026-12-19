# Experiments and results

All numbers: seed 42, data v2 (2,126 articles), stratified 75/25 split, test set of 532
articles. One test article is about 0.19 points of accuracy.

## 0. Protocol: choose on the training set, report on the test set

Every configuration gets two kinds of scores:

- a **selection score**, computed on the training set only: 5-fold cross-validation accuracy
  (`cv_accuracy`, the TF-IDF vectorizer is refitted inside each fold) for Logistic Regression
  and Naive Bayes, accuracy on a 10% validation split of the training set (`val_accuracy`)
  for the LSTM;
- a **test score** (`accuracy`, `f1_macro`), reported but never used to choose.

Choosing on the test set would be data leakage: the test score of the chosen configuration
would be optimistic. Full table of the 16 experiments: `docs/evidence/08_experiments.txt`
(`dvc exp show`). Every run is also in MLflow (experiment `bbc-classification`), tagged with
its DVC experiment name (`dvc_exp`).

## 1. Hyperparameters

| Model and parameter | Values                     | Selection score (train)        | Test accuracy               | Chosen      |
| ------------------- | -------------------------- | ------------------------------ | --------------------------- | ----------- |
| LogReg `C`          | 0.5, 2, 8, 32              | CV 96.30, 97.55, 97.68, 97.74  | 96.62, 97.74, 97.93, 97.93  | C=32        |
| NB `alpha`          | 0.01, 0.1, 0.3, 1.0        | CV 97.37, 97.11, 96.17, 93.66  | 97.93, 96.80, 96.24, 94.74  | alpha=0.01  |
| LSTM `hidden` x `spatial_dropout` | (64, 0.5), (64, 0.8), (128, 0.5), (128, 0.8) | val 94.38, 95.00, 96.88, 96.88 | 93.61, 94.74, 95.68, 94.92 | (128, 0.5) |

(TF-IDF on uni+bigrams, lemma preprocessing, as in the committed configuration of that time.)

- LogReg: weak regularisation helps; beyond C=8 the scores barely move (the CV standard
  deviation is 0.65 points, larger than the gap between C=8 and C=32). With 277k TF-IDF
  features for 1.6k documents the classes are almost linearly separable.
- Naive Bayes is the most sensitive model: the default `alpha=1` smooths too much when most
  features (bigrams) appear in few documents. With `alpha=0.01` it matches LogReg.
- LSTM: halving the hidden size costs accuracy. With 128 units, spatial dropout 0.5 and 0.8
  tie on validation accuracy (same number of correct articles out of 160); we kept 0.5, whose
  validation loss at the best epoch is lower (0.131 vs 0.132). On such a small validation set
  the choice is fragile.

## 2. Features and preprocessing

| Change (other settings chosen above) | LogReg CV / test | NB CV / test  | LSTM val / test |
| ------------------------------------ | ---------------- | ------------- | --------------- |
| lemma, uni+bigrams                   | 97.68 / 97.93    | 97.37 / 97.93 | 96.88 / 95.68   |
| lemma, unigrams only                 | **97.87** / 98.12 | **97.55** / 96.62 | (unchanged) |
| stem instead of lemma                | 97.62 / 97.93    | 97.30 / 97.93 | 96.88 / 94.36   |
| raw (stop words kept, no lemma)      | 97.43 / 97.93    | 97.11 / 97.56 | 93.75 / 94.17   |

- **Unigrams** beat uni+bigrams in cross-validation for both TF-IDF models, so we switched to
  `ngram_max=1`, then reran the pipeline (final LogReg with C=32 and unigrams: CV 97.99).
- This is where the protocol matters: on the test set, Naive Bayes with unigrams is *worse*
  (96.62 vs 97.93). Had we chosen on the test set we would have kept bigrams. The
  cross-validation estimate uses 5 x 319 held-out articles instead of 532 seen once, and the two
  disagree by about one CV standard deviation: the difference is mostly noise, and the honest
  report is the test score of the configuration chosen without looking at it.
- Preprocessing: lemma is the best or tied for every model. Removing stop words matters most
  for the LSTM (its input is cut at 400 words, and stop words take room in that window).

## 3. Data versions (same code, `dvc exp run` on each data version)

| Data                           | LogReg CV / test | NB CV / test  | LSTM val / test |
| ------------------------------ | ---------------- | ------------- | --------------- |
| v1: 2,225 rows (99 duplicates) | 97.72 / 97.31    | 97.54 / 98.38 | 94.61 / 93.72   |
| v2: 2,126 rows, deduplicated   | 97.68 / 97.93    | 97.37 / 97.93 | 96.88 / 95.68   |

(settings: C=8, alpha=0.01, uni+bigrams, lemma.)

With v1, some duplicated articles are on both sides of the split (and of the CV folds): the
model is partly tested on articles it has seen. Naive Bayes with little smoothing memorises
specific word combinations and profits most (98.38 on v1). v2 gives the more honest estimate,
and is the version we keep: the choice of data is made for correctness, not for the score.

The chain is deterministic on CPU: rerunning an experiment on the same code, data and
parameters gives the same scores to the last digit (e.g. the `data-v1` experiment of the
first grid reproduced the `baseline` tag hours later).

## 4. Final models

| Model                             | Selection score | Test accuracy | Test macro F1 | Legacy reference |
| --------------------------------- | --------------- | ------------- | ------------- | ---------------- |
| Logistic Regression (C=32)        | CV 97.99        | 98.12%        | 98.10%        | 96.58%           |
| Multinomial NB (alpha=0.01)       | CV 97.55        | 96.62%        | 96.47%        | 94.97%           |
| BiLSTM (128 units, dropout 0.5)   | val 96.88       | 95.68%        | 95.46%        | 99.22%           |
| DistilBERT (outside the pipeline) | val 98.12       | **98.87%**    | **98.87%**    | 99.60% (BERT)    |

- The legacy LSTM reference is optimistic: the legacy script picked its best epoch on the test
  set (`validation_data=(XX_test, y_test)` with checkpointing on `val_acc`) and fitted its
  tokenizer on all texts, test included.
- DistilBERT (3 epochs, 256 word pieces, raw text, best epoch 2 on validation) is the best
  model, 0.75 points above LogReg: 6 errors instead of 10. It reads the uncleaned text: its
  tokenizer and pretraining rely on natural sentences, not on lemmas.

### Why BERT is outside the DVC pipeline

`src/train_bert.py` is run once by hand (`python src/train_bert.py model=bert`) and its run is
recorded in MLflow (tags `pipeline=outside dvc`, `git_sha`, `data_hash`; parameters, per-epoch
curves, confusion matrix) and in `reports/bert/` in Git. We did not make it a DVC stage because:

- it takes about 11 minutes on an 8-core CPU, twice the whole pipeline, and every rebuild of
  the chain (by us or by the grader) would pay it;
- it downloads its pretrained weights from the Hugging Face Hub: the pipeline would depend on
  the network and on an external service;
- the fine-tuned model weighs 255 MB, which would bloat the DVC remote. It is kept locally in
  `models/bert/` and is not in the remote.

It uses the same train/test split as the pipeline (`prepare.split`, same seed), checked by an
assertion, so its test score is comparable.

## 5. Error analysis (final models)

F1 per class:

| Class         | LogReg | NB    | LSTM  | DistilBERT |
| ------------- | ------ | ----- | ----- | ---------- |
| business      | 0.965  | 0.957 | 0.953 | 0.976      |
| entertainment | 0.973  | 0.962 | 0.967 | 0.995      |
| politics      | 0.985  | 0.960 | 0.940 | 0.990      |
| sport         | 1.000  | 0.996 | 0.988 | 1.000      |
| tech          | 0.983  | 0.949 | 0.924 | 0.983      |

- Sport is (almost) perfect for every model: its vocabulary (clubs, matches, player names) is
  specific.
- **Business** is the hardest class and the most frequent confusion is business <-> tech or
  politics (`reports/error_pairs.csv`): companies, markets, products and regulation are shared
  topics.
- LogReg makes 10 errors, NB 18, the LSTM 23, DistilBERT 6. LogReg and NB share 8 errors; only
  2 of DistilBERT's 6 errors are also LogReg errors.
- 4 articles are misclassified by the three pipeline models, and they are arguably ambiguous:
  EU fraud controls (labelled politics, predicted business), McDonald's sponsoring an MTV show
  (labelled business, predicted entertainment), a video game maker put up for sale (labelled
  tech, predicted business), a play banned by a government (labelled entertainment, predicted
  politics). Part of the remaining error is label ambiguity rather than model error.

## 6. Limits

- One train/test split and one seed. The gaps between the best configurations (0.1 to 0.5
  points) are within the CV standard deviation (0.65 points): rankings between close
  configurations are not significant. Repeated CV or several seeds would give intervals.
- The hyperparameters were tuned one at a time (C, then alpha, then n-grams...), not jointly:
  the final combination (C=32 with unigrams) was only evaluated at the end.
- The LSTM is selected on 160 validation articles (1 article = 0.6 points), with one seed: two
  of its configurations tie.
- One preprocessing choice is shared by all models of the pipeline, while the LSTM would
  prefer slightly different settings.
- DistilBERT was trained once (one seed, 3 epochs, no hyperparameter search).
