# Experiments and results

All numbers: seed 42, stratified 75/25 split, test set of 532 articles (data v2) or 557
(data v1). One article is about 0.19 points of accuracy, so differences below ~0.4 points
are within one or two articles and should not be over-interpreted.

Full table: `docs/evidence/08_experiments.txt` (`dvc exp show`). Every run is also in MLflow
(experiment `bbc-classification`), tagged with its DVC experiment name (`dvc_exp`).

## 1. Hyperparameters

| Model         | Values tried (committed default in bold)          | Accuracy                          | Kept   |
| ------------- | ------------------------------------------------- | --------------------------------- | ------ |
| LogReg `C`    | 0.5, **2**, 8, 32                                 | 96.62, 97.74, 97.93, 97.93        | C=8    |
| NB `alpha`    | 0.01, 0.1, 0.3, **1.0**                           | 97.93, 96.80, 96.24, 94.74        | 0.01   |
| LSTM `hidden` x `spatial_dropout` | (128, **0.8**), (64, 0.8), (128, 0.5), (64, 0.5) | 94.92, 94.74, 95.68, 93.61 | 128, 0.5 |

- LogReg: weak regularisation helps. Beyond C=8 nothing changes: with 277k TF-IDF features
  and 1.6k documents the classes are already linearly separable.
- Naive Bayes is the most sensitive model: the default `alpha=1` smooths too much when the
  vocabulary is this large (most bigrams appear in few documents). With `alpha=0.01` it
  matches LogReg.
- LSTM: the legacy spatial dropout of 0.8 slows learning; 0.5 is better. Halving the hidden
  size costs accuracy, more so when combined with less dropout (less regularisation and less
  capacity at the same time).

## 2. Features and preprocessing

| Change                         | LogReg | NB (alpha=1) | LSTM  |
| ------------------------------ | ------ | ------------ | ----- |
| lemma, uni+bigrams (reference) | 97.74  | 94.74        | 94.92 |
| unigrams only                  | 97.56  | 95.68        | =     |
| stem instead of lemma          | 97.56  | 94.17        | 95.86 |
| raw (no stop words, no lemma)  | 97.56  | 91.73        | 90.79 |

- Bigrams help LogReg slightly but hurt NB with `alpha=1` (more rare features to smooth).
- LogReg is robust to preprocessing. NB and LSTM depend on it: without stop-word removal NB
  loses 3 points, and the LSTM, whose input is cut at 400 words, loses 4 (stop words take
  room in the window).
- Stemming is slightly better for the LSTM (smaller vocabulary, fewer unknown words) and
  slightly worse for the TF-IDF models. The pipeline uses one preprocessing for all models;
  we keep `lemma`, best for two models out of three.

## 3. Data versions (same code, `dvc exp run` on each data version)

| Data                          | LogReg | NB    | LSTM  |
| ----------------------------- | ------ | ----- | ----- |
| v1: 2,225 rows (99 duplicates) | 97.13  | 96.23 | 94.97 |
| v2: 2,126 rows, deduplicated   | 97.74  | 94.74 | 94.92 |

With v1, some duplicated articles end up in both the training and the test set, so part of
the test set has been seen during training. That favours the model that memorises
the most specific features: Naive Bayes with smoothing loses 1.5 points once the
duplicates are gone. v2 gives the more honest estimate, and is the version we keep.

The `data-v1` experiment reproduced the results of the `baseline` tag to the last digit,
hours later and with modified code around the model (new tags, new scripts): the chain is
deterministic on CPU.

## 4. Final models (committed configuration, data v2)

| Model               | Accuracy | Macro F1 | Reference (legacy) |
| ------------------- | -------- | -------- | ------------------ |
| Logistic Regression | 97.93%   | 97.85%   | 96.58%             |
| Multinomial NB      | 97.93%   | 97.82%   | 94.97%             |
| BiLSTM              | 95.68%   | 95.46%   | 99.22%             |

The legacy LSTM reference is optimistic: the legacy script chose its best epoch on the test
set (`validation_data=(XX_test, y_test)` with checkpointing on `val_acc`) and fitted its
tokenizer on all texts. Here the test set is used once, at the end.

## 5. Error analysis

F1 per class:

| Class         | LogReg | NB    | LSTM  |
| ------------- | ------ | ----- | ----- |
| business      | 0.965  | 0.968 | 0.953 |
| entertainment | 0.972  | 0.978 | 0.967 |
| politics      | 0.990  | 0.990 | 0.940 |
| sport         | 1.000  | 1.000 | 0.988 |
| tech          | 0.966  | 0.955 | 0.924 |

- Sport is perfect for the TF-IDF models: its vocabulary (club, match, player names) is
  specific.
- Most errors are between **business and tech** (`reports/error_pairs.csv`), the two topics
  that share the most vocabulary: companies, markets, products.
- LogReg and NB make 11 errors each, 8 of them on the same articles; the LSTM makes 23.
- 3 articles are misclassified by all three models, and they are arguably ambiguous:
  card fraud on the web (labelled business, predicted tech), a video game maker put up for
  sale (labelled tech, predicted business), a play banned by a government (labelled
  entertainment, predicted politics). Some of the remaining error is label noise, not model
  error.

## 6. Limits

- One train/test split: the ranking of close configurations (C=8 vs C=32, NB vs LogReg) is
  not significant. Cross-validation or several seeds would give confidence intervals.
- Hyperparameters were chosen on the test set. A strict protocol would choose them on a
  validation split (or by cross-validation on the training set) and report the test score
  once.
- The LSTM was tuned on 4 configurations only and with one seed; it is the slowest model
  (about 4 minutes per run on CPU), which limits the search.
- One preprocessing choice is shared by all models in the pipeline.
- BERT was not run: fine-tuning it on CPU is not practical on our machine. It would be
  run once outside the pipeline and its result logged to MLflow.
