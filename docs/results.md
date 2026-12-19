# Experiments and results

Seed 42, stratified 75/25 split. On data v2 (2,126 articles) the test set has 532 articles:
one article is about 0.19 points of accuracy. Full table of the experiments:
`docs/evidence/08_experiments.txt` (`dvc exp show`); every run is also in MLflow, tagged with
its experiment name (`dvc_exp`).

## 1. Hyperparameters (data v2, lemma, TF-IDF on uni+bigrams)

| Model and parameter        | Values tried                    | Test accuracy (%)             | Kept     |
| -------------------------- | ------------------------------- | ----------------------------- | -------- |
| LogReg `C`                 | 0.5, 2, **8**, 32               | 96.62, 97.74, **97.93**, 97.93 | C=8      |
| Naive Bayes `alpha`        | **0.01**, 0.1, 0.3, 1.0         | **97.93**, 96.80, 96.24, 94.74 | 0.01     |
| LSTM `hidden`              | 64, **128**                     | 93.61, **95.68**               | 128      |
| LSTM `spatial_dropout`     | **0.5**, 0.8                    | **95.68**, 94.92               | 0.5      |

- LogReg: weak regularisation helps (many TF-IDF features, few documents, the classes are
  almost linearly separable); beyond C=8 nothing changes.
- Naive Bayes is the most sensitive: the default `alpha=1` smooths too much when most
  features (bigrams) appear in few documents.
- LSTM: 64 units are not enough; the legacy dropout 0.8 is too strong for our smaller model.

## 2. Features and preprocessing

| Change                            | LogReg | NB    | LSTM  |
| --------------------------------- | ------ | ----- | ----- |
| committed: lemma, uni+bigrams     | 97.93  | 97.93 | 95.68 |
| unigrams only                     | 98.12  | 96.62 | 95.68 |
| stem instead of lemma             | 97.93  | 97.93 | 94.36 |
| raw (stop words kept, no lemma)   | 97.93  | 97.56 | 94.17 |

- Unigrams help LogReg by one article but cost Naive Bayes seven: TF-IDF is shared by both
  models, so we keep uni+bigrams.
- Lemma is the best or tied for every model. Removing stop words matters most for the LSTM:
  its input is cut at 400 words, and stop words take room in that window.

## 3. Data versions (`docs/evidence/05`)

| Data                            | LogReg | NB    | LSTM  |
| ------------------------------- | ------ | ----- | ----- |
| v1: 2,225 rows, 99 duplicates   | 97.31  | 98.38 | 93.72 |
| v2: 2,126 rows, deduplicated    | 97.93  | 97.93 | 95.68 |

In v1 some duplicated articles are on both sides of the split: the model is partly tested on
articles it has seen. Naive Bayes with little smoothing memorises word combinations and
profits most (98.38 on v1). v2 gives the more honest score and is the version we keep.

## 4. Final models

| Model                             | Accuracy | Macro F1 | Legacy reference |
| --------------------------------- | -------- | -------- | ---------------- |
| Logistic Regression (C=8)         | 97.93%   | 97.85%   | 96.58%           |
| Multinomial NB (alpha=0.01)       | 97.93%   | 97.82%   | 94.97%           |
| BiLSTM (128 units)                | 95.68%   | 95.46%   | 99.22%           |
| DistilBERT (outside the pipeline) | 98.50%   | 98.50%   | 99.60% (BERT)    |

- The legacy LSTM score is optimistic: the script picked its best epoch on the test set
  (`validation_data=(XX_test, y_test)`) and fitted its tokenizer on the test texts. Here early
  stopping uses 10% of the training set.
- DistilBERT (2 epochs, 256 word pieces, raw text) is the best model. Why it runs outside the
  pipeline: see the README.

## 5. Error analysis (`reports/errors.csv`)

F1 per class:

| Class         | LogReg | NB    | LSTM  |
| ------------- | ------ | ----- | ----- |
| business      | 0.965  | 0.968 | 0.953 |
| entertainment | 0.972  | 0.978 | 0.967 |
| politics      | 0.990  | 0.990 | 0.940 |
| sport         | 1.000  | 1.000 | 0.988 |
| tech          | 0.966  | 0.955 | 0.924 |

- Sport is perfect or nearly: its vocabulary (clubs, matches, players) is specific.
- Most errors are between **business and tech** (companies, markets and products are shared
  topics); the LSTM also sends politics articles to business.
- LogReg and NB make 11 errors each, 8 of them the same; the LSTM makes 23.
- 3 articles are wrong for all three models, and are ambiguous: card fraud on the web
  (business, predicted tech), a video game maker fighting to survive (tech, predicted
  business), a play banned by a government (entertainment, predicted politics).

## 6. Limits

- One split and one seed: differences of one or two articles (0.2-0.4 points) are not
  significant.
- Hyperparameters were compared on the test set (`dvc exp show`), so the scores of the kept
  configuration are slightly optimistic. Cross-validation on the training set would avoid it.
- Hyperparameters were changed one at a time, not jointly.
- One preprocessing is shared by all models, and one TF-IDF by both classical models.
