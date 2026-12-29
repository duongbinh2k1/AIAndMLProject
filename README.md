# BBC news classification

MLOps project, USTH ICT M2 2026. News articles are classified into five topics (business,
entertainment, politics, sport, tech) with Logistic Regression, Naive Bayes, an LSTM and
DistilBERT. Tools: Git, Hydra, DVC, MLflow and Pandera.

## Rebuild everything

1. Clone the repository and install the environment

```bash
git clone https://github.com/duongbinh2k1/MLOpsProject.git
cd MLOpsProject
conda create -n mlops python=3.11 -y
conda activate mlops
pip install -r requirements.txt
```

2. Start MLflow in another terminal (optional: without a server, the runs go to `mlflow.db`)

```bash
mkdir -p .mlflow
mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///.mlflow/mlflow.db --artifacts-destination .mlflow/artifacts
```

3. Restore the data. Download the DVC remote folder
([bbc-dvc-storage.zip](https://drive.google.com/file/d/1L5fABhLHd-h6m0mblXsNgDjcoCvqfm_x/view), 81 MB),
unzip it, then give its path:

```bash
dvc remote add --local -d storage /path/to/bbc-dvc-storage
dvc pull
```

4. Rebuild the models

```bash
dvc repro
```

After `dvc pull` everything is up to date, so `dvc repro` skips all the stages.
`dvc repro --force` trains the models again (about 5 minutes on a CPU). It needs the network the first
time, to download the NLTK stop words and WordNet.

## Files

| Path                      | Content                                                    |
| ------------------------- | ---------------------------------------------------------- |
| `conf/`                   | parameters (Hydra), one file per model                     |
| `dvc.yaml`, `dvc.lock`    | pipeline                                                   |
| `src/`                    | one script per stage                                       |
| `src/train_bert.py`       | BERT, outside the pipeline                                 |
| `src/deduplicate.py`      | creates data v2                                            |
| `src/trace_run.py`        | finds the code and data of an MLflow run                   |
| `scripts/`                | `run_experiments.sh`, all the experiments                  |
| `reports/`                | metrics (Git) and plots (DVC)                              |
| `docs/evidence/`          | outputs of the commands shown in the report                |
| `data/raw/*.dvc`          | pointer to the dataset                                     |
| `data/sample/`            | 100 articles for the tests                                 |
| `legacy/`                 | scripts given at the start                                 |

## Usage

```bash
python src/train.py model=logreg model.C=2                     # one run
python src/train.py --multirun model=logreg model.C=0.5,2,8    # sweep
dvc exp run -S conf/model/logreg.yaml:C=2                      # DVC experiment
dvc exp show
python src/trace_run.py <run_id>                               # from a run to its code and data
pytest
```

`src/train.py` uses the data that is already prepared, so only the model can be changed on its command
line. For the preprocessing, edit `preprocess` in `conf/pipeline.yaml` and run `dvc repro`. A direct run
replaces the model in `models/`: `dvc repro` puts the committed one back.

The experiments of the report were run from commit `c689219` with `scripts/run_experiments.sh`. DVC keeps
experiments on the machine where they ran, so their table is in `docs/evidence/08_experiments.txt`.

## Data versions

| Tag       | Rows  | Data                        |
| --------- | ----- | --------------------------- |
| `data-v1` | 2,225 | original dataset            |
| `data-v2` | 2,126 | duplicated texts removed    |

```bash
git checkout data-v1 && dvc pull data/raw/bbc-text.csv.dvc
git checkout main && dvc pull
```

The zipped remote contains both versions of the raw data and the results of `main` and `data-v2`. The
models of older commits are not in it, `dvc repro` trains them again.

## BERT

```bash
pip install -r requirements-bert.txt
python src/train_bert.py model=bert
```

BERT is trained once, outside the pipeline, and its run is recorded in MLflow. As a stage it
would make `dvc repro` more than twice as long and need a download from Hugging Face. The model
(255 MB) is saved in `models/bert` and in MLflow, but it is not in the DVC remote.

## Results

Test set of data v2 (532 articles).

| Model               | Accuracy | Macro F1 | Reference accuracy |
| ------------------- | -------- | -------- | ------------------ |
| Logistic Regression | 97.93%   | 97.85%   | 96.58%             |
| Naive Bayes         | 97.93%   | 97.82%   | 94.97%             |
| LSTM                | 97.37%   | 97.26%   | 99.22%             |
| DistilBERT          | 98.50%   | 98.45%   | 99.60%             |

The reference LSTM chose its best epoch on the test set. Here it is chosen on a part of the
train set.
