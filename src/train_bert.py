"""Fine-tune DistilBERT once, outside the DVC pipeline, and record the run in MLflow.

Why outside the pipeline: it takes about 10 minutes on a laptop CPU (twice the whole
pipeline), downloads its pretrained weights from the Hugging Face Hub, and the fine-tuned
model weighs 255 MB. As a stage it would slow every `dvc repro`, need the network, and bloat
the DVC remote. Its run is recorded instead: params, metrics, plots and tags in MLflow, and
reports/bert/metrics.json in Git.

It uses the same train/test split as the pipeline (prepare.split, same seed), on the raw
texts: BERT has its own tokenizer and was pretrained on natural sentences, not on lemmas.

Usage: python src/train_bert.py model=bert
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import mlflow
import numpy as np
from omegaconf import DictConfig, OmegaConf

from common import LABEL, TEXT, model_dir, read_raw, report_dir, save_json, set_seed
from metrics import compute_metrics
from prepare import split
from tracking import flatten, run_tags, setup_mlflow
from train import log_plots


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    os.environ.setdefault("HF_HOME", str(Path(cfg.paths.hf_cache).resolve()))  # stay in project
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    p, labels = cfg.model, list(cfg.data.labels)
    set_seed(cfg.seed)
    torch.set_num_threads(p.threads)
    train, test = split(read_raw(cfg), cfg)  # same split as the pipeline, raw texts

    tokenizer = AutoTokenizer.from_pretrained(p.pretrained)
    model = AutoModelForSequenceClassification.from_pretrained(p.pretrained, num_labels=len(labels))

    def encode(df):
        return tokenizer(
            df[TEXT].tolist(),
            truncation=True,
            max_length=p.max_len,
            padding="max_length",
            return_tensors="pt",
        )

    x_train, x_test = encode(train), encode(test)
    y_train = torch.tensor(train[LABEL].map({label: i for i, label in enumerate(labels)}).values)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    # Usual BERT fine-tuning schedule: linear warm-up, then linear decay to 0.
    steps = p.epochs * -(-len(y_train) // p.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(p.warmup_ratio * steps), steps)

    setup_mlflow(cfg)
    with mlflow.start_run(run_name="bert-raw"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tags(
            {**run_tags(cfg), "preprocess": "none (raw text)", "pipeline": "outside dvc"}
        )
        for epoch in range(p.epochs):
            model.train()
            total = 0.0
            for idx in torch.randperm(len(y_train)).split(p.batch_size):
                loss = model(
                    input_ids=x_train["input_ids"][idx],
                    attention_mask=x_train["attention_mask"][idx],
                    labels=y_train[idx],
                ).loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += loss.item() * len(idx)
            mlflow.log_metric("train_loss", total / len(y_train), step=epoch)
            print(f"epoch {epoch + 1}: train_loss={total / len(y_train):.4f}")

        model.eval()
        with torch.no_grad():
            pred_ids = torch.cat(
                [
                    model(
                        input_ids=x_test["input_ids"][idx],
                        attention_mask=x_test["attention_mask"][idx],
                    ).logits.argmax(1)
                    for idx in torch.arange(len(test)).split(p.batch_size)
                ]
            )
        y_pred = np.array(labels)[pred_ids.numpy()]
        metrics = compute_metrics(test[LABEL], y_pred)
        mlflow.log_metrics(metrics)
        save_json(metrics, report_dir(cfg, "bert") / "metrics.json")
        log_plots(cfg, train, test, y_pred, "bert (raw text)")
        model.save_pretrained(model_dir(cfg))  # local only: not in Git, not in the DVC remote
    print(f"bert: {metrics}")


if __name__ == "__main__":
    main()
