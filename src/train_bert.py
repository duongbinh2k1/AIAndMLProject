"""Fine-tune DistilBERT once, outside the DVC pipeline, and record the run in MLflow.

Why outside the pipeline: training takes about 11 minutes on an 8-core laptop CPU (twice the
whole pipeline), the model weighs 255 MB and its pretrained weights come from the Hugging Face
Hub, an external service. Inside `dvc repro` it would slow every rebuild of the chain, make it
depend on the network, and bloat the DVC remote. The run is fully recorded instead:
parameters, metrics, plots and tags in MLflow, and reports/bert/ in Git.

It uses the same train/test split as the pipeline (same function, same seed), on the raw
texts: BERT has its own tokenizer and is trained on natural text, not on lemmas.

Usage: python src/train_bert.py model=bert
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import train_test_split

from common import (
    LABEL,
    TEXT,
    load_split,
    model_dir,
    processed_path,
    read_raw,
    report_dir,
    set_seed,
)
from metrics import compute_metrics, save_json
from prepare import split
from tracking import flatten, run_tags, setup_mlflow
from train import log_plots


def encode(tokenizer, texts: pd.Series, max_len: int):
    return tokenizer(
        texts.tolist(),
        truncation=True,
        max_length=max_len,
        padding="max_length",
        return_tensors="pt",
    )


def batches(enc, labels, batch_size: int, generator=None):
    import torch

    n = len(labels)
    order = torch.randperm(n, generator=generator) if generator else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield enc["input_ids"][idx], enc["attention_mask"][idx], labels[idx]


def predict(model, enc, batch_size: int):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(enc["input_ids"]), batch_size):
            sl = slice(start, start + batch_size)
            logits = model(input_ids=enc["input_ids"][sl], attention_mask=enc["attention_mask"][sl])
            out.append(logits.logits.argmax(1))
    return torch.cat(out).numpy()


def fine_tune(cfg, fit_df, val_df, labels):
    """Return the model at its best epoch (validation accuracy) and that accuracy."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    p = cfg.model
    tokenizer = AutoTokenizer.from_pretrained(p.pretrained)
    model = AutoModelForSequenceClassification.from_pretrained(p.pretrained, num_labels=len(labels))
    label_id = {label: i for i, label in enumerate(labels)}
    fit_enc = encode(tokenizer, fit_df[TEXT], p.max_len)
    val_enc = encode(tokenizer, val_df[TEXT], p.max_len)
    fit_y = torch.tensor(fit_df[LABEL].map(label_id).to_numpy())
    val_y = val_df[LABEL].map(label_id).to_numpy()

    optimizer = torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    steps = p.epochs * -(-len(fit_y) // p.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(p.warmup_ratio * steps), steps)
    generator = torch.Generator().manual_seed(cfg.seed)
    best_acc, best_state = -1.0, None
    for epoch in range(p.epochs):
        model.train()
        total = 0.0
        for ids, mask, yb in batches(fit_enc, fit_y, p.batch_size, generator):
            loss = model(input_ids=ids, attention_mask=mask, labels=yb).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(yb)
        val_acc = float((predict(model, val_enc, p.batch_size) == val_y).mean())
        mlflow.log_metrics({"train_loss": total / len(fit_y), "val_acc": val_acc}, step=epoch)
        print(f"epoch {epoch + 1}: train_loss={total / len(fit_y):.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, tokenizer, best_acc


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.model.name != "bert":
        raise SystemExit("Run with model=bert")
    os.environ.setdefault("HF_HOME", str(Path(cfg.paths.hf_cache).resolve()))  # stay in the project
    import torch

    set_seed(cfg.seed)
    torch.set_num_threads(cfg.model.threads)
    labels = list(cfg.data.labels)
    train, test = split(read_raw(cfg), cfg)  # same split as the pipeline, raw texts
    fit_df, val_df = train_test_split(
        train, test_size=cfg.model.val_size, random_state=cfg.seed, stratify=train[LABEL]
    )

    setup_mlflow(cfg)
    with mlflow.start_run(run_name="bert-raw"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        tags = run_tags(cfg, processed_path(cfg, "train"), processed_path(cfg, "test"))
        mlflow.set_tags({**tags, "preprocess": "none (raw text)", "pipeline": "outside dvc"})
        model, tokenizer, val_acc = fine_tune(cfg, fit_df, val_df, labels)
        enc = encode(tokenizer, test[TEXT], cfg.model.max_len)
        y_pred = np.array(labels)[predict(model, enc, cfg.model.batch_size)]

        metrics = {"val_accuracy": val_acc, **compute_metrics(test[LABEL], y_pred)}
        mlflow.log_metrics(metrics)
        rep = report_dir(cfg, "bert")
        save_json(metrics, rep / "metrics.json")
        test.assign(pred=y_pred).drop(columns=TEXT).to_csv(rep / "predictions.csv", index=False)
        cleaned_train, cleaned_test = load_split(cfg)
        assert (cleaned_test[LABEL].to_numpy() == test[LABEL].to_numpy()).all(), "split mismatch"
        log_plots(cfg, cleaned_train, test, y_pred, title="bert (raw text)")
        out = model_dir(cfg)  # kept locally (models/ is not in Git, and not pushed to DVC)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        mlflow.set_tag("model_location", f"{out} (local only, 255 MB)")
    print("bert: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
