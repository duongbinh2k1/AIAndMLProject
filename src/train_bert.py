"""Fine-tune DistilBERT once, outside the DVC pipeline (reasons in the README).

python src/train_bert.py model=bert
"""

import os
from pathlib import Path

import hydra
import mlflow
import numpy as np
from omegaconf import OmegaConf

from common import LABEL, TEXT, read_raw
from prepare import split
from tracking import flatten, run_tags, setup_mlflow
from train import log_results


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    os.environ["HF_HOME"] = str(Path(cfg.paths.hf_cache).resolve())
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg.seed)
    p, labels = cfg.model, list(cfg.data.labels)
    train, test = split(read_raw(cfg), cfg)  # same articles as the pipeline, not cleaned
    tokenizer = AutoTokenizer.from_pretrained(p.pretrained)
    model = AutoModelForSequenceClassification.from_pretrained(p.pretrained, num_labels=len(labels))

    def to_dataset(df):
        encoded = tokenizer(df[TEXT].tolist(), truncation=True, max_length=p.max_len)
        return [
            {"input_ids": ids, "attention_mask": mask, "labels": labels.index(label)}
            for ids, mask, label in zip(
                encoded["input_ids"], encoded["attention_mask"], df[LABEL], strict=True
            )
        ]

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=Path(cfg.paths.models_dir) / "bert",
            num_train_epochs=p.epochs,
            per_device_train_batch_size=p.batch_size,
            learning_rate=p.lr,
            weight_decay=p.weight_decay,
            seed=cfg.seed,
            use_cpu=True,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=to_dataset(train),
        processing_class=tokenizer,
    )

    setup_mlflow(cfg)
    with mlflow.start_run(run_name="bert"):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tags({**run_tags(cfg), "preprocess": "none"})
        trainer.train()
        y_pred = np.array(labels)[trainer.predict(to_dataset(test)).predictions.argmax(axis=1)]
        log_results(cfg, train, test, y_pred)
        trainer.save_model()
        mlflow.log_artifacts(trainer.args.output_dir, "model")


if __name__ == "__main__":
    main()
