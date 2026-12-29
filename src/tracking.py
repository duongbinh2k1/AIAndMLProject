"""MLflow setup, and the tags that link a run to its code and data."""

import hashlib
import os
import subprocess
import urllib.request
from http.client import HTTPException
from pathlib import Path

import mlflow
import yaml


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def data_hash(path: str) -> str:
    """md5 written by DVC in the .dvc file, or md5 of the file if it is not tracked."""
    pointer = Path(f"{path}.dvc")
    if pointer.exists():
        return yaml.safe_load(pointer.read_text())["outs"][0]["md5"]
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def run_tags(cfg) -> dict[str, str]:
    changes = git("status", "--porcelain", "--", "src", "conf", "dvc.yaml", f"{cfg.data.raw}.dvc")
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": str(bool(changes)),
        "data_hash": data_hash(cfg.data.raw),
        "model": cfg.model.name,
        "preprocess": cfg.preprocess.name,
        "dvc_exp": os.environ.get("DVC_EXP_NAME", ""),
    }


def flatten(d: dict, prefix: str = "") -> dict:
    """{"model": {"C": 2}} -> {"model.C": 2}"""
    flat = {}
    for key, value in d.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def setup_mlflow(cfg) -> None:
    """Use the MLflow server, or a local file if the server does not answer."""
    uri = cfg.mlflow.tracking_uri
    try:
        urllib.request.urlopen(f"{uri}/health", timeout=2)
    except (OSError, HTTPException):
        print(f"MLflow server {uri} not reachable, using {cfg.mlflow.fallback_uri}")
        uri = cfg.mlflow.fallback_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
