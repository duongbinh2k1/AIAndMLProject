"""MLflow setup and the tags that link a run to its code and data."""

from __future__ import annotations

import hashlib
import os
import subprocess
import urllib.request
from collections.abc import Mapping
from pathlib import Path

import mlflow
import yaml


def git_sha() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def git_dirty(data_path: str) -> bool:
    """True if the code, the configuration or the data pointer differ from the commit."""
    paths = ["src", "conf", "dvc.yaml", f"{data_path}.dvc"]
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths], capture_output=True, text=True
    )
    return bool(out.stdout.strip())


def data_hash(path: str) -> str:
    """md5 that DVC records for the data in `<path>.dvc`: it identifies the data version.
    Without a .dvc file (e.g. the test sample), the md5 of the file itself."""
    pointer = Path(f"{path}.dvc")
    if pointer.exists():
        return yaml.safe_load(pointer.read_text())["outs"][0]["md5"]
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def run_tags(cfg) -> dict[str, str]:
    """Tags that tie an MLflow run to the exact code and data."""
    tags = {
        "git_sha": git_sha(),
        # True in `dvc exp run -S`: the changed values are in the params of the run.
        "git_dirty": str(git_dirty(cfg.data.raw)),
        "data_hash": data_hash(cfg.data.raw),
        "model": cfg.model.name,
        "preprocess": cfg.preprocess.name,
    }
    if os.environ.get("DVC_EXP_NAME"):  # set by DVC inside `dvc exp run`
        tags["dvc_exp"] = os.environ["DVC_EXP_NAME"]
    return tags


def flatten(d: Mapping, prefix: str = "") -> dict:
    """{"model": {"C": 2}} -> {"model.C": 2}, the form mlflow.log_params expects."""
    flat = {}
    for key, value in d.items():
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def server_is_up(uri: str) -> bool:
    if not uri.startswith("http"):
        return True
    try:
        with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=2) as resp:
            return resp.status == 200
    except OSError:
        return False


def setup_mlflow(cfg) -> None:
    """Point MLflow at the server, or at the local fallback if the server is down."""
    uri = cfg.mlflow.tracking_uri
    if not server_is_up(uri):
        print(f"MLflow server {uri} not reachable, logging to {cfg.mlflow.fallback_uri}")
        uri = cfg.mlflow.fallback_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
