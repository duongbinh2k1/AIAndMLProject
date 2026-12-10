"""MLflow setup and the tags that link a run to its code and data."""

from __future__ import annotations

import hashlib
import subprocess
import urllib.request
from collections.abc import Mapping
from pathlib import Path

import mlflow
import yaml


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def git_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return bool(out.stdout.strip())


def data_hash(path: str) -> str:
    """md5 recorded by DVC in `<path>.dvc`, or the md5 of the file itself."""
    pointer = Path(f"{path}.dvc")
    if pointer.exists():
        return yaml.safe_load(pointer.read_text())["outs"][0]["md5"]
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def flatten(d: Mapping, prefix: str = "") -> dict:
    """{"model": {"C": 2}} -> {"model.C": 2}, the form mlflow.log_params expects."""
    flat = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _reachable(uri: str, timeout: float = 2.0) -> bool:
    if not uri.startswith("http"):
        return True
    try:
        with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def setup_mlflow(cfg) -> str:
    """Point MLflow at the server, or at the local fallback if the server is down."""
    uri = cfg.mlflow.tracking_uri
    if not _reachable(uri):
        print(f"MLflow server {uri} not reachable, logging to {cfg.mlflow.fallback_uri}")
        uri = cfg.mlflow.fallback_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    return uri
