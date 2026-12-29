"""Trace an MLflow run back to the code and the data that produced it.

Usage:
    python src/trace_run.py <run_id>
    python src/trace_run.py --best logreg      # best run (accuracy) of one model
"""

from __future__ import annotations

import argparse
import subprocess

import mlflow
import yaml
from hydra import compose, initialize

from tracking import setup_mlflow


def commits_with_data(pointer_path: str, md5: str) -> list[str]:
    """Git commits in which the .dvc file of the raw data records this md5."""
    log = subprocess.run(
        ["git", "log", "--all", "--format=%h %s", "--", pointer_path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    found = []
    for line in log:
        pointer = subprocess.run(
            ["git", "show", f"{line.split()[0]}:{pointer_path}"], capture_output=True, text=True
        ).stdout
        if pointer and yaml.safe_load(pointer)["outs"][0]["md5"] == md5:
            found.append(line)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--best", metavar="MODEL")
    args = parser.parse_args()

    with initialize(version_base="1.3", config_path="../conf"):
        cfg = compose("config")
    setup_mlflow(cfg)
    if args.best:
        run = mlflow.search_runs(
            filter_string=f"tags.model = '{args.best}'",
            order_by=["metrics.accuracy DESC"],
            max_results=1,
            output_format="list",
        )[0]
    else:
        run = mlflow.get_run(args.run_id)
    tags = run.data.tags
    pointer_path = f"{cfg.data.raw}.dvc"
    data_commits = commits_with_data(pointer_path, tags["data_hash"])

    print(
        f"run      {run.info.run_id} ({run.info.run_name}), "
        f"accuracy {run.data.metrics['accuracy']:.4f}"
    )
    dirty = tags.get("git_dirty", "unknown")
    print(f"code     git commit {tags['git_sha']} (uncommitted changes: {dirty})")
    print(f"data     md5 {tags['data_hash']}, recorded in:")
    for line in data_commits:
        print(f"           {line}")
    print("config   logged with the run: artifact hydra/config.yaml, and the run's params")
    print("\nTo rebuild it:")
    print(f"  git checkout {tags['git_sha'][:7]}")
    if data_commits:
        print(f"  git checkout {data_commits[0].split()[0]} -- {pointer_path}")
    print("  dvc pull && dvc repro")
    if "dvc_exp" in tags:
        print(f"  (it was the experiment {tags['dvc_exp']}: apply its params from the run first)")


if __name__ == "__main__":
    main()
