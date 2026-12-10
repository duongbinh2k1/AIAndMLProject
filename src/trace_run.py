"""Trace an MLflow run back to the code, configuration and data that produced it.

Usage:
    python src/trace_run.py <run_id>
    python src/trace_run.py --best logreg      # best run (accuracy) of one model
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import mlflow
import yaml
from hydra import compose, initialize_config_dir

from tracking import setup_mlflow

CONF_DIR = str(Path(__file__).resolve().parents[1] / "conf")


def commits_with_data(pointer: str, md5: str) -> list[str]:
    """Git commits in which `pointer` (a .dvc file) records the given md5."""
    log = subprocess.run(
        ["git", "log", "--all", "--format=%h %d %s", "--", pointer],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    found = []
    for line in log:
        sha = line.split()[0]
        show = subprocess.run(["git", "show", f"{sha}:{pointer}"], capture_output=True, text=True)
        if show.returncode == 0 and yaml.safe_load(show.stdout)["outs"][0]["md5"] == md5:
            found.append(line)
    return found


def find_run(args) -> mlflow.entities.Run:
    if args.run_id:
        return mlflow.get_run(args.run_id)
    runs = mlflow.search_runs(
        filter_string=f"tags.model = '{args.best}'",
        order_by=["metrics.accuracy DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise SystemExit(f"No run found for model {args.best!r}")
    return runs[0]


def stage_args(params: dict[str, str], groups: tuple[str, ...]) -> str:
    """Explicit Hydra overrides rebuilt from the logged params, e.g. `model.C=8`.

    They do not depend on what conf/ contains at checkout time, so they also cover values
    changed with `dvc exp run -S` (written in the files, not on the command line).
    """
    out = []
    for key, value in sorted(params.items()):
        top, _, leaf = key.partition(".")
        if top in groups and leaf not in {"name", "input", "keep_stopwords"}:
            out.append(f"{key}={'null' if value == 'None' else value}")  # MLflow logs None
    return " ".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("run_id", nargs="?")
    group.add_argument("--best", metavar="MODEL")
    args = parser.parse_args()

    with initialize_config_dir(version_base="1.3", config_dir=CONF_DIR):
        cfg = compose("config")
    setup_mlflow(cfg)
    run = find_run(args)
    tags, metrics = run.data.tags, run.data.metrics
    pointer = f"{tags.get('data_path', cfg.data.raw)}.dvc"
    data_commits = commits_with_data(pointer, tags["data_hash"])
    params = run.data.params
    preprocess = f"preprocess={params['preprocess.name']}"
    prepare_args = f"{preprocess} seed={params['seed']} {stage_args(params, ('split',))}"
    features_args = f"{preprocess} {stage_args(params, ('features',))}"
    train_args = (
        f"model={params['model.name']} {preprocess} seed={params['seed']} "
        f"{stage_args(params, ('model',))}"
    )

    print(f"run        {run.info.run_id}  ({run.info.run_name})")
    print(f"metrics    accuracy={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}")
    print(f"code       git {tags['git_sha']}  (uncommitted changes: {tags.get('git_dirty')})")
    print(f"dvc exp    {tags.get('dvc_exp', '-')}")
    print(f"data       {pointer[:-4]} md5 {tags['data_hash']}")
    for line in data_commits or ["(no commit records this md5)"]:
        print(f"           found in commit {line}")
    print(f"processed  train md5 {tags.get('train_md5', '-')}")
    print(f"           test md5  {tags.get('test_md5', '-')}")
    print("config     the resolved config is logged with the run: hydra/config.yaml")
    print("\nTo rebuild this run:")
    print(f"  git checkout {tags['git_sha'][:7]}")
    if data_commits:
        print(f"  git checkout {data_commits[0].split()[0]} -- {pointer}")
    print("  dvc checkout")
    if tags.get("dvc_exp"):
        print(f"  # or, while the experiment exists: dvc exp apply {tags['dvc_exp']} && dvc repro")
    print("  python src/validate.py")
    print(f"  python src/prepare.py {prepare_args}")
    print(f"  python src/features.py {features_args}")
    print(f"  python src/train.py {train_args}")


if __name__ == "__main__":
    main()
