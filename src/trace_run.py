"""Find the code and the data of an MLflow run: python src/trace_run.py <run_id>"""

import sys

import mlflow
import yaml
from hydra import compose, initialize

from tracking import git, setup_mlflow


def commits_with_data(pointer: str, md5: str) -> list[str]:
    """Commits whose .dvc file contains this md5."""
    commits = git("log", "--all", "--format=%h", "--", pointer).split()
    return [
        c for c in commits if yaml.safe_load(git("show", f"{c}:{pointer}"))["outs"][0]["md5"] == md5
    ]


def changed_params(run) -> list[str]:
    """DVC options for the parameters of the run that are different in its commit."""
    files = {
        "model": f"conf/model/{run.data.tags['model']}.yaml",
        "features": "conf/features/tfidf.yaml",
    }
    options = []
    for group, file in files.items():
        committed = yaml.safe_load(git("show", f"{run.data.tags['git_sha']}:{file}"))
        for key, old in committed.items():
            new = run.data.params[f"{group}.{key}"]
            if new != str(old):
                options.append(f"-S {file}:{key}={new}")
    return options


def rebuild_command(run) -> str:
    model, preprocess = run.data.tags["model"], run.data.tags["preprocess"]
    if model == "bert":
        return "python src/train_bert.py model=bert"
    options = [f"-S conf/pipeline.yaml:preprocess={preprocess}", *changed_params(run)]
    return f"dvc exp run {' '.join(options)} train@{model}"


def main():
    with initialize(version_base="1.3", config_path="../conf"):
        cfg = compose("config")
    setup_mlflow(cfg)
    run = mlflow.get_run(sys.argv[1])
    tags = run.data.tags
    pointer = f"{cfg.data.raw}.dvc"
    data_commit = commits_with_data(pointer, tags["data_hash"])[-1]

    print(f"run:   {run.info.run_name}, accuracy {run.data.metrics['accuracy']:.4f}")
    print(f"code:  commit {tags['git_sha']}, uncommitted changes: {tags['git_dirty']}")
    print(f"data:  md5 {tags['data_hash']}, commit {data_commit}")
    print("\nTo rebuild it:")
    print(f"  git checkout {tags['git_sha'][:7]}")
    print(f"  git checkout {data_commit} -- {pointer}")
    print(f"  dvc pull {pointer}")
    print(f"  {rebuild_command(run)}")


if __name__ == "__main__":
    main()
