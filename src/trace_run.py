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


def changed_values(params: dict, group: str, committed: dict) -> dict:
    """Parameters of the run that are different in the commit."""
    values = {key: params.get(f"{group}.{key}", str(old)) for key, old in committed.items()}
    return {key: value for key, value in values.items() if value != str(committed[key])}


def rebuild_command(run) -> str:
    tags, params = run.data.tags, run.data.params
    if tags["model"] == "bert":
        return "python src/train_bert.py model=bert"

    def committed(file):
        return yaml.safe_load(git("show", f"{tags['git_sha']}:{file}"))

    files = {"model": f"conf/model/{tags['model']}.yaml", "features": "conf/features/tfidf.yaml"}
    changes = [
        f"-S {file}:{key}={value}"
        for group, file in files.items()
        for key, value in changed_values(params, group, committed(file)).items()
    ]
    if tags["preprocess"] != committed("conf/pipeline.yaml")["preprocess"]:
        changes.append(f"-S conf/pipeline.yaml:preprocess={tags['preprocess']}")
    if not changes:
        return "dvc repro"
    return " ".join(["dvc exp run", *changes, f"train@{tags['model']}"])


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
