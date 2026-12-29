from http.client import BadStatusLine

import mlflow

from tracking import data_hash, flatten, setup_mlflow


def test_flatten():
    assert flatten({"model": {"C": 2}, "seed": 1}) == {"model.C": 2, "seed": 1}


def test_data_hash_reads_the_dvc_file(tmp_path):
    (tmp_path / "d.csv.dvc").write_text("outs:\n- md5: abc123\n  path: d.csv\n")
    assert data_hash(str(tmp_path / "d.csv")) == "abc123"


def test_fallback_when_another_program_answers(make_cfg, monkeypatch, tmp_path):
    def bad_answer(*args, **kwargs):
        raise BadStatusLine("not http")

    monkeypatch.setattr("urllib.request.urlopen", bad_answer)
    fallback = f"sqlite:///{tmp_path}/mlflow.db"
    setup_mlflow(make_cfg(f"mlflow.fallback_uri={fallback}"))
    assert mlflow.get_tracking_uri() == fallback
