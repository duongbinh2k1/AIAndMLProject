from types import SimpleNamespace

from trace_run import changed_params


def test_changed_params(monkeypatch):
    committed = {"conf/model/logreg.yaml": "C: 8.0", "conf/features/tfidf.yaml": "ngram_max: 2"}
    monkeypatch.setattr("trace_run.git", lambda _, file: committed[file.split(":")[1]])
    params = {"model.C": "0.5", "features.ngram_max": "2"}
    data = SimpleNamespace(tags={"model": "logreg", "git_sha": "abc"}, params=params)
    assert changed_params(SimpleNamespace(data=data)) == ["-S conf/model/logreg.yaml:C=0.5"]
