from quality_gate import check

METRICS = {"logreg": {"accuracy": 0.97}, "naive_bayes": {"accuracy": 0.93}}


def test_quality_gate():
    assert check(METRICS, 0.95) == {"best_model": "logreg", "accuracy": 0.97, "passed": True}
    assert not check(METRICS, 0.98)["passed"]
