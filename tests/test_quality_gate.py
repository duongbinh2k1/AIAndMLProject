from quality_gate import check

TABLE = {"logreg": {"accuracy": 0.97}, "naive_bayes": {"accuracy": 0.93}}


def test_gate_uses_best_model_and_passes():
    result = check(TABLE, min_accuracy=0.95)
    assert result["best_model"] == "logreg"
    assert result["passed"] is True


def test_gate_fails_below_threshold():
    assert check(TABLE, min_accuracy=0.98)["passed"] is False
