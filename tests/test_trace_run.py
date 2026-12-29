from trace_run import changed_values


def test_changed_values():
    params = {"model.C": "2", "model.max_iter": "1000", "features.ngram_max": "2"}
    assert changed_values(params, "model", {"C": 8.0, "max_iter": 1000}) == {"C": "2"}
    assert changed_values(params, "features", {"ngram_max": 2}) == {}
