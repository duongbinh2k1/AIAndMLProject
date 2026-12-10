from trace_run import stage_args


def test_stage_args_rebuilds_overrides_from_logged_params():
    params = {
        "model.name": "logreg",
        "model.input": "tfidf",
        "model.C": "8",
        "features.max_features": "None",
        "seed": "42",
    }
    assert stage_args(params, ("model",)) == "model.C=8"
    assert stage_args(params, ("features",)) == "features.max_features=null"
