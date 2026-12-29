import pytest

from train import check_overrides


def test_only_the_model_can_change(make_cfg):
    cfg = make_cfg("model.C=2", "preprocess=lemma")
    check_overrides(cfg, ["model=logreg", "model.C=2", "preprocess=lemma"])
    with pytest.raises(SystemExit):
        check_overrides(cfg, ["features.ngram_max=1"])
    with pytest.raises(SystemExit):
        check_overrides(cfg, ["preprocess.min_token_len=1"])


def test_preprocess_must_be_the_one_of_the_pipeline(make_cfg):
    with pytest.raises(SystemExit):
        check_overrides(make_cfg("preprocess=raw"), ["preprocess=raw"])
