import pytest


@pytest.mark.parametrize("model", ["logreg", "naive_bayes", "lstm"])
def test_every_model_config_composes(make_cfg, model):
    cfg = make_cfg(f"model={model}")
    assert cfg.model.name == model
    assert cfg.model.input in {"tfidf", "sequence"}


@pytest.mark.parametrize("preprocess", ["lemma", "stem", "raw"])
def test_every_preprocess_config_composes(make_cfg, preprocess):
    cfg = make_cfg(f"preprocess={preprocess}")
    assert cfg.preprocess.name == preprocess
    assert cfg.preprocess.normalizer in {"lemma", "stem", "none"}


def test_command_line_override(make_cfg):
    cfg = make_cfg("model=logreg", "model.C=0.5", "seed=7")
    assert cfg.model.C == 0.5
    assert cfg.seed == 7


def test_quoted_stopwords_stay_strings(make_cfg):
    # An unquoted `no` in YAML would become the boolean False.
    assert "no" in make_cfg().preprocess.keep_stopwords


def test_pipeline_models_match_evaluate_models(make_cfg):
    from omegaconf import OmegaConf

    pipeline = OmegaConf.load("conf/pipeline.yaml")
    assert list(pipeline.models) == list(make_cfg().evaluate.models)
