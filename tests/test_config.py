import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize("model", ["logreg", "naive_bayes", "lstm", "bert"])
def test_model_configs(make_cfg, model):
    assert make_cfg(f"model={model}").model.name == model


def test_override(make_cfg):
    assert make_cfg("model=logreg", "model.C=0.5").model.C == 0.5


def test_same_models_in_pipeline_and_evaluate(make_cfg):
    pipeline = OmegaConf.load("conf/pipeline.yaml")
    assert list(pipeline.models) == list(make_cfg().evaluate.models)
