import pytest
from hydra import compose, initialize


@pytest.fixture
def make_cfg():
    def make(*overrides):
        with initialize(version_base="1.3", config_path="../conf"):
            return compose("config", overrides=list(overrides))

    return make
