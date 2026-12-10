from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONF_DIR = str(Path(__file__).resolve().parents[1] / "conf")


@pytest.fixture
def make_cfg():
    """Compose the real Hydra config with overrides, as the command line would."""

    def _make(*overrides: str):
        with initialize_config_dir(version_base="1.3", config_dir=CONF_DIR):
            return compose("config", overrides=list(overrides))

    return _make
