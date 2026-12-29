import pytest

from text_cleaning import build_cleaner

TEXT = "The players are NOT happy: see http://bbc.co.uk/sport for 2 stories."


@pytest.mark.parametrize(
    "preprocess, expected",
    [
        ("lemma", "player not happy see story"),
        ("stem", "player not happi see stori"),
        ("raw", "the players are not happy see for stories"),
    ],
)
def test_cleaning(make_cfg, preprocess, expected):
    cfg = make_cfg(f"preprocess={preprocess}")
    clean = build_cleaner(cfg.preprocess, cfg.paths.nltk_data)
    assert clean(TEXT) == expected
    assert clean("") == ""
