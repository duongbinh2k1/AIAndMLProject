from text_cleaning import build_cleaner

TEXT = "The players are NOT happy: see http://bbc.co.uk/sport for 2 stories."


def test_lemma_cleaning(make_cfg):
    cfg = make_cfg("preprocess=lemma")
    out = build_cleaner(cfg.preprocess, cfg.paths.nltk_data)(TEXT)
    assert out == "player not happy see story"  # stop words, link, digits removed; lemmas


def test_stem_cleaning(make_cfg):
    cfg = make_cfg("preprocess=stem")
    out = build_cleaner(cfg.preprocess, cfg.paths.nltk_data)(TEXT)
    assert out == "player not happi see stori"


def test_raw_cleaning_keeps_stop_words(make_cfg):
    cfg = make_cfg("preprocess=raw")
    out = build_cleaner(cfg.preprocess, cfg.paths.nltk_data)(TEXT)
    assert out.startswith("the players are not happy")


def test_empty_text(make_cfg):
    cfg = make_cfg()
    assert build_cleaner(cfg.preprocess, cfg.paths.nltk_data)("") == ""
