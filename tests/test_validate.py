import pandas as pd

from validate import validate

LABELS = ["sport", "tech"]


def test_good_data():
    df = pd.DataFrame({"text": ["a b", "c d"], "label": ["sport", "tech"]})
    assert validate(df, LABELS)["valid"]


def test_unknown_label_and_empty_text():
    df = pd.DataFrame({"text": ["a b", " ", None], "label": ["weather", "sport", "tech"]})
    report = validate(df, LABELS)
    assert not report["valid"]
    assert len(report["failures"]) == 3
