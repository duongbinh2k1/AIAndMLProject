import pandas as pd

from validate import validate

LABELS = ["business", "entertainment", "politics", "sport", "tech"]


def test_clean_data_passes():
    df = pd.DataFrame({"text": ["a b", "c d"], "label": ["sport", "tech"]})
    report = validate(df, LABELS)
    assert report["valid"] and report["failures"] == []


def test_unknown_label_empty_text_and_missing_value_fail():
    df = pd.DataFrame({"text": ["fine text", "   ", None], "label": ["weather", "sport", "tech"]})
    report = validate(df, LABELS)
    assert not report["valid"]
    failing = {f["column"] for f in report["failures"]}
    assert failing == {"text", "label"}


def test_duplicates_are_reported_not_rejected():
    df = pd.DataFrame({"text": ["same", "same"], "label": ["sport", "sport"]})
    report = validate(df, LABELS)
    assert report["valid"] and report["duplicated_texts"] == 1


def test_deduplicate_keeps_first_occurrence():
    from deduplicate import deduplicate

    df = pd.DataFrame({"text": ["a", "b", "a"], "category": ["sport", "tech", "sport"]})
    assert deduplicate(df, "text")["text"].tolist() == ["a", "b"]
