"""Text cleaning driven by the `preprocess` config group."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import nltk

_LINK = re.compile(r"http\S+|www\.\S+")
_NON_LETTER = re.compile(r"[^a-z]+")
_NON_WORD = re.compile(r"[^\w]+")


def ensure_nltk(resource: str, package: str, data_dir: str) -> None:
    """Download an NLTK resource into the project cache (not the home folder) if needed."""
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    if data_dir not in nltk.data.path:
        nltk.data.path.insert(0, data_dir)
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(package, download_dir=data_dir, quiet=True)


def stop_words(opts, data_dir: str) -> frozenset[str]:
    if not opts.remove_stopwords:
        return frozenset()
    ensure_nltk("corpora/stopwords", "stopwords", data_dir)
    from nltk.corpus import stopwords

    keep = set(opts.keep_stopwords)
    return frozenset(w for w in stopwords.words("english") if w not in keep)


def normalizer(name: str, data_dir: str) -> Callable[[str], str]:
    if name == "none":
        return lambda w: w
    if name == "stem":
        from nltk.stem import SnowballStemmer

        return SnowballStemmer("english").stem
    if name == "lemma":
        ensure_nltk("corpora/wordnet", "wordnet", data_dir)
        from nltk.stem import WordNetLemmatizer

        return WordNetLemmatizer().lemmatize
    raise ValueError(f"Unknown normalizer: {name!r} (expected lemma, stem or none)")


def build_cleaner(opts, data_dir: str) -> Callable[[str], str]:
    """Return a function str -> cleaned str configured by `opts` (cfg.preprocess)."""
    stops = stop_words(opts, data_dir)
    norm = normalizer(opts.normalizer, data_dir)
    split_re = _NON_LETTER if opts.letters_only else _NON_WORD

    def clean(text: str) -> str:
        if opts.lowercase:
            text = text.lower()
        if opts.remove_links:
            text = _LINK.sub(" ", text)
        tokens = [t for t in split_re.split(text) if t and t not in stops]
        tokens = [norm(t) for t in tokens if len(t) >= opts.min_token_len]
        return " ".join(tokens)

    return clean
