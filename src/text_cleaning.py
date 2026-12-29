"""Text cleaning, configured by conf/preprocess/."""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer


def build_cleaner(opts, nltk_dir: str):
    """Return the function that cleans one text."""
    nltk.data.path.insert(0, nltk_dir)
    for package in ("stopwords", "wordnet"):
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            nltk.download(package, download_dir=nltk_dir, quiet=True)

    removed = set()
    if opts.remove_stopwords:
        removed = set(stopwords.words("english")) - set(opts.keep_stopwords)

    normalize = {
        "lemma": WordNetLemmatizer().lemmatize,
        "stem": SnowballStemmer("english").stem,
        "none": lambda word: word,
    }[opts.normalizer]

    def clean(text: str) -> str:
        text = re.sub(r"http\S+", " ", text.lower())
        words = re.sub(r"[^a-z]", " ", text).split()
        words = [w for w in words if w not in removed and len(w) >= opts.min_token_len]
        return " ".join(normalize(w) for w in words)

    return clean
