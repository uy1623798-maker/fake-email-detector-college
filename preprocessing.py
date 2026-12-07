"""Text preparation shared by the notebook and Streamlit app."""

import re
from functools import lru_cache
from pathlib import Path

from nltk.stem import PorterStemmer

NLTK_DATA = Path(__file__).resolve().parent / "nltk_data"


@lru_cache(maxsize=1)
def _resources():
    # Read the bundled NLTK English list directly so cloud runtimes need no corpus lookup.
    english_file = NLTK_DATA / "corpora" / "stopwords" / "english"
    words_to_ignore = set(english_file.read_text(encoding="utf-8").splitlines())
    return words_to_ignore, PorterStemmer()


def clean_email(text):
    """Normalize an email using exactly the same steps at training and prediction."""
    words_to_ignore, stemmer = _resources()
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [stemmer.stem(word) for word in text.split() if word not in words_to_ignore]
    return " ".join(words)
