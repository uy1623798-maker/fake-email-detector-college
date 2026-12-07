"""Text preparation shared by the notebook and Streamlit app."""

import re
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

NLTK_DATA = Path(__file__).resolve().parent / "nltk_data"
nltk.data.path.insert(0, str(NLTK_DATA))


@lru_cache(maxsize=1)
def _resources():
    return set(stopwords.words("english")), PorterStemmer()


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
