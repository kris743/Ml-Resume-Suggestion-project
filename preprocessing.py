"""
preprocessing.py
─────────────────
Text preprocessing utilities for the Resume Matcher app.
Uses NLTK for tokenization, stopword removal, and lemmatization.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ── NLTK resource bootstrap ────────────────────────────────────────────────
_NLTK_RESOURCES = ["punkt", "punkt_tab", "stopwords", "wordnet"]

def ensure_nltk_resources():
    """Download required NLTK data if not already present."""
    for resource in _NLTK_RESOURCES:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

ensure_nltk_resources()

# ── Shared objects ──────────────────────────────────────────────────────────
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))

# Extra domain stop words that add noise to resume/JD matching
_EXTRA_STOP = {
    "experience", "work", "company", "team", "role", "responsibilities",
    "required", "preferred", "must", "ability", "strong", "good",
    "including", "using", "etc", "also", "well", "year", "years",
}
_stop_words.update(_EXTRA_STOP)


def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Remove URLs, emails, special characters, digits
    3. Tokenize
    4. Remove stopwords
    5. Lemmatize
    Returns a single cleaned string.
    """
    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove non-alphabetic characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords & lemmatize
    cleaned_tokens = [
        _lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in _stop_words and len(tok) > 2
    ]

    return " ".join(cleaned_tokens)


def extract_tokens(text: str) -> list[str]:
    """Return the cleaned token list (useful for keyword extraction)."""
    cleaned = clean_text(text)
    return cleaned.split()
