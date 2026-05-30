"""
internal/data/preprocessor.py

Handles loading and preprocessing of the WikiQA dataset.
Includes text cleaning, tokenization, stopword removal, and lemmatization.
"""

import re
import logging
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from config.config import settings

logger = logging.getLogger(__name__)

# Initialize preprocessing tools once at module level
_stop_words = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()


def preprocess_text(text: str) -> list[str]:
    """
    Clean and tokenize a single text string.

    Steps: lowercase, remove special characters, tokenize,
    remove stopwords, and lemmatize.
    """
    text = text.lower()
    text = re.sub(r"\W", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [_lemmatizer.lemmatize(w) for w in tokens if w not in _stop_words]
    return tokens


def load_dataset(path: str | None = None) -> pd.DataFrame:
    """
    Load the WikiQA dataset from CSV and apply text preprocessing.

    Returns a DataFrame with preprocessed question and answer columns.
    """
    file_path = path or settings.dataset_path
    logger.info(f"Loading dataset from {file_path}")

    df = pd.read_csv(file_path)

    logger.info("Preprocessing question and answer text...")
    df["preprocess_question"] = df["question"].apply(preprocess_text)
    df["preprocess_answer"] = df["answer"].apply(preprocess_text)

    # Compute text length features
    df["question_length"] = df["question"].apply(lambda x: len(x.split()))
    df["answer_length"] = df["answer"].apply(lambda x: len(x.split()))

    logger.info(f"Dataset loaded with {len(df)} rows.")
    return df