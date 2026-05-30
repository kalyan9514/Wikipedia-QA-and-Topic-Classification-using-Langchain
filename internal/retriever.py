"""
internal/retriever.py

GloVe-based semantic retriever for question answering.
Finds the most relevant answer from the dataset using
cosine similarity on GloVe embeddings.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from config.config import settings

logger = logging.getLogger(__name__)


class GloVeRetriever:
    """
    Retrieves the most semantically similar answer to a question
    using precomputed GloVe embeddings and cosine similarity.
    """

    def __init__(self, glove_model: dict, df: pd.DataFrame):
        self.glove_model = glove_model
        self.df = df.copy()
        logger.info("Precomputing GloVe embeddings for all questions...")
        self.df["embedding"] = self.df["question"].apply(self._embed)
        logger.info("GloVe retriever ready.")

    def _embed(self, text: str) -> np.ndarray:
        """Compute the average GloVe vector for a text string."""
        tokens = text.lower().split()
        vectors = [
            self.glove_model[w]
            for w in tokens
            if w in self.glove_model
        ]
        if vectors:
            return np.mean(vectors, axis=0)
        return np.zeros(settings.glove_vector_size)

    def find_answer(self, question: str) -> dict:
        """
        Find the most relevant answer for a given question.

        First checks for an exact question match, then falls back
        to cosine similarity on GloVe embeddings.
        """
        # Exact match check
        exact = self.df[self.df["question"] == question]
        if not exact.empty:
            row = exact.iloc[0]
            return {
                "match_type": "exact",
                "matched_question": question,
                "answer": row["answer"],
                "similarity": 1.0,
            }

        # Semantic similarity fallback
        query_embedding = self._embed(question)
        similarities = self.df["embedding"].apply(
            lambda emb: cosine_similarity(
                query_embedding.reshape(1, -1), emb.reshape(1, -1)
            )[0][0]
        )

        best_idx = similarities.idxmax()
        best_row = self.df.iloc[best_idx]

        return {
            "match_type": "semantic",
            "matched_question": best_row["question"],
            "answer": best_row["answer"],
            "similarity": float(similarities[best_idx]),
        }
    