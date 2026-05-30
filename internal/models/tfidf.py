"""
internal/models/tfidf.py

TF-IDF based question answering model.
Retrieves the most relevant answer for a given question
using cosine similarity on TF-IDF vectors.
"""

import logging
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
from config.config import settings

logger = logging.getLogger(__name__)


class TFIDFRetriever:
    """Retrieves the best answer for a question using TF-IDF cosine similarity."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words=settings.tfidf_stop_words)

    def get_best_answer(self, question: str, df: pd.DataFrame) -> str:
        """
        Find the most relevant answer to a question from a DataFrame of candidates.

        Inserts the question at the top of the answer list, computes TF-IDF
        similarity, and returns the answer with the highest score.
        """
        documents = df["answer"].tolist()
        documents.insert(0, question)

        tfidf_matrix = self.vectorizer.fit_transform(documents)
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

        best_index = similarities.argmax()
        return df.iloc[best_index]["answer"]

    def evaluate(self, df: pd.DataFrame) -> dict:
        """
        Evaluate the TF-IDF retriever across all unique questions in the dataset.

        Returns accuracy, precision, recall, and F1 score.
        """
        y_true = []
        y_pred = []

        for question_id in df["question_id"].unique():
            question_data = df[df["question_id"] == question_id]
            question = question_data.iloc[0]["question"]
            best_answer = self.get_best_answer(question, question_data)

            correct_rows = question_data[question_data["label"] == 1]
            if not correct_rows.empty:
                correct_idx = correct_rows.index[0]
                predicted_rows = question_data[question_data["answer"] == best_answer]

                if len(predicted_rows) > 0:
                    predicted_idx = predicted_rows.index[0]
                    y_true.append(1)
                    y_pred.append(1 if predicted_idx == correct_idx else 0)
                else:
                    y_true.append(0)
                    y_pred.append(0)
            else:
                y_true.append(0)
                y_pred.append(0)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        results = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }

        logger.info(f"TF-IDF evaluation: {results}")
        return results