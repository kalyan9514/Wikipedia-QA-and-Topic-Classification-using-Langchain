"""
internal/models/siamese.py

Siamese Network for question-answer relevance matching.
Uses pre-trained GloVe embeddings with shared LSTM layers
to learn semantic similarity between questions and answers.
"""

import logging
import numpy as np
import pandas as pd
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from config.config import settings

logger = logging.getLogger(__name__)


def build_embedding_matrix(word_index: dict, glove_model: dict) -> np.ndarray:
    """Build an embedding matrix from a GloVe model for a given vocabulary."""
    embedding_matrix = np.zeros((len(word_index) + 1, settings.glove_vector_size))
    for word, idx in word_index.items():
        vector = glove_model.get(word)
        if vector is not None:
            embedding_matrix[idx] = vector
    return embedding_matrix


def load_glove(path: str | None = None) -> dict:
    """Load GloVe embeddings from a text file into a dictionary."""
    glove_path = path or settings.glove_path
    logger.info(f"Loading GloVe embeddings from {glove_path}")
    model = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            word = parts[0]
            vector = np.array(parts[1:], dtype=float)
            if len(vector) == settings.glove_vector_size:
                model[word] = vector
    logger.info(f"Loaded {len(model)} GloVe vectors.")
    return model


class SiameseQA:
    """
    Siamese Network for answer selection from candidate answers.
    Trained using GloVe embeddings and shared LSTM layers.
    """

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.model = None
        self.max_index = None

    def prepare_data(self, df: pd.DataFrame) -> tuple:
        """Tokenize and pad question and answer sequences."""
        self.tokenizer.fit_on_texts(
            df["question"].tolist() + df["answer"].tolist()
        )
        x_question = self.tokenizer.texts_to_sequences(df["question"])
        x_answer = self.tokenizer.texts_to_sequences(df["answer"])

        x_question = pad_sequences(
            x_question, maxlen=settings.siamese_max_length, padding="post"
        )
        x_answer = pad_sequences(
            x_answer, maxlen=settings.siamese_max_length, padding="post"
        )

        y = self.tokenizer.texts_to_sequences(df["answer"])
        y = pad_sequences(y, maxlen=settings.siamese_max_length, padding="post")

        self.max_index = len(self.tokenizer.word_index)
        x_question = np.clip(x_question, 0, self.max_index - 1)
        x_answer = np.clip(x_answer, 0, self.max_index - 1)

        return x_question, x_answer, y

    def build_model(self, embedding_matrix: np.ndarray) -> None:
        """Build the Siamese network architecture."""
        vocab_size = embedding_matrix.shape[0]
        max_length = settings.siamese_max_length

        question_input = Input(shape=(max_length,), name="question")
        answer_input = Input(shape=(max_length,), name="answer")

        embedding_layer = Embedding(
            input_dim=vocab_size,
            output_dim=settings.glove_vector_size,
            weights=[embedding_matrix],
            input_length=max_length,
            trainable=False,
        )

        shared_lstm = LSTM(
            settings.siamese_lstm_units, return_sequences=True, dropout=0.2
        )
        shared_dense = Dense(settings.siamese_lstm_units, activation="relu")

        question_out = shared_dense(shared_lstm(embedding_layer(question_input)))
        answer_out = shared_dense(shared_lstm(embedding_layer(answer_input)))

        output = Dense(vocab_size, activation="softmax")(answer_out)

        self.model = Model(
            inputs=[question_input, answer_input], outputs=output
        )
        self.model.compile(
            loss="sparse_categorical_crossentropy",
            optimizer="adam",
            metrics=["accuracy"],
        )
        logger.info("Siamese network built.")

    def train(
        self,
        x_question: np.ndarray,
        x_answer: np.ndarray,
        y: np.ndarray,
    ) -> None:
        """Train the Siamese network."""
        self.model.fit(
            [x_question, x_answer],
            y,
            epochs=settings.siamese_epochs,
            batch_size=settings.siamese_batch_size,
            validation_split=0.2,
        )

    def predict(self, question: str, answer: str) -> str:
        """Predict the answer sequence for a given question and answer input."""
        q_seq = self.tokenizer.texts_to_sequences([question])
        a_seq = self.tokenizer.texts_to_sequences([answer])

        q_seq = pad_sequences(
            q_seq, maxlen=settings.siamese_max_length, padding="post"
        )
        a_seq = pad_sequences(
            a_seq, maxlen=settings.siamese_max_length, padding="post"
        )

        q_seq = np.clip(q_seq, 0, self.max_index - 1)
        a_seq = np.clip(a_seq, 0, self.max_index - 1)

        predicted = self.model.predict([q_seq, a_seq])
        predicted_seq = np.argmax(predicted, axis=-1)
        predicted_words = self.tokenizer.sequences_to_texts(predicted_seq)
        return " ".join(predicted_words[0])
    