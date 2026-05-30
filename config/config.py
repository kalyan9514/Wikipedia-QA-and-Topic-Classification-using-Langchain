"""
config/config.py

Central configuration for the Wikipedia QA project.
All settings are loaded from environment variables or a .env file.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # OpenAI (not used here but reserved for future LangChain integration)
    openai_api_key: str = ""

    # Dataset path
    dataset_path: str = str(ROOT_DIR / "wiki_QA_df.csv")

    # GloVe embeddings path (downloaded separately, not committed)
    glove_path: str = str(DATA_DIR / "glove.42B.300d.txt")
    glove_vector_size: int = 300

    # Word2Vec and FastText settings
    embedding_vector_size: int = 300
    embedding_window: int = 7
    embedding_min_count: int = 5
    embedding_epochs: int = 20

    # Siamese network settings
    siamese_max_length: int = 100
    siamese_lstm_units: int = 128
    siamese_epochs: int = 5
    siamese_batch_size: int = 64

    # BERT settings
    bert_model_id: str = "bert-base-uncased"
    bert_max_length: int = 128
    bert_batch_size: int = 16
    bert_learning_rate: float = 2e-5
    bert_epochs: int = 2

    # TF-IDF settings
    tfidf_stop_words: str = "english"


# Single instance used across the application
settings = Settings()

# Make sure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)