"""
internal/models/bert.py

BERT-based question answer classification model.
Fine-tunes bert-base-uncased on the WikiQA dataset
to classify whether a question-answer pair is relevant.
"""

import logging
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from torch.cuda.amp import GradScaler, autocast
import pandas as pd
from config.config import settings

logger = logging.getLogger(__name__)


class BERTClassifier:
    """
    Fine-tunes and evaluates BERT for question-answer relevance classification.
    Instantiate once and reuse across training and evaluation calls.
    """

    def __init__(self):
        logger.info(f"Loading BERT tokenizer and model: {settings.bert_model_id}")
        self.tokenizer = BertTokenizer.from_pretrained(settings.bert_model_id)
        self.model = BertForSequenceClassification.from_pretrained(
            settings.bert_model_id, num_labels=2
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        logger.info(f"BERT model loaded on {self.device}.")

    def tokenize(self, df: pd.DataFrame) -> dict:
        """Tokenize question-answer pairs into BERT input format."""
        return self.tokenizer.batch_encode_plus(
            list(zip(df["question"], df["answer"])),
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=settings.bert_max_length,
            return_attention_mask=True,
            return_tensors="pt",
        )

    def build_loader(self, df: pd.DataFrame, shuffle: bool = False) -> DataLoader:
        """Build a DataLoader from a DataFrame of question-answer pairs."""
        encodings = self.tokenize(df)
        labels = torch.tensor(df["label"].values)
        dataset = TensorDataset(
            encodings["input_ids"], encodings["attention_mask"], labels
        )
        return DataLoader(
            dataset, batch_size=settings.bert_batch_size, shuffle=shuffle
        )

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        """Fine-tune BERT on the training set with mixed precision training."""
        train_loader = self.build_loader(train_df, shuffle=True)
        val_loader = self.build_loader(val_df)

        optimizer = AdamW(self.model.parameters(), lr=settings.bert_learning_rate)
        scaler = GradScaler()
        accumulation_steps = 4

        for epoch in range(settings.bert_epochs):
            self.model.train()
            total_loss = 0
            optimizer.zero_grad()

            for i, batch in enumerate(train_loader):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, attention_masks, labels = batch

                with autocast():
                    outputs = self.model(
                        input_ids, attention_mask=attention_masks, labels=labels
                    )
                    loss = outputs.loss / accumulation_steps

                total_loss += loss.item()
                scaler.scale(loss).backward()

                if (i + 1) % accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

            val_accuracy = self.evaluate(val_loader)
            logger.info(
                f"Epoch {epoch + 1} | Loss: {total_loss / len(train_loader):.4f} "
                f"| Val Accuracy: {val_accuracy:.4f}"
            )

    def evaluate(self, loader: DataLoader) -> float:
        """Evaluate the model on a DataLoader and return accuracy."""
        self.model.eval()
        total_correct = 0
        total = 0

        with torch.no_grad():
            for batch in loader:
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, attention_masks, labels = batch
                outputs = self.model(input_ids, attention_mask=attention_masks)
                predictions = torch.argmax(outputs.logits, dim=1)
                total_correct += (predictions == labels).sum().item()
                total += labels.size(0)

        return total_correct / total

    def predict(self, question: str, answer: str) -> int:
        """
        Predict whether a question-answer pair is relevant.
        Returns 1 if relevant, 0 if not.
        """
        self.model.eval()
        encoding = self.tokenizer.encode_plus(
            question,
            answer,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=settings.bert_max_length,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            prediction = torch.argmax(outputs.logits, dim=1).item()

        return prediction
    