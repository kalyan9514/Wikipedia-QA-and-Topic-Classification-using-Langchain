"""
cmd/gradio/main.py

Gradio app entry point for the Wikipedia QA system.
Uses TF-IDF retrieval as the default inference method
since it requires no large model files to run locally.
Falls back to GloVe semantic search when available.
"""

import logging
import gradio as gr
import pandas as pd
from internal.data.preprocessor import load_dataset
from internal.models.tfidf import TFIDFRetriever
from config.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load dataset and model once at startup
df = load_dataset()
retriever = TFIDFRetriever()


def answer_question(question: str) -> tuple[str, str]:
    """
    Answer a user question using TF-IDF retrieval.

    Returns the best matching answer and the matched document title.
    """
    if not question.strip():
        return "Please enter a question.", ""

    # Filter to candidate answers for this question if exact match exists
    exact = df[df["question"].str.lower() == question.lower()]
    candidate_df = exact if not exact.empty else df

    best_answer = retriever.get_best_answer(question, candidate_df)

    # Find the document title for the matched answer
    matched_row = df[df["answer"] == best_answer]
    doc_title = (
        matched_row.iloc[0]["document_title"]
        if not matched_row.empty and "document_title" in df.columns
        else "Unknown"
    )

    return best_answer, doc_title


def build_ui() -> gr.Blocks:
    """Build and return the Gradio interface."""
    with gr.Blocks(title="Wikipedia QA") as app:
        gr.Markdown("# Wikipedia Question Answering")
        gr.Markdown(
            "Ask a question and the system will retrieve the most relevant "
            "answer from the WikiQA dataset using TF-IDF semantic matching."
        )

        with gr.Row():
            question_input = gr.Textbox(
                lines=2,
                placeholder="e.g. How are glacier caves formed?",
                label="Your Question",
            )

        submit_btn = gr.Button("Get Answer")

        with gr.Row():
            answer_output = gr.Textbox(label="Best Answer", lines=4)
            doc_output = gr.Textbox(label="Source Document", lines=1)

        submit_btn.click(
            answer_question,
            inputs=[question_input],
            outputs=[answer_output, doc_output],
        )

        gr.Examples(
            examples=[
                ["How are glacier caves formed?"],
                ["What is the speed of light?"],
                ["Who was the first president of the United States?"],
            ],
            inputs=question_input,
        )

    return app


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=False)