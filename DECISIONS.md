# Architecture Decision Records

This document explains the key design decisions made during the refactor
of the Wikipedia QA project from a single Jupyter notebook into a
production-grade project structure.

---

## 1. Modular `internal/` package structure

**Decision:** Split all core logic into separate modules under `internal/`.

**Why:** The original code had everything in one giant `Code.ipynb` with
hardcoded local paths. Each module now has a single responsibility, making
it independently testable and reusable.

---

## 2. TF-IDF as the default inference method in the Gradio app

**Decision:** The Gradio app uses TF-IDF retrieval by default rather than
the Siamese Network or BERT.

**Why:** TF-IDF requires no large model files or GPU to run. The Siamese
Network requires GloVe embeddings (several GBs) and the BERT model requires
downloading weights at runtime. TF-IDF gives a working demo immediately,
while the heavier models are available in `internal/models/` for research use.

---

## 3. GloVe file is not committed

**Decision:** The GloVe embeddings file (`glove.42B.300d.txt`) is excluded
from the repo via `.gitignore`.

**Why:** The file is several GBs and not suitable for version control.
The path is configurable via the `GLOVE_PATH` environment variable.
Instructions for downloading it are in the README.

---

## 4. Notebook preserved in `notebooks/` folder

**Decision:** The original `Code.ipynb` is kept as `notebooks/experiments.ipynb`.

**Why:** The notebook contains the full research experiments including embedding
comparisons, model training runs, and evaluation results. It serves as the
research record behind the production pipeline.

---

## 5. `wiki_QA_df.csv` committed to the repo

**Decision:** The preprocessed dataset CSV is committed directly to the repo.

**Why:** At 2MB it is well within GitHub's file size limits and makes the
project immediately runnable without any external data download steps.

---

## 6. `refactor/production-structure` branch strategy

**Decision:** All refactor work is done on a feature branch, not directly on `main`.

**Why:** Keeps `main` stable while the refactor is in progress. Once reviewed,
the branch gets merged via a pull request.