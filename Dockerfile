# Dockerfile
# Builds the container for the Wikipedia QA Gradio app

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data needed for preprocessing
RUN python -m nltk.downloader stopwords punkt wordnet

# Copy application code
COPY config/ config/
COPY internal/ internal/
COPY cmd/gradio/ cmd/gradio/
COPY wiki_QA_df.csv .

# Expose Gradio default port
EXPOSE 7860

CMD ["python", "cmd/gradio/main.py"]