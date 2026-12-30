FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    PORT=7860

WORKDIR /app

# Create non-root user (UID 1000 for Hugging Face Spaces compatibility)
RUN useradd -m -u 1000 appuser

# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

# Copy project source
COPY . .

# Pre-download tiktoken encoding, fetch the 3 arXiv papers, and build BM25 + FAISS indexes
# (also caches sentence-transformers/all-MiniLM-L6-v2) so container startup is fast.
RUN mkdir -p /app/.cache/huggingface /app/.cache/sentence_transformers /app/.cache/tiktoken /app/data/papers /app/data/index && \
    python -c "import tiktoken; tiktoken.get_encoding('o200k_base')" && \
    python fetch_papers.py && \
    python index.py --build && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

# Works on Hugging Face Spaces (7860), Render/Railway ($PORT), and local Docker (-p 8501:7860)
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false --server.enableXsrfProtection=false --browser.gatherUsageStats=false"]
