"""PDF chunking and per-session FAISS retrieval for user-uploaded documents."""
from dataclasses import dataclass
from pathlib import Path
import time

import fitz
import numpy as np
import tiktoken
from rank_bm25 import BM25Okapi

import index
from retrieve import Hit, confidence_key, tokenize

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class UploadedChunk:
    chunk_id: str
    document_name: str
    page: int
    text: str

    def label(self):
        return f"[{self.document_name}, p.{self.page}]"


def chunks_from_pdfs(files, chunk_tokens=400, overlap=50, encoding="o200k_base"):
    """Extract page-aware, overlapping text chunks from (filename, PDF bytes) pairs."""
    if chunk_tokens <= 0 or overlap < 0 or overlap >= chunk_tokens:
        raise ValueError(f"need chunk_tokens > overlap >= 0, got {chunk_tokens=} {overlap=}")
    if sum(len(data) for _, data in files) > MAX_UPLOAD_BYTES:
        raise ValueError("The combined PDF upload exceeds the 50 MB limit.")

    tokenizer = tiktoken.get_encoding(encoding)
    chunks = []
    readable_pages = 0
    step = chunk_tokens - overlap
    for file_number, (filename, data) in enumerate(files):
        name = Path(filename).name
        if not name.lower().endswith(".pdf"):
            raise ValueError(f"{name} is not a PDF.")
        if not data:
            raise ValueError(f"{name} is empty.")
        try:
            document = fitz.open(stream=data, filetype="pdf")
        except fitz.FileDataError as exc:
            raise ValueError(f"{name} is not a readable PDF.") from exc
        with document:
            if document.needs_pass:
                raise ValueError(f"{name} is password-protected.")
            for page_number, page in enumerate(document, start=1):
                text = " ".join(page.get_text("text").split())
                if not text:
                    continue
                readable_pages += 1
                token_ids = tokenizer.encode(text, disallowed_special=())
                for chunk_number, start in enumerate(range(0, len(token_ids), step), start=1):
                    window = token_ids[start:start + chunk_tokens]
                    if not window:
                        break
                    chunks.append(UploadedChunk(
                        chunk_id=f"upload-{file_number}-{page_number}-{chunk_number}",
                        document_name=name,
                        page=page_number,
                        text=tokenizer.decode(window).strip(),
                    ))
                    if start + chunk_tokens >= len(token_ids):
                        break

    if not readable_pages:
        raise ValueError("No selectable text was found in the uploaded PDFs. Scanned PDFs need OCR first.")
    return chunks


class UploadedDocumentsRetriever:
    """A session-scoped retriever with the same interface Relay expects."""

    def __init__(self, cfg, chunks, embedder):
        if not chunks:
            raise ValueError("Index at least one PDF containing selectable text.")
        self.settings = cfg["retrieval"]["settings"]
        self.embedder = embedder
        self.chunks = list(chunks)
        texts = [f"{chunk.document_name}. {chunk.text}" for chunk in self.chunks]
        self.bm25 = BM25Okapi([tokenize(text) for text in texts])
        self.vocab = set().union(*(set(tokenize(text)) for text in texts))
        vectors = np.asarray(
            embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        self.faiss = index.create_faiss_index(vectors)

    def vocabulary(self, setting):
        return self.vocab

    def search(self, query, setting, k=None, pool=None, rerank=None, mode=None, paper=None):
        del paper  # Uploaded documents form the corpus; built-in paper hints do not apply.
        started = time.perf_counter()
        options = self.settings[setting]
        k = options["k"] if k is None else k
        mode = options["mode"] if mode is None else mode

        bm25 = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        query_vector = np.asarray(
            self.embedder.encode(query, normalize_embeddings=True),
            dtype=np.float32,
        ).reshape(1, -1)
        dense_scores, dense_ids = self.faiss.search(
            np.ascontiguousarray(query_vector), len(self.chunks)
        )
        dense = np.full(len(self.chunks), -np.inf, dtype=np.float32)
        valid = dense_ids[0] >= 0
        dense[dense_ids[0][valid]] = dense_scores[0][valid]

        if mode == "bm25":
            order = np.argsort(-bm25)
        elif mode == "dense":
            order = np.argsort(-dense)
        else:
            rrf = np.zeros(len(self.chunks), dtype=np.float32)
            for scores in (bm25, dense):
                ranks = np.empty(len(scores), dtype=np.int64)
                ranks[np.argsort(-scores)] = np.arange(len(scores))
                rrf += 1.0 / (60 + ranks)
            order = np.argsort(-rrf)

        key = confidence_key(mode, False)
        hits = []
        for chunk_index in order[:k]:
            chunk = self.chunks[int(chunk_index)]
            scores = {
                "bm25": float(bm25[chunk_index]),
                "dense": float(dense[chunk_index]),
            }
            hits.append(Hit(chunk, scores[key], scores, key))
        return hits, (time.perf_counter() - started) * 1000


class CombinedRetriever:
    """Search the built-in paper index and optional uploaded-document index together."""

    def __init__(self, *retrievers):
        self.retrievers = [retriever for retriever in retrievers if retriever is not None]
        if not self.retrievers:
            raise ValueError("At least one document retriever is required.")
        self.settings = self.retrievers[0].settings

    def vocabulary(self, setting):
        return set().union(*(retriever.vocabulary(setting) for retriever in self.retrievers))

    def search(self, query, setting, k=None, pool=None, rerank=None, mode=None, paper=None):
        options = self.settings[setting]
        k = options["k"] if k is None else k
        combined = []
        elapsed_ms = 0.0
        for retriever in self.retrievers:
            hits, elapsed = retriever.search(
                query,
                setting,
                k=k,
                pool=pool,
                rerank=False,
                mode="hybrid",
                paper=paper,
            )
            combined.extend(hits)
            elapsed_ms += elapsed
        combined.sort(key=lambda hit: hit.scores.get("dense", hit.score), reverse=True)
        return combined[:k], elapsed_ms


def format_conversation_question(history, question):
    """Add recent turns so the existing RAG pipeline can resolve follow-up references."""
    usable_history = []
    for item in history:
        content = item["content"]
        normalized = content.strip().casefold()
        if item["role"] == "assistant" and (
            item.get("refused")
            or item.get("retracted")
            or normalized.startswith("the papers don't say.")
            or "could not be verified against the passages" in normalized
            or "[correction:" in normalized
        ):
            continue
        usable_history.append(item)
    recent = usable_history[-6:]
    if not recent:
        return question
    turns = "\n".join(
        f"{'User' if item['role'] == 'user' else 'Assistant'}: {item['content'][:800]}"
        for item in recent
    )
    return (
        "Conversation context (use only to interpret the current question; it is not evidence):\n"
        f"{turns}\n\nCurrent question: {question}"
    )
