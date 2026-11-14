import fitz
import numpy as np

from uploaded_documents import (
    CombinedRetriever,
    UploadedDocumentsRetriever,
    chunks_from_pdfs,
    format_conversation_question,
)


def make_pdf(pages):
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        if isinstance(texts, str):
            texts = [texts]
        vectors = []
        for text in texts:
            lower = text.lower()
            vector = [float("alpha" in lower), float("beta" in lower)]
            norm = np.linalg.norm(vector) or 1.0
            vectors.append([value / norm for value in vector])
        return np.asarray(vectors, dtype=np.float32)


def test_chunks_keep_pdf_page_and_filename_for_citations():
    chunks = chunks_from_pdfs(
        [("report.pdf", make_pdf(["alpha finding", "beta finding"]))],
        chunk_tokens=100,
        overlap=10,
    )

    assert [chunk.page for chunk in chunks] == [1, 2]
    assert chunks[0].label() == "[report.pdf, p.1]"
    assert "beta finding" in chunks[1].text


def test_uploaded_retriever_returns_matching_document_chunk():
    cfg = {
        "retrieval": {
            "settings": {
                "dense": {"k": 2, "mode": "dense"},
            },
        },
    }
    chunks = chunks_from_pdfs(
        [
            ("alpha.pdf", make_pdf(["alpha research result"])),
            ("beta.pdf", make_pdf(["beta research result"])),
        ],
        chunk_tokens=100,
        overlap=10,
    )
    retriever = UploadedDocumentsRetriever(cfg, chunks, FakeEmbedder())

    hits, _ = retriever.search("alpha", "dense", k=1)

    assert hits[0].chunk.document_name == "alpha.pdf"
    assert hits[0].chunk.label() == "[alpha.pdf, p.1]"


def test_combined_retriever_searches_built_in_and_uploaded_documents():
    cfg = {
        "retrieval": {
            "settings": {
                "dense": {"k": 2, "mode": "dense"},
            },
        },
    }
    built_in = UploadedDocumentsRetriever(
        cfg,
        chunks_from_pdfs([("included.pdf", make_pdf(["alpha built-in finding"]))],
                         chunk_tokens=100, overlap=10),
        FakeEmbedder(),
    )
    uploaded = UploadedDocumentsRetriever(
        cfg,
        chunks_from_pdfs([("extra.pdf", make_pdf(["alpha uploaded finding"]))],
                         chunk_tokens=100, overlap=10),
        FakeEmbedder(),
    )

    hits, _ = CombinedRetriever(built_in, uploaded).search("alpha", "dense", k=2)

    assert {hit.chunk.document_name for hit in hits} == {"included.pdf", "extra.pdf"}


def test_follow_up_context_includes_recent_turns_and_current_question():
    history = [
        {"role": "user", "content": "What does report A say about cost?"},
        {"role": "assistant", "content": "It reports a lower cost. [S1]"},
    ]

    contextual_question = format_conversation_question(history, "How about report B?")

    assert "What does report A say about cost?" in contextual_question
    assert "It reports a lower cost." in contextual_question
    assert "Current question: How about report B?" in contextual_question
    assert format_conversation_question([], "Standalone question") == "Standalone question"


def test_failed_assistant_answer_is_not_reused_as_follow_up_context():
    history = [
        {"role": "user", "content": "How long was training?"},
        {
            "role": "assistant",
            "content": "The papers don't say. (A drafted answer could not be verified against the passages.)",
        },
    ]

    contextual_question = format_conversation_question(history, "What about the big model?")

    assert "How long was training?" in contextual_question
    assert "The papers don't say" not in contextual_question
    assert "Current question: What about the big model?" in contextual_question
