import faiss
import numpy as np

import index
from index import Chunk, create_faiss_index, save_faiss_index


def test_faiss_flat_ip_matches_cosine_scores():
    vectors = np.asarray([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [2 ** -0.5, 2 ** -0.5],
    ], dtype=np.float32)
    query = np.asarray([[0.8, 0.6]], dtype=np.float32)

    index = create_faiss_index(vectors)
    scores, ids = index.search(query, len(vectors))

    expected = vectors @ query[0]
    np.testing.assert_array_equal(ids[0], np.argsort(-expected))
    np.testing.assert_allclose(scores[0], expected[ids[0]], atol=1e-6)


def test_faiss_index_persists(tmp_path):
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    path = tmp_path / "dense.faiss"

    save_faiss_index(vectors, path)
    loaded = faiss.read_index(str(path))

    assert loaded.ntotal == 2
    assert loaded.d == 2


def test_build_index_writes_faiss_alongside_existing_embeddings(tmp_path, monkeypatch):
    chunks = [
        Chunk("paper-0001", "id", "paper", "Paper title", 1, "1", 1, 1, 2, "first"),
        Chunk("paper-0002", "id", "paper", "Paper title", 1, "1", 1, 1, 2, "second"),
    ]

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return [1, 2]

    class FakeEmbedder:
        max_seq_length = 16
        tokenizer = FakeTokenizer()

        def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
            return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(index, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(index, "build_chunks", lambda *args: chunks)
    cfg = {"retrieval": {
        "tokenizer": "o200k_base",
        "exclude_references": True,
        "embed_model": "test-model",
    }}

    index.build_index(cfg, 400, 50, FakeEmbedder())

    assert (tmp_path / "c400_o50" / "dense.npy").exists()
    persisted = faiss.read_index(str(tmp_path / "c400_o50" / "dense.faiss"))
    assert persisted.ntotal == 2
