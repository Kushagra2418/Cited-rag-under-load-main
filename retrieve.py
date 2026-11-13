"""Local retrieval: BM25, dense (MiniLM, cosine via FAISS), hybrid (reciprocal rank fusion),
optional cross-encoder re-rank of a candidate pool. Costs zero Groq tokens.

Models and indexes are loaded once (constructor / first use) so per-request latency is only search.
Usage: python retrieve.py "what is the dimension of the keys" [--setting c400_p16_k4_rerank]
"""
import argparse
import re
import time
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

import config
import index as idx

STOP = set("""a an the of to in on for and or is are was were be been by with as at from that this these
those it its what which who whom how why when where does do did can could should would will shall may might
paper papers about into than then there their they them we our you your i me my not no""".split())
PAPER_HINTS = {
    "Attention": ["attention is all you need", "transformer paper", "vaswani", "1706.03762"],
    "Moshi": ["moshi", "mimi", "helium", "2410.00037"],
    "DynamicChunking": ["h-net", "hnet", "dynamic chunking", "2507.07955"],
}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk: idx.Chunk
    score: float                       # the score the decide step thresholds on (see confidence_key)
    scores: dict = field(default_factory=dict)
    key: str = ""                      # which score `score` is: rerank | dense | bm25


class _Index:
    def __init__(self, size, overlap):
        self.chunks = idx.load_chunks(size, overlap)
        self.faiss = idx.load_faiss_index(size, overlap, len(self.chunks))
        self.bm25 = BM25Okapi([tokenize(idx.search_text(c)) for c in self.chunks])
        self.vocab = set().union(*(set(tokenize(idx.search_text(c))) for c in self.chunks))


class Retriever:
    def __init__(self, cfg):
        from sentence_transformers import SentenceTransformer
        self.cfg = cfg["retrieval"]
        self.settings = self.cfg["settings"]
        self.embedder = SentenceTransformer(self.cfg["embed_model"], device="cpu")
        self.reranker = None
        if any(s["rerank"] for s in self.settings.values()):
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.cfg["rerank_model"], device="cpu", max_length=512)
        self._indexes = {}
        for s in self.settings.values():           # load every index now, not on the first request
            self._index(s)

    def _index(self, s):
        key = (s["chunk_tokens"], s["overlap"])
        if key not in self._indexes:
            self._indexes[key] = _Index(*key)
        return self._indexes[key]

    def vocabulary(self, setting):
        return self._index(self.settings[setting]).vocab

    def search(self, query, setting, k=None, pool=None, rerank=None, mode=None, paper=None):
        """Returns (hits, elapsed_ms). Overrides (k/pool/rerank/mode) are how the decide step
        widens or degrades a search without changing the configured setting."""
        t0 = time.perf_counter()
        s = self.settings[setting]
        k = s["k"] if k is None else k
        pool = s["pool"] if pool is None else pool
        rerank = s["rerank"] if rerank is None else rerank
        mode = s["mode"] if mode is None else mode
        ix = self._index(s)
        allowed = np.array([paper is None or c.paper_short == paper for c in ix.chunks])
        n_cand = max(pool, k)

        bm25 = np.asarray(ix.bm25.get_scores(tokenize(query)))
        query_vec = np.asarray(self.embedder.encode(query, normalize_embeddings=True), dtype=np.float32)
        query_vec = np.ascontiguousarray(query_vec.reshape(1, -1))
        dense_scores, dense_ids = ix.faiss.search(query_vec, len(ix.chunks))
        dense = np.full(len(ix.chunks), -np.inf, dtype=np.float32)
        valid = dense_ids[0] >= 0
        dense[dense_ids[0][valid]] = dense_scores[0][valid]
        bm25[~allowed] = -np.inf
        dense[~allowed] = -np.inf

        if mode == "bm25":
            order = np.argsort(-bm25)[:n_cand]
        elif mode == "dense":
            order = np.argsort(-dense)[:n_cand]
        else:
            # Reciprocal rank fusion: robust to BM25 and cosine living on different scales.
            rrf = np.zeros(len(ix.chunks))
            for scores in (bm25, dense):
                ranks = np.empty(len(scores), dtype=int)
                ranks[np.argsort(-scores)] = np.arange(len(scores))
                rrf += 1.0 / (60 + ranks)
            rrf[~allowed] = -np.inf
            order = np.argsort(-rrf)[:n_cand]
        order = [i for i in order if allowed[i]]

        hits = [Hit(ix.chunks[i], 0.0, {"bm25": float(bm25[i]), "dense": float(dense[i])}) for i in order]
        if rerank and self.reranker is not None and hits:
            logits = self.reranker.predict([(query, idx.search_text(h.chunk)) for h in hits])
            for h, z in zip(hits, logits):
                h.scores["rerank"] = float(z)
            hits.sort(key=lambda h: -h.scores["rerank"])
        hits = hits[:k]
        key = confidence_key(mode, rerank and self.reranker is not None)
        for h in hits:
            h.score, h.key = h.scores[key], key
        return hits, (time.perf_counter() - t0) * 1000


def confidence_key(mode, reranked):
    """Which score the decide step trusts: re-rank logit > cosine > BM25."""
    if reranked:
        return "rerank"
    return "bm25" if mode == "bm25" else "dense"


def min_score(cfg, key):
    return cfg["retrieval"][f"min_score_{key}"]


def papers_named(question):
    q = question.lower()
    return [p for p, hints in PAPER_HINTS.items() if any(h in q for h in hints)]


def bench(cfg, r):
    """Search latency per setting over every question in questions.json (local CPU, zero tokens)."""
    import json
    qs = [q["question"] for q in json.loads(config.path(cfg["eval"]["questions"]).read_text(encoding="utf-8"))["questions"]]
    print(f"Search latency on this machine, N={len(qs)} queries per setting (after 1 warm-up), numpy linear percentiles")
    print("| Setting | p50 ms | p95 ms | max ms |\n|---|---|---|---|")
    for name in r.settings:
        r.search(qs[0], name)
        ms = [r.search(q, name)[1] for q in qs]
        print(f"| {name} | {np.percentile(ms, 50):.1f} | {np.percentile(ms, 95):.1f} | {max(ms):.1f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--setting", default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    if a.bench:
        return bench(cfg, Retriever(cfg))
    setting = a.setting if a.setting is not None else cfg["retrieval"]["active_setting"]
    r = Retriever(cfg)
    hits, ms = r.search(a.query, setting)
    hits, ms = r.search(a.query, setting)        # second call = warm timing
    print(f"{setting}: {ms:.1f} ms (warm)")
    for i, h in enumerate(hits, 1):
        sc = " ".join(f"{k}={v:.3f}" for k, v in h.scores.items())
        print(f"[S{i}] {h.chunk.label()} score={h.score:.3f} ({sc})\n     {h.chunk.text[:200]!r}")


if __name__ == "__main__":
    main()
