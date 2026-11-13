"""Extract the papers page by page, detect sections, chunk by tokens, build BM25 + dense indexes.

Usage:
  python index.py --inspect            # report extraction quality on sample pages
  python index.py --build              # build indexes for every chunk size used in config
"""
import argparse
import json
import re
from dataclasses import dataclass, asdict

import fitz
import numpy as np
import tiktoken

import config
from fetch_papers import PAPERS, pdf_path

INDEX_DIR = config.ROOT / "data" / "index"

NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z][A-Za-z0-9\-:,()&/' ]{2,80})$")
LETTERED = re.compile(r"^([A-H](?:\.\d{1,2}){0,2})\.?\s+([A-Z][A-Za-z0-9\-:,()&/' ]{2,80})$")
APPENDIX = re.compile(r"^Appendix ([A-H])\.?\s+([A-Z].{2,80})$")
NAMED = re.compile(r"^(Abstract|References|Acknowledgements?|Appendix|Introduction|Conclusions?)$", re.I)
REFERENCE_SECTIONS = re.compile(r"^(references|bibliography)$", re.I)
ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}v\d")


@dataclass
class Block:
    text: str
    page: int          # 1-based, as printed in citations
    section: str


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    paper_short: str
    paper_title: str
    version: int
    section: str
    page_start: int
    page_end: int
    n_tokens: int
    text: str

    def label(self):
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"
        # Numbered sections read "Sec 3.2.1"; named ones ("Abstract") are shown as-is.
        sec = f"Sec {self.section}" if re.match(r"^([A-H]|\d{1,2})(\.\d{1,2})*$", self.section) else self.section
        return f"[{self.paper_short} {self.paper_id}v{self.version}, {sec}, {pages}]"


# ---------------------------------------------------------------- extraction

def _order_blocks(raw, width):
    """Reading order that survives two-column pages: full-width blocks cut the page into bands,
    inside a band read the left column top-to-bottom, then the right column.
    raw items are dicts with a 'bbox'."""
    mid = width / 2

    def col(b):
        x0, _, x1, _ = b["bbox"]
        if x1 <= mid + 15:
            return 0
        if x0 >= mid - 15:
            return 1
        return -1

    raw = sorted(raw, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    two_col = sum(col(b) == 0 for b in raw) >= 3 and sum(col(b) == 1 for b in raw) >= 3
    if not two_col:
        return raw
    out, left, right = [], [], []
    for b in raw:
        c = col(b)
        if c == -1:
            out += left + right + [b]
            left, right = [], []
        else:
            (left if c == 0 else right).append(b)
    return out + left + right


def _lines(block):
    """Merge PDF lines that sit at the same height ('3.2.1' and 'Scaled Dot-Product Attention'
    are separate lines in the PDF). Returns [(text, all_bold)]."""
    merged = []
    for line in block.get("lines", []):
        spans = [s for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = " ".join(s["text"].strip() for s in spans)
        bold = all(s["flags"] & 16 or "Bold" in s["font"] or "Medi" in s["font"] or s["font"].startswith("CMBX")
                   or s["font"].endswith("TB") for s in spans)
        y = line["bbox"][1]
        if merged and abs(merged[-1][2] - y) < 2.0:
            prev_text, prev_bold, _ = merged[-1]
            merged[-1] = (prev_text + " " + text, prev_bold and bold, y)
        else:
            merged.append((text, bold, y))
    return [(t, b) for t, b, _ in merged]


def _heading(line, after_refs):
    line = line.strip()
    if line.endswith("."):            # run-in paragraph titles ("Encoder:" / "Routing Module.") are not sections
        return None
    m = NUMBERED.match(line)
    if m and int(m.group(1).split(".")[0]) <= 15:
        return f"{m.group(1)} {m.group(2).strip()}"
    m = APPENDIX.match(line)                     # Moshi style: "Appendix D. Characterizing ..."
    if m:
        return f"{m.group(1)} {m.group(2).strip()}"
    m = NAMED.match(line)
    if m:
        return m.group(1).title()
    # Appendix headings are lettered ("A Details"); only trust that after the references.
    m = LETTERED.match(line) if after_refs else None
    if m:
        return f"{m.group(1)} {m.group(2).strip()}"
    return None


def _repeated_margin_lines(doc):
    """Lines that repeat in the top/bottom band on 3+ pages are running headers/footers."""
    counts = {}
    for page in doc:
        h = page.rect.height
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            if b["bbox"][3] < 0.10 * h or b["bbox"][1] > 0.90 * h:
                for text, _ in _lines(b):
                    counts[text] = counts.get(text, 0) + 1
    return {t for t, n in counts.items() if n >= 3}


def _clean(text):
    """Repair what the math fonts break: '0 . 1' -> '0.1', 'warmup _ steps' -> 'warmup_steps'.
    Superscripts are still lost ('10 19' means 10^19): a known extraction limit."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(\d) \. (\d)", r"\1.\2", text)
    text = re.sub(r"(\w) _ (\w)", r"\1_\2", text)
    return text


def extract_blocks(paper):
    """Blocks in reading order, each tagged with the section it belongs to."""
    doc = fitz.open(pdf_path(paper))
    repeated = _repeated_margin_lines(doc)
    blocks, section, after_refs = [], "Front matter", False
    for pno, page in enumerate(doc, start=1):
        h = page.rect.height
        raw = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
        for b in _order_blocks(raw, page.rect.width):
            in_margin = b["bbox"][3] < 0.10 * h or b["bbox"][1] > 0.90 * h
            body = []
            for text, bold in _lines(b):
                if ARXIV_STAMP.match(text) or text in repeated:
                    continue                                  # version stamp, running header
                if in_margin and text.isdigit():
                    continue                                  # page number
                head = _heading(text, after_refs) if bold and len(text) < 90 else None
                if head:
                    if body:                                  # text before the heading stays in the old section
                        blocks.append(Block(_clean("\n".join(body)), pno, section))
                        body = []
                    section = head
                    after_refs = after_refs or bool(REFERENCE_SECTIONS.match(head))
                else:
                    body.append(text)
            if body:
                blocks.append(Block(_clean("\n".join(body)), pno, section))
    return blocks


def section_number(section):
    """'3.2.1 Scaled Dot-Product Attention' -> '3.2.1'; 'References' -> 'References'."""
    head = section.split(" ", 1)[0]
    return head if re.match(r"^([A-H]|\d{1,2})(\.\d{1,2})*$", head) else section


# ---------------------------------------------------------------- chunking

def chunk_units(units, size, overlap):
    """units: list of (token_ids, page). Returns [(token_ids, page_start, page_end)].

    A sliding window over the concatenated tokens of ONE section. overlap=0 gives disjoint
    windows; the final window may be shorter than `size`.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"need size > overlap >= 0, got size={size} overlap={overlap}")
    tokens, pages = [], []
    for ids, page in units:
        tokens.extend(ids)
        pages.extend([page] * len(ids))
    out, step = [], size - overlap
    for start in range(0, len(tokens), step):
        window = tokens[start:start + size]
        if not window:
            break
        out.append((window, pages[start], pages[start + len(window) - 1]))
        if start + size >= len(tokens):
            break
    return out


def build_chunks(size, overlap, exclude_references, enc):
    chunks = []
    for paper in PAPERS:
        blocks = extract_blocks(paper)
        # Group consecutive blocks by section so a chunk never straddles two sections.
        groups = []
        for b in blocks:
            if groups and groups[-1][0] == b.section:
                groups[-1][1].append(b)
            else:
                groups.append((b.section, [b]))
        n = 0
        for section, group in groups:
            if exclude_references and REFERENCE_SECTIONS.match(section):
                continue
            # disallowed_special=(): the Dynamic Chunking paper literally contains "<|endoftext|>".
            units = [(enc.encode(b.text + "\n", disallowed_special=()), b.page) for b in group]
            for ids, p0, p1 in chunk_units(units, size, overlap):
                n += 1
                chunks.append(Chunk(
                    chunk_id=f"{paper['short']}-{n:04d}", paper_id=paper["paper_id"],
                    paper_short=paper["short"], paper_title=paper["title"], version=paper["version"],
                    section=section_number(section), page_start=p0, page_end=p1,
                    n_tokens=len(ids), text=enc.decode(ids).strip()))
    return chunks


def index_dir(size, overlap):
    return INDEX_DIR / f"c{size}_o{overlap}"


def faiss_path(size, overlap):
    return index_dir(size, overlap) / "dense.faiss"


def create_faiss_index(vectors):
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("FAISS is required; install dependencies from requirements.txt") from exc

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[0] or not vectors.shape[1]:
        raise ValueError("FAISS vectors must be a non-empty 2D array")
    if not np.isfinite(vectors).all():
        raise ValueError("FAISS vectors must contain only finite values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
        raise ValueError("FAISS cosine-search vectors must be L2-normalized")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    return index


def save_faiss_index(vectors, path):
    import faiss

    path = config.ROOT / path if not path.is_absolute() else path
    path.parent.mkdir(parents=True, exist_ok=True)
    index = create_faiss_index(vectors)
    faiss.write_index(index, str(path))
    return index


def load_faiss_index(size, overlap, expected_count):
    import faiss

    path = faiss_path(size, overlap)
    if not path.exists():
        raise FileNotFoundError(f"Missing FAISS index {path}; run `python index.py --build-faiss`")
    index = faiss.read_index(str(path))
    if index.ntotal != expected_count:
        raise ValueError(f"FAISS index has {index.ntotal} vectors but chunks.json has {expected_count}")
    return index


def build_faiss_from_saved_embeddings(cfg):
    sizes = sorted({(s["chunk_tokens"], s["overlap"]) for s in cfg["retrieval"]["settings"].values()})
    for size, overlap in sizes:
        out = index_dir(size, overlap)
        vectors = np.load(out / "dense.npy", mmap_mode="r")
        index = save_faiss_index(vectors, faiss_path(size, overlap))
        meta_path = out / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["dense_index"] = "faiss.IndexFlatIP"
        meta["dense_metric"] = "inner_product (L2-normalized embeddings)"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"c{size}_o{overlap}: FAISS vectors={index.ntotal} dimension={index.d}")


def search_text(c):
    # The section title is indexed with the text: it carries strong topical words.
    return f"{c.paper_title}. {c.section}. {c.text}"


def build_index(cfg, size, overlap, embedder=None):
    rcfg = cfg["retrieval"]
    enc = tiktoken.get_encoding(rcfg["tokenizer"])
    chunks = build_chunks(size, overlap, rcfg["exclude_references"], enc)
    out = index_dir(size, overlap)
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], indent=1), encoding="utf-8")
    if embedder is None:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(rcfg["embed_model"], device="cpu")
    vecs = embedder.encode([search_text(c) for c in chunks], batch_size=32,
                           normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype=np.float32)
    np.save(out / "dense.npy", vecs)
    save_faiss_index(vecs, faiss_path(size, overlap))
    meta = {"chunk_tokens": size, "overlap": overlap, "tokenizer": rcfg["tokenizer"],
            "embed_model": rcfg["embed_model"], "exclude_references": rcfg["exclude_references"],
            "n_chunks": len(chunks), "dense_index": "faiss.IndexFlatIP",
            "dense_metric": "inner_product (L2-normalized embeddings)"}
    # Report how much of each chunk the embedding model actually sees.
    max_len = embedder.max_seq_length
    wp = [len(embedder.tokenizer.encode(search_text(c), add_special_tokens=True)) for c in chunks]
    meta["embed_max_seq_length"] = max_len
    meta["chunks_truncated_pct"] = round(100 * sum(w > max_len for w in wp) / len(wp), 1)
    meta["wordpieces_invisible_pct"] = round(100 * sum(max(0, w - max_len) for w in wp) / sum(wp), 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_chunks(size, overlap):
    data = json.loads((index_dir(size, overlap) / "chunks.json").read_text(encoding="utf-8"))
    return [Chunk(**d) for d in data]


# ---------------------------------------------------------------- inspection

def inspect():
    """Print what extraction looks like, so problems are visible rather than assumed."""
    for paper in PAPERS:
        blocks = extract_blocks(paper)
        doc = fitz.open(pdf_path(paper))
        text = "\n".join(b.text for b in blocks)
        sections = []
        for b in blocks:
            if not sections or sections[-1] != b.section:
                sections.append(b.section)
        odd = sum(1 for ch in text if ord(ch) > 0x2000 and not ch.isalpha())
        two_col_pages = 0
        for page in doc:
            raw = [b for b in page.get_text("blocks") if b[6] == 0]
            mid = page.rect.width / 2
            if sum(b[2] <= mid + 15 for b in raw) >= 3 and sum(b[0] >= mid - 15 for b in raw) >= 3:
                two_col_pages += 1
        print(f"\n=== {paper['short']} {paper['paper_id']}v{paper['version']}: {len(doc)} pages, "
              f"{len(blocks)} blocks, {len(text):,} chars")
        print(f"pages that look two-column: {two_col_pages}/{len(doc)}")
        print(f"symbol chars (math/odd glyphs): {odd} ({100 * odd / max(1, len(text)):.2f}% of chars)")
        print(f"sections detected ({len(sections)}): " + " | ".join(s[:40] for s in sections))
        for pno in (2, 4):
            sample = [b for b in blocks if b.page == pno][:3]
            for b in sample:
                print(f"  p.{pno} [{b.section[:30]}] {b.text[:160]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--build-faiss", action="store_true",
                    help="create FAISS indexes from existing dense.npy files without re-embedding")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    if a.inspect:
        inspect()
    if a.build:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(cfg["retrieval"]["embed_model"], device="cpu")
        sizes = sorted({(s["chunk_tokens"], s["overlap"]) for s in cfg["retrieval"]["settings"].values()})
        for size, overlap in sizes:
            print(f"c{size}_o{overlap}:", json.dumps(build_index(cfg, size, overlap, embedder)))
    if a.build_faiss:
        build_faiss_from_saved_embeddings(cfg)


if __name__ == "__main__":
    main()
