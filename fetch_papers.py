"""Download the three papers at their exact arXiv versions and record sha256 in a manifest.

Fails loudly if a version is missing or the PDF's arXiv stamp names a different version.
Usage: python fetch_papers.py
"""
import hashlib
import json
import sys
from datetime import datetime, timezone

import fitz  # pymupdf
import httpx

from config import ROOT

PAPERS = [
    {"paper_id": "1706.03762", "version": 7, "short": "Attention",
     "title": "Attention Is All You Need"},
    {"paper_id": "2410.00037", "version": 1, "short": "Moshi",
     "title": "Moshi: a speech-text foundation model for real-time dialogue"},
    {"paper_id": "2507.07955", "version": 2, "short": "DynamicChunking",
     "title": "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"},
]
PAPER_DIR = ROOT / "data" / "papers"
MANIFEST = PAPER_DIR / "manifest.json"


def pdf_path(p):
    return PAPER_DIR / f"{p['paper_id']}v{p['version']}.pdf"


def main():
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": "relay-assignment/1.0"}) as client:
        for p in PAPERS:
            versioned = f"{p['paper_id']}v{p['version']}"
            url = f"https://arxiv.org/pdf/{versioned}"
            out = pdf_path(p)
            if not out.exists():
                r = client.get(url)
                if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                    sys.exit(f"FAILED: {url} -> HTTP {r.status_code}, not a PDF. Wrong version?")
                out.write_bytes(r.content)
            data = out.read_bytes()
            # The arXiv stamp on page 1 carries the version, e.g. "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023".
            first_page = fitz.open(out)[0].get_text()
            if versioned not in first_page:
                sys.exit(f"FAILED: {out.name} does not carry the stamp '{versioned}'. Wrong version downloaded.")
            stamp = next((l for l in first_page.splitlines() if versioned in l), "")
            manifest.append({**p, "url": url, "file": out.name, "bytes": len(data),
                             "sha256": hashlib.sha256(data).hexdigest(), "arxiv_stamp": stamp.strip(),
                             "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            print(f"OK {versioned}  {len(data):>9,} bytes  sha256={manifest[-1]['sha256'][:16]}...  stamp='{stamp.strip()}'")
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest -> {MANIFEST}")


if __name__ == "__main__":
    main()
