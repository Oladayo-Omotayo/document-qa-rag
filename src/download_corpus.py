"""Download the corpus from Project Gutenberg and strip its boilerplate.

Usage:
    python src/download_corpus.py

Writes data/raw/<slug>.txt for each book plus data/raw/manifest.json with
source URLs, byte/word counts and SHA-256 checksums. The data/ directory is
git-ignored: the texts are re-downloaded, never committed.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import BOOKS, book_url  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

START = re.compile(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S)
END = re.compile(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S)


def strip_boilerplate(text: str) -> str:
    start = START.search(text)
    if start:
        text = text[start.end():]
    end = END.search(text)
    if end:
        text = text[:end.start()]
    return text.strip() + "\n"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for book in BOOKS:
        url = book_url(book)
        request = urllib.request.Request(
            url, headers={"User-Agent": "document-qa-rag/1.0 (portfolio project)"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read()
        text = strip_boilerplate(raw.decode("utf-8", errors="replace"))
        words = len(text.split())
        if words < 5_000:
            raise RuntimeError(f"{book['slug']}: only {words} words downloaded; aborting")
        path = RAW_DIR / f"{book['slug']}.txt"
        path.write_text(text, encoding="utf-8")
        entry = {
            **book,
            "source_url": url,
            "file": f"data/raw/{book['slug']}.txt",
            "words": words,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        manifest.append(entry)
        print(f"{book['title']:<40} {words:>8,} words  -> {path.relative_to(ROOT)}")

    (RAW_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    total = sum(m["words"] for m in manifest)
    print(f"\n{len(manifest)} books, {total:,} words total. Manifest: data/raw/manifest.json")


if __name__ == "__main__":
    main()
