"""Build (or rebuild) the local TF-IDF index from the downloaded corpus.

Usage:
    python src/build_index.py
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import INDEX_PATH, Retriever, load_chunks  # noqa: E402


def main() -> None:
    start = time.time()
    chunks = load_chunks()
    retriever = Retriever.build(chunks)
    retriever.save()

    per_doc = Counter(c.title for c in chunks)
    for title, count in per_doc.items():
        print(f"{title:<40} {count:>6,} chunks")
    vocab = len(retriever.vectorizer.vocabulary_)
    print(f"\n{len(chunks):,} chunks | TF-IDF vocabulary {vocab:,} terms "
          f"| index {INDEX_PATH.name} ({INDEX_PATH.stat().st_size / 1e6:.1f} MB) "
          f"| built in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
