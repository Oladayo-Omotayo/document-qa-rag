"""TF-IDF retrieval over document chunks.

Local, dependency-light stand-in for a vector database: chunks are embedded
as TF-IDF vectors (word 1-2 grams, sublinear term frequency, English stop
words removed) and ranked by cosine similarity. The interface mirrors the
Azure version in azure/ -- build an index once, then search(query, k) --
so swapping TF-IDF for Azure AI Search hybrid retrieval changes only this
layer, not the QA or evaluation code.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunking import Chunk, chunk_document  # noqa: E402
from corpus import BOOKS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INDEX_PATH = ROOT / "data" / "index.pkl"


class Retriever:
    def __init__(self, chunks: list[Chunk], vectorizer: TfidfVectorizer, matrix):
        self.chunks = chunks
        self.vectorizer = vectorizer
        self.matrix = matrix

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "Retriever":
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=60_000,
            sublinear_tf=True,
            stop_words="english",
        )
        matrix = vectorizer.fit_transform([c.text for c in chunks])
        return cls(chunks, vectorizer, matrix)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return the top-k chunks for a query, best first, with scores."""
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        top = scores.argsort()[::-1][:k]
        results = []
        for rank, idx in enumerate(top, start=1):
            chunk = self.chunks[idx]
            results.append({
                "rank": rank,
                "score": float(scores[idx]),
                "chunk_id": chunk.chunk_id,
                "doc_slug": chunk.doc_slug,
                "title": chunk.title,
                "author": chunk.author,
                "chunk_index": chunk.chunk_index,
                "char_offset": chunk.char_offset,
                "text": chunk.text,
            })
        return results

    def save(self, path: Path = INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"chunks": self.chunks, "vectorizer": self.vectorizer,
                         "matrix": self.matrix}, fh)

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "Retriever":
        with path.open("rb") as fh:
            state = pickle.load(fh)  # noqa: S301 - own index file, built locally
        return cls(state["chunks"], state["vectorizer"], state["matrix"])


def load_chunks() -> list[Chunk]:
    """Chunk every downloaded book. Raises with instructions if data is absent."""
    manifest_path = RAW_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Corpus not downloaded yet. Run: python src/download_corpus.py"
        )
    manifest = {m["slug"]: m for m in json.loads(manifest_path.read_text())}
    chunks: list[Chunk] = []
    for book in BOOKS:
        meta = manifest[book["slug"]]
        text = (ROOT / meta["file"]).read_text(encoding="utf-8")
        chunks.extend(chunk_document(book["slug"], book["title"], book["author"], text))
    return chunks


def get_retriever(rebuild: bool = False) -> Retriever:
    if INDEX_PATH.exists() and not rebuild:
        return Retriever.load()
    retriever = Retriever.build(load_chunks())
    retriever.save()
    return retriever
