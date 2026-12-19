"""Word-based chunking with overlap.

Chunks are the retrieval unit. 180 words (~one long paragraph) is small
enough to pinpoint a passage and large enough to carry context; a 40-word
overlap means a fact sitting on a boundary still appears whole in at least
one chunk. Each chunk keeps its source document and character offset so
answers can cite exactly where a passage came from.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

CHUNK_WORDS = 180
OVERLAP_WORDS = 40
_WORD = re.compile(r"\S+")


@dataclass
class Chunk:
    chunk_id: str          # e.g. "frankenstein#0123"
    doc_slug: str
    title: str
    author: str
    chunk_index: int       # position within the document
    char_offset: int       # offset of the chunk start in the source text
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_document(doc_slug: str, title: str, author: str, text: str,
                   chunk_words: int = CHUNK_WORDS,
                   overlap_words: int = OVERLAP_WORDS) -> list[Chunk]:
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")
    spans = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    step = chunk_words - overlap_words
    chunks: list[Chunk] = []
    for index, start in enumerate(range(0, max(len(spans), 1), step)):
        window = spans[start:start + chunk_words]
        if not window:
            break
        # Drop a tiny trailing remainder already covered by the previous chunk.
        if index > 0 and len(window) <= overlap_words:
            break
        char_start, char_end = window[0][0], window[-1][1]
        passage = re.sub(r"\s+", " ", text[char_start:char_end]).strip()
        chunks.append(Chunk(
            chunk_id=f"{doc_slug}#{index:04d}",
            doc_slug=doc_slug,
            title=title,
            author=author,
            chunk_index=index,
            char_offset=char_start,
            text=passage,
        ))
        if start + chunk_words >= len(spans):
            break
    return chunks
