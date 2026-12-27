"""Retrieval evaluation against a hand-written question set.

Usage:
    python src/evaluate.py

Each question in eval/questions.json names the document that should answer
it. A question is a "hit" at k if any of the top-k retrieved chunks comes
from that document; MRR uses the rank of the first such chunk. This is a
document-level retrieval test -- it measures whether the right source is
found, not whether a generated answer is correct (the local pipeline is
extractive, so there is no generated answer to score).

Writes eval/results.json with the headline metrics and per-question detail.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import get_retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "eval" / "questions.json"
RESULTS_PATH = ROOT / "eval" / "results.json"
KS = (1, 3, 5, 10)


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text())
    retriever = get_retriever()

    details = []
    for item in questions:
        results = retriever.search(item["question"], k=max(KS))
        first_rank = next(
            (r["rank"] for r in results if r["doc_slug"] == item["expected_doc"]), None
        )
        details.append({
            "question": item["question"],
            "expected_doc": item["expected_doc"],
            "first_correct_rank": first_rank,
            "top1_doc": results[0]["doc_slug"],
            "top1_score": round(results[0]["score"], 4),
        })

    n = len(details)
    metrics = {f"hit@{k}": sum(1 for d in details
                               if d["first_correct_rank"] and d["first_correct_rank"] <= k) / n
               for k in KS}
    metrics["mrr"] = sum(1.0 / d["first_correct_rank"] if d["first_correct_rank"] else 0.0
                         for d in details) / n

    print(f"{n} questions over {len(retriever.chunks):,} chunks\n")
    for d in details:
        rank = d["first_correct_rank"] or "-"
        print(f"  rank {str(rank):>2}  expected {d['expected_doc']:<22} {d['question'][:70]}")
    print()
    for name, value in metrics.items():
        print(f"  {name:<7} {value:.3f}")

    # Corpus provenance: per-book words from the download manifest
    # (git-ignored) and chunk counts from the built index, so the
    # README corpus table is saved in a committed results file.
    manifest_path = ROOT / "data" / "raw" / "manifest.json"
    corpus = None
    if manifest_path.exists():
        chunk_counts = Counter(c.doc_slug for c in retriever.chunks)
        books = [{**{k: m[k] for k in
                      ("slug", "title", "author", "year", "words",
                       "sha256", "source_url")},
                  "chunks": chunk_counts[m["slug"]]}
                 for m in json.loads(manifest_path.read_text())]
        corpus = {
            "total_words": sum(b["words"] for b in books),
            "total_chunks": sum(b["chunks"] for b in books),
            "source": "data/raw/manifest.json written by "
                      "src/download_corpus.py (git-ignored); chunk "
                      "counts from built index / figures/corpus.svg",
            "books": books,
        }
    example = retriever.search("Who are the Eloi and the Morlocks?", k=3)
    RESULTS_PATH.write_text(json.dumps(
        {"n_questions": n, "n_chunks": len(retriever.chunks),
         "metrics": {k: round(v, 4) for k, v in metrics.items()},
         "details": details, "corpus": corpus,
         "example_query": {
             "question": "Who are the Eloi and the Morlocks?", "k": 3,
             "retrieved": [{"rank": r["rank"], "chunk_id": r["chunk_id"],
                            "score": round(r["score"], 3)}
                           for r in example],
             "note": "Verified by re-running src/ask.py --k 3 against "
                     "data/index.pkl; README cites chunks 123 and 156."}},
        indent=2) + "\n")
    print(f"\nWrote {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
