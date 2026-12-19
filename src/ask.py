"""Extractive question answering over the local corpus.

Usage:
    python src/ask.py "Who is Elizabeth Bennet's proud suitor?"
    python src/ask.py "What does the Cheshire Cat do?" --k 3

There is no language model in the local pipeline, by design: the answer is
assembled from the most relevant sentences of the top retrieved chunks, and
every sentence carries a citation back to its source chunk. That makes the
output fully traceable -- and it is exactly the context block the Azure
version (azure/azure_rag.py) hands to Azure OpenAI to phrase an answer.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import get_retriever  # noqa: E402

STOP = set(
    "a an and are as at be by do does for from how in is it of on or that "
    "the their they this to was what when where which who whom why with".split()
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“'(])")
_WORD = re.compile(r"[a-z']+")


def query_terms(question: str) -> set[str]:
    return {w for w in _WORD.findall(question.lower()) if w not in STOP and len(w) > 2}


def extract_answer(question: str, passages: list[dict], max_sentences: int = 3) -> list[dict]:
    """Pick the sentences that best cover the question's terms, with citations."""
    terms = query_terms(question)
    scored = []
    for passage in passages:
        for sentence in _SENTENCE.split(passage["text"]):
            sentence = sentence.strip()
            if not 40 <= len(sentence) <= 420:
                continue
            words = _WORD.findall(sentence.lower())
            distinct = len(terms & set(words))
            if distinct == 0:
                continue
            mentions = sum(words.count(t) for t in terms)
            # Distinct question terms covered first, then total mentions,
            # lightly favouring higher-ranked chunks.
            score = distinct + 0.1 * mentions + 0.05 * passage["score"]
            scored.append({"sentence": sentence, "score": score, "passage": passage})
    scored.sort(key=lambda s: s["score"], reverse=True)

    chosen, seen = [], set()
    for item in scored:
        key = item["sentence"][:80].lower()
        if key in seen:  # overlapping chunks repeat sentences
            continue
        seen.add(key)
        chosen.append(item)
        if len(chosen) == max_sentences:
            break
    return chosen


def citation(passage: dict) -> str:
    return (f"[{passage['title']} by {passage['author']}, "
            f"chunk {passage['chunk_index']} ({passage['chunk_id']}), "
            f"score {passage['score']:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="question to answer from the corpus")
    parser.add_argument("--k", type=int, default=5, help="chunks to retrieve (default 5)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the TF-IDF index first")
    args = parser.parse_args()

    retriever = get_retriever(rebuild=args.rebuild)
    passages = retriever.search(args.question, k=args.k)

    print(f"Q: {args.question}\n")
    answer = extract_answer(args.question, passages)
    if answer:
        print("Answer (extractive, from the corpus):")
        for item in answer:
            print(f"  {item['sentence']} {citation(item['passage'])}")
    else:
        print("No sentence in the retrieved passages covers the question terms; "
              "showing the closest passages instead.")

    print("\nRetrieved passages:")
    for p in passages:
        snippet = p["text"][:300].replace("\n", " ")
        print(f"  {p['rank']}. {citation(p)}\n     {snippet}...")


if __name__ == "__main__":
    main()
