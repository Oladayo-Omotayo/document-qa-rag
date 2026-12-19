"""Generate the README figures (SVG) with matplotlib.

Usage:
    python src/make_figures.py

figures/architecture.svg   local pipeline vs Azure production design
figures/evaluation.svg     hit@k / MRR from eval/results.json (real run)
figures/corpus.svg         chunks per document from the built index
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import get_retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
NAVY, TEAL, AMBER, GREY = "#1f3a5f", "#1b9aaa", "#f2a541", "#6b7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})


def _box(ax, x, y, w, h, title, body, face):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=face, edgecolor="white", linewidth=1.5))
    ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white")
    ax.text(x + w / 2, y + h / 2 - 0.32, body, ha="center", va="center",
            fontsize=8.2, color="white", linespacing=1.45)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=1.6, color=NAVY))


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(5.5, 5.35, "Document QA (RAG): local pipeline and Azure production design",
            ha="center", fontsize=13, fontweight="bold", color=NAVY)

    ax.text(0.15, 4.72, "LOCAL  (runs today, no API keys)", fontsize=9.5,
            fontweight="bold", color=TEAL)
    local = [
        ("Corpus", "8 public-domain\nbooks (Gutenberg)"),
        ("Chunking", "180 words\n40-word overlap"),
        ("Index", "TF-IDF 1–2 grams\ncosine similarity"),
        ("Retrieval", "top-k chunks\nwith citations"),
        ("Answer", "extractive:\nbest sentences"),
    ]
    for i, (title, body) in enumerate(local):
        x = 0.15 + i * 2.18
        _box(ax, x, 3.35, 1.95, 1.15, title, body, TEAL)
        if i:
            _arrow(ax, x - 0.23, 3.92, x - 0.02, 3.92)

    ax.text(0.15, 2.92, "AZURE  (ready to run once resources exist — not yet run live)",
            fontsize=9.5, fontweight="bold", color=AMBER)
    azure = [
        ("Corpus", "same chunks\nfrom src/"),
        ("Embeddings", "Azure OpenAI\ntext-embedding-3-small"),
        ("Index", "Azure AI Search\nhybrid + HNSW vector"),
        ("Retrieval", "keyword + vector\ntop-k passages"),
        ("Answer", "Azure OpenAI chat\ncited, grounded"),
    ]
    for i, (title, body) in enumerate(azure):
        x = 0.15 + i * 2.18
        _box(ax, x, 1.55, 1.95, 1.15, title, body, NAVY)
        if i:
            _arrow(ax, x - 0.23, 2.12, x - 0.02, 2.12)

    ax.annotate("", xy=(1.1, 1.5), xytext=(1.1, 3.3),
                arrowprops=dict(arrowstyle="-|>", color=GREY, ls="dashed", lw=1.4))
    ax.text(5.5, 0.95, "Same chunking, same citations, same evaluation set — only the "
                       "retrieval and answer layers change.",
            ha="center", fontsize=9, color=GREY, style="italic")
    ax.text(5.5, 0.45, "Evaluation: 24 hand-written questions · hit@k and MRR on document retrieval",
            ha="center", fontsize=9, color=GREY)
    fig.savefig(FIGURES / "architecture.svg", bbox_inches="tight")
    plt.close(fig)


def evaluation() -> None:
    results = json.loads((ROOT / "eval" / "results.json").read_text())
    metrics = results["metrics"]
    labels = ["hit@1", "hit@3", "hit@5", "hit@10", "MRR"]
    values = [metrics["hit@1"], metrics["hit@3"], metrics["hit@5"],
              metrics["hit@10"], metrics["mrr"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(labels, values, color=[TEAL] * 4 + [AMBER], width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}",
                ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"Retrieval evaluation — {results['n_questions']} questions, "
                 f"{results['n_chunks']:,} chunks", color=NAVY, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "evaluation.svg", bbox_inches="tight")
    plt.close(fig)


def corpus() -> None:
    retriever = get_retriever()
    counts = Counter(c.title for c in retriever.chunks)
    titles = [t.replace("Alice's Adventures in Wonderland", "Alice in Wonderland")
              for t in counts]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.barh(titles[::-1], list(counts.values())[::-1], color=NAVY, height=0.62)
    for bar, value in zip(bars, list(counts.values())[::-1]):
        ax.text(value + 12, bar.get_y() + bar.get_height() / 2, f"{value:,}",
                va="center", fontsize=9.5, color=NAVY)
    ax.set_xlabel("Chunks (180 words, 40-word overlap)")
    ax.set_title(f"Corpus: {len(counts)} books, {sum(counts.values()):,} chunks",
                 color=NAVY, fontweight="bold")
    ax.set_xlim(0, max(counts.values()) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "corpus.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    architecture()
    evaluation()
    corpus()
    print("Wrote figures/architecture.svg, figures/evaluation.svg, figures/corpus.svg")
