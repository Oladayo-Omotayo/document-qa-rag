# Document QA with Retrieval-Augmented Generation (RAG)

## In plain English

**The problem.** Organisations sit on large collections of documents —
manuals, policies, reports — that are only useful if people can ask them
questions and trust the answers. A system that simply makes up a plausible
reply is worse than useless; the answer needs to come from the documents
themselves, with a source you can check.

**The data.** Eight well-known public-domain books (729,256 words in total),
used as a safe, open stand-in for a real document collection.

**How it works, step by step:**

1. Download the eight books and clean off the publisher's boilerplate text.
2. Split each book into short passages of about 180 words, keeping a note of
   exactly where each passage came from.
3. Build a searchable index of those passages, based on the words they contain.
4. When someone asks a question, find the passages that match it best.
5. Build the answer only from sentences in those passages, and show a
   citation for each one, so nothing is paraphrased or invented.
6. Test the system on 24 hand-written questions (three per book) to check
   whether it finds the right source.

![How the system works](figures/architecture.svg)

**What was found.** The right book was the very first result for 23 of the
24 test questions, and it appeared in the top three results for all 24. The
one question that needed a little more digging came from reflective,
philosophical writing with few distinctive words to match on — a known weak
spot of word-matching search. A production version using Microsoft Azure AI
services is also written and ready to run, but it has not yet been run
against a live Azure account, so no results are claimed for it.

**What this means for a client.** The value here is trust: every answer can
be traced back to its source passage before anyone acts on it. The project
also shows a sensible buying decision — prove the search works well on a
laptop first, measure it honestly, and only then pay for cloud services to
scale it up.

---

## Technical detail

A question-answering pipeline over real documents, built in two layers:

1. **Local pipeline (runs today, no API keys)** — download an open corpus,
   chunk it, index it with TF-IDF, retrieve passages by cosine similarity,
   and answer *extractively*: the reply is assembled from the most relevant
   sentences in the corpus, each with a citation to its source chunk.
2. **Azure production version (ready to run)** — the same chunking and
   citations, with retrieval moved to **Azure AI Search** (hybrid keyword +
   vector) and answer generation to **Azure OpenAI**. This code is written
   and schema-checked locally (`--dry-run`) but **has not yet been run
   against a live Azure subscription**; it needs only environment variables
   once the resources exist.

## Problem

Large document collections are only useful if you can ask them questions and
trust the answers. Retrieval-augmented generation grounds an answer in
retrieved passages instead of a model's memory — but the retrieval layer is
where quality is won or lost, and it is the part you can measure. This
project builds that layer end to end, evaluates it honestly, and shows the
path from a laptop prototype to a managed Azure deployment.

## Corpus and licence

Eight public-domain books from [Project Gutenberg](https://www.gutenberg.org),
downloaded by `src/download_corpus.py` (Gutenberg boilerplate stripped,
checksums recorded in a local manifest). The texts are **not committed to
this repo** (`data/` is git-ignored); the download script recreates them.

| Book | Author | Year | Words | Chunks |
|---|---|---:|---:|---:|
| Pride and Prejudice | Jane Austen | 1813 | 127,360 | 910 |
| Alice's Adventures in Wonderland | Lewis Carroll | 1865 | 26,525 | 190 |
| On the Origin of Species | Charles Darwin | 1859 | 155,526 | 1,111 |
| Frankenstein | Mary Shelley | 1818 | 75,042 | 536 |
| A Tale of Two Cities | Charles Dickens | 1859 | 135,886 | 971 |
| The Adventures of Sherlock Holmes | Arthur Conan Doyle | 1892 | 104,506 | 747 |
| The Time Machine | H. G. Wells | 1895 | 32,454 | 232 |
| Meditations | Marcus Aurelius | c. 180 | 71,957 | 514 |
| **Total** | | | **729,256** | **5,211** |

**Licence:** all eight works are in the public domain in the United States
and are distributed by Project Gutenberg under its licence terms; check
local copyright law before redistributing the texts themselves. The code in
this repository is MIT-licensed (see `LICENSE`).

![Corpus](figures/corpus.svg)

## How the local pipeline works

- **Chunking** (`src/chunking.py`) — 180-word windows with a 40-word overlap,
  so a fact on a boundary still appears whole in at least one chunk. Each
  chunk keeps its document, position and character offset for citation.
- **Index** (`src/retriever.py`) — TF-IDF vectors over word 1–2 grams
  (sublinear term frequency, English stop words removed, 60,000-term
  vocabulary cap), ranked by cosine similarity.
- **Answer** (`src/ask.py`) — extractive QA: sentences from the top-k chunks
  are scored by coverage of the question's terms and returned with citations
  like `[The Time Machine by H. G. Wells, chunk 123 (time-machine#0123),
  score 0.303]`. No language model, so nothing is paraphrased or invented —
  and the retrieved context is exactly what the Azure version hands to a
  chat model.

Example (real output, trimmed):

```text
$ python src/ask.py "Who are the Eloi and the Morlocks?" --k 3

Q: Who are the Eloi and the Morlocks?

Answer (extractive, from the corpus):
  What had happened to the Undergrounders I did not yet suspect; but, from
  what I had seen of the Morlocks ... I could imagine that the modification
  of the human type was even far more profound than among the 'Eloi,' the
  beautiful race that I already knew. [The Time Machine by H. G. Wells,
  chunk 123 (time-machine#0123), score 0.303]
  These Eloi were mere fatted cattle, which the ant-like Morlocks preserved
  and preyed upon ... [The Time Machine by H. G. Wells, chunk 156
  (time-machine#0156), score 0.220]
```

## Evaluation (real run)

24 hand-written questions (`eval/questions.json`, three per book), each
labelled with the document that should answer it. A question is a hit at *k*
if any of the top-*k* retrieved chunks comes from that document; MRR uses
the rank of the first such chunk. Full per-question detail is in
`eval/results.json`, produced by actually running `src/evaluate.py`:

| Metric | Score |
|---|---:|
| hit@1 | **0.958** (23/24) |
| hit@3 | **1.000** (24/24) |
| hit@5 | **1.000** |
| hit@10 | **1.000** |
| MRR | **0.972** |

![Evaluation](figures/evaluation.svg)

The one miss at rank 1 is a *Meditations* question ("What should a man say
to himself in the morning about meeting ungrateful and violent people?"),
whose correct document first appears at rank 3 — reflective prose with few
distinctive terms is harder for lexical retrieval than narrative with named
characters, which is precisely the gap dense embeddings are meant to close.

## Azure production design

`azure/` contains the production version, configured **only** through
environment variables (no credentials in code):

| Variable | Purpose |
|---|---|
| `AZURE_SEARCH_ENDPOINT` | e.g. `https://<service>.search.windows.net` |
| `AZURE_SEARCH_API_KEY` | Azure AI Search key (admin to create/upload, query to ask) |
| `AZURE_SEARCH_INDEX` | Index name (default `document-qa`) |
| `AZURE_OPENAI_ENDPOINT` | e.g. `https://<resource>.openai.azure.com` |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI key |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | Chat deployment (default `gpt-4o-mini`) |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Embedding deployment (default `text-embedding-3-small`) |

- `azure/create_index.py` creates a hybrid Azure AI Search index (searchable
  text fields plus a 1,536-dimension HNSW vector field) and, with
  `--upload`, embeds the same local chunks with Azure OpenAI and indexes
  them. `--dry-run` prints the schema with no Azure calls.
- `azure/azure_rag.py` embeds the question, runs hybrid (BM25 + vector)
  search, and asks the chat deployment to answer **only** from the numbered
  passages, citing each claim — refusing to guess when the passages do not
  contain the answer.

```bash
pip install -r requirements-azure.txt
export AZURE_SEARCH_ENDPOINT="https://<service>.search.windows.net"
export AZURE_SEARCH_API_KEY="<key>"
export AZURE_OPENAI_ENDPOINT="https://<resource>.openai.azure.com"
export AZURE_OPENAI_API_KEY="<key>"
python azure/create_index.py --upload
python azure/azure_rag.py "Why does Elizabeth refuse Mr Collins?"
```

> Status: ready to run once the Azure AI Search and Azure OpenAI resources
> exist. It has **not** been executed against a live subscription yet, so no
> Azure-side metrics are claimed. The natural next step is re-running the
> same 24-question evaluation against the hybrid index and comparing hit@k /
> MRR with the TF-IDF baseline above.

## How to run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_corpus.py   # 8 books -> data/raw/ (git-ignored)
python src/build_index.py       # chunk + TF-IDF index -> data/index.pkl
python src/ask.py "How does natural selection work?"
python src/evaluate.py          # hit@k / MRR -> eval/results.json
python src/make_figures.py      # regenerate figures/*.svg
```

## Repository layout

```text
src/corpus.py           book catalogue (Project Gutenberg IDs)
src/download_corpus.py  download + strip boilerplate + manifest with SHA-256
src/chunking.py         180-word chunks, 40-word overlap, citation metadata
src/retriever.py        TF-IDF index, cosine-similarity search
src/build_index.py      build the local index
src/ask.py              CLI extractive QA with citations
src/evaluate.py         hit@k / MRR on the hand-written question set
src/make_figures.py     architecture / evaluation / corpus figures (SVG)
eval/questions.json     24 hand-written questions with expected documents
eval/results.json       real evaluation output
azure/create_index.py   Azure AI Search index creation + chunk upload
azure/azure_rag.py      Azure OpenAI RAG answer with citations
figures/                SVG figures used in this README
```

## Limitations

- **Lexical retrieval.** TF-IDF matches words, not meaning: a question using
  synonyms absent from the text will retrieve poorly. Dense embeddings (the
  Azure version) address this.
- **Small, self-written evaluation.** 24 questions, written by the author,
  at document level. Questions containing distinctive names flatter hit@1;
  the set measures "did we find the right source?", not answer correctness.
  A larger, independently written set with passage-level labels would be
  stricter.
- **Extractive answers.** Local answers quote sentences; they do not
  synthesise across passages or reason. That is deliberate locally (fully
  traceable, no hallucination) and is what the Azure chat layer adds.
- **Fixed chunking.** One window size for all documents; structure-aware
  chunking (chapters, headings) would likely help the non-fiction texts.
- **Azure path unverified live.** Written against the current
  `azure-search-documents` and `openai` SDKs and dry-run checked, but not
  yet executed against real resources.

## Author

**Oladayo Omotayo** — MSc Data Science, University of Aberdeen.
GitHub: [Oladayo-Omotayo](https://github.com/Oladayo-Omotayo)
