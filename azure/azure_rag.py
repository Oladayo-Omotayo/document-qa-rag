"""Retrieval-augmented generation with Azure AI Search + Azure OpenAI.

READY TO RUN, NOT YET RUN LIVE: this script has not been executed against a
real Azure subscription. Once the resources exist and azure/create_index.py
has populated the index, this is the production counterpart of src/ask.py:
hybrid (keyword + vector) retrieval replaces TF-IDF, and an Azure OpenAI
chat model phrases the answer from the retrieved passages, citing them.

Required environment variables:
    AZURE_SEARCH_ENDPOINT      e.g. https://<service>.search.windows.net
    AZURE_SEARCH_API_KEY       key for the search service (query key is enough)
    AZURE_SEARCH_INDEX         index name (default: document-qa)
    AZURE_OPENAI_ENDPOINT      e.g. https://<resource>.openai.azure.com
    AZURE_OPENAI_API_KEY       key for the Azure OpenAI resource
    AZURE_OPENAI_CHAT_DEPLOYMENT        chat deployment (default: gpt-4o-mini)
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT   embedding deployment
                                        (default: text-embedding-3-small)

Usage:
    pip install -r requirements-azure.txt
    python azure/azure_rag.py "Why does Elizabeth refuse Mr Collins?"
"""
from __future__ import annotations

import argparse
import os

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite every claim with its passage number in square brackets, e.g. [2]. "
    "If the passages do not contain the answer, say so plainly instead of guessing."
)


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def retrieve(question: str, k: int = 5) -> list[dict]:
    """Hybrid search: BM25 keyword match fused with vector similarity."""
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.models import VectorizedQuery
    from openai import AzureOpenAI

    openai_client = AzureOpenAI(
        azure_endpoint=require_env("AZURE_OPENAI_ENDPOINT"),
        api_key=require_env("AZURE_OPENAI_API_KEY"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )
    embedding = openai_client.embeddings.create(
        model=os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        input=[question],
    ).data[0].embedding

    search_client = SearchClient(
        endpoint=require_env("AZURE_SEARCH_ENDPOINT"),
        index_name=os.environ.get("AZURE_SEARCH_INDEX", "document-qa"),
        credential=AzureKeyCredential(require_env("AZURE_SEARCH_API_KEY")),
    )
    results = search_client.search(
        search_text=question,  # keyword (BM25) leg of the hybrid query
        vector_queries=[VectorizedQuery(vector=embedding, k_nearest_neighbors=k,
                                        fields="content_vector")],
        select=["id", "title", "author", "chunk_index", "content"],
        top=k,
    )
    return [dict(r) for r in results]


def answer(question: str, passages: list[dict]) -> str:
    from openai import AzureOpenAI

    context = "\n\n".join(
        f"[{i}] {p['title']} by {p['author']}, chunk {p['chunk_index']}:\n{p['content']}"
        for i, p in enumerate(passages, start=1)
    )
    client = AzureOpenAI(
        azure_endpoint=require_env("AZURE_OPENAI_ENDPOINT"),
        api_key=require_env("AZURE_OPENAI_API_KEY"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )
    response = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini"),
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Passages:\n\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5, help="passages to retrieve (default 5)")
    args = parser.parse_args()

    passages = retrieve(args.question, k=args.k)
    if not passages:
        raise SystemExit("No passages retrieved; is the index populated? "
                         "Run azure/create_index.py --upload first.")

    print(f"Q: {args.question}\n")
    print(answer(args.question, passages))
    print("\nSources:")
    for i, p in enumerate(passages, start=1):
        print(f"  [{i}] {p['title']} by {p['author']}, chunk {p['chunk_index']} ({p['id']})")


if __name__ == "__main__":
    main()
