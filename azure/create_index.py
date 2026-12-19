"""Create the Azure AI Search index and (optionally) upload corpus chunks.

READY TO RUN, NOT YET RUN LIVE: this script has not been executed against a
real Azure subscription. It is written against the current
azure-search-documents / openai SDKs and needs only the environment
variables below once the Azure resources exist.

Required environment variables:
    AZURE_SEARCH_ENDPOINT      e.g. https://<service>.search.windows.net
    AZURE_SEARCH_API_KEY       admin key for the search service
    AZURE_SEARCH_INDEX         index name (default: document-qa)
    AZURE_OPENAI_ENDPOINT      e.g. https://<resource>.openai.azure.com
    AZURE_OPENAI_API_KEY       key for the Azure OpenAI resource
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT   embedding deployment name
                                        (default: text-embedding-3-small)

Usage:
    pip install -r requirements-azure.txt
    python azure/create_index.py              # create / update the index
    python azure/create_index.py --upload     # also embed + upload chunks
    python azure/create_index.py --dry-run    # print the schema, no Azure calls
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def build_index_definition(index_name: str):
    """Hybrid index: full-text fields plus an HNSW vector field."""
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="doc_slug", type=SearchFieldDataType.String,
                    filterable=True, facetable=True),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SearchableField(name="author", type=SearchFieldDataType.String),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32, sortable=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="hnsw-profile",
        ),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
        profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw")],
    )
    return SearchIndex(name=index_name, fields=fields, vector_search=vector_search)


def embed_texts(client, deployment: str, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=deployment, input=texts)
    return [item.embedding for item in response.data]


def upload_chunks(search_client, openai_client, deployment: str, batch_size: int = 64) -> int:
    from retriever import load_chunks  # local chunking, reused unchanged

    chunks = load_chunks()
    uploaded = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = embed_texts(openai_client, deployment, [c.text for c in batch])
        documents = [{
            # Azure AI Search keys allow letters, digits, -, _ and =
            "id": chunk.chunk_id.replace("#", "-"),
            "doc_slug": chunk.doc_slug,
            "title": chunk.title,
            "author": chunk.author,
            "chunk_index": chunk.chunk_index,
            "content": chunk.text,
            "content_vector": vector,
        } for chunk, vector in zip(batch, vectors)]
        results = search_client.upload_documents(documents=documents)
        failed = [r for r in results if not r.succeeded]
        if failed:
            raise RuntimeError(f"{len(failed)} documents failed to upload, first: {failed[0]}")
        uploaded += len(documents)
        print(f"  uploaded {uploaded:,}/{len(chunks):,} chunks")
    return uploaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true",
                        help="embed the local corpus chunks and upload them")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the index schema and exit (no Azure calls)")
    args = parser.parse_args()

    index_name = os.environ.get("AZURE_SEARCH_INDEX", "document-qa")

    if args.dry_run:
        # No Azure SDK or credentials needed to inspect the planned schema.
        print(f"Index '{index_name}' fields:")
        for name, type_ in [("id", "Edm.String (key)"), ("doc_slug", "Edm.String"),
                            ("title", "Edm.String (searchable)"),
                            ("author", "Edm.String (searchable)"),
                            ("chunk_index", "Edm.Int32"),
                            ("content", "Edm.String (searchable)"),
                            ("content_vector", "Collection(Edm.Single)")]:
            print(f"  {name:<16} {type_}")
        print("Vector search: HNSW profile 'hnsw-profile', "
              f"{EMBEDDING_DIMENSIONS} dimensions")
        return

    index = build_index_definition(index_name)

    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from openai import AzureOpenAI

    search_endpoint = require_env("AZURE_SEARCH_ENDPOINT")
    search_key = require_env("AZURE_SEARCH_API_KEY")
    credential = AzureKeyCredential(search_key)

    index_client = SearchIndexClient(endpoint=search_endpoint, credential=credential)
    index_client.create_or_update_index(index)
    print(f"Index '{index_name}' created/updated on {search_endpoint}")

    if args.upload:
        openai_client = AzureOpenAI(
            azure_endpoint=require_env("AZURE_OPENAI_ENDPOINT"),
            api_key=require_env("AZURE_OPENAI_API_KEY"),
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
        deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
                                    "text-embedding-3-small")
        search_client = SearchClient(endpoint=search_endpoint, index_name=index_name,
                                     credential=credential)
        total = upload_chunks(search_client, openai_client, deployment)
        print(f"Done: {total:,} chunks indexed.")


if __name__ == "__main__":
    main()
