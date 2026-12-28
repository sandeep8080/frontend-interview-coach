import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from coach.constant import (
    CHUNKER_VERSION,
    DOC_FORMAT,
    EMBED_BATCH_SIZE,
    EMBEDDING_MODEL,
    MODEL_DIMENSIONS,
    QUERY_FORMAT,
)

# Embeddings file paths
embed_dir = Path(
    f"data/embeddings/{EMBEDDING_MODEL}_{MODEL_DIMENSIONS}_{CHUNKER_VERSION}/"
)
vectors_path = embed_dir / "vectors.npy"
chunks_ids_path = embed_dir / "chunks_ids.json"
meta_path = embed_dir / "meta.json"
chunk_file_path = Path("data/chunks.json")

# Rate limits (429) and temporary server errors (5xx) are worth a retry; anything else is a real bug
RETRYABLE = {429, 500, 502, 503, 504}

_client = None


def get_client() -> genai.Client:
    """Create the API client on first use, so BM25 search (and CI) can run without a Gemini key."""
    global _client
    if _client is None:
        load_dotenv()  # loads variables from .env into os.environ
        if not os.getenv("GEMINI_API_KEY"):
            raise ValueError("GEMINI_API_KEY not found. Did you set up your .env file?")
        _client = genai.Client()  # picks up GEMINI_API_KEY from the environment
    return _client


def chunk_title(chunk) -> str:
    """'Page > Section'; just the page title for a page's intro chunk; 'none' if there's no title (per the docs)."""
    parts = [part for part in (chunk["heading"], chunk["sub_heading"]) if part]
    return " > ".join(parts) or "none"


def document_text(chunk) -> str:
    """The exact text sent to the API for one chunk, in the documented document format."""
    return DOC_FORMAT.format(title=chunk_title(chunk), text=chunk["text"])


def prepare_corpus(chunks) -> list:
    """One Content per chunk. (Several parts inside ONE Content would come back as ONE vector.)"""
    return [
        types.Content(role="user", parts=[types.Part(text=document_text(chunk))])
        for chunk in chunks
    ]


def call_api(contents, max_retries: int = 5):
    # Ask for the size explicitly: it only matched before because 3072 is the default
    config = types.EmbedContentConfig(output_dimensionality=MODEL_DIMENSIONS)
    for attempt in range(max_retries):
        try:
            result = get_client().models.embed_content(
                model=EMBEDDING_MODEL, contents=contents, config=config
            )
            return result.embeddings
        except errors.APIError as error:
            if error.code not in RETRYABLE:
                raise
            wait = (
                60 if error.code == 429 else 2**attempt
            )  # a rate limit needs the minute window to pass
            print(
                f"API error {error.code}: {error.message} -> retrying in {wait}s ({attempt + 1}/{max_retries})"
            )
            time.sleep(wait)
    raise RuntimeError(f"Gave up after {max_retries} retries")


def embed_batch(batch_contents: list):
    """Embed one batch, and check that one vector came back per chunk"""
    response = call_api(batch_contents)
    raw_embeddings = [embedding.values for embedding in response or []]

    if len(batch_contents) != len(raw_embeddings):
        raise RuntimeError(
            f"Sent {len(batch_contents)} texts but got {len(raw_embeddings)} vectors back"
        )

    return raw_embeddings


def embed_all(contents: list):
    all_embeddings = []

    for start in range(0, len(contents), EMBED_BATCH_SIZE):
        batch_contents = contents[start : start + EMBED_BATCH_SIZE]
        batch_vectors = embed_batch(batch_contents)
        all_embeddings.extend(batch_vectors)

        # Pause for 60 seconds between API calls (free tier per-minute limits)
        # Do not pause after the last API call
        if start + EMBED_BATCH_SIZE < len(contents):
            time.sleep(60)

    return np.array(all_embeddings, dtype=np.float32)


def get_chunks_signature(chunks) -> str:
    """Short hash of every chunk ID AND the exact text sent to the API.
    Any change to a chunk's text, its title or the document format gives a new signature,
    which triggers fresh embeddings instead of silently reusing stale ones.
    """
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(
            f"{chunk['chunk_id']}\n{document_text(chunk)}\n\x1e\n".encode("utf-8")
        )
    return digest.hexdigest()[:12]


def normalize(vectors):
    """Normalization of the vectors (embeddings)
    Pre-calculating the denominator of the cosine similarity formula.
    We normalize the vectors so that the total magnitude of each vector becomes 1.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def build_meta(chunks):
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "model": EMBEDDING_MODEL,
        "dimensions": MODEL_DIMENSIONS,
        "doc_format": DOC_FORMAT,
        "chunker_version": CHUNKER_VERSION,
        "total_chunks": len(chunks),
        "chunks_fingerprint": get_chunks_signature(chunks),
        "normalized": True,
    }


def generate_embeddings(chunks) -> tuple[list, np.ndarray]:
    print("📡 Calling the Google Embedding API to get the embeddings vectors")
    contents = prepare_corpus(chunks)
    chunks_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunks_ids) == len(contents)
    duplicates = len(chunks_ids) - len(set(chunks_ids))
    assert duplicates == 0, (
        f"{duplicates} duplicate chunk IDs: each chunk should have a unique ID"
    )

    normalized_embeddings = normalize(embed_all(contents))

    # Save the normalized embeddings, then the IDs in the same row order, and meta.json LAST:
    # meta.json marks the set as complete, so a crashed run is never reused
    embed_dir.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, normalized_embeddings)
    with chunks_ids_path.open("w", encoding="utf-8") as file:
        json.dump(chunks_ids, file)
    with meta_path.open("w", encoding="utf-8") as file:
        json.dump(build_meta(chunks), file, indent=2)

    return chunks_ids, normalized_embeddings


def get_embeddings(chunks) -> tuple[list, np.ndarray]:
    """Chunk IDs and their vectors in the same row order. Reuses the saved set if nothing changed."""
    if vectors_path.exists() and chunks_ids_path.exists() and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as file:
            saved_meta_data = json.load(file)

        # If the chunks or the document format changed, generate new embeddings
        if saved_meta_data.get("chunks_fingerprint") == get_chunks_signature(chunks):
            saved_embeddings = np.load(vectors_path)
            with chunks_ids_path.open("r", encoding="utf-8") as file:
                saved_ids = json.load(file)
            assert len(saved_ids) == saved_embeddings.shape[0], (
                "chunks_ids.json and vectors.npy are out of sync"
            )
            print("Re-using the stored embeddings vectors")
            return saved_ids, saved_embeddings

    return generate_embeddings(chunks)


def get_query_embeddings(query: str) -> np.ndarray:
    """The question in the documented query format, as one normalized vector."""
    # print("\n", f"Embedding the query {query}", "\n")
    raw_embeddings = call_api(QUERY_FORMAT.format(query=query))
    if not raw_embeddings:
        raise RuntimeError("The embedding API returned no query embedding")
    query_vector = np.array(raw_embeddings[0].values, dtype=np.float32)
    return query_vector / np.linalg.norm(query_vector)


def main():
    print("\n" + "=" * 100)
    print("🚀 Running the Embedding Script to embed the generated chunks")
    print("=" * 100)

    if not chunk_file_path.is_file():
        raise FileNotFoundError("📁 Chunk file not found! Please run the ingest script")

    with open(chunk_file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    chunks_ids, embeddings = get_embeddings(data["chunks"])
    print(
        f"{len(data['chunks'])} chunks -> {len(chunks_ids)} vectors of {embeddings.shape[1]} dimensions"
    )


if __name__ == "__main__":
    main()
