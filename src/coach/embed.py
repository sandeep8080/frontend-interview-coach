import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from coach.constant import (
    CHUNKER_VERSION,
    EMBED_BATCH_SIZE,
    EMBEDDING_MODEL,
    MODEL_DIMENSIONS,
)

# Embeddings file paths
embed_dir = Path(
    f"data/embeddings/{EMBEDDING_MODEL}_{MODEL_DIMENSIONS}_{CHUNKER_VERSION}/"
)
vectors_path = embed_dir / "vectors.npy"
chunks_ids_path = embed_dir / "chunks_ids.json"
meta_path = embed_dir / "meta.json"
chunk_file_path = Path("data/chunks.json")

# Loads variables from .env into os.environ
load_dotenv()

# The Google GenAI SDK automatically detects GEMINI_API_KEY from the environment, or you can explicitly verify it:
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Did you set up your .env file?")

client = genai.Client()


def prepare_corpus(chunks) -> list:
    """Prepare the content structure to be pass to the google embedding API"""
    contents = []
    for chunk in chunks:
        chunk_title = f"{chunk['heading']} > {chunk['sub_heading']}"
        content = types.Content(
            role="user",
            parts=[types.Part(text=f"title: {chunk_title} | text:{chunk['text']}")],
        )
        contents.append(content)
    return contents


def call_api(contents):
    result = client.models.embed_content(model=EMBEDDING_MODEL, contents=contents)
    return result.embeddings


def embed_batch(batch_contents: list):
    """Group the chunks (contents) into batches to keep them under the limit"""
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

        # Pause for 60 seconds after making the API call (google free tier request per min (RPM) restriction)
        # Do not pause on the last API call
        if start + EMBED_BATCH_SIZE < len(contents):
            time.sleep(60)

    return np.array(all_embeddings, dtype=np.float32)


def get_chunks_signature(chunks_ids: list) -> str:
    """Generate a short hash for the ordered chunk ID list.
    If the chunks changes, it will trigger the API to re-fetch the fresh embeddings
    """
    agg_ids = ",".join(str(chunk_id) for chunk_id in chunks_ids)
    return hashlib.sha256(agg_ids.encode("utf-8")).hexdigest()[:12]


def normalize(vectors):
    """Normalization of the vectors (embeddings)
    Pre-calculating the denominator of the cosine similarity formula.
    We normalize the vectors to that the total magnitude of the vector becomes 1,
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def build_meta(chunks_ids):
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "model": EMBEDDING_MODEL,
        "dimensions": MODEL_DIMENSIONS,
        "chunker_version": CHUNKER_VERSION,
        "total_chunks": len(chunks_ids),
        "chunks_fingerprint": get_chunks_signature(chunks_ids),
        "normalized": True,
    }


def generate_embeddings(chunks):

    print("📡 Calling the Google Embedding API to get the embeddings vectors")
    contents = prepare_corpus(chunks)
    chunks_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunks_ids) == len(contents)
    duplicates = len(chunks_ids) - len(set(chunks_ids))

    assert duplicates == 0, (
        f"{duplicates} duplicates chunks ID's: each chunk should have a unique ID"
    )

    embeddings = embed_all(contents)

    normalized_embeddings = normalize(embeddings)

    # Save the normalized embeddings data
    embed_dir.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, normalized_embeddings)
    with chunks_ids_path.open("w", encoding="utf-8") as file:
        json.dump(chunks_ids, file)
    with meta_path.open("w", encoding="utf-8") as file:
        json.dump(build_meta(chunks_ids), file)

    return normalized_embeddings


def get_embeddings(chunks):

    # Get the chunks ids & store separately along with the vectors as it will help us later to match the vectors with the chunks
    chunks_ids = [chunk["chunk_id"] for chunk in chunks]
    chunk_signature = get_chunks_signature(chunks_ids)

    if vectors_path.exists() and meta_path.exists():
        save_embeddings = np.load(vectors_path)
        with meta_path.open("r", encoding="utf-8") as file:
            saved_meta_data = json.load(file)

        # If chunks fingerprint changes will generate new embeddings
        if save_embeddings.size and chunk_signature == saved_meta_data.get(
            "chunks_fingerprint"
        ):
            print("Re-using the stored embeddings vectors")
            return save_embeddings

    return generate_embeddings(chunks)


def get_query_embeddings(query):

    print("\n", f"Embedding the query {query}", "\n")
    contents = f"task: question answer | query:{query}"

    raw_embeddings = call_api(contents)
    query_embeddings = np.array(
        [embedding.values for embedding in raw_embeddings or []], dtype=np.float32
    )
    normalize_query_embeddings = normalize(query_embeddings)

    return normalize_query_embeddings


def main():
    print("\n" + "=" * 100)
    print("🚀 Running the Embedding Script to embed the generated chunks")
    print("=" * 100)

    if not chunk_file_path.is_file():
        raise FileNotFoundError("📁 Chunk file not found! Please run the ingest script")

    with open(chunk_file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    embeddings = get_embeddings(data["chunks"])
    print(len(data["chunks"]), len(embeddings))


if __name__ == "__main__":
    main()
