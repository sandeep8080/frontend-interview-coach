import json
import re

import numpy as np
from rank_bm25 import BM25Plus

from coach.constant import SEARCH_METHOD, SEARCH_METHODS, K
from coach.embed import get_embeddings, get_query_embeddings

# Extract alphanumeric word tokens, stripping punctuation and whitespace
TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    # Lowercase and keep only word characters, so "useEffect?" and "useeffect" are the same token.
    return TOKEN.findall(text.lower())


def load_chunk_file():
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)


def vector_search(query: str, chunks: list, k: int) -> list:
    chunk_ids, chunks_vector = get_embeddings(chunks)
    query_vector = get_query_embeddings(query)

    # Both sides are normalized, so the dot product IS the cosine similarity
    scores = chunks_vector @ query_vector
    top_indices = np.argsort(scores)[::-1][:k]

    # Look chunks up by ID, never by position
    chunk_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    return [chunk_by_id[chunk_ids[index]] for index in top_indices]


def bm25_search(query: str, chunks: list, k: int) -> list:
    # Tokenize the chunks to a corpus which can be used to search the query
    tokenized_corpus = [tokenize(f"{chunk['heading'] or ''} {chunk['text'] or ''}") for chunk in chunks]

    # BM25Plus keeps every word's IDF positive, so rarer words always weigh more
    # (BM25Okapi's epsilon floor made "is"/"how" outweigh "jsx"; see D-004)
    bm25 = BM25Plus(tokenized_corpus)
    return bm25.get_top_n(tokenize(query), chunks, k)


# Stage 3: Search the query in the chunks and return the top k relevant chunks
def search(query: str, search_method: str = SEARCH_METHOD, k: int = K) -> list:
    if search_method not in SEARCH_METHODS:
        raise ValueError(f"Unsupported search method: {search_method} (expected one of {SEARCH_METHODS})")

    chunks = load_chunk_file()["chunks"]
    if search_method == "vector":
        return vector_search(query, chunks, k)
    return bm25_search(query, chunks, k)


def main():
    print("\n" + "=" * 100)
    print(f"🚀 Running the search script in terminal ({SEARCH_METHOD})")
    print("=" * 100)
    mock_query = "What are props?"
    for position, chunk in enumerate(search(mock_query), start=1):
        print(position, chunk["file_path"], "→", chunk["sub_heading"])


if __name__ == "__main__":
    main()
