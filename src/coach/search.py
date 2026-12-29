import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Plus

from coach.constant import (
    BM25_SEARCH,
    CHUNKS_FILE,
    HYBRID_SEARCH,
    SEARCH_MODES,
    VECTOR_SEARCH,
    K,
)
from coach.embed import get_chunks_signature, get_embeddings, get_query_embeddings

# Extract alphanumeric word tokens, stripping punctuation and whitespace
TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    # Lowercase and keep only word characters, so "useEffect?" and "useeffect" are the same token.
    return TOKEN.findall(text.lower())


def load_chunk_file(chunk_path: Path = CHUNKS_FILE):
    with open(chunk_path, "r", encoding="utf-8") as f:
        return json.load(f)


class SearchEngine:
    def __init__(self, chunk_path, search_mode):
        # Load once, chunks, chunks_ids, fingerprint, vectors, bm25
        self.search_mode = search_mode
        self.chunks = load_chunk_file(chunk_path)["chunks"]
        self.chunks_fingerprint = None
        self.chunk_ids = None
        self.vectors = None
        self.bm25 = None

        if search_mode not in SEARCH_MODES:
            raise ValueError(
                f"Unsupported search method: {search_mode} (expected one of {SEARCH_MODES})"
            )

        if search_mode in (VECTOR_SEARCH, HYBRID_SEARCH):
            self.chunks_fingerprint = get_chunks_signature(self.chunks)
            self.chunk_ids, self.vectors = get_embeddings(
                self.chunks, self.chunks_fingerprint
            )

        if search_mode in (HYBRID_SEARCH, BM25_SEARCH):
            """Tokenization & initialization of the chunks will only happens once"""

            # Tokenize the chunks to a corpus which can be used to search the query
            tokenized_corpus = [
                tokenize(f"{chunk['heading'] or ''} {chunk['text'] or ''}")
                for chunk in self.chunks
            ]

            # BM25Plus keeps every word's IDF positive, so rarer words always weigh more
            # (BM25Okapi's epsilon floor made "is"/"how" outweigh "jsx"; see D-004)
            self.bm25 = BM25Plus(tokenized_corpus)

    # Stage 3: Search the query in the chunks and return the top k relevant chunks
    def search(self, query: str, k: int = K) -> list:

        if self.search_mode == VECTOR_SEARCH:
            return self.vector_search(query, k)
        elif self.search_mode == BM25_SEARCH:
            return self.bm25_search(query, k)
        else:
            raise NotImplementedError(
                f"The search mode {self.search_mode} in not implemented yet"
            )

    def bm25_search(self, query: str, k: int) -> list:
        if self.bm25 != None:
            return self.bm25.get_top_n(tokenize(query), self.chunks, k)

        raise ValueError("BM25 instance is not created!!")

    def vector_search(self, query: str, k: int) -> list:
        if self.chunk_ids is None or self.vectors is None:
            raise ValueError("Vector search is not initialized")

        query_vector = get_query_embeddings(query)

        # Both sides are normalized, so the dot product IS the cosine similarity
        scores = self.vectors @ query_vector
        top_indices = np.argsort(scores)[::-1][:k]

        # Look chunks up by ID, never by position
        chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        return [chunk_by_id[self.chunk_ids[index]] for index in top_indices]


def main():
    search_mode = BM25_SEARCH
    print("\n" + "=" * 100)
    print(f"🚀 Running the ({search_mode.capitalize()}) search")
    print("=" * 100)
    mock_query = "What are props?"
    engine = SearchEngine(CHUNKS_FILE, search_mode)
    for position, chunk in enumerate(engine.search(mock_query), start=1):
        print(position, chunk["file_path"], "→", chunk["sub_heading"])


if __name__ == "__main__":
    main()
