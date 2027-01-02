import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Plus

from coach.constant import (
    BM25_SEARCH,
    CANDIDATES_K,
    CHUNKS_FILE,
    HYBRID_SEARCH,
    RRF_K,
    SEARCH_MODES,
    TOP_K,
    VECTOR_SEARCH,
)
from coach.embed import get_embeddings, get_query_embeddings
from coach.utils.ui import banner, status

# Extract alphanumeric word tokens, stripping punctuation and whitespace
TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    # Lowercase and keep only word characters, so "useEffect?" and "useeffect" are the same token.
    return TOKEN.findall(text.lower())


def load_chunk_file(chunk_path: Path = CHUNKS_FILE):
    with open(chunk_path, "r", encoding="utf-8") as f:
        return json.load(f)


def reciprocal_rank_fusion(ranked_lists: list[list], rrf_k: int = RRF_K) -> list:
    """Fuse/Combine ranked lists: each chunk scores - 1 / (rrf_k + rank) in every list it appears in.
    Ranks count within each list (1 = top), so neither method's raw scores matter.
    """
    scores = {}
    chunks_by_ids = {}
    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk["chunk_id"]
            chunks_by_ids[chunk_id] = chunk
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (rrf_k + rank)

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [chunks_by_ids[chunk_id] for chunk_id, _ in sorted_scores]


class SearchEngine:
    def __init__(self, chunk_path, search_mode, candidates_k: int = CANDIDATES_K):
        # Load once, chunks, chunks_ids, fingerprint, vectors, bm25
        self.search_mode = search_mode
        self.candidates_k = candidates_k  # used by hybrid search only
        self.chunks = load_chunk_file(chunk_path)["chunks"]
        # Look chunks up by ID, never by position
        self.chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.chunk_ids = None
        self.vectors = None
        self.bm25 = None

        if search_mode not in SEARCH_MODES:
            raise ValueError(
                f"Unsupported search method: {search_mode} (expected one of {SEARCH_MODES})"
            )

        if search_mode in (VECTOR_SEARCH, HYBRID_SEARCH):
            self.chunk_ids, self.vectors = get_embeddings(self.chunks)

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

    # Stage 3: Search the query in the chunks and return the top_k relevant chunks
    def search(self, query: str, top_k: int = TOP_K) -> list:
        if self.search_mode == VECTOR_SEARCH:
            return self.vector_search(query, top_k)
        if self.search_mode == BM25_SEARCH:
            return self.bm25_search(query, top_k)

        # Hybrid: fetch a deeper candidate list from each method, fuse, then keep top_k
        candidates_k = max(self.candidates_k, top_k)
        fused_results = reciprocal_rank_fusion(
            [
                self.vector_search(query, candidates_k),
                self.bm25_search(query, candidates_k),
            ]
        )
        return fused_results[:top_k]

    def bm25_search(self, query: str, k: int) -> list:
        if self.bm25 is not None:
            return self.bm25.get_top_n(tokenize(query), self.chunks, k)

        raise ValueError("BM25 instance is not created!!")

    def vector_search(self, query: str, k: int) -> list:
        if self.chunk_ids is None or self.vectors is None:
            raise ValueError("Vector search is not initialized")

        query_vector = get_query_embeddings(query)

        # Both sides are normalized, so the dot product IS the cosine similarity
        scores = self.vectors @ query_vector
        top_indices = np.argsort(scores)[::-1][:k]
        return [self.chunk_by_id[self.chunk_ids[index]] for index in top_indices]


def main():
    search_mode = HYBRID_SEARCH
    banner(f"Running the ({search_mode.capitalize()}) search")
    mock_query = "Why does the useEffect run twice in development mode in React?"

    with status("Loading the search engine"):
        engine = SearchEngine(CHUNKS_FILE, search_mode)

    with status(f"Searching: {mock_query}") as step:
        results = engine.search(mock_query)
        step.detail = f"{len(results)} results"

    for position, chunk in enumerate(results, start=1):
        print(position, chunk["file_path"], "→", chunk["sub_heading"])


if __name__ == "__main__":
    main()
