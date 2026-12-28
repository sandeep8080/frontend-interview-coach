import json
import re

import numpy as np
from rank_bm25 import BM25Plus

from coach.constant import SEARCH_METHOD, K
from coach.embeddings import chunks_ids_path, get_embeddings, get_query_embeddings

# Extract alphanumeric word tokens, stripping punctuation and whitespace
TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    # Lowercase and keep only word characters, so "useEffect?" and "useeffect" are the same token.
    return TOKEN.findall(text.lower())


def load_chunk_file():
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)


def embedding_workflow(query, chunks):
    chunks_vector = get_embeddings(chunks)
    query_vector = get_query_embeddings(query)

    # Find the cosine
    cosine = chunks_vector @ query_vector.squeeze()

    # # print("COSINE:", cosine)
    # print("COSINE==========:", cosine[:5])

    top_indices = np.argsort(cosine)[::-1][:5]

    with chunks_ids_path.open("r", encoding="utf-8") as file:
        chunks_ids = json.load(file)

    top_chunks = []
    for idx in top_indices:
        print("TOP_INDICES:", idx, chunks_ids[idx])
        target_id = chunks_ids[idx]
        for chunk in chunks:
            if chunk["chunk_id"] == target_id:
                top_chunks.append(chunk)

    # print(top_chunks)
    return top_chunks


# Stage 3: Search the query (keyword) from the chunks.json file and return the relevant chunks
def search(query: str, search_method: str, k: int = K):
    print("\n", f"🔍 {search_method} search running")
    # Step 3.1: Load the chunks.json file
    chunks = load_chunk_file()

    if search_method == SEARCH_METHOD["VECTOR_SEARCH"]:
        # Embeddings workflow
        return embedding_workflow(query, chunks["chunks"])
    elif search_method == SEARCH_METHOD["BM25"]:
        # Step 3.2: Tokenize the chunks to a corpus which can be used to search the query
        tokenized_corpus = [
            tokenize(f"{chunk['heading'] or ''} {chunk['text'] or ''}")
            for chunk in chunks["chunks"]
        ]

        # 3.3: Initialize the BM25 index. BM25Plus keeps every word's IDF positive, so rarer words
        # always weigh more (BM25Okapi's epsilon floor made "is"/"how" outweigh "jsx"; see D-004)
        bm25 = BM25Plus(tokenized_corpus)

        # Step 3.4: Get the search query/keyword & tokenize that as well
        tokenized_query = tokenize(query)

        # Step 3.5: Use the BM25 algo to find the best match
        best_chunks = bm25.get_top_n(tokenized_query, chunks["chunks"], k)
        return best_chunks

    raise ValueError(f"Unsupported search method: {search_method}")


def main():
    print("\n" + "=" * 100)
    print("🚀 Running the search script in terminal")
    print("=" * 100)
    mock_query = "What are props?"
    # mock_query = "What is JSX in React and how does it work?"
    for position, chunk in enumerate(
        search(mock_query, SEARCH_METHOD["VECTOR_SEARCH"]), start=1
    ):
        print(position, chunk["file_path"], "→", chunk["sub_heading"])


if __name__ == "__main__":
    main()
