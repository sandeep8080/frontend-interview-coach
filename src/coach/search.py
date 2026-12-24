import json
import re

from rank_bm25 import BM25Okapi

from coach.constant import K

# Extract alphanumeric word tokens, stripping punctuation and whitespace
TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    # Lowercase and keep only word characters, so "useEffect?" and "useeffect" are the same token.
    return TOKEN.findall(text.lower())


def load_chunk_file():
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)


# Stage 3: Search the query (keyword) from the chunks.json file and return the relevant chunks
def search_main(query: str, k: int = K):
    # Step 3.1: Load the chunks.json file
    chunks = load_chunk_file()

    # Step 3.2: Tokenize the chunks to a corpus which can be used to search the query
    # chunk["heading"] (not .get) so a renamed key fails loudly instead of silently becoming ""
    tokenized_corpus = [
        tokenize(f"{chunk['heading'] or ''} {chunk['text'] or ''}")
        for chunk in chunks["chunks"]
    ]
    # print(tokenized_corpus)

    # 3.3: Initialize the BM25 index
    bm25 = BM25Okapi(tokenized_corpus)

    # Step 3.4: Get the search query/keyword & tokenize that as well
    tokenized_query = tokenize(query)

    # Step 3.5: Use the BM25 algo to find the best match
    best_chunks = bm25.get_top_n(tokenized_query, chunks["chunks"], k)
    return best_chunks


if __name__ == "__main__":
    print("\n" + "=" * 100)
    print("🚀 Running the search script in terminal")
    print("=" * 100)
    mock_query = "What is useEffect?"
    search_chunks = search_main(mock_query)

    for top_chunk in search_chunks:
        print("\n", top_chunk, "\n")
