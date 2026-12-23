import json

from rank_bm25 import BM25Okapi

# Stage 3: Search the query (keyword) from the chunks.json file and return the relevant chunks


def load_chunk_file():
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)


def search_main(query: str, n: int = 5):
    # Step 3.1: Load the chunks.json file
    chunks = load_chunk_file()

    # Step 3.2: Tokenize the chunks to a corpus which can be used to search the query
    tokenized_corpus = [
        f"{chunk.get('title', '')} {chunk['text']}".lower().split()
        for chunk in chunks["chunks"]
    ]
    # print(tokenized_corpus)

    # 3.3: Initialize the BM25 index
    bm25 = BM25Okapi(tokenized_corpus)

    # Step 3.4: Get the search query/keyword & tokenize that as well
    tokenized_query = query.lower().split()

    # Step 3.5: Use the BM25 algo to find the best match
    best_chunks = bm25.get_top_n(tokenized_query, chunks["chunks"], n)
    return best_chunks


if __name__ == "__main__":
    print("###### -------- Running the script in terminal")
    mock_query = "What is useEffect?"
    search_chunks = search_main(mock_query)

    for top_chunk in search_chunks:
        print("\n", top_chunk, "\n")
