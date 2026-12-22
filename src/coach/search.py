import json

from rank_bm25 import BM25Okapi

# Stage 3: Search the query (keyword) from the chunks.json file and return the relevant chunks

# Step 3.1: Load the chunks.json file
with open("data/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Step 3.2: Tokenize the chunks to a corpus which can be used to search the query
tokenized_corpus = [
    f"{chunk.get('title', '')} {chunk['text']}".lower().split()
    for chunk in chunks["chunks"]
]
# print(tokenized_corpus)

# 3.3: Initialize the BM25 index
bm25 = BM25Okapi(tokenized_corpus)

# Step 3.4: Get the search query/keyword & tokenize that as well
# TODO Have to take this query dynamically rather than a hard-coded mock
# mock_search_query = "What is React components"
mock_search_query = "What is useEffect?"
tokenized_query = mock_search_query.lower().split()

# Step 3.5: Use the BM25 algo to find the best match
best_chunks = bm25.get_top_n(tokenized_query, chunks["chunks"], n=5)

for top_chunk in best_chunks:
    print("\n", top_chunk, "\n")
