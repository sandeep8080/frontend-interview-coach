import json
import re

from rank_bm25 import BM25Plus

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
def search(query: str, k: int = K):
    # Step 3.1: Load the chunks.json file
    chunks = load_chunk_file()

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


def main():
    print("\n" + "=" * 100)
    print("🚀 Running the search script in terminal")
    print("=" * 100)
    mock_query = "What is JSX in React and how does it work?"
    for position, chunk in enumerate(search(mock_query), start=1):
        print(position, chunk["file_path"], "→", chunk["sub_heading"])


if __name__ == "__main__":
    main()
