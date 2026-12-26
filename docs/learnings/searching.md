# Searching in the chunks

- We are using BM25 algo for searching the query (keyword) from the chunks.json file and return the relevant chunks.

General mental model of any searching algorithm is:
 - Given a query, the algorithm will search for the relevant documents (chunks) from the corpus (chunks.json file) and return the top K relevant documents (chunks).

 - The search mainly depends on the below factors: 
    - The frequency of the word with diminishing returns (TF (Term Frequency) score)
    - The rarity score of the word: IDF (Inverse Document Frequency)
    - The length of the document (chunk) (longer documents are penalized)

- Now we have used a `BM25Okapi` algo from the `rank_bm25` library to implement the search functionality. The `BM25Okapi` already implements the ranking algorithm based on the above factors and returns the top K relevant documents (chunks) for a given query.

- if we had use a vanilla BM25 algo, we would have notices that the search results for some queries made up mostly of common words will likely to fail or return irrelevant results. 
    - Thats because how the underlying Bm25 works: 

    `ln(N -n + 0.5)/(n + 0.5)`

    where N is the total number of documents (chunks) in the corpus (chunks.json file) and n is the number of documents (chunks) containing the word.

    - So, for a word in more than half of the chunks, will have a negative IDF score. 
    - `rank_bm25`'s `BM25Okapi` doesn't allow negative IDF: it replaces it with a floor of `epsilon × average IDF` (0.25 × 4.28 ≈ 1.07 on my v1 chunks). That backfires: very common words like `is`, `how` and `it` end up weighing *more* than a moderately common key term like `jsx` (0.93), which is why Q-011 dropped. Fixed by switching to `BM25Plus`, whose IDF is always positive (see D-004).



