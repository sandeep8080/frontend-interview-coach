 # Evaluation Metrics for any RAG or IR (information retrieval) systems: 

![alt text](../assets/evaluation-metrics-classification.png)


Some metrics used in this repo are: 

1. **Precision**: Precision is the fraction of retrieved documents that are relevant to the query. It is calculated as:

   $$\text{Precision@K} = \frac{\text{Total Relevant items Retrieved from search }}{\text{(Total items Retrieved by the search)}}$$

2. **Recall**: Recall is the fraction of relevant documents that are retrieved by the search. It is calculated as:

   $$\text{Recall@K} = \frac{\text{Total Relevant items Retrieved from search }}{\text{(Total Relevant items in the eval dataset (for a given query))}}$$

3. **hit@K**: Hit@K is a binary metric that indicates whether at least one relevant document was retrieved in the top K results. It is calculated as:

   $$\text{Hit@K} = \begin{cases} 
      1 & \text{if at least one relevant document is retrieved in the top K results} \\
      0 & \text{otherwise}
   \end{cases}$$


### Some Learning:
After the D-003 decision, the chunking strategy was changed to split the file's data at every h2 heading, which resulted in smaller chunks. This change led to an improvement in the search results, with the average Mean Reciprocal Rank (avg_mrr) improving from 0.49 to 0.55. This indicates that the new chunking strategy has positively impacted the retrieval performance of the system.

But when I see the results for each evals, I notice an interesting insight: the metrics for questions Q-011 for the run [24-12-2026](../../evals/results/runs/2026-12-24_20-13-42__bm25_v0.json) are good but after the chunker v1 for the run[26-12-2026](../../evals/results/runs/2026-12-26_20-13-42__bm25_v0.json) it dropped to 0. 

The reason for this drop is: 

- When calculated the IDF score [Inverse Document Frequency](./searching.md) for the words in the question Q-011, the word `JSX` has lower IDF score than the words common words like `is`, `in`, `and`, `how` etc.

```json
{
   "what":0.6535118737025494,
   "is":1.0706146026097836,
   "jsx":0.9349828648863081,
   "in":1.0706146026097836,
   "react":1.0706146026097836,
   "and":1.0706146026097836,
   "how":1.0706146026097836,
   "does":1.276860520074428,
   "it":1.0706146026097836,
   "work":1.2977792244483943
}
```

- This cause the BM25 algorithm to rank the chunks that contain the word `JSX` lower than the chunks that contain the common words like `is`, `in`, `and`, `how` etc. Resulting in the relevant chunks not being retrieved in the top K results, leading to a drop in the metrics for question Q-011.

- Now what happens in our cases is that, for Q-011, the words `JSX` got the lower IDF because the common words like `is`, `in`, `and`, `how` etc is multiplied by `epsilon` and got a higher value. That's the root cause of the drop in the metrics for Q-011 after the chunker v1 was implemented.