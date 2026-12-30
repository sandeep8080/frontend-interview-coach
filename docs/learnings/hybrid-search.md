# Hybrid Search: Semantic + Keyword

![alt text](../assets/hybrid_search_mental_model.png)

## RRF (Reciprocal Rank Fusion):
Standard way to normalize the top_k chunks from the hybrid search. Basically it ranks the results from both the searchers irrespective of what the actual raw score they have. 

RRF score of a chunk  = sum of the rankings from both search: 1 / (k + rank) 

where k = fusion constant (generally kept at 60)


## References: 
- https://aiengineeringfromscratch.com/learn/llm-engineering/advanced-rag