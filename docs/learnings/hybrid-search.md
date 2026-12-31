# Hybrid Search: Semantic + Keyword

## How it words (Mental model)

![alt text](../assets/hybrid_search_mental_model.png)

## In this project: 

 - Have skip 2 techniques, HyDE (Hypothetical Documents Embeddings) & Re-ranking on purpose. 

### HyDE (Hypothetical Documents Embeddings): 
The concept: Not always the query is has the similar vocabulary as of the documents (answer) embeddings. So, you add a step where, you ask the question to the LLM & possible answer and then we embed that and then do a vector search on those embeddings. 

Basically the whole purpose is that the question asked should have the same vocabulary & shape as the documents.

** The reason we have skip that steps is: cost **. 

### RE-RANKING with a cross-encoder
 Currently in out architecture, we do a bi-encoder embedding, that mean, the chunks (corpus) & the query is embedded separately. The cross-encoder, what it does it it encodes the top_k chunks + query together. 

 Why we use re-rankers as it embeds both at the same time its more accurate & can fetch good results.

 ** The reason we have skip that steps is: cost **. 

### RRF (Reciprocal Rank Fusion):
Standard way to combine the top_k chunks from the hybrid search. Basically it ranks the results from both the searchers irrespective of what the actual raw score they have. 

RRF score of a chunk  = sum of: 1 / (k + rank) over each the chunks appears in 

where k = fusion constant (generally kept at 60)


## References: 
- https://aiengineeringfromscratch.com/learn/llm-engineering/advanced-rag