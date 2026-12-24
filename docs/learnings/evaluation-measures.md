 # Evaluation Metrics for any RAG or IR (information retrieval) systems: 

![alt text](evaluation-metrics-classigication.png)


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