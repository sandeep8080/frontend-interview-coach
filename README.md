# frontend-interview-coach
Frontend interview coach: a RAG system over React docs, with hybrid search &amp; evals

## RAG Stages:
1. Chunking (Ingestion): basically creating chunks from the provided docs
2. Search: searching the top matches from the chunks using BM25 algo (Best match 25)
3. Run Evals & evaluation the search by running Evaluation Metrics