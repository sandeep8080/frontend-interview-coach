# Setting the value of K
K = 5
CHUNKER_VERSION = "v1"
DOCS_SCOPE = "react-docs/learn"
TEST_DOCS_SCOPE = "react-docs/test"
EVALS_VERSION = "e1"
EVALS_SUMMARY_FILE_PATH = "evals/results/summary.jsonl"
EMBEDDING_MODEL = "gemini-embedding-2"
MODEL_DIMENSIONS = 3072
EMBED_BATCH_SIZE = 100
# Which search method runs, and the allowed values
SEARCH_METHODS = ("bm25plus", "vector")
SEARCH_METHOD = "vector"
# The formats documented for gemini-embedding-2 retrieval (task_type isn't supported by this model)
DOC_FORMAT = "title: {title} | text: {text}"
QUERY_FORMAT = "task: question answering | query: {query}"
