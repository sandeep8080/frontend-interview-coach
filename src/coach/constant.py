from pathlib import Path

# Search sizes
TOP_K = 5  # results returned by search, and scored by the evals (hit@5, MRR@5)
CANDIDATES_K = 5  # results each method fetches before hybrid fusion
RRF_K = 60  # RRF smoothing constant, not a result count: higher = top ranks matter less
CHUNKER_VERSION = "v1"
DOCS_SCOPE = "react-docs/learn"
TEST_DOCS_SCOPE = "react-docs/test"
EVALS_VERSION = "e2"
EVALS_SUMMARY_FILE_PATH = "evals/results/summary.jsonl"

# Embedding Model
EMBEDDING_MODEL = "gemini-embedding-2"
MODEL_DIMENSIONS = 3072
EMBED_BATCH_SIZE = 100

# Generation Model
GENERATION_MODEL = "gemini-3.5-flash-lite"
GENERATION_MODEL_RATE_LIMIT = 15  # API call per min
GENERATION_TEMPERATURE = (
    0  # 0 = nearly the same answer every run, so evals are comparable
)


# Directories & File paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
# Embeddings file paths
EMBED_DIR = (
    DATA_DIR / "embeddings" / f"{EMBEDDING_MODEL}_{MODEL_DIMENSIONS}_{CHUNKER_VERSION}"
)
VECTORS_PATH = EMBED_DIR / "vectors.npy"
CHUNKS_IDS_PATH = EMBED_DIR / "chunks_ids.json"
META_PATH = EMBED_DIR / "meta.json"


# Which search method runs, and the allowed values
VECTOR_SEARCH = "vector"
BM25_SEARCH = "bm25plus"
HYBRID_SEARCH = "hybrid"
SEARCH_MODES = (VECTOR_SEARCH, BM25_SEARCH, HYBRID_SEARCH)

# The formats documented for gemini-embedding-2 retrieval (task_type isn't supported by this model)
DOC_FORMAT = "title: {title} | text: {text}"
QUERY_FORMAT = "task: question answering | query: {query}"
