# Frontend Interview Coach

A RAG system over the official React docs: ask a frontend interview question and get an answer grounded in the docs, with citations. Built by hand in Python (no LangChain), and measured with an eval suite made from real interview questions.

> **Work in progress:** retrieval (BM25 and embeddings) and evals are done. Hybrid search and answer generation are next.

## Status

- [x] Ingestion: the React docs' `learn/` section, split into chunks at h2 headings
- [x] Keyword search: BM25 (`BM25Plus`)
- [x] Evals: hit@5, recall@5 and MRR@5, with every run recorded
- [x] Embeddings: in-memory vector search with `gemini-embedding-2`
- [ ] Hybrid search (BM25 + embeddings, reciprocal rank fusion)
- [ ] Answers with citations, and refusals when the docs don't cover a question
- [ ] Answer-quality judge
- [ ] API, UI and deployment

## Results

Retrieval on eval set e1 (13 answerable questions within the `learn/` docs), top 5 results:

| Run | Search | Chunker | hit@5 | recall@5 | MRR@5 |
|---|---|---|---|---|---|
| `2026-12-24_20-13-42` | BM25Okapi | v0: one chunk per page | 0.692 | 0.615 | 0.494 |
| `2026-12-26_07-59-47` | BM25Okapi | v1: split at h2 | 0.692 | 0.692 | 0.545 |
| `2026-12-26_16-53-32` | BM25Okapi, `epsilon=0` | v1 | 0.846 | 0.718 | 0.667 |
| `2026-12-26_17-11-57` | BM25Okapi, 6 common words removed | v1 | 0.769 | 0.769 | 0.615 |
| `2026-12-26_17-53-06` | BM25Plus | v1 | 0.846 | 0.718 | 0.647 |
| `2026-12-28_18-30-46` | **Vector: gemini-embedding-2, 3,072 dims (current)** | v1 | **1.000** | **0.897** | **0.938** |

With 13 questions, one question moves hit@5 by about 8 points, so treat small differences as noise. The vector row used a typo in the query instruction; it will be replaced by a re-run with the documented format. With hit@5 at 1.0, the next eval version adds harder questions. Why each change was made: [docs/decisions.md](docs/decisions.md).

## How it works

1. **Ingest** (`src/coach/ingest.py`): reads the docs' markdown, drops the frontmatter, splits each page at its h2 headings and writes `data/chunks.json`.
2. **Embed** (`src/coach/embed.py`): embeds every chunk with `gemini-embedding-2` in the documented document format, normalizes the vectors and caches them in `data/embeddings/`, re-embedding only when the chunks change.
3. **Search** (`src/coach/search.py`): `SEARCH_METHOD` in `constant.py` picks `vector` (cosine similarity against the embedded question) or `bm25plus` (keyword ranking).
4. **Evals** (`src/coach/evals.py`): runs every question through search, scores each one, saves the per-question results to `evals/results/runs/` and appends a summary row to `evals/results/summary.jsonl`.

## Run it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sandeep8080/frontend-interview-coach.git
cd frontend-interview-coach
uv sync

# Get the React docs (git-ignored). The markdown lives in react.dev's src/content.
git clone --depth 1 https://github.com/reactjs/react.dev.git data/react.dev
cp -r data/react.dev/src/content data/react-docs

cp .env.example .env                          # then put your Gemini API key in .env

uv run ingest                                 # build data/chunks.json
uv run embed                                  # embed the chunks (first run takes a few minutes)
uv run search                                 # run a sample query
uv run evals --notes "what this run tests"    # score search and record the run
```

## Project layout

```
src/coach/   ingestion, search, evals and config (constant.py)
evals/       versioned questions (questions_e1.json) and results
docs/        decision records and learning notes
data/        React docs and generated chunks (git-ignored)
```

## Docs

- [Decision records](docs/decisions.md): what was decided, the alternatives, and the evidence
- [Learning notes](docs/learnings/): evaluation metrics and search

## Credits

The corpus is the [React documentation](https://github.com/reactjs/react.dev), licensed CC BY 4.0.
