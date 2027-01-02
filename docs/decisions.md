# Major Decisions

## D-001 Chunking: One chunk per page
**Date:** 2026-12-22 · **Status:** Superseded by D-003 · **PR:** #1

**Context:** I needed the full pipeline (chunking → search → evals) running before any optimization or tuning.
**Decision:** To keep it simple, each file becomes one chunk.
**Alternatives:** Splitting each file into multiple chunks, to see how that affects the pipeline. That became chunker v1 (D-003).
**Evidence:** Run `2026-12-24_20-13-42__bm25_v0` (eval e1, 13 questions): hit@5 0.692, recall@5 0.615, MRR@5 0.494.
**Revisit:** Done; replaced by D-003.

## D-002 Evals: Versioning of evals
**Date:** 2026-12-24 · **Status:** Accepted

**Context:** I need to version the evals so I can track the system's performance over time and spot regressions or improvements.
**Decision:** To keep it simple, every time I update or add evals, I copy the existing file to a new version, `questions_eX.json`, and never edit a version a run has used.
**Alternatives:** A hash of the questions file. Kept the manual label because it's easier to read.
**Evidence:** e1 is the first official version (16 questions, `type` labels corrected per D-005). The earlier draft labels were never used for a valid run, so they weren't kept as a version.
**Note (2026-12-26):** The v0 summary row was relabeled from e2 to e1; it ran on the same questions as every later row.
**Revisit:** When the eval set needs a format change.

## D-003 Chunking: Split each page at h2 headings (chunker v1)
**Date:** 2026-12-25 · **Status:** Accepted · **PR:** #5

**Context:** Whole-page chunks are too large: they dilute search matches and would be too big to send to an LLM or an embedding model.
**Decision:** To keep it simple and effective, split each file at every h2 heading to build smaller chunks.
**Alternatives/Plan:** Further clean-up (code blocks, tags, extra spaces) is v2 chunking work. For now I'm happy with this strategy.
**Evidence:** Run `2026-12-26_07-59-47__bm25_v1`: MRR@5 0.494 → 0.545 and recall@5 0.615 → 0.692; hit@5 unchanged at 0.692. Per question: 3 better (Q-005, Q-008, Q-013), 2 worse (Q-006, Q-011). Details in [evaluation-measures.md](./learnings/evaluation-measures.md).
**Revisit:** Before embeddings (Step 5): 42 chunks are still over ~2,000 tokens. Also when the same page takes several of the top 5 spots (only 3.85 different pages on average).

## D-004 Search: How to handle common words in the query
**Date:** 2026-12-26 · **Status:** Accepted

**Context:** After D-003, Q-011 ("What is JSX in React and how does it work?") dropped out of the top 5. `BM25Okapi` replaces negative IDF with a floor (epsilon × average IDF ≈ 1.07), so words in over half the chunks (`is`, `in`, `how`, `it`) outweighed `jsx` (0.93). See [Searching notes](./learnings/searching.md).
**Options tried:**

| Option | Run ID | hit@5 | recall@5 | MRR@5 | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline: BM25Okapi (defaults) | `2026-12-26_07-59-47__bm25_v1` | 0.692 | 0.692 | 0.545 | Before the fix |
| 1. Epsilon 0 | `2026-12-26_16-53-32__bm25_v1` | 0.846 | 0.718 | 0.667 | Common words count for nothing |
| 2. Remove common words from the tokenized corpus | `2026-12-26_17-11-57__bm25_v1` | 0.769 | 0.769 | 0.615 | Only a 6-word list |
| 3. BM25Plus | `2026-12-26_17-53-06__bm25plus_v1` | 0.846 | 0.718 | 0.647 | Always-positive IDF |

**Decision:** BM25Plus. It ties option 1 on hit@5 and recall@5, and its IDF is always positive, so rarer words always weigh more without a library-specific setting.
**Rejected:** Option 1: its slightly higher MRR (0.667 vs 0.647) is about one question moving one spot, which is noise with 13 questions; it also drops common words entirely. Option 2: a partial test, because the 6-word list left `it`, `and` and `does` at the inflated weight.
**Revisit:** When search moves into Postgres (Stage 4), which ranks differently anyway, or when the eval set is big enough to re-check the MRR gap.

## D-005 Evals: What "out-of-scope" means, and which questions get evaluated
**Date:** 2026-12-25 · **Status:** Accepted · **PR:** #4

**Context:** `type: out-of-scope` was being used to mean "not in the learn folder," so only 7 of 16 questions were evaluated, and refusal tests in Step 8 would have been wrong. The first run was also invalid: chunks held only the page intro, and titles weren't searched.
**Decision:** `type` means only whether the docs can answer the question. Which questions get evaluated is worked out from `DOCS_SCOPE`: a question counts if at least one expected page is in the ingested folder, and it's scored only against those pages.
**Alternatives:** Hand-labeling scope in the eval file. Rejected: it goes stale whenever the docs scope changes.
**Evidence:** Eval e1: 16 questions, 13 evaluated with the learn folder; the recall ceiling is gone.
**Revisit:** When more docs folders are ingested; recheck labels, since new pages may also answer existing questions.

## D-006 Search: k = 5
**Date:** 2026-12-24 · **Status:** Accepted

**Context:** k is how many results search returns, and later how many chunks go to the LLM. Comparing runs requires a fixed k.
**Decision:** k = 5, a common default, kept in one constant and recorded in every summary row.
**Alternatives:** k = 3; calculating hit@3/5/10 from one longer result list.
**Evidence:** Not measured yet.
**Revisit:** Step 8, using hit@3, hit@5 and hit@10 to pick how many chunks the LLM needs.

## D-007 Search: Vector search with gemini-embedding-2
**Date:** 2026-12-28 · **Status:** Accepted · **PR:** #8

**Context:** BM25Plus misses questions worded differently from the docs: Q-009 (reconciliation) and Q-012 (props vs. state) weren't found at all, and Q-010 (virtual DOM) came in 4th.
**Decision:** `gemini-embedding-2` at 3,072 dimensions (the default, now passed explicitly). Documents use the documented format `title: {Page > Section} | text: {chunk}`, and questions `task: question answering | query: {question}`. Vectors are normalized, so cosine similarity is a plain dot product, searched in memory with numpy. Vectors are cached in `data/embeddings/` and re-embedded whenever the chunk signature (IDs + exact document text) changes.
**Alternatives:** 768 dimensions: smaller, and under pgvector's 2,000-dimension index limit, so worth comparing before Stage 4. A local model through Ollama.
**Evidence:** Run `2026-12-28_17-42-41`: hit@5 1.000, recall@5 0.859, MRR@5 0.910, against BM25Plus's 0.846 / 0.718 / 0.647. Per question: vectors better on 6 (Q-005, Q-006, Q-008, Q-009, Q-010, Q-012), worse on 1 (Q-016 "optimize performance": 3rd vs. 1st), the same on 6. That run used a typo in the query instruction ("question answer") and was labeled with the wrong search name; a re-run with the fixed format is pending.
**Also:** chunk IDs now come from the file path plus the section, e.g. `learn/synchronizing-with-effects#how-to-write-an-effect`. Title-based IDs collided: `learn/installation` and `learn/react-compiler/installation` are both titled "Installation".
**Known limitations:** 6 chunks are over the model's 8,192-token input limit and are cut off silently. With hit@5 at 1.0, eval e1 is too easy to show further gains; e2 needs harder questions.
**Revisit when:** Step 6 (hybrid search: Q-016 is the case BM25 wins), Stage 4 (pgvector's index limit), and when the eval set grows.

## D-008 Evals: Updated evals question set to version e2 
**Date:** 2026-12-30 **Status:** Accepted

**Context:** The problem was after the vector search D-007, the e1 evals are maxed out of you check the [last vector search run on e1](../evals/results/summary.jsonl). For further steps needed a new evals to judge the BM25 vs vectors searches and see what works best in what use-cases.
**Decision:** Added a number of different kind of question ranging from, direct, use-cases bases, conceptual onces, in oder to see which search suites what kind of question. 
**Alternatives:**
**Evidence:** Vector wins 10 abstract, vocabulary-gap questions (including Q-009, Q-012, Q-020, Q-027, and Q-028), while BM25 wins 3: Q-016 (1st vs. 5th), Q-019 (1st vs. 3rd), and Q-025 (1st vs. not found).
**Revisit:**

## D-009 Hybrid Search: Add the search along with RRF 
**Date:** 2026-12-30 **Status:** Accepted

**Context:** The problem questions are mixed of type where we see for some the vector search excels & for some the BM25 search excels. Basically both searches have its props & cons.
**Decision:** Added a new mode called hybrid search, with a RRF (Reciprocal rank fusion) logic to basically combine & ranked the chunks from both the searches. Skip, HyDE & Re-ranking due to cost constrains.  
**Alternatives:**
**Evidence:** Have seen, the improvement in all the metrics when candidate@5 but when run with candidate@20, the metrics drops a little as compared with candidate@5 results. The reason is simple RRF add more weight to an avg result in both the searches then, a good result in one. That is why we need a Re-ranker (cross-encoder) step which will filter out such avg chunks and return the relevant chunks.
**Revisit: If implement a Re-ranker**

## D-010 Generation Model LLM Call: Add an LLM call to generate the answer from the top chunks 
**Date:** 2027-01-01 **Status:** Accepted

**Context:** After the hybrid search, we have a good set of chunks to generate the answer from. The next step is to generate the answer from the top chunks & see how the answer looks like & validates the model response on our evals.
**Decision:** Added a `GENERATION_MODEL` based on the RPM, TPM & RPD (requests per day). Then added a system prompt to control the model response & handle the refusal use-cases. 

Also added new metrics in the evals to validate the model response for Refusal Accuracy. 
**Alternatives:**
**Evidence:** Not measured yet (the model was overloaded). To fill in after the first run: false refusals, correct refusals.
**Revisit:** If need to add a citation validation & metrics to evaluate the citation accuracy.
