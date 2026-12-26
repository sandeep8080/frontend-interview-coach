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
