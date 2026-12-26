# Major Decisions 

## D-001 Chunking: One chunk per page | Superseded by D-003 
**Date:** 2026-12-22 **Status:** Accepted

**Context:** I need to first complete the full pipeline (chunking -> searching -> evals) running before any optimization or tuning.
**Decision:** To keep it simple, each file becomes one chunk
**Alternatives:** Will split a single file into multiple chunks to see how this effect the over pipeline. That will be v1 chunking work.
**Evidence:**
**Revisit:** When pipeline work is done

## D-002 Evals: Versioning of evals
**Date:** 2026-12-24 **Status:** Accepted

**Context:**  I need to version the evals so that I can track the performance of the system over time. This will help me to identify any regressions or improvements in the system.
**Decision:** To keep is simple, every time I update or add new evals, I will copy the existing evals to the new version file `questions_eX.json` where X is the version number.
**Alternatives:**
**Evidence:**
**Revisit:** When pipeline work is done

## D-003 Chunking: Moved to chunk on h2 for a page 
**Date:** 2026-12-25 **Status:** Accepted

**Context:** Before moving to the next step I see the chunking strategy needs to be optimized as we cannot send larges chunks to the LLM.
**Decision:** To keep it simple & effective, decided to split the file's data at every h2 heading, to build smaller chunks
**Alternatives/Plan:** Thinking of refining the chunks more by doing some clean up like removing extra code, tags un-necessary spaces. That will be v2 chunking work. For now I am happy with the current chunking strategy.
**Evidence:** See improvement in the search results after this change. The avg_mrr has improved from 0.49 to 0.55 after this change. But notice a drop in the metrics for question Q-011 after this change. See the details in the [evaluation-measures.md](./evaluation-measures.md) file.
**Revisit:**

## D-004 Search: How to handle common words in the query
**Date:** 2026-12-26 **Status:** Accepted
**Context:** After the D-003 decision, the chunking strategy was changed. This change led to an improvement in the search results, but with a caveat, in the [Evaluating Metrics -> Some Learning](./learnings/evaluation-measures.md)
**Option tried:**

| Option | Run ID | hit@5 | recall@5 | MRR@5 | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Epsilon 0 | `2026-12-26_16-53-32__bm25_v1` | 0.846 | 0.718 | 0.667 | Improve all the metrics |
| 2. Remove common words from tokenize corpus | `2026-12-26_17-11-57__bm25_v1` | 0.769 | 0.769| 0.615| Improve the metrics by less than option 1 |
| 3. BM25plus | `2026-12-26_17-18-21__bm25_v1` | 0.846 | 0.718 | 0.647 | Improve the metrics from option 2 and identical to option 1 |

**Decision:**
**Rejected:**
**Revisit:**