# Majors Decisions 

## D-001 Chunking: One chunk per page | Superseded by D-003 
**Date:** 2026-12-22 **Status:** Accepted

**Context:** I need to fist complete the full pipeline (chunking -> searching -> evals) running before any optimization or tunning.
**Decision:** To keep is simple, each file becomes one chunk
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
**Date:** 2026-12-26 **Status:** Accepted

**Context:** Before moving to the next step I see the chunking strategy needs to be optimized as we cannot send larges chunks to the LLM.
**Decision:** To keep is simple & effective, decided to split the file's data at every h2 heading, to build smaller chunks
**Alternatives/Plan:** Thinking of refining the chunks more by doing some clean up like removing extra code, tags un-necessary spaces. That will be v2 chunking work. For now I am happy with the current chunking strategy.
**Evidence:** See improvement in the search results after this change. The avg_mrr has improved from 0.49 to 0.55 after this change.
**Revisit:**