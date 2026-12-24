# Majors Decisions 

## D-001 Chunking: One chunk per page 
**Date:** 2026-12-22 **Status:** Accepted

**Context:** I need to fist complete the full pipeline (chunking -> searching -> evals) running before any optimization or tunning.
**Decision:** To keep is simple, each file becomes one chunk
**Alternatives:** Will split a single file into multiple chunks to see how this effect the over pipeline. That will be v2 chunking work.
**Evidence:**
**Revisit:** When pipeline work is done

## D-002 Evals: Versioning of evals
**Date:** 2026-12-24 **Status:** Accepted

**Context:**  I need to version the evals so that I can track the performance of the system over time. This will help me to identify any regressions or improvements in the system.
**Decision:** To keep is simple, every time I update or add new evals, I will copy the existing evals to the new version file `questions_eX.json` where X is the version number.
**Alternatives:**
**Evidence:**
**Revisit:** When pipeline work is done