import argparse
import json
from datetime import UTC, datetime

from coach.answer import get_llm_answers
from coach.constant import (
    BM25_SEARCH,
    CANDIDATES_K,
    CHUNKER_VERSION,
    CHUNKS_FILE,
    DOCS_SCOPE,
    EVALS_SUMMARY_FILE_PATH,
    EVALS_VERSION,
    GENERATION_MODEL,
    GENERATION_MODEL_RATE_LIMIT,
    GENERATION_TEMPERATURE,
    HYBRID_SEARCH,
    RRF_K,
    TOP_K,
)
from coach.search import SearchEngine
from coach.utils.rate_limiter import RateLimiter
from coach.utils.ui import banner, progress, status

# "learn" when DOCS_SCOPE is "react-docs/learn": the part of react.dev we have ingested
SCOPE = DOCS_SCOPE.split("react-docs/")[-1]


def page_path(url):
    return url.split("react.dev/")[-1].strip("/")


def get_evals():
    with open(f"evals/questions_{EVALS_VERSION}.json", "r", encoding="UTF-8") as f:
        questions = json.load(f)

    evaluated = []
    for item in questions:
        if item["type"] != "answerable":
            evaluated.append({**item, "in_scope_pages": None})
        # Only pages inside the ingested folder can be found right now
        in_scope_pages = [
            url
            for url in item["expected_pages"]
            if page_path(url).startswith(SCOPE + "/")
        ]
        if in_scope_pages:
            evaluated.append({**item, "in_scope_pages": in_scope_pages})
    # print("Function get_Evals:", evaluated, "\n")
    return evaluated


# Function to find the total number of relevant items from the search
def total_relevant_items_from_search(actual_result, search_result):
    target_subpaths = {url.split("react.dev/")[-1].strip("/") for url in actual_result}

    # A set of pages, so several chunks from one page (chunker v1) count once
    retrieved_pages = {
        item["file_path"].split("react-docs/")[-1].removesuffix(".md").strip("/")
        for item in search_result
    }

    return len(retrieved_pages & target_subpaths)


def cal_recall(actual_results: list | None, search_results):
    if actual_results is None:
        return None
    total_relevant_items = total_relevant_items_from_search(
        actual_results, search_results
    )
    return total_relevant_items / len(actual_results)


# Function to get the position of the first relevant search result
def first_correct_item_from_search(actual_result: list | None, search_result):
    if actual_result is None:
        return {"found": None, "position": None, "result": None}

    target_subpaths = {url.split("react.dev/")[-1].strip("/") for url in actual_result}

    for index, item in enumerate(search_result):
        file_path = (
            item["file_path"].split("react-docs/")[-1].removesuffix(".md").strip("/")
        )
        if file_path in target_subpaths:
            return {"found": 1, "position": index + 1, "result": file_path}

    return {"found": 0, "position": 0, "result": ""}


def avg_metrics(data):
    total_hit_score: int = 0
    total_recall_score: int = 0
    total_mrr_score: int = 0
    false_refusals_score: int = 0

    # Only cal the evals metrics for `answerable` questions
    answerable_data = [val for val in data if val["question_type"] == "answerable"]
    out_of_scope_data = [val for val in data if val["question_type"] == "out-of-scope"]

    for value in answerable_data:
        total_hit_score += value["eval_metrics"]["hit_metrics"]
        total_recall_score += value["eval_metrics"]["recall_score"]
        total_mrr_score += value["eval_metrics"]["mrr_score"]
        if value["eval_metrics"]["refused"]:
            false_refusals_score += 1

    # Full precision is stored; round only when displaying
    return {
        "avg_hit_score": total_hit_score / len(answerable_data),
        "avg_recall_score": total_recall_score / len(answerable_data),
        "avg_mrr_score": total_mrr_score / len(answerable_data),
        "avg_false_refusals": false_refusals_score / len(answerable_data),
        # None = not calculated (no out-of-scope questions in this eval version)
        "correct_refusals": (
            sum(val["eval_metrics"]["refused"] for val in out_of_scope_data)
            / len(out_of_scope_data)
            if out_of_scope_data
            else None
        ),
    }


# Stage 4: Run evals
def evals_main():
    banner("Running Evals Script")

    # What this run is testing, e.g. uv run evals --mode vector --notes "Run description"
    parser = argparse.ArgumentParser(description="Run the retrieval evals")
    parser.add_argument(
        "--mode", default=f"{HYBRID_SEARCH}", help="Please define the search mode"
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=CANDIDATES_K,
        help="Hybrid only: results each method fetches before fusion",
    )
    parser.add_argument("--notes", default="", help="Saved in the summary row")
    args = parser.parse_args()

    # Step 4.1: Load the evals & initialize the search engine
    questions_list = get_evals()
    with status(f"Loading the search engine ({args.mode})"):
        engine = SearchEngine(
            CHUNKS_FILE, args.mode, candidates_k=args.candidates
        )  # will only loads, the chunks & vectors once

    # Initializing the Rate Limiter
    limiter = RateLimiter(GENERATION_MODEL_RATE_LIMIT)

    RUN_ID = f"{datetime.now(UTC).strftime('%Y-%m-%d_%H-%M-%S')}__{args.mode}_{CHUNKER_VERSION}"

    # Step 4.2: Run the filtered evals & cal metrics for Evaluating the search results & capture it for each question
    run_summary = {"run_id": RUN_ID, "data": []}
    for number, question in enumerate(questions_list, start=1):
        searched_chunks = engine.search(question["question"])

        # Calling the rate limiter before the generation API call
        limiter.wait()
        llm_results = get_llm_answers(searched_chunks, question["question"])

        progress(number, len(questions_list), question["id"])

        # calculating recall@k, hit@k & MRR@k metrics
        # Score against the pages that can actually be found in the ingested docs
        recall_score = cal_recall(question.get("in_scope_pages"), searched_chunks)
        data = first_correct_item_from_search(
            question.get("in_scope_pages"), searched_chunks
        )
        hit_score = data["found"]
        # None stays None (out-of-scope: not calculated), 0 means "not found"
        mrr_score = 1 / data["position"] if data["position"] else data["position"]

        metric_payload = {
            "question_id": question["id"],
            "question": question["question"],
            "question_type": question["type"],
            "expected_pages": question["expected_pages"],
            "in_scope_pages": question.get("in_scope_pages"),
            "retrieved": searched_chunks,
            "eval_metrics": {
                "first_hit_position": data["position"],
                "hit_metrics": hit_score,
                "recall_score": recall_score,
                "mrr_score": mrr_score,
                "refused": llm_results["refused"],
            },
            "llm_results": llm_results,
        }
        run_summary["data"].append(metric_payload)

    # Step 4.3: Summarize the eval run & capture the avg metrics for the run
    avg_data = avg_metrics(run_summary["data"])
    overall_summary = {
        "run_id": RUN_ID,
        "config": {
            "search": args.mode,
            "chunker_version": CHUNKER_VERSION,
            "top_k": TOP_K,
            "generation_model": GENERATION_MODEL,
            "temperature": GENERATION_TEMPERATURE,
            # Hybrid only: how deep each list was before fusion, and the RRF constant
            **(
                {"candidates_k": args.candidates, "rrf_k": RRF_K}
                if args.mode == HYBRID_SEARCH
                else {}
            ),
        },
        "docs": {"scope": DOCS_SCOPE},
        "evals": {
            "version": EVALS_VERSION,
            "answerable_questions": sum(
                q["type"] == "answerable" for q in questions_list
            ),
            "out_of_scope_questions": sum(
                q["type"] == "out-of-scope" for q in questions_list
            ),
        },
        "metrics": avg_data,
        "notes": args.notes,
    }

    with status("Saving the run") as step:
        with open(
            f"evals/results/runs/{RUN_ID}.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(run_summary, f)

        with open(EVALS_SUMMARY_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(overall_summary) + "\n")

        correct_refusals = avg_data["correct_refusals"]
        step.detail = (
            f"HIT@{TOP_K} {avg_data['avg_hit_score']:.3f} | "
            f"RECALL@{TOP_K} {avg_data['avg_recall_score']:.3f} | "
            f"MRR@{TOP_K} {avg_data['avg_mrr_score']:.3f} | "
            f"False refusals {avg_data['avg_false_refusals']:.3f} | "
            f"Correct refusals {'n/a' if correct_refusals is None else f'{correct_refusals:.3f}'} | "
            f"{RUN_ID}"
        )


if __name__ == "__main__":
    evals_main()
