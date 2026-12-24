import json
from datetime import UTC, datetime

from coach.constant import (
    CHUNKER_VERSION,
    DOCS_SCOPE,
    EVALS_SUMMARY_FILE_PATH,
    EVALS_VERSION,
    SEARCH_METHOD,
    K,
)
from coach.search import search_main

RUN_ID = f"{datetime.now(UTC).strftime('%Y-%m-%d_%H-%M-%S')}__{SEARCH_METHOD}_{CHUNKER_VERSION}"


def get_evals():
    with open("evals/questions_e1.json", "r", encoding="UTF-8") as f:
        questions = json.load(f)
        # TODO For now filter out the out-of-scope questions
        filtered_list = []
        for item in questions:
            if item["type"] != "out-of-scope":
                filtered_list.append(item)
        return filtered_list


# Function to find the total number of relevant items from the search
def total_relevant_items_from_search(actual_result, search_result):
    target_subpaths = {url.split("react.dev/")[-1].strip("/") for url in actual_result}

    matched_chunks = [
        item
        for item in search_result
        if item.get("file_path", "")
        .split("react-docs/")[-1]
        .removesuffix(".md")
        .strip("/")
        in target_subpaths
    ]

    return len(matched_chunks)


def cal_recall(actual_results, search_results):
    total_relevant_items = total_relevant_items_from_search(
        actual_results, search_results
    )
    return total_relevant_items / len(actual_results)


# Function to get the position of the first relevant search result
def first_correct_item_from_search(actual_result, search_result):
    target_subpaths = {url.split("react.dev/")[-1].strip("/") for url in actual_result}

    for index, item in enumerate(search_result):
        file_path = (
            item["file_path"].split("react-docs/")[-1].removesuffix(".md").strip("/")
        )
        if file_path in target_subpaths:
            # print("!!!!FOUND", index, file_path, target_subpaths)
            return {"found": 1, "position": index + 1, "result": file_path}

    return {"found": 0, "position": 0, "result": ""}


def avg_metrics(data):
    total_hit_score: int = 0
    total_recall_score: int = 0
    total_mrr_score: int = 0

    for value in data:
        print(value["eval_metrics"])
        total_hit_score += value["eval_metrics"]["hit_metrics"]
        total_recall_score += value["eval_metrics"]["recall_score"]
        total_mrr_score += value["eval_metrics"]["mrr_score"]

    return {
        "avg_hit_score": total_hit_score / len(data),
        "avg_recall_score": total_recall_score / len(data),
        "total_mrr_score": total_mrr_score / len(data),
    }


# Stage 4: Run evals
def evals_main():
    # Step 4.1: Load the evals
    questions_list = get_evals()

    # Step 4.2: Run the filtered evals & cal metrics for Evaluating the search results & capture it for each question
    # TODO for now its just one search item, will enhance it for all the filtered_list.
    run_summary = {"run_id": RUN_ID, "data": []}
    for question in questions_list:
        # print(
        #     "## Question is:",
        #     "\n",
        #     question["question"],
        #     "\n",
        #     question["expected_pages"],
        # )
        searched_chunks = search_main(question["question"])

        # we are cal recall@k, hit@k & MRR@k metrics
        recall_score = cal_recall(question["expected_pages"], searched_chunks)
        data = first_correct_item_from_search(
            question["expected_pages"], searched_chunks
        )
        hit_score = data["found"]
        mrr_score = 1 / data["position"] if data["position"] else 0

        metric_payload = {
            "question_id": question["id"],
            "expected_pages": question["expected_pages"],
            "retrieved": searched_chunks,
            "first_hit_position": data["position"],
            "eval_metrics": {
                "hit_metrics": hit_score,
                "recall_score": recall_score,
                "mrr_score": mrr_score,
            },
        }
        run_summary["data"].append(metric_payload)
        # print(metric_payload)

    # Step 4.3: Summarize the eval run & capture the avg metrics for the run
    avg_data = avg_metrics(run_summary["data"])
    overall_summary = {
        "run_id": RUN_ID,
        "config": {
            "search": SEARCH_METHOD,
            "chunker_version": CHUNKER_VERSION,
            "top_k": K,
        },
        "docs": {"scope": DOCS_SCOPE},
        "evals": {
            "version": EVALS_VERSION,
            "answerable_questions": len(questions_list),
        },
        "metrics": avg_data,
    }

    with open(
        f"evals/results/runs/{RUN_ID}.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(run_summary, f)

    with open(EVALS_SUMMARY_FILE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(overall_summary) + "\n")


if __name__ == "__main__":
    print("\n" + "=" * 100)
    print("🚀 Running Evals Script")
    print("=" * 100)
    evals_main()
