import json
import sys

from coach import evals
from coach.constant import BM25_SEARCH, EVALS_VERSION
from coach.evals import (
    avg_metrics,
    cal_recall,
    first_correct_item_from_search,
    get_evals,
    page_path,
)

PROPS_URL = "https://react.dev/learn/passing-props-to-a-component"
STATE_URL = "https://react.dev/learn/state-a-components-memory"


def chunk(page):
    return {"file_path": f"data/react-docs/{page}.md"}


def record(question_type, hit=None, recall=None, mrr=None, refused=None):
    return {
        "question_type": question_type,
        "eval_metrics": {
            "hit_metrics": hit,
            "recall_score": recall,
            "mrr_score": mrr,
            "refused": refused,
        },
    }


class TestMetrics:
    def test_page_path(self):
        assert page_path(PROPS_URL + "/") == "learn/passing-props-to-a-component"

    def test_recall_counts_each_page_once(self):
        # Two chunks from the same page, one of two expected pages found
        results = [
            chunk("learn/passing-props-to-a-component"),
            chunk("learn/passing-props-to-a-component"),
        ]
        assert cal_recall([PROPS_URL, STATE_URL], results) == 0.5

    def test_first_correct_item_position(self):
        results = [chunk("learn/other-page"), chunk("learn/state-a-components-memory")]
        assert first_correct_item_from_search([STATE_URL], results)["position"] == 2

    def test_first_correct_item_not_found(self):
        results = [chunk("learn/other-page")]
        assert first_correct_item_from_search([STATE_URL], results) == {
            "found": 0,
            "position": 0,
            "result": "",
        }

    def test_avg_metrics_uses_answerable_questions_only(self):
        data = [
            record("answerable", 1, 1.0, 1.0, refused=False),
            record("answerable", 0, 0.0, 0.0, refused=False),
            record("out-of-scope", refused=True),  # must not drag retrieval down
        ]
        metrics = avg_metrics(data)
        assert metrics["avg_hit_score"] == 0.5
        assert metrics["avg_recall_score"] == 0.5
        assert metrics["avg_mrr_score"] == 0.5

    def test_avg_metrics_refusals(self):
        data = [
            record("answerable", 1, 1.0, 1.0, refused=False),
            record("answerable", 1, 1.0, 1.0, refused=True),  # false refusal
            record("out-of-scope", refused=True),  # correct
            record("out-of-scope", refused=False),  # should have refused
        ]
        metrics = avg_metrics(data)
        assert metrics["avg_false_refusals"] == 0.5
        assert metrics["correct_refusals"] == 0.5

    def test_correct_refusals_is_none_without_out_of_scope_questions(self):
        data = [record("answerable", 1, 1.0, 1.0, refused=False)]
        assert avg_metrics(data)["correct_refusals"] is None


def write_questions(base, questions):
    (base / "evals" / "results" / "runs").mkdir(parents=True)
    path = base / "evals" / f"questions_{EVALS_VERSION}.json"
    path.write_text(json.dumps(questions), encoding="utf-8")


class TestGetEvals:
    def test_keeps_in_scope_answerable_and_out_of_scope_questions(
        self, tmp_path, monkeypatch
    ):
        questions = [
            {"id": "Q-1", "type": "answerable", "expected_pages": [PROPS_URL]},
            {
                "id": "Q-2",
                "type": "answerable",
                "expected_pages": ["https://react.dev/reference/react/useEffect"],
            },
            {"id": "Q-3", "type": "out-of-scope", "expected_pages": []},
        ]
        write_questions(tmp_path, questions)
        monkeypatch.chdir(tmp_path)

        evaluated = get_evals()

        # Q-2 only has a reference/ page, so it can't be scored yet
        assert [q["id"] for q in evaluated] == ["Q-1", "Q-3"]
        assert evaluated[0]["in_scope_pages"] == [PROPS_URL]
        assert evaluated[1]["in_scope_pages"] is None


class TestEvalsMain:
    def test_saves_run_and_summary(self, chunks_file, tmp_path, monkeypatch, capsys):
        questions = [
            {
                "id": "Q-1",
                "question": "How do I pass props to a component?",
                "type": "answerable",
                "expected_pages": [PROPS_URL],
            },
            {
                "id": "Q-2",
                "question": "How does an event loop work?",
                "type": "out-of-scope",
                "expected_pages": [],
            },
        ]
        write_questions(tmp_path, questions)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(evals, "CHUNKS_FILE", chunks_file)
        monkeypatch.setattr(evals.RateLimiter, "wait", lambda self: None)
        monkeypatch.setattr(
            evals,
            "get_llm_answers",
            lambda chunks, question: {
                "answer": "x",
                "refused": "event loop" in question,
            },
        )
        monkeypatch.setattr(
            sys, "argv", ["evals", "--mode", BM25_SEARCH, "--notes", "test run"]
        )

        evals.evals_main()

        results = tmp_path / "evals" / "results"
        summary = json.loads((results / "summary.jsonl").read_text().splitlines()[0])
        assert summary["config"]["search"] == BM25_SEARCH
        assert summary["notes"] == "test run"
        assert summary["metrics"]["avg_hit_score"] == 1.0  # out-of-scope not counted
        assert summary["metrics"]["correct_refusals"] == 1.0
        assert summary["metrics"]["avg_false_refusals"] == 0.0
        assert summary["evals"]["answerable_questions"] == 1
        assert summary["evals"]["out_of_scope_questions"] == 1

        run = json.loads(next((results / "runs").iterdir()).read_text())["data"]
        assert run[0]["llm_results"]["answer"] == "x"
        assert run[1]["eval_metrics"]["mrr_score"] is None  # not calculated
        assert "✅ Saving the run" in capsys.readouterr().out
