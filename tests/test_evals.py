import json
import sys

import pytest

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

    def test_avg_metrics(self):
        data = [
            {"eval_metrics": {"hit_metrics": 1, "recall_score": 1.0, "mrr_score": 1.0}},
            {"eval_metrics": {"hit_metrics": 0, "recall_score": 0.0, "mrr_score": 0.0}},
        ]
        assert avg_metrics(data) == pytest.approx(
            {"avg_hit_score": 0.5, "avg_recall_score": 0.5, "avg_mrr_score": 0.5}
        )


def write_questions(base, questions):
    (base / "evals" / "results" / "runs").mkdir(parents=True)
    path = base / "evals" / f"questions_{EVALS_VERSION}.json"
    path.write_text(json.dumps(questions), encoding="utf-8")


class TestGetEvals:
    def test_keeps_answerable_in_scope_questions(self, tmp_path, monkeypatch):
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

        assert [q["id"] for q in evaluated] == ["Q-1"]
        assert evaluated[0]["in_scope_pages"] == [PROPS_URL]


class TestEvalsMain:
    def test_saves_run_and_summary(self, chunks_file, tmp_path, monkeypatch, capsys):
        question = {
            "id": "Q-1",
            "question": "How do I pass props to a component?",
            "type": "answerable",
            "expected_pages": [PROPS_URL],
        }
        write_questions(tmp_path, [question])
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(evals, "CHUNKS_FILE", chunks_file)
        monkeypatch.setattr(
            sys, "argv", ["evals", "--mode", BM25_SEARCH, "--notes", "test run"]
        )

        evals.evals_main()

        results = tmp_path / "evals" / "results"
        summary = json.loads((results / "summary.jsonl").read_text().splitlines()[0])
        assert summary["config"]["search"] == BM25_SEARCH
        assert summary["notes"] == "test run"
        assert summary["metrics"]["avg_hit_score"] == 1.0
        assert len(list((results / "runs").iterdir())) == 1
        assert "✅ Saving the run" in capsys.readouterr().out
