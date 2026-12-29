import pytest

from coach import embed, search
from coach.constant import BM25_SEARCH, HYBRID_SEARCH, VECTOR_SEARCH
from coach.search import SearchEngine, tokenize

PROPS_ID = "learn/passing-props-to-a-component#intro"


class TestTokenize:
    def test_lowercases_and_strips_punctuation(self):
        assert tokenize("What is useEffect?") == ["what", "is", "useeffect"]


class TestBM25Search:
    def test_returns_best_match_first(self, chunks_file):
        engine = SearchEngine(chunks_file, BM25_SEARCH)
        results = engine.search("How do I pass props to a component?")
        assert results[0]["chunk_id"] == PROPS_ID

    def test_does_not_need_an_api_key(self, chunks_file, monkeypatch):
        monkeypatch.setattr(embed, "_client", None)
        monkeypatch.setattr(embed, "load_dotenv", lambda: None)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        engine = SearchEngine(chunks_file, BM25_SEARCH)
        assert engine.search("props")


class TestVectorSearch:
    def test_returns_best_match_first(self, chunks_file, fake_api):
        engine = SearchEngine(chunks_file, VECTOR_SEARCH)
        results = engine.search("What are props?")
        assert results[0]["chunk_id"] == PROPS_ID

    def test_only_embeds_the_query_per_search(self, chunks_file, fake_api):
        engine = SearchEngine(chunks_file, VECTOR_SEARCH)
        calls_after_setup = len(fake_api.calls)

        engine.search("What are props?")
        engine.search("What is JSX?")

        assert len(fake_api.calls) - calls_after_setup == 2


class TestSearchEngine:
    def test_respects_k(self, chunks_file):
        engine = SearchEngine(chunks_file, BM25_SEARCH)
        assert len(engine.search("component", k=2)) == 2

    def test_unknown_mode_raises(self, chunks_file):
        with pytest.raises(ValueError):
            SearchEngine(chunks_file, "keyword")

    def test_hybrid_is_not_implemented_yet(self, chunks_file, fake_api):
        engine = SearchEngine(chunks_file, HYBRID_SEARCH)
        with pytest.raises(NotImplementedError):
            engine.search("props")


class TestSearchMain:
    def test_prints_results(self, chunks_file, fake_api, monkeypatch, capsys):
        monkeypatch.setattr(search, "CHUNKS_FILE", chunks_file)

        search.main()

        out = capsys.readouterr().out
        assert "✅ Searching" in out
        assert "passing-props-to-a-component.md" in out
