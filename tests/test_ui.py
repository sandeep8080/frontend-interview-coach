import pytest

from coach.utils.ui import banner, progress, status


class TestBannerAndProgress:
    def test_banner(self, capsys):
        banner("Running the Ingestion Script")
        assert "🚀 Running the Ingestion Script" in capsys.readouterr().out

    def test_progress(self, capsys):
        progress(2, 5, "chunks embedded")
        assert "[2/5] chunks embedded" in capsys.readouterr().out


class TestStatus:
    def test_success_shows_detail(self, capsys):
        with status("Embedding") as step:
            step.detail = "281 vectors"

        out = capsys.readouterr().out
        assert "⏳ Embedding..." in out
        assert "✅ Embedding" in out
        assert "281 vectors" in out

    def test_failure_prints_and_reraises(self, capsys):
        with pytest.raises(ValueError), status("Embedding"):
            raise ValueError("no api key")

        out = capsys.readouterr().out
        assert "❌ Embedding failed" in out
        assert "ValueError: no api key" in out
        assert "✅" not in out
