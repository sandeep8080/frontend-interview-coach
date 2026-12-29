from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

from coach import embed
from coach.constant import QUERY_FORMAT


class TestDocumentFormat:
    def test_chunk_title(self):
        assert (
            embed.chunk_title({"heading": "Page", "sub_heading": "Section"})
            == "Page > Section"
        )
        assert embed.chunk_title({"heading": "Page", "sub_heading": ""}) == "Page"
        assert embed.chunk_title({"heading": None, "sub_heading": ""}) == "none"

    def test_document_text_uses_doc_format(self):
        chunk = {"heading": "Page", "sub_heading": "", "text": "Body"}
        assert embed.document_text(chunk) == "title: Page | text: Body"


class TestSignature:
    def test_is_stable_and_changes_with_text(self, sample_chunks):
        signature = embed.get_chunks_signature(sample_chunks)
        assert embed.get_chunks_signature(sample_chunks) == signature

        sample_chunks[0]["text"] += " changed"
        assert embed.get_chunks_signature(sample_chunks) != signature


class TestNormalize:
    def test_gives_unit_length(self, unit_vectors):
        norms = np.linalg.norm(embed.normalize(unit_vectors), axis=1)
        assert np.allclose(norms, 1.0)


class TestEmbeddingsCache:
    def test_reuses_saved_vectors(self, sample_chunks, fake_api):
        ids, vectors = embed.get_embeddings(sample_chunks)
        calls_after_first_run = len(fake_api.calls)

        saved_ids, saved_vectors = embed.get_embeddings(sample_chunks)

        assert len(fake_api.calls) == calls_after_first_run  # no new API calls
        assert saved_ids == ids
        assert np.allclose(saved_vectors, vectors)

    def test_reembeds_when_a_chunk_changes(self, sample_chunks, fake_api):
        embed.get_embeddings(sample_chunks)
        calls_after_first_run = len(fake_api.calls)

        sample_chunks[0]["text"] += " changed"
        embed.get_embeddings(sample_chunks)

        assert len(fake_api.calls) > calls_after_first_run

    def test_ids_match_vector_rows(self, sample_chunks, fake_api):
        ids, vectors = embed.get_embeddings(sample_chunks)
        assert ids == [chunk["chunk_id"] for chunk in sample_chunks]
        assert vectors.shape[0] == len(ids)

    def test_rejects_duplicate_chunk_ids(self, sample_chunks, fake_api):
        sample_chunks[1]["chunk_id"] = sample_chunks[0]["chunk_id"]
        with pytest.raises(AssertionError):
            embed.generate_embeddings(sample_chunks, "fingerprint")


class TestBatching:
    def test_batches_and_pauses_between_batches(
        self, sample_chunks, fake_api, monkeypatch
    ):
        sleeps = []
        monkeypatch.setattr(embed, "EMBED_BATCH_SIZE", 3)
        monkeypatch.setattr(embed.time, "sleep", sleeps.append)

        vectors = embed.embed_all(embed.prepare_corpus(sample_chunks))

        assert vectors.shape[0] == 4
        assert len(fake_api.calls) == 2  # 3 + 1
        assert sleeps == [60]  # no pause after the last batch

    def test_raises_when_vectors_are_missing(self, fake_api, monkeypatch):
        monkeypatch.setattr(
            embed, "call_api", lambda contents: [SimpleNamespace(values=[1.0])]
        )
        with pytest.raises(RuntimeError):
            embed.embed_batch(["one", "two"])


class TestApiCalls:
    def test_retries_on_rate_limit(self, fake_api, monkeypatch):
        attempts = {"count": 0}
        real_embed_content = fake_api.embed_content

        def rate_limited_once(model, contents, config):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise errors.ClientError(
                    429,
                    {
                        "error": {
                            "message": "rate limited",
                            "status": "RESOURCE_EXHAUSTED",
                        }
                    },
                )
            return real_embed_content(model, contents, config)

        monkeypatch.setattr(fake_api, "embed_content", rate_limited_once)
        assert embed.call_api("hello")
        assert attempts["count"] == 2

    def test_raises_on_other_errors(self, fake_api, monkeypatch):
        def bad_request(model, contents, config):
            raise errors.ClientError(
                400, {"error": {"message": "bad request", "status": "INVALID_ARGUMENT"}}
            )

        monkeypatch.setattr(fake_api, "embed_content", bad_request)
        with pytest.raises(errors.ClientError):
            embed.call_api("hello")

    def test_query_uses_query_format_and_is_normalized(self, fake_api):
        vector = embed.get_query_embeddings("What are props?")

        assert fake_api.calls[-1] == QUERY_FORMAT.format(query="What are props?")
        assert np.isclose(np.linalg.norm(vector), 1.0)

    def test_client_requires_an_api_key(self, monkeypatch):
        monkeypatch.setattr(embed, "_client", None)
        monkeypatch.setattr(embed, "load_dotenv", lambda: None)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        with pytest.raises(ValueError):
            embed.get_client()


class TestEmbedMain:
    def test_needs_the_chunks_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(embed, "CHUNKS_FILE", tmp_path / "missing.json")
        with pytest.raises(FileNotFoundError):
            embed.main()

    def test_reports_success(self, chunks_file, fake_api, monkeypatch, capsys):
        monkeypatch.setattr(embed, "CHUNKS_FILE", chunks_file)

        embed.main()

        out = capsys.readouterr().out
        assert "✅ Getting the embeddings" in out
        assert "4 vectors" in out
