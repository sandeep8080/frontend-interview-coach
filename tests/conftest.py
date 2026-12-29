import json
from types import SimpleNamespace

import numpy as np
import pytest

from coach import embed

# Words the fake embedder turns into vector dimensions, so "similar" texts get similar vectors
VOCAB = ["props", "state", "effect", "jsx", "render"]


@pytest.fixture
def sample_chunks():
    return [
        {
            "file_path": "data/react-docs/learn/passing-props-to-a-component.md",
            "chunk_id": "learn/passing-props-to-a-component#intro",
            "heading": "Passing Props to a Component",
            "sub_heading": "",
            "text": "Components use props to communicate. Every parent can pass props to its children.",
        },
        {
            "file_path": "data/react-docs/learn/state-a-components-memory.md",
            "chunk_id": "learn/state-a-components-memory#adding-a-state-variable",
            "heading": "State: A Component's Memory",
            "sub_heading": "Adding a state variable",
            "text": "Use state to remember values between renders. Call useState to add state.",
        },
        {
            "file_path": "data/react-docs/learn/synchronizing-with-effects.md",
            "chunk_id": "learn/synchronizing-with-effects#how-to-write-an-effect",
            "heading": "Synchronizing with Effects",
            "sub_heading": "How to write an Effect",
            "text": "An effect lets you synchronize a component with an external system.",
        },
        {
            "file_path": "data/react-docs/learn/writing-markup-with-jsx.md",
            "chunk_id": "learn/writing-markup-with-jsx#intro",
            "heading": "Writing Markup with JSX",
            "sub_heading": "",
            "text": "JSX is a syntax extension for JavaScript that lets you write markup.",
        },
    ]


@pytest.fixture
def chunks_file(tmp_path, sample_chunks):
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps({"chunks": sample_chunks}), encoding="utf-8")
    return path


def fake_vector(text: str) -> list[float]:
    words = text.lower()
    # Small baseline so no vector is all zeros
    return [words.count(word) + 0.01 for word in VOCAB]


class FakeModels:
    """Stands in for client.models: records calls and returns keyword-based vectors"""

    def __init__(self):
        self.calls = []

    def embed_content(self, model, contents, config):
        self.calls.append(contents)
        texts = (
            [contents]
            if isinstance(contents, str)
            else [c.parts[0].text for c in contents]
        )
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=fake_vector(t)) for t in texts]
        )


@pytest.fixture
def fake_api(tmp_path, monkeypatch):
    """Fake embedding API, with the embeddings cache redirected to a temp folder"""
    embed_dir = tmp_path / "embeddings"
    monkeypatch.setattr(embed, "EMBED_DIR", embed_dir)
    monkeypatch.setattr(embed, "VECTORS_PATH", embed_dir / "vectors.npy")
    monkeypatch.setattr(embed, "CHUNKS_IDS_PATH", embed_dir / "chunks_ids.json")
    monkeypatch.setattr(embed, "META_PATH", embed_dir / "meta.json")
    monkeypatch.setattr(embed.time, "sleep", lambda seconds: None)

    models = FakeModels()
    monkeypatch.setattr(embed, "_client", SimpleNamespace(models=models))
    return models


@pytest.fixture
def unit_vectors():
    return np.array([[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
