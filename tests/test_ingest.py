import json

from coach import ingest
from coach.ingest import (
    clean_heading,
    make_chunk_ids,
    slugify,
    split_markdown_into_chunks_str,
    split_mdx_by_h2_headings,
)

PAGE = "---\ntitle: 'Passing Props'\n---\n\nIntro text\n## First\nFirst body\n## Second\nSecond body"


class TestHeadings:
    def test_clean_heading_removes_hashes_and_anchor(self):
        heading = "## Use cases for context {/*use-cases-for-context*/}"
        assert clean_heading(heading) == "Use cases for context"

    def test_slugify(self):
        assert slugify("How to write an Effect") == "how-to-write-an-effect"


class TestChunkIds:
    def test_uses_path_and_section(self):
        chunks = [{"sub_heading": ""}, {"sub_heading": "Step 1"}]
        assert make_chunk_ids("learn/installation", chunks) == [
            "learn/installation#intro",
            "learn/installation#step-1",
        ]

    def test_repeated_heading_on_one_page_stays_unique(self):
        chunks = [{"sub_heading": "Step 1"}, {"sub_heading": "Step 1"}]
        assert make_chunk_ids("learn/installation", chunks) == [
            "learn/installation#step-1",
            "learn/installation#step-1-2",
        ]


class TestSplitting:
    def test_splits_at_h2_headings(self):
        mdx = "Intro line\n## First {/*first*/}\nFirst body\n## Second\nSecond body"
        chunks = split_mdx_by_h2_headings(mdx)

        assert [chunk["sub_heading"] for chunk in chunks] == ["", "First", "Second"]
        assert chunks[0]["text"] == "Intro line"
        assert chunks[2]["text"] == "Second body"

    def test_reads_title_and_drops_frontmatter(self):
        content = (
            "---\ntitle: 'Synchronizing with Effects'\n---\n\nIntro\n## Section\nBody"
        )
        data = split_markdown_into_chunks_str(content)

        assert data["title"] == "Synchronizing with Effects"
        assert "title:" not in data["chunks"][0]["text"]
        assert len(data["chunks"]) == 2


class TestIngestMain:
    def test_writes_chunks_file(self, tmp_path, monkeypatch, capsys):
        docs = tmp_path / "react-docs" / "learn"
        docs.mkdir(parents=True)
        (docs / "passing-props.md").write_text(PAGE, encoding="utf-8")
        chunks_file = tmp_path / "chunks.json"
        monkeypatch.setattr(ingest, "docs_dir", docs)
        monkeypatch.setattr(ingest, "CHUNKS_FILE", chunks_file)

        ingest.ingest_main()

        data = json.loads(chunks_file.read_text(encoding="utf-8"))
        assert data["total_chunks"] == 3
        assert data["chunks"][0]["chunk_id"] == "learn/passing-props#intro"
        assert "✅" in capsys.readouterr().out
