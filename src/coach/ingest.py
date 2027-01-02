import json
import re
from datetime import UTC, datetime
from pathlib import Path

from coach.constant import CHUNKER_VERSION, CHUNKS_FILE, DOCS_SCOPE
from coach.utils.ui import banner, status

# TODO for now, I will just read the markdown files from data/react-docs/learn only. Will extent to other directories later.
docs_dir = Path(f"data/{DOCS_SCOPE}")

# To remove the title & ---- lines from the MDX file
FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# Removes 1 to 6 '#' characters and trailing spaces at the start of any line
CLEAN_HEADINGS = re.compile(r"^#{1,6}\s*", flags=re.MULTILINE)

# Removes the anchor marker at the end of react.dev headings, e.g. "{/*use-cases-for-context*/}"
HEADING_ANCHOR = re.compile(r"\s*\{/\*.*?\*/\}\s*$")


def clean_heading(line: str) -> str:
    return HEADING_ANCHOR.sub("", CLEAN_HEADINGS.sub("", line, count=1)).strip()


def slugify(text: str) -> str:
    """'How to write an Effect' -> 'how-to-write-an-effect'"""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def make_chunk_ids(page_id: str, chunks: list) -> list[str]:
    """IDs from the file path plus the section, e.g. 'learn/synchronizing-with-effects#how-to-write-an-effect'.
    File paths are unique; page titles aren't (learn/installation and learn/react-compiler/installation
    are both titled 'Installation'). The chunker version lives in the metadata, not in the ID.
    """
    ids, seen = [], set()
    for chunk in chunks:
        section = slugify(chunk["sub_heading"]) or "intro"
        chunk_id, n = f"{page_id}#{section}", 2
        while chunk_id in seen:  # the same h2 heading twice on one page
            chunk_id, n = f"{page_id}#{section}-{n}", n + 1
        seen.add(chunk_id)
        ids.append(chunk_id)
    return ids


def split_mdx_by_h2_headings(mdx_text: str = ""):
    split_chunks = []
    currentLines = []
    sub_heading = ""

    for line in mdx_text.splitlines():
        if line.startswith("## "):
            split_chunks.append(
                {
                    "sub_heading": clean_heading(sub_heading),
                    "text": "\n".join(currentLines),
                }
            )
            sub_heading = line
            currentLines = []
        else:
            currentLines.append(line.strip())

    split_chunks.append(
        {
            "sub_heading": clean_heading(sub_heading),
            "text": "\n".join(currentLines),
        }
    )
    return split_chunks


# Step 2.2: Split each file into chunks at its h2 headings (chunker v1, see D-003)
def split_markdown_into_chunks_str(content: str):
    # 1: Extract the title from the frontmatter, without the quotes around it
    title_match = re.search(r"^title:\s*(.+?)\s*$", content, re.MULTILINE)
    title = title_match.group(1).strip().strip("'\"") if title_match else None

    # 2. Drop the frontmatter, then split at h2 headings.
    # MDX tags and code blocks are kept for now; cleaning them is v2 chunking work.
    text = FRONTMATTER.sub("", content, count=1).strip()

    chunks = split_mdx_by_h2_headings(text)
    return {"title": title, "chunks": chunks}


# Step 2: Turn the docs into chunks
def ingest_main():
    banner("Running the Ingestion Script")

    with status("Ingesting the docs into chunks") as step:
        # Step 2.1: Read all the markdown files
        list_of_docs = []
        md_files = sorted(docs_dir.glob("**/*.md"))
        for md_file in md_files:
            content = md_file.read_text(encoding="utf-8")
            # Call the function to split the content into chunks
            chunks_data = split_markdown_into_chunks_str(content)

            # e.g. "learn/react-compiler/installation" for data/react-docs/learn/react-compiler/installation.md
            page_id = str(md_file.relative_to(docs_dir.parent)).removesuffix(".md")
            chunk_ids = make_chunk_ids(page_id, chunks_data["chunks"])

            # Step 2.3: Store all the content in the list (.json file)
            for chunk_id, chunk in zip(chunk_ids, chunks_data["chunks"]):
                docs_details = {
                    "file_path": str(md_file),
                    "chunk_id": chunk_id,
                    "heading": chunks_data["title"],
                    "sub_heading": chunk["sub_heading"],
                    "text": chunk["text"],
                }
                list_of_docs.append(docs_details)

        # Step 2.4: Save the list of docs to a JSON file
        chunk_payload = {
            "version": CHUNKER_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "total_chunks": len(list_of_docs),
            "chunks": list_of_docs,
        }
        with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump(chunk_payload, f)

        step.detail = f"{len(list_of_docs)} chunks from {len(md_files)} pages -> {CHUNKS_FILE.name}"


if __name__ == "__main__":
    ingest_main()
