import json
import re
from datetime import UTC, datetime
from pathlib import Path

from coach.constant import CHUNKER_VERSION, DOCS_SCOPE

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


def split_mdx_by_h2_headings(title: str, mdx_text: str = ""):
    split_chunks = []
    currentLines = []
    sub_heading = ""

    for line in mdx_text.splitlines():
        if line.startswith("## "):
            split_chunks.append(
                {
                    "chunk_id": f"{title}_{clean_heading(sub_heading)}_{CHUNKER_VERSION}",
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
            "chunk_id": f"{title}_{clean_heading(sub_heading)}_{CHUNKER_VERSION}",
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

    chunks = split_mdx_by_h2_headings(title if title is not None else "", text)
    return {"title": title, "chunks": chunks}


# Step 2: Turn the docs into chunks
def ingest_main():
    print("\n" + "=" * 100)
    print("🚀 Running the Ingestion Script")
    print("=" * 100)
    
    # Step 2.1: Read all the markdown files
    list_of_docs = []
    for md_file in docs_dir.glob("**/*.md"):
        docs_details = {}
        content = md_file.read_text(encoding="utf-8")
        # Call the function to split the content into chunks
        chunks_data = split_markdown_into_chunks_str(content)

        # Step 2.3: Store all the content in the list (.json file)
        for index, chunk in enumerate(chunks_data["chunks"]):
            #     print("\n", index, chunk, "\n")
            docs_details = {
                "file_path": str(md_file),
                "chunk_id": chunk["chunk_id"],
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
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunk_payload, f)


if __name__ == "__main__":
    ingest_main()
