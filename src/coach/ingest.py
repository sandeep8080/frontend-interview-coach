import json
import re
from datetime import UTC, datetime
from pathlib import Path

from coach.constant import CHUNKER_VERSION, DOCS_SCOPE

# TODO for now, I will just read the markdown files from data/react-docs/learn only. Will extent to other directories later.
docs_dir = Path(f"data/{DOCS_SCOPE}")


FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


# Step 2.2: Split all the file content into chunks (v0: one chunk per file, holding the WHOLE page)
def split_markdown_into_chunks_str(content):
    # 1: Extract the title from the frontmatter, without the quotes around it
    title_match = re.search(r"^title:\s*(.+?)\s*$", content, re.MULTILINE)
    title = title_match.group(1).strip().strip("'\"") if title_match else None

    # 2. The chunk text is the whole page minus the frontmatter.
    #    v0 keeps MDX tags and code blocks; deciding what to clean is a later step.
    text = FRONTMATTER.sub("", content, count=1).strip()

    return {"heading": title, "text": text}


# Step 2: Turn the docs into chunks
def ingest_main():
    # Step 2.1: Read all the markdown files
    list_of_docs = []
    for md_file in docs_dir.glob("**/*.md"):
        docs_details = {}
        content = md_file.read_text(encoding="utf-8")
        # Call the function to split the content into chunks
        chunk = split_markdown_into_chunks_str(content)

        # Step 2.3: Store all the content in the list (.json file)
        docs_details = {
            "file_path": str(md_file),
            "heading": chunk["heading"],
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
    print("\n" + "=" * 100)
    print("🚀 Running the Ingestion Script")
    print("=" * 100)
    ingest_main()
