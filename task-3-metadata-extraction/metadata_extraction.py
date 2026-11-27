
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import tiktoken


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PDF_PATH = Path("data/policy.pdf")
OUTPUT_PATH = Path(
    "task-3-metadata-extraction/output/chunks.jsonl"
)

CHUNK_SIZE = 256
CHUNK_OVERLAP = 26

ENCODING_NAME = "cl100k_base"
encoding = tiktoken.get_encoding(ENCODING_NAME)


# --------------------------------------------------
# 1. EXTRACT PDF CREATION DATE
# --------------------------------------------------

def extract_creation_date(metadata: dict) -> str | None:
    """
    Extract the PDF creation date.

    PDF date format commonly looks like:
    D:20260101120000
    """

    raw_date = metadata.get("creationDate")

    if not raw_date:
        return None

    match = re.search(r"D:(\d{4})(\d{2})?(\d{2})?", raw_date)

    if not match:
        return None

    year, month, day = match.groups()

    if not month or not day:
        return year

    return f"{year}-{month}-{day}"


# --------------------------------------------------
# 2. DETECT MAIN SECTION HEADING
# --------------------------------------------------

def detect_section_heading(page) -> str:
    """
    Detect the numbered main heading using PDF font
    information.

    Example:
    3. Leave and Time-Off Policy
    """

    candidates = []

    page_dict = page.get_text("dict")

    for block in page_dict["blocks"]:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            for span in line["spans"]:

                text = span["text"].strip()
                font_size = span["size"]

                if not text:
                    continue

                if font_size >= 14 and re.match(
                    r"^\d{1,2}\.\s+\S+", text
                ):
                    candidates.append(
                        (font_size, text)
                    )

    if candidates:
        candidates.sort(
            key=lambda item: item[0],
            reverse=True
        )
        return candidates[0][1]

    return "Unknown Section"


# --------------------------------------------------
# 3. FIXED-SIZE TOKEN CHUNKING
# --------------------------------------------------

def fixed_chunks(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:

    if size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    tokens = encoding.encode(text)

    if not tokens:
        return []

    chunks = []
    step = size - overlap

    for start in range(0, len(tokens), step):
        token_slice = tokens[start:start + size]
        chunks.append(encoding.decode(token_slice))

    return chunks


# --------------------------------------------------
# 4. BUILD CHUNK METADATA
# --------------------------------------------------

def build_chunk_records(pdf_path: Path) -> list[dict]:
    """
    Extract page text, split it into chunks, and attach
    metadata to every chunk.
    """

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    records = []
    ingested_at = datetime.now(
        timezone.utc
    ).isoformat()

    with pymupdf.open(pdf_path) as document:

        document_metadata = document.metadata or {}

        created_date = extract_creation_date(
            document_metadata
        )

        for page_number, page in enumerate(
            document,
            start=1
        ):

            page_text = page.get_text("text").strip()

            if not page_text:
                continue

            section_heading = detect_section_heading(page)

            page_chunks = fixed_chunks(page_text)

            for chunk_index, chunk_text in enumerate(
                page_chunks
            ):

                metadata = {
                    "source": pdf_path.name,
                    "page_number": page_number,
                    "section_heading": section_heading,
                    "created_date": created_date,
                    "chunk_index": chunk_index,
                    "word_count": len(chunk_text.split()),
                    "doc_type": pdf_path.suffix.lstrip(".").upper(),
                    "ingested_at": ingested_at
                }

                records.append({
                    "text": chunk_text,
                    "metadata": metadata
                })

    return records


# --------------------------------------------------
# 5. SAVE CHUNKS AS JSONL
# --------------------------------------------------

def save_jsonl(records: list[dict], output_path: Path) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


# --------------------------------------------------
# 6. GENERATE HUMAN-READABLE CITATION
# --------------------------------------------------

def describe_chunk(chunk: dict) -> str:
    """
    Generate a citation describing the chunk's origin.
    """

    metadata = chunk["metadata"]

    return (
        f"{metadata['source']}, "
        f"page {metadata['page_number']}, "
        f"{metadata['section_heading']}"
    )


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

def main() -> None:

    print("=" * 65)
    print("TASK 3: METADATA EXTRACTION")
    print("=" * 65)

    records = build_chunk_records(PDF_PATH)

    save_jsonl(records, OUTPUT_PATH)

    print("\nPDF:", PDF_PATH)
    print("Document type: PDF")
    print("Chunk size:", CHUNK_SIZE)
    print("Chunk overlap:", CHUNK_OVERLAP)
    print("Total chunks:", len(records))

    if records:

        print("\n--- THREE SAMPLE CHUNKS ---")

        for index, record in enumerate(records[:3], start=1):

            print(f"\nSAMPLE {index}")
            print("Text:", record["text"][:250])
            print("Metadata:")

            print(
                json.dumps(
                    record["metadata"],
                    indent=4,
                    ensure_ascii=False
                )
            )

            print(
                "Citation:",
                describe_chunk(record)
            )

    print("\nJSONL saved to:", OUTPUT_PATH)

    print("\n" + "=" * 65)
    print("TASK 3 EXECUTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
