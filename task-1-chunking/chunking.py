
import re
from pathlib import Path

import pymupdf
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PDF_PATH = Path("data/policy.pdf")
ENCODING_NAME = "cl100k_base"

encoding = tiktoken.get_encoding(ENCODING_NAME)


# --------------------------------------------------
# 1. EXTRACT TEXT FROM PDF
# --------------------------------------------------

def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from every page of a PDF."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    page_texts = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()

            if page_text:
                page_texts.append(page_text)

    return "\n\n".join(page_texts)


# --------------------------------------------------
# 2. FIXED-SIZE TOKEN CHUNKING
# --------------------------------------------------

def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text into fixed-size token chunks.

    size: Maximum tokens per chunk.
    overlap: Number of tokens repeated between chunks.
    """

    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be >= 0 and smaller than size.")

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
# 3. SENTENCE-BASED CHUNKING
# --------------------------------------------------

def sentence_chunks(text: str, max_tokens: int) -> list[str]:
    """
    Group complete sentences without exceeding max_tokens.

    An individual sentence longer than max_tokens is kept
    intact rather than being split.
    """

    if max_tokens <= 0:
        raise ValueError("Maximum tokens must be greater than zero.")

    normalized_text = re.sub(r"\s+", " ", text).strip()

    if not normalized_text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", normalized_text)

    chunks = []
    current_sentences = []
    current_token_count = 0

    for sentence in sentences:
        sentence_token_count = len(encoding.encode(sentence))

        if current_sentences and (
            current_token_count + sentence_token_count > max_tokens
        ):
            chunks.append(" ".join(current_sentences))
            current_sentences = []
            current_token_count = 0

        current_sentences.append(sentence)
        current_token_count += sentence_token_count

        # Keep an oversized sentence intact.
        if current_token_count >= max_tokens:
            chunks.append(" ".join(current_sentences))
            current_sentences = []
            current_token_count = 0

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


# --------------------------------------------------
# 4. RECURSIVE CHARACTER SPLITTING
# --------------------------------------------------

def recursive_chunks(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> list[str]:
    """
    Recursively split text using token-aware chunk sizing.
    """

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING_NAME,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    return splitter.split_text(text)


# --------------------------------------------------
# 5. DEMONSTRATE SENTENCE SPLITTING
# --------------------------------------------------

def demonstrate_sentence_split(text: str, chunk_size: int = 256) -> None:
    """Display text around a fixed-token chunk boundary."""

    tokens = encoding.encode(text)

    if len(tokens) <= chunk_size:
        print("\nDocument is too short to demonstrate this boundary.")
        return

    left_text = encoding.decode(tokens[:chunk_size])
    right_text = encoding.decode(tokens[chunk_size:chunk_size + 40])

    print("\n--- Fixed-size boundary demonstration ---")
    print("Text immediately before the boundary:")
    print(repr(left_text[-180:]))

    print("\nText immediately after the boundary:")
    print(repr(right_text[:180]))


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main() -> None:

    print("=" * 60)
    print("TASK 1: CHUNKING IMPLEMENTATIONS")
    print("=" * 60)

    text = extract_pdf_text(PDF_PATH)

    print("\nPDF extraction successful.")
    print("Total characters:", len(text))
    print("Total tokens:", len(encoding.encode(text)))

    # Fixed-size chunking
    fixed_256 = fixed_chunks(text, size=256, overlap=32)
    fixed_512 = fixed_chunks(text, size=512, overlap=50)

    print("\n--- Fixed-size chunking ---")
    print("Chunk size 256, overlap 32:", len(fixed_256))
    print("Chunk size 512, overlap 50:", len(fixed_512))

    # Sentence-based chunking
    sentence_result = sentence_chunks(text, max_tokens=512)

    print("\n--- Sentence-based chunking ---")
    print("Maximum token target: 512")
    print("Total chunks:", len(sentence_result))

    # Recursive splitting
    recursive_result = recursive_chunks(
        text,
        chunk_size=512,
        chunk_overlap=50
    )

    print("\n--- Recursive character splitting ---")
    print("Chunk size: 512")
    print("Overlap: 50")
    print("Total chunks:", len(recursive_result))

    # Demonstration
    demonstrate_sentence_split(text, chunk_size=256)

    print("\n" + "=" * 60)
    print("TASK 1 EXECUTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
