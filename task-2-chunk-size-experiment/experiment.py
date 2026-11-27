
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
import requests
import tiktoken


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PDF_PATH = Path("data/policy.pdf")
QUESTIONS_PATH = Path("task-2-chunk-size-experiment/questions.json")
RESULTS_DIR = Path("task-2-chunk-size-experiment/results")

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text:latest"

CHUNK_SIZES = [128, 256, 512, 1024]
TOP_K = 3
ENCODING_NAME = "cl100k_base"

# Use approximately 10% overlap for every chunk size.
encoding = tiktoken.get_encoding(ENCODING_NAME)


# --------------------------------------------------
# 1. LOAD PDF PAGES
# --------------------------------------------------

def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Extract text from each PDF page separately."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


# --------------------------------------------------
# 2. CREATE PAGE-AWARE CHUNKS
# --------------------------------------------------

def create_page_chunks(
    pages: list[dict],
    chunk_size: int
) -> list[dict]:
    """Create token chunks without crossing PDF page boundaries."""

    overlap = round(chunk_size * 0.10)
    step = chunk_size - overlap

    all_chunks = []

    for page in pages:
        tokens = encoding.encode(page["text"])

        for start in range(0, len(tokens), step):
            token_slice = tokens[start:start + chunk_size]

            if not token_slice:
                continue

            chunk_text = encoding.decode(token_slice)

            all_chunks.append({
                "page": page["page"],
                "chunk_index": len(all_chunks),
                "text": chunk_text,
                "token_count": len(token_slice)
            })

    return all_chunks


# --------------------------------------------------
# 3. GENERATE OLLAMA EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings using Ollama's local /api/embed endpoint.

    Batch requests to avoid sending too much text at once.
    """

    if not texts:
        raise ValueError("Cannot generate embeddings for empty input.")

    all_embeddings = []
    batch_size = 32

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": EMBEDDING_MODEL,
                "input": batch
            },
            timeout=180
        )

        response.raise_for_status()

        data = response.json()
        embeddings = data["embeddings"]

        if len(embeddings) != len(batch):
            raise RuntimeError("Ollama returned an unexpected embedding count.")

        all_embeddings.extend(embeddings)

    vectors = np.asarray(all_embeddings, dtype=np.float32)

    if vectors.ndim != 2:
        raise RuntimeError("Unexpected embedding dimensions.")

    return vectors


# --------------------------------------------------
# 4. COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(
    query_vectors: np.ndarray,
    document_vectors: np.ndarray
) -> np.ndarray:
    """Calculate cosine similarity between queries and chunks."""

    query_norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
    document_norms = np.linalg.norm(
        document_vectors, axis=1, keepdims=True
    )

    query_norms = np.maximum(query_norms, 1e-12)
    document_norms = np.maximum(document_norms, 1e-12)

    normalized_queries = query_vectors / query_norms
    normalized_documents = document_vectors / document_norms

    return normalized_queries @ normalized_documents.T


# --------------------------------------------------
# 5. RUN RETRIEVAL EXPERIMENT
# --------------------------------------------------

def evaluate_chunk_size(
    chunk_size: int,
    pages: list[dict],
    questions: list[dict],
    query_vectors: np.ndarray
) -> tuple[dict, list[dict]]:
    """Evaluate retrieval accuracy for one chunk size."""

    print(f"\nTesting chunk size: {chunk_size}")

    chunks = create_page_chunks(pages, chunk_size)

    print("Generated chunks:", len(chunks))

    document_texts = [chunk["text"] for chunk in chunks]
    document_vectors = generate_embeddings(document_texts)

    if document_vectors.shape[1] != query_vectors.shape[1]:
        raise RuntimeError("Query and document embedding dimensions differ.")

    similarity_matrix = cosine_similarity(
        query_vectors,
        document_vectors
    )

    successful_questions = 0
    details = []

    for question_index, question in enumerate(questions):

        scores = similarity_matrix[question_index]

        top_indices = np.argsort(scores)[::-1][:TOP_K]

        retrieved_chunks = [
            chunks[index] for index in top_indices
        ]

        retrieved_pages = [
            chunk["page"] for chunk in retrieved_chunks
        ]

        correct_page = question["correct_page"]
        hit = correct_page in retrieved_pages

        if hit:
            successful_questions += 1

        details.append({
            "chunk_size": chunk_size,
            "question_id": question["id"],
            "question": question["question"],
            "correct_page": correct_page,
            "retrieved_pages": retrieved_pages,
            "top_scores": [
                round(float(scores[index]), 4)
                for index in top_indices
            ],
            "hit": hit
        })

        print(
            f"Question {question['id']:02d} | "
            f"Expected page: {correct_page:02d} | "
            f"Retrieved: {retrieved_pages} | "
            f"Hit: {hit}"
        )

    total_questions = len(questions)

    hit_rate = (
        successful_questions / total_questions
    ) * 100

    overlap = round(chunk_size * 0.10)

    summary = {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": len(chunks),
        "successful_questions": successful_questions,
        "total_questions": total_questions,
        "hit_rate": round(hit_rate, 2)
    }

    print(
        f"Hit rate for {chunk_size} tokens: "
        f"{hit_rate:.2f}%"
    )

    return summary, details


# --------------------------------------------------
# 6. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

def save_results(
    summaries: list[dict],
    all_details: list[dict]
) -> None:
    """Save summary and question-level results as CSV."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = RESULTS_DIR / "chunk_size_results.csv"
    details_path = RESULTS_DIR / "retrieval_details.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summaries[0].keys()
        )
        writer.writeheader()
        writer.writerows(summaries)

    with details_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_details[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_details)

    print("\nSaved summary:", summary_path)
    print("Saved retrieval details:", details_path)


# --------------------------------------------------
# 7. GENERATE HIT RATE GRAPH
# --------------------------------------------------

def create_hit_rate_plot(summaries: list[dict]) -> None:
    """Plot hit rate against chunk size."""

    chunk_sizes = [
        item["chunk_size"] for item in summaries
    ]

    hit_rates = [
        item["hit_rate"] for item in summaries
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        chunk_sizes,
        hit_rates,
        marker="o",
        linewidth=2
    )

    plt.xticks(chunk_sizes)
    plt.ylim(0, 105)

    plt.xlabel("Chunk Size (Tokens)")
    plt.ylabel("Hit Rate (%)")
    plt.title("Retrieval Hit Rate vs Chunk Size")

    plt.grid(True, alpha=0.3)

    for size, rate in zip(chunk_sizes, hit_rates):
        plt.annotate(
            f"{rate:.1f}%",
            (size, rate),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center"
        )

    plt.tight_layout()

    plot_path = RESULTS_DIR / "hit_rate_comparison.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print("Saved graph:", plot_path)


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main() -> None:

    print("=" * 65)
    print("TASK 2: CHOOSING CHUNK SIZE BY EXPERIMENT")
    print("=" * 65)

    pages = extract_pdf_pages(PDF_PATH)

    questions = json.loads(
        QUESTIONS_PATH.read_text(encoding="utf-8")
    )

    if len(questions) != 10:
        raise ValueError(
            f"Expected 10 questions, received {len(questions)}."
        )

    if len(pages) != 10:
        raise ValueError(
            f"Expected 10 PDF pages, received {len(pages)}."
        )

    print("\nPDF pages:", len(pages))
    print("Evaluation questions:", len(questions))
    print("Embedding model:", EMBEDDING_MODEL)

    # Generate query embeddings once and reuse them.
    query_texts = [
        question["question"] for question in questions
    ]

    print("\nGenerating question embeddings...")

    query_vectors = generate_embeddings(query_texts)

    print("Query embedding shape:", query_vectors.shape)

    summaries = []
    all_details = []

    for chunk_size in CHUNK_SIZES:

        summary, details = evaluate_chunk_size(
            chunk_size,
            pages,
            questions,
            query_vectors
        )

        summaries.append(summary)
        all_details.extend(details)

    # Save CSV files and graph.
    save_results(summaries, all_details)
    create_hit_rate_plot(summaries)

    # Final comparison.
    print("\n" + "=" * 65)
    print("FINAL CHUNK SIZE COMPARISON")
    print("=" * 65)

    print(
        f"{'Chunk Size':<15}"
        f"{'Chunks':<12}"
        f"{'Successful':<15}"
        f"{'Hit Rate':<12}"
    )

    for result in summaries:
        print(
            f"{result['chunk_size']:<15}"
            f"{result['total_chunks']:<12}"
            f"{result['successful_questions']}/"
            f"{result['total_questions']:<13}"
            f"{result['hit_rate']:.2f}%"
        )

    best_result = max(
        summaries,
        key=lambda item: item["hit_rate"]
    )

    print("\nBest observed hit rate:")
    print(
        f"{best_result['chunk_size']} tokens "
        f"({best_result['hit_rate']:.2f}%)"
    )

    print("\nTASK 2 EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
