# Document Chunking and Retrieval Assessment

A hands-on implementation of document processing and retrieval techniques using Python, local embedding models, and vector databases.

This project explores four important stages of a document retrieval pipeline:

1. Document chunking strategies
2. Chunk-size experimentation and retrieval evaluation
3. Metadata extraction and citation generation
4. Stable identifiers and incremental vector indexing

The project uses a fictional employee HR policy handbook as its sample document. All processing and embedding experiments are performed locally, without requiring paid cloud APIs.

---

## Project Overview

The objective of this assessment is to understand how documents can be transformed into smaller, searchable units and prepared for efficient retrieval in a vector database.

The project covers text extraction, chunking, embedding generation, similarity-based retrieval, metadata enrichment, stable ID generation, and incremental upserts.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyMuPDF | PDF text extraction |
| tiktoken | Token counting |
| LangChain Text Splitters | Recursive chunking |
| NumPy | Vector and similarity operations |
| Matplotlib | Experiment visualization |
| Ollama | Local embedding generation |
| nomic-embed-text | Text embedding model |
| Qdrant | Vector storage and upserts |
| JSONL / CSV | Data storage and experiment results |

## Project Structure

```text
document-chunking-retrieval-assessment/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── policy.pdf
│
├── task-1-chunking/
│   └── chunking.py
│
├── task-2-chunk-size-experiment/
│   ├── experiment.py
│   ├── questions.json
│   ├── EXPERIMENTAL_FINDINGS.md
│   └── results/
│       ├── chunk_size_results.csv
│       ├── retrieval_details.csv
│       └── hit_rate_comparison.png
│
├── task-3-metadata-extraction/
│   ├── metadata_extraction.py
│   └── output/
│       └── chunks.jsonl
│
└── task-4-stable-ids-upserts/
    ├── stable_ids_upserts.py
    └── screenshots/
        ├── image.png
        └── Screenshot 2026-11-27 115410.png
```

---

# Task 1 – Chunking Implementations

## Objective

Implement and compare different document chunking strategies to understand how extracted text can be divided into smaller units for retrieval.

## Implementations

The `chunking.py` script includes:

- PDF text extraction using PyMuPDF.
- Fixed-size token chunking.
- Sentence-based chunking.
- Recursive token-aware chunking using LangChain Text Splitters.
- Chunk overlap and boundary demonstrations.

## Experimental Results

The sample PDF contains 10 pages.

| Chunking Strategy | Configuration | Chunks Generated |
|---|---|---:|
| Fixed-size | 256 tokens, 32 overlap | 14 |
| Fixed-size | 512 tokens, 50 overlap | 7 |
| Sentence-based | Maximum 512 tokens | 6 |
| Recursive | 512 tokens, 50 overlap | 10 |

Extracted document statistics:

- Total extracted characters: 16,168
- Total tokens: 3,070

## Key Learning

Chunk size and overlap influence how information is divided. Fixed-size chunking is straightforward, sentence-based chunking preserves sentence boundaries, and recursive chunking attempts to retain meaningful text structure while respecting token limits.

---

# Task 2 – Chunk Size Experiment

## Objective

Evaluate different chunk sizes and measure their effect on retrieval performance using a set of questions with known answer pages.

## Experiment Configuration

- Embedding model: `nomic-embed-text:latest`
- Embedding generation: Local Ollama
- Similarity metric: Cosine similarity
- Evaluation questions: 10
- Retrieval evaluation: Top-3 hit rate
- Chunk sizes: 128, 256, 512, and 1024 tokens
- Overlap: Approximately 10%

## Experimental Results

| Chunk Size | Number of Chunks | Correct Retrievals | Top-3 Hit Rate |
|---|---:|---:|---:|
| 128 tokens | 32 | 10/10 | 100% |
| 256 tokens | 20 | 10/10 | 100% |
| 512 tokens | 10 | 10/10 | 100% |
| 1024 tokens | 10 | 10/10 | 100% |

### Retrieval Performance Comparison

![Chunk Size Hit Rate Comparison](task-2-chunk-size-experiment/results/hit_rate_comparison.png)

## Findings

All four configurations achieved a 100% Top-3 hit rate on the evaluation dataset.

The 128-token configuration generated the highest number of chunks. The 256-token configuration generated fewer chunks while retaining the same observed retrieval accuracy.

Therefore, 256 tokens was selected as the practical default for this particular dataset because it provides a reasonable balance between retrieval granularity and retained context.

## Key Learning

A smaller chunk is not automatically better, and a larger chunk does not necessarily improve retrieval.

The best chunk size depends on the document, the structure of its content, and the retrieval requirements.

**Limitation:** The experiment uses a small 10-page document and 10 evaluation questions. Its results should not be generalized to larger or more complex documents without further testing.

Additional experiment outputs:

- `chunk_size_results.csv`
- `retrieval_details.csv`
- `EXPERIMENTAL_FINDINGS.md`

---

# Task 3 – Metadata Extraction

## Objective

Extract structured metadata from document chunks to improve traceability, filtering, and retrieval context.

## Implementation

The `metadata_extraction.py` script:

1. Extracts text page by page using PyMuPDF.
2. Identifies section headings using font size and heading patterns.
3. Splits the extracted text into chunks of approximately 256 tokens.
4. Uses an overlap of approximately 10%.
5. Attaches metadata to every chunk.
6. Exports the results as JSON Lines.

## Metadata Fields

| Field | Description |
|---|---|
| `source` | Source document name |
| `page_number` | Original PDF page number |
| `section_heading` | Associated section heading |
| `created_date` | Original document creation date, if available |
| `chunk_index` | Chunk position |
| `word_count` | Number of words in the chunk |
| `doc_type` | Document type |
| `ingested_at` | UTC ingestion timestamp |

## Output

Generated file:

`task-3-metadata-extraction/output/chunks.jsonl`

Verified results:

- Total chunks: 20
- Unique document pages: 10
- Metadata fields: 8
- Output format: JSONL
- All 10 section headings were identified.

The original PDF did not provide a creation date in its metadata, so `created_date` is stored as `null`.

## Citation Generation

The implementation includes a `describe_chunk(chunk)` function that generates readable document references.

Example:

`policy.pdf, page 3, 3. Leave and Time-Off Policy`

## Key Learning

Metadata makes retrieved chunks more useful by preserving their document origin and structural context.

It also enables filtering and source citations in downstream retrieval applications.

---

# Task 4 – Stable IDs and Upserts

## Objective

Implement deterministic chunk identifiers and incremental indexing to prevent duplicate records and update only modified content.

## Implementation

The `stable_ids_upserts.py` script integrates:

- UUID5 for deterministic point IDs.
- SHA-256 for content change detection.
- Local Ollama embeddings.
- Local Qdrant vector storage.
- Conditional upserts.
- Metadata-based document deletion.

## Stable ID Generation

Each chunk receives an identifier based on:

- Source document
- Page number
- Chunk index

The same chunk identity produces the same UUID5 identifier across indexing runs.

## Content Change Detection

SHA-256 generates a hash from the chunk text.

The generated hash is compared with the stored hash:

- Same hash: Skip the chunk.
- Different hash: Re-embed and update the existing point.
- New identifier: Insert a new point.

## Experimental Results

| Execution | Operation | Inserted / Updated | Total Points |
|---|---|---:|---:|
| Run 1 | Initial indexing | 20 | 20 |
| Run 2 | Unchanged reindexing | 0 | 20 |
| Run 3 | One chunk modified | 1 | 20 |
| Final | Delete source document | — | 0 |

## Verification

The implementation successfully demonstrated:

- All 20 chunks indexed during initial execution.
- All 20 unchanged chunks skipped during reindexing.
- Exactly one modified chunk updated.
- Identical stable IDs before and after modification.
- Changed content hash for the modified chunk.
- No duplicate points created.
- All document points successfully deleted.

## Screenshots

The execution evidence is available in:

`task-4-stable-ids-upserts/screenshots/`

## Key Learning

Stable identifiers and content hashes are important for efficient incremental indexing.

They allow a retrieval system to distinguish between a new chunk, an unchanged chunk, and modified content without unnecessarily re-embedding every document chunk.

**Implementation note:** The modified chunk is simulated in memory for this assessment. The original Task 3 JSONL file remains unchanged. The demonstration collection is reset at the beginning of each script execution.

---

# Installation and Execution

## Prerequisites

- Python 3.14 or a compatible Python version
- Ollama
- Local embedding model: `nomic-embed-text`
- Windows, Linux, or macOS

## 1. Clone the Repository

```bash
git clone https://github.com/ajayharrieshtYT260949/document-chunking-retrieval-assessment.git
cd document-chunking-retrieval-assessment
```

## 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## 4. Download the Embedding Model

```powershell
ollama pull nomic-embed-text
```

Make sure Ollama is running locally.

## 5. Execute the Tasks

Run each task from the project root:

```powershell
python task-1-chunking\chunking.py

python task-2-chunk-size-experiment\experiment.py

python task-3-metadata-extraction\metadata_extraction.py

python task-4-stable-ids-upserts\stable_ids_upserts.py
```

Task 4 uses local persistent Qdrant storage under its task directory. Its demonstration collection is recreated at the beginning of each execution.

---

# Important Notes

- The sample HR policy handbook is fictional training material, not legal advice.
- Embeddings are generated locally using Ollama.
- Qdrant runs in local embedded-storage mode.
- No paid API keys, cloud vector databases, or Docker services are required.
- Generated experiment results and source files are included for reproducibility.
- Local environments, caches, and Qdrant storage are excluded from version control.

---

# Overall Learning Outcomes

Through this assessment, the project demonstrates practical understanding of:

1. PDF text extraction and document preprocessing.
2. Fixed-size, sentence-based, and recursive chunking.
3. Token counting and chunk overlap.
4. Embedding generation using local language models.
5. Cosine similarity and retrieval evaluation.
6. Chunk-size experimentation.
7. Metadata extraction and source citation.
8. Deterministic ID generation.
9. Content hashing and change detection.
10. Incremental vector database indexing and upserts.

## Conclusion

This assessment demonstrates a complete document preparation and indexing workflow, starting from raw PDF extraction and ending with efficient vector database management.

It provides a practical foundation for understanding document retrieval pipelines and the preprocessing techniques used in Retrieval-Augmented Generation (RAG) systems.

---

**Project:** Document Chunking and Retrieval Assessment  
**Language:** Python  
**Embedding Model:** Ollama – nomic-embed-text  
**Vector Database:** Qdrant (Local)
