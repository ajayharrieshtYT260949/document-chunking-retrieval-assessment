
import copy
import hashlib
import json
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from qdrant_client import QdrantClient, models


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = (
    BASE_DIR.parent
    / "task-3-metadata-extraction"
    / "output"
    / "chunks.jsonl"
)

QDRANT_PATH = BASE_DIR / "qdrant_storage"
COLLECTION_NAME = "policy_chunks"

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text:latest"

VECTOR_SIZE = 768

# A fixed namespace ensures the same input always produces
# the same UUID5 identifier.
ID_NAMESPACE = uuid.UUID(
    "12345678-1234-5678-1234-567812345678"
)


# ---------------------------------------------------------
# Load source chunks
# ---------------------------------------------------------

def load_chunks():
    records = []

    with SOURCE_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


# ---------------------------------------------------------
# Generate stable IDs and content hashes
# ---------------------------------------------------------

def generate_stable_id(metadata):
    identity = (
        f"{metadata['source']}:"
        f"{metadata['page_number']}:"
        f"{metadata['chunk_index']}"
    )

    return str(uuid.uuid5(ID_NAMESPACE, identity))


def generate_content_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------
# Generate embeddings using local Ollama
# ---------------------------------------------------------

def generate_embeddings(texts):
    if not texts:
        return []

    request_body = {
        "model": EMBEDDING_MODEL,
        "input": texts
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        raise RuntimeError(
            "Could not generate embeddings. "
            "Check whether Ollama is running and the model is available."
        ) from error

    embeddings = result["embeddings"]

    if len(embeddings) != len(texts):
        raise ValueError("Embedding count does not match input count.")

    for embedding in embeddings:
        if len(embedding) != VECTOR_SIZE:
            raise ValueError(
                f"Expected {VECTOR_SIZE} dimensions, "
                f"received {len(embedding)}."
            )

    return embeddings


# ---------------------------------------------------------
# Read existing points from Qdrant
# ---------------------------------------------------------

def get_existing_points(client):
    existing = {}

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1000,
        with_payload=True,
        with_vectors=False
    )

    for point in points:
        existing[str(point.id)] = point.payload

    return existing


# ---------------------------------------------------------
# Insert new chunks or update changed chunks only
# ---------------------------------------------------------

def index_changed_chunks(client, records, run_name):
    existing = get_existing_points(client)

    pending = []

    for record in records:
        text = record["text"]
        metadata = record["metadata"]

        point_id = generate_stable_id(metadata)
        content_hash = generate_content_hash(text)

        stored_payload = existing.get(point_id)

        # New chunk: insert it.
        # Existing chunk with changed content: update it.
        # Existing chunk with identical content: skip it.
        if (
            stored_payload is None
            or stored_payload.get("content_hash") != content_hash
        ):
            pending.append({
                "id": point_id,
                "text": text,
                "metadata": metadata,
                "content_hash": content_hash
            })

    print(f"\n--- {run_name} ---")
    print(f"Source chunks: {len(records)}")
    print(f"Existing Qdrant points: {len(existing)}")
    print(f"Chunks to insert/update: {len(pending)}")
    print(f"Unchanged chunks skipped: {len(records) - len(pending)}")

    if pending:
        embeddings = generate_embeddings(
            [item["text"] for item in pending]
        )

        points = []

        for item, embedding in zip(pending, embeddings):
            payload = {
                "text": item["text"],
                "content_hash": item["content_hash"],
                **item["metadata"]
            }

            points.append(
                models.PointStruct(
                    id=item["id"],
                    vector=embedding,
                    payload=payload
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

    total = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    print(f"Total Qdrant points after indexing: {total}")

    return pending


# ---------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------

def main():
    print("=" * 60)
    print("TASK 4 - STABLE IDS AND UPSERTS")
    print("=" * 60)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source JSONL file not found: {SOURCE_FILE}"
        )

    original_records = load_chunks()

    if not original_records:
        raise ValueError("No source chunks were found.")

    print(f"\nLoaded source chunks: {len(original_records)}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Vector dimensions: {VECTOR_SIZE}")

    # Start each demonstration with a clean local collection.
    # The three indexing runs below then demonstrate how
    # stable IDs behave across repeated indexing operations.
    client = QdrantClient(path=str(QDRANT_PATH))

    try:
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        # RUN 1: Initial indexing
        first_run = index_changed_chunks(
            client,
            original_records,
            "RUN 1 - INITIAL INDEXING"
        )

        original_first_id = generate_stable_id(
            original_records[0]["metadata"]
        )

        original_first_hash = generate_content_hash(
            original_records[0]["text"]
        )

        # RUN 2: Reindex identical source data
        second_run = index_changed_chunks(
            client,
            original_records,
            "RUN 2 - UNCHANGED REINDEXING"
        )

        # RUN 3: Simulate one changed chunk.
        # This modification is in memory only. The original
        # Task 3 JSONL file is not modified.
        modified_records = copy.deepcopy(original_records)

        modified_records[0]["text"] += (
            "\n\nUpdated clarification for the stable-ID "
            "and upsert demonstration."
        )

        modified_first_id = generate_stable_id(
            modified_records[0]["metadata"]
        )

        modified_first_hash = generate_content_hash(
            modified_records[0]["text"]
        )

        third_run = index_changed_chunks(
            client,
            modified_records,
            "RUN 3 - ONE CHUNK MODIFIED"
        )

        # Verify stable identity and changed content.
        print("\n--- STABLE ID VERIFICATION ---")
        print(f"Original ID: {original_first_id}")
        print(f"Modified ID: {modified_first_id}")
        print(f"Same ID: {original_first_id == modified_first_id}")
        print(
            "Content hash changed: "
            f"{original_first_hash != modified_first_hash}"
        )

        # Verify expected results.
        final_count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        assert len(first_run) == len(original_records)
        assert len(second_run) == 0
        assert len(third_run) == 1
        assert original_first_id == modified_first_id
        assert original_first_hash != modified_first_hash
        assert final_count == len(original_records)

        print("\n--- ASSESSMENT CHECKS ---")
        print("Initial indexing: PASS")
        print("Unchanged reindexing: PASS")
        print("Single-chunk update: PASS")
        print("Stable ID verification: PASS")
        print(f"Final point count: {final_count}")

        # Delete all points belonging to this source document.
        print("\n--- SOURCE DOCUMENT DELETION ---")

        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(
                                value="policy.pdf"
                            )
                        )
                    ]
                )
            ),
            wait=True
        )

        remaining = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        print(f"Remaining points: {remaining}")
        assert remaining == 0

        print("\nAll Task 4 demonstrations completed successfully!")

    finally:
        client.close()


if __name__ == "__main__":
    main()
