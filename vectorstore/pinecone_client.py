import hashlib
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from config import Settings


def get_or_create_index(pc: Pinecone, settings: Settings):
    """Return the Pinecone index, creating it if it doesn't exist."""
    name = settings.pinecone_index_name
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        print(f"  Creating Pinecone index '{name}'...")
        pc.create_index(
            name=name,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
    return pc.Index(name)


def _make_id(path: str, chunk_index: int) -> str:
    h = hashlib.md5(path.encode()).hexdigest()[:12]
    return f"{h}_{chunk_index}"


def upsert_records(index, records: list[dict], embeddings: list[list[float]]) -> int:
    """Batch-upsert records with embeddings into Pinecone. Returns total upserted."""
    vectors = []
    for record, embedding in zip(records, embeddings):
        vec_id = _make_id(record["path"], record["chunk_index"])
        metadata = {
            "source": record["path"],
            "file_name": Path(record["path"]).name,
            "modality": record["modality"],
            "chunk_index": record["chunk_index"],
            "content": record.get("content", ""),
        }
        vectors.append({"id": vec_id, "values": embedding, "metadata": metadata})

    batch_size = 100
    total = 0
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        index.upsert(vectors=batch)
        total += len(batch)

    return total


def query_index(index, query_vector: list[float], top_k: int) -> list[dict]:
    """Query the index and return top-k matches with metadata."""
    result = index.query(vector=query_vector, top_k=top_k, include_metadata=True)
    return [
        {"id": m.id, "score": m.score, "metadata": m.metadata}
        for m in result.matches
    ]
