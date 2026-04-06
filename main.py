import sys
import click
from pinecone import Pinecone
from tqdm import tqdm

from config import Settings
from ingestion.loader import discover_files
from ingestion.text_processor import process_text_file
from ingestion.image_processor import process_image_file
from ingestion.video_processor import process_video_file
from embeddings.embedder import embed_record
from vectorstore.pinecone_client import get_or_create_index, upsert_records
from retrieval.rag_pipeline import run_query


@click.group()
def cli():
    pass


@cli.command()
@click.argument("input_path")
def ingest(input_path):
    """Ingest files from INPUT_PATH (file or directory) into Pinecone."""
    settings = Settings()
    settings.validate()

    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = get_or_create_index(pc, settings)

    print(f"Discovering files in: {input_path}")
    file_infos = discover_files(input_path)
    if not file_infos:
        print("No supported files found.")
        sys.exit(0)
    print(f"Found {len(file_infos)} file(s).")

    all_records = []
    for info in file_infos:
        path, modality = info["path"], info["modality"]
        try:
            if modality == "text":
                all_records.extend(process_text_file(path))
            elif modality == "image":
                all_records.append(process_image_file(path))
            elif modality == "video":
                record = process_video_file(path)
                if record:
                    all_records.append(record)
        except Exception as e:
            print(f"  [error] Failed to process {path}: {e}")

    if not all_records:
        print("No records to embed.")
        sys.exit(0)

    print(f"Embedding {len(all_records)} record(s)...")
    embeddings = []
    failed = []
    for record in tqdm(all_records, unit="record"):
        try:
            vec = embed_record(settings.google_api_key, record, settings.embedding_dimension)
            embeddings.append(vec)
        except Exception as e:
            print(f"\n  [error] Embedding failed for {record['path']} chunk {record['chunk_index']}: {e}")
            failed.append(record)
            embeddings.append(None)

    # Filter out failed records
    pairs = [(r, e) for r, e in zip(all_records, embeddings) if e is not None]
    if not pairs:
        print("All embeddings failed. Check your GOOGLE_API_KEY.")
        sys.exit(1)

    valid_records, valid_embeddings = zip(*pairs)
    total = upsert_records(index, list(valid_records), list(valid_embeddings))
    print(f"\nIngested {total} record(s) from {len(file_infos)} file(s).")
    if failed:
        print(f"  ({len(failed)} record(s) failed and were skipped)")


@cli.command()
@click.argument("question")
def query(question):
    """Query the knowledge base with a natural language QUESTION."""
    settings = Settings()
    settings.validate()
    print(f"Querying: {question}\n")
    answer = run_query(question, settings)
    print(answer)


if __name__ == "__main__":
    cli()
