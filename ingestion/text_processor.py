from pathlib import Path


def load_text_file(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return p.read_text(encoding="latin-1")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def process_text_file(path: str) -> list[dict]:
    text = load_text_file(path)
    chunks = chunk_text(text)
    return [
        {"path": path, "modality": "text", "chunk_index": i, "content": chunk}
        for i, chunk in enumerate(chunks)
    ]
