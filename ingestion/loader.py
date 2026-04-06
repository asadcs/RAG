from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".pdf"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}


def discover_files(input_path: str) -> list[dict]:
    """Walk input_path and return classified file records."""
    path = Path(input_path)
    files = []

    if path.is_file():
        candidates = [path]
    else:
        candidates = [p for p in path.rglob("*") if p.is_file()]

    for p in candidates:
        suffix = p.suffix.lower()
        if suffix in TEXT_EXTENSIONS:
            modality = "text"
        elif suffix in IMAGE_EXTENSIONS:
            modality = "image"
        elif suffix in VIDEO_EXTENSIONS:
            modality = "video"
        else:
            print(f"  [skip] Unsupported file type: {p}")
            continue
        files.append({"path": str(p), "modality": modality})

    return files
