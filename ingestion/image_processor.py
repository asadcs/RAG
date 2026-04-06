from pathlib import Path

MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
SIZE_WARN_BYTES = 20 * 1024 * 1024  # 20 MB


def process_image_file(path: str) -> dict:
    p = Path(path)
    mime_type = MIME_MAP.get(p.suffix.lower(), "image/jpeg")
    size = p.stat().st_size
    if size > SIZE_WARN_BYTES:
        print(f"  [warn] Large image ({size / 1024 / 1024:.1f} MB): {p.name}")
    data = p.read_bytes()
    return {
        "path": path,
        "modality": "image",
        "chunk_index": 0,
        "content": "",
        "bytes": data,
        "mime_type": mime_type,
    }
