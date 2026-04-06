from pathlib import Path

MIME_MAP = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
}
SIZE_LIMIT_BYTES = 150 * 1024 * 1024  # 150 MB proxy for ~120s limit


def process_video_file(path: str) -> dict | None:
    p = Path(path)
    mime_type = MIME_MAP.get(p.suffix.lower(), "video/mp4")
    size = p.stat().st_size
    if size > SIZE_LIMIT_BYTES:
        print(f"  [skip] Video too large ({size / 1024 / 1024:.1f} MB, limit ~150 MB / 120s): {p.name}")
        return None
    data = p.read_bytes()
    return {
        "path": path,
        "modality": "video",
        "chunk_index": 0,
        "content": "",
        "bytes": data,
        "mime_type": mime_type,
    }
