from __future__ import annotations

from pathlib import Path


TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030")
DEFAULT_MAX_FILE_BYTES = 512 * 1024
BINARY_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".zip",
    ".gz",
    ".tar",
    ".7z",
    ".mp3",
    ".mp4",
    ".mov",
    ".avi",
    ".exe",
    ".dll",
    ".so",
    ".bin",
    ".class",
    ".jar",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".pyc",
    ".pyd",
    ".db",
    ".sqlite",
    ".onnx",
}


def looks_like_binary(data: bytes) -> bool:
    if not data:
        return False
    if b"\x00" in data:
        return True

    sample = data[:2048]
    control_bytes = sum(byte < 9 or (13 < byte < 32) for byte in sample)
    return control_bytes / max(1, len(sample)) > 0.3


def read_text_file(path: Path, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> tuple[str | None, str]:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return None, "binary_extension"

    try:
        size_bytes = path.stat().st_size
    except OSError:
        return None, "stat_error"

    if size_bytes > max_file_bytes:
        return None, "too_large"

    try:
        data = path.read_bytes()
    except OSError:
        return None, "read_error"

    if looks_like_binary(data):
        return None, "binary_content"

    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding), "ok"
        except UnicodeDecodeError:
            continue

    return None, "decode_error"
