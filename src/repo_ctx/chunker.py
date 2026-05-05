from __future__ import annotations

import ast
from pathlib import Path

from repo_ctx.models import FileChunk
from repo_ctx.tokenizer import count_tokens


DEFAULT_CHUNK_LINES = 80
DEFAULT_CHUNK_OVERLAP = 12
MIN_OVERLAP_LINES = 0
PYTHON_STRUCTURE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def normalize_chunk_config(chunk_lines: int, overlap_lines: int) -> tuple[int, int]:
    normalized_chunk_lines = max(20, chunk_lines)
    normalized_overlap = max(MIN_OVERLAP_LINES, overlap_lines)
    normalized_overlap = min(normalized_overlap, normalized_chunk_lines - 1)
    return normalized_chunk_lines, normalized_overlap


def build_chunks(
    relative_path: Path,
    content: str,
    chunk_lines: int = DEFAULT_CHUNK_LINES,
    overlap_lines: int = DEFAULT_CHUNK_OVERLAP,
) -> list[FileChunk]:
    suffix = relative_path.suffix.lower()

    if suffix == ".py":
        python_chunks = _build_python_structure_chunks(
            relative_path,
            content,
            chunk_lines=chunk_lines,
            overlap_lines=overlap_lines,
        )
        if python_chunks:
            return python_chunks

    from repo_ctx.parsers import extract_structure_blocks, language_for_suffix

    lang = language_for_suffix(suffix)
    if lang is not None:
        blocks = extract_structure_blocks(content, language=lang)
        if blocks:
            return _build_generic_structure_chunks(
                relative_path, content, blocks, chunk_lines=chunk_lines, overlap_lines=overlap_lines,
            )

    return _build_window_chunks(relative_path, content, chunk_lines=chunk_lines, overlap_lines=overlap_lines)


def _build_window_chunks(
    relative_path: Path,
    content: str,
    chunk_lines: int,
    overlap_lines: int,
) -> list[FileChunk]:
    normalized_chunk_lines, normalized_overlap = normalize_chunk_config(chunk_lines, overlap_lines)
    lines = content.splitlines()

    if not lines:
        return []

    if len(lines) <= normalized_chunk_lines:
        return [
            _make_chunk(
                relative_path=relative_path,
                content=content,
                line_start=1,
                line_end=len(lines),
                chunk_kind="window",
            )
        ]

    chunks: list[FileChunk] = []
    step = normalized_chunk_lines - normalized_overlap
    start_index = 0

    while start_index < len(lines):
        end_index = min(len(lines), start_index + normalized_chunk_lines)
        chunk_lines_content = lines[start_index:end_index]
        chunk_text = "\n".join(chunk_lines_content)
        chunks.append(
            _make_chunk(
                relative_path=relative_path,
                content=chunk_text,
                line_start=start_index + 1,
                line_end=end_index,
                chunk_kind="window",
            )
        )

        if end_index >= len(lines):
            break

        start_index += step

    return chunks


def _build_generic_structure_chunks(
    relative_path: Path,
    content: str,
    blocks: list[tuple[int, int, str, str | None]],
    chunk_lines: int,
    overlap_lines: int,
) -> list[FileChunk]:
    normalized_chunk_lines, normalized_overlap = normalize_chunk_config(chunk_lines, overlap_lines)
    lines = content.splitlines()
    if not lines:
        return []

    chunks: list[FileChunk] = []
    for start, end, kind, symbol_name in blocks:
        if end - start <= normalized_chunk_lines:
            chunk_text = "\n".join(lines[start:end])
            chunks.append(
                _make_chunk(
                    relative_path=relative_path,
                    content=chunk_text,
                    line_start=start + 1,
                    line_end=end,
                    chunk_kind=kind,
                    symbol_name=symbol_name,
                )
            )
            continue

        sub_content = "\n".join(lines[start:end])
        sub_chunks = _build_window_chunks(
            relative_path=relative_path,
            content=sub_content,
            chunk_lines=normalized_chunk_lines,
            overlap_lines=normalized_overlap,
        )
        for chunk in sub_chunks:
            chunks.append(
                _make_chunk(
                    relative_path=chunk.relative_path,
                    content=chunk.content,
                    line_start=start + chunk.line_start,
                    line_end=start + chunk.line_end,
                    chunk_kind=f"{kind}_window",
                    symbol_name=symbol_name,
                )
            )

    return chunks


def _build_python_structure_chunks(
    relative_path: Path,
    content: str,
    chunk_lines: int,
    overlap_lines: int,
) -> list[FileChunk]:
    normalized_chunk_lines, normalized_overlap = normalize_chunk_config(chunk_lines, overlap_lines)
    lines = content.splitlines()
    if not lines:
        return []

    blocks = _extract_python_structure_blocks(content=content, lines=lines)
    if not blocks:
        return []

    chunks: list[FileChunk] = []
    for start, end, kind, symbol_name in blocks:
        if end - start <= normalized_chunk_lines:
            chunk_text = "\n".join(lines[start:end])
            chunks.append(
                _make_chunk(
                    relative_path=relative_path,
                    content=chunk_text,
                    line_start=start + 1,
                    line_end=end,
                    chunk_kind=kind,
                    symbol_name=symbol_name,
                )
            )
            continue

        # 对超长函数/类回退到窗口切分，保持结构边界内连续性。
        sub_content = "\n".join(lines[start:end])
        sub_chunks = _build_window_chunks(
            relative_path=relative_path,
            content=sub_content,
            chunk_lines=normalized_chunk_lines,
            overlap_lines=normalized_overlap,
        )
        for chunk in sub_chunks:
            chunks.append(
                _make_chunk(
                    relative_path=chunk.relative_path,
                    content=chunk.content,
                    line_start=start + chunk.line_start,
                    line_end=start + chunk.line_end,
                    chunk_kind=f"{kind}_window",
                    symbol_name=symbol_name,
                )
            )

    return chunks


def _extract_python_structure_blocks(content: str, lines: list[str]) -> list[tuple[int, int, str, str | None]]:
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    blocks: list[tuple[int, int, str, str | None]] = []
    cursor = 0
    total_lines = len(lines)

    for node in tree.body:
        if not isinstance(node, PYTHON_STRUCTURE_NODES):
            continue

        start = max(0, int(getattr(node, "lineno", 1)) - 1)
        end = int(getattr(node, "end_lineno", start + 1))
        end = min(max(start + 1, end), total_lines)

        if start > cursor:
            preamble = (cursor, start)
            if _has_non_empty_lines(lines=lines, start=preamble[0], end=preamble[1]):
                blocks.append((preamble[0], preamble[1], "preamble", None))

        blocks.append((start, end, "definition", getattr(node, "name", None)))
        cursor = max(cursor, end)

    if cursor < total_lines and _has_non_empty_lines(lines=lines, start=cursor, end=total_lines):
        blocks.append((cursor, total_lines, "preamble", None))

    return blocks


def _has_non_empty_lines(lines: list[str], start: int, end: int) -> bool:
    return any(line.strip() for line in lines[start:end])


def _make_chunk(
    *,
    relative_path: Path,
    content: str,
    line_start: int,
    line_end: int,
    chunk_kind: str,
    symbol_name: str | None = None,
) -> FileChunk:
    return FileChunk(
        relative_path=relative_path,
        content=content,
        line_start=line_start,
        line_end=line_end,
        estimated_tokens=count_tokens(content),
        chunk_kind=chunk_kind,
        symbol_name=symbol_name,
        summary_text=_build_chunk_summary(content, symbol_name=symbol_name),
    )


def _build_chunk_summary(content: str, symbol_name: str | None = None) -> str | None:
    meaningful_line = _first_meaningful_line(content)
    if not meaningful_line:
        return symbol_name
    if symbol_name and symbol_name not in meaningful_line:
        return _truncate_summary(f"{symbol_name}: {meaningful_line}")
    return _truncate_summary(meaningful_line)


def _first_meaningful_line(content: str) -> str | None:
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            continue
        if stripped in {'"""', "'''"}:
            continue
        return stripped
    return None


def _truncate_summary(summary: str, max_length: int = 80) -> str:
    if len(summary) <= max_length:
        return summary
    return summary[: max_length - 3].rstrip() + "..."
