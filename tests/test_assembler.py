from pathlib import Path

from repo_ctx.assembler import (
    CHUNK_INDEX_HEADER,
    FILE_CONTENTS_HEADER,
    _build_estimated_summary_section,
    assemble_output,
    build_header,
    make_chunk_index_line,
    make_file_block,
)
from repo_ctx.models import FileChunk
from repo_ctx.tokenizer import count_tokens


def test_assembler_skips_high_overlap_chunks(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    chunks = [
        FileChunk(
            relative_path=Path("src/demo.py"),
            content="\n".join(f"line {i}" for i in range(1, 41)),
            line_start=1,
            line_end=40,
            estimated_tokens=100,
            chunk_kind="window",
            summary_text="line 1",
        ),
        FileChunk(
            relative_path=Path("src/demo.py"),
            content="\n".join(f"line {i}" for i in range(5, 45)),
            line_start=5,
            line_end=44,
            estimated_tokens=100,
            chunk_kind="window",
            summary_text="line 5",
        ),
    ]

    result = assemble_output(chunks, output_path, max_tokens=20000, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 1
    assert result.skipped_redundant_chunks == 1
    assert result.max_tokens == 20000
    assert result.token_utilization_ratio > 0
    assert result.total_tokens == count_tokens(content)
    assert "## Pack Summary" in content
    assert "- Packed files: `1`" in content
    assert "- Redundant chunks skipped: `1`" in content
    assert "## Chunk Index" in content
    assert "summary: line 1" in content


def test_assembler_prefers_definition_over_definition_window_for_same_symbol(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    chunks = [
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return name\n    return True",
            line_start=10,
            line_end=12,
            estimated_tokens=20,
            chunk_kind="definition_window",
            symbol_name="login_user",
            summary_text="login_user: def login_user(name):",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)",
            line_start=10,
            line_end=11,
            estimated_tokens=12,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="login_user: def login_user(name):",
        ),
    ]

    result = assemble_output(chunks, output_path, max_tokens=20000, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 1
    assert result.skipped_redundant_chunks == 1
    assert "kind `definition`, symbol: login_user" in content
    assert "kind `definition_window`, symbol: login_user" not in content


def test_assembler_keeps_higher_priority_symbol_chunk(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    chunks = [
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)\n    return True",
            line_start=10,
            line_end=12,
            estimated_tokens=20,
            chunk_kind="definition_window",
            symbol_name="login_user",
            summary_text="login_user: extended window",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)",
            line_start=10,
            line_end=11,
            estimated_tokens=12,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="login_user: compact definition",
        ),
    ]

    result = assemble_output(chunks, output_path, max_tokens=20000, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 1
    assert result.skipped_redundant_chunks == 1
    assert "summary: login_user: compact definition" in content
    assert "summary: login_user: extended window" not in content


def test_assembler_does_not_replace_higher_priority_symbol_chunk(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    chunks = [
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)",
            line_start=10,
            line_end=11,
            estimated_tokens=12,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="login_user: compact definition",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)\n    return True",
            line_start=10,
            line_end=12,
            estimated_tokens=20,
            chunk_kind="definition_window",
            symbol_name="login_user",
            summary_text="login_user: extended window",
        ),
    ]

    result = assemble_output(chunks, output_path, max_tokens=20000, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 1
    assert result.skipped_redundant_chunks == 1
    assert "summary: login_user: compact definition" in content
    assert "summary: login_user: extended window" not in content


def test_assembler_keeps_earlier_chunk_for_same_priority_symbol(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    chunks = [
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)",
            line_start=10,
            line_end=11,
            estimated_tokens=20,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="login_user: earlier definition",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return sanitize(name)",
            line_start=20,
            line_end=21,
            estimated_tokens=12,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="login_user: later definition",
        ),
    ]

    result = assemble_output(chunks, output_path, max_tokens=20000, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 1
    assert result.skipped_redundant_chunks == 1
    assert "summary: login_user: earlier definition" in content
    assert "summary: login_user: later definition" not in content


def test_assembler_keeps_same_symbol_chunks_from_different_files(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    chunks = [
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(name):\n    return validate(name)",
            line_start=10,
            line_end=11,
            estimated_tokens=12,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="auth login",
        ),
        FileChunk(
            relative_path=Path("src/admin.py"),
            content="def login_user(name):\n    return check_admin(name)",
            line_start=30,
            line_end=31,
            estimated_tokens=12,
            chunk_kind="definition",
            symbol_name="login_user",
            summary_text="admin login",
        ),
    ]

    result = assemble_output(chunks, output_path, max_tokens=20000, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 2
    assert result.skipped_redundant_chunks == 0
    assert "summary: auth login" in content
    assert "summary: admin login" in content


def test_assembler_keeps_existing_symbol_chunk_when_replacement_exceeds_budget(tmp_path: Path) -> None:
    output_path = tmp_path / "context.txt"
    existing_chunk = FileChunk(
        relative_path=Path("src/auth.py"),
        content="def login_user(name):\n    return validate(name)\n" + "\n".join("x" for _ in range(3)),
        line_start=10,
        line_end=14,
        estimated_tokens=18,
        chunk_kind="definition_window",
        symbol_name="login_user",
        summary_text="login_user: budget-friendly window",
    )
    replacement_chunk = FileChunk(
        relative_path=Path("src/auth.py"),
        content="def login_user(name):\n    return validate(name)\n" + "\n".join("y" * 40 for _ in range(20)),
        line_start=10,
        line_end=30,
        estimated_tokens=180,
        chunk_kind="definition",
        symbol_name="login_user",
        summary_text="login_user: expensive definition",
    )

    max_tokens = 600
    header = build_header(query=None, query_note=None)
    base_tokens = count_tokens(
        header + _build_estimated_summary_section(max_tokens) + CHUNK_INDEX_HEADER + FILE_CONTENTS_HEADER
    )
    existing_total = count_tokens(make_chunk_index_line(existing_chunk)) + count_tokens(make_file_block(existing_chunk))
    replacement_total = count_tokens(make_chunk_index_line(replacement_chunk)) + count_tokens(
        make_file_block(replacement_chunk)
    )
    max_tokens = base_tokens + existing_total + 10

    assert base_tokens + existing_total <= max_tokens
    assert base_tokens + replacement_total > max_tokens

    result = assemble_output([existing_chunk, replacement_chunk], output_path, max_tokens=max_tokens, query=None)
    content = output_path.read_text(encoding="utf-8")

    assert result.packed_chunks == 1
    assert result.skipped_redundant_chunks == 1
    assert "summary: login_user: budget-friendly window" in content
    assert "summary: login_user: expensive definition" not in content
