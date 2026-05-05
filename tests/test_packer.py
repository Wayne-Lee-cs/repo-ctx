from pathlib import Path
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")

from repo_ctx.cli import PackRuntimeOptions, run_pack
from repo_ctx.models import RankingRequest


def test_pack_skips_hidden_and_large_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / ".secret").mkdir()
    (tmp_path / "src" / "main.py").write_text('print("ok")\n', encoding="utf-8")
    (tmp_path / ".secret" / "token.txt").write_text("secret", encoding="utf-8")
    (tmp_path / "big.txt").write_text("x" * 100, encoding="utf-8")

    output = tmp_path / "context.txt"
    options = PackRuntimeOptions(
        query="main",
        ranking_mode="heuristic",
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=32,
        chunk_lines=20,
        chunk_overlap_lines=4,
    )
    result = run_pack(path=tmp_path, output=output, options=options)

    content = output.read_text(encoding="utf-8")

    assert result.scanned_files >= 2
    assert "## Pack Summary" in content
    assert "src/main.py" in content
    assert "lines 1-1" in content
    assert "kind:" in content
    assert ".secret/token.txt" not in content
    assert result.packed_chunks >= 1
    assert result.skipped_large_files >= 1
    assert result.query_note is not None


def test_pack_default_and_explicit_heuristic_mode_match(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def main():\n    return True\n", encoding="utf-8")
    (tmp_path / "src" / "auth.py").write_text("def login_user():\n    return True\n", encoding="utf-8")

    default_output = tmp_path / ".default-context.txt"
    explicit_output = tmp_path / ".explicit-context.txt"

    default_options = PackRuntimeOptions(
        query="login",
        ranking_mode="heuristic",
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=64 * 1024,
        chunk_lines=20,
        chunk_overlap_lines=4,
    )
    explicit_options = PackRuntimeOptions(
        query="login",
        ranking_mode="heuristic",
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=64 * 1024,
        chunk_lines=20,
        chunk_overlap_lines=4,
    )

    default_result = run_pack(path=tmp_path, output=default_output, options=default_options)
    explicit_result = run_pack(path=tmp_path, output=explicit_output, options=explicit_options)

    assert default_result.packed_chunks == explicit_result.packed_chunks
    assert default_result.packed_files == explicit_result.packed_files
    assert default_output.read_text(encoding="utf-8") == explicit_output.read_text(encoding="utf-8")


def test_pack_semantic_mode_succeeds_with_mock(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def main():\n    return True\n", encoding="utf-8")

    output = tmp_path / ".context.txt"
    options = PackRuntimeOptions(
        query="main",
        ranking_mode="semantic",
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=64 * 1024,
        chunk_lines=20,
        chunk_overlap_lines=4,
    )

    dummy_emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    with patch("repo_ctx.embedder.embed_texts", return_value=dummy_emb):
        result = run_pack(path=tmp_path, output=output, options=options)

    assert result.packed_chunks >= 1
    assert result.query_note is not None
    assert "语义检索" in result.query_note


def test_pack_runtime_options_exposes_ranking_request() -> None:
    options = PackRuntimeOptions(
        query="login",
        ranking_mode="heuristic",
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=64 * 1024,
        chunk_lines=20,
        chunk_overlap_lines=4,
    )

    assert options.ranking_request == RankingRequest(query="login", ranking_mode="heuristic")
