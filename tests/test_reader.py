from pathlib import Path

from repo_ctx.reader import looks_like_binary, read_text_file


def test_detect_binary_by_null_byte() -> None:
    assert looks_like_binary(b"abc\x00def") is True


def test_read_utf8_text_file(tmp_path: Path) -> None:
    file_path = tmp_path / "hello.py"
    file_path.write_text('print("hello")\n', encoding="utf-8")

    content, reason = read_text_file(file_path)

    assert reason == "ok"
    assert content is not None
    assert "hello" in content


def test_skip_large_file(tmp_path: Path) -> None:
    file_path = tmp_path / "big.txt"
    file_path.write_text("a" * 32, encoding="utf-8")

    content, reason = read_text_file(file_path, max_file_bytes=8)

    assert content is None
    assert reason == "too_large"
