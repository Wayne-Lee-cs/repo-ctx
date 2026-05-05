from __future__ import annotations

from pathlib import Path

from repo_ctx.discovery import discover_files
from repo_ctx.ignore import load_ignore_spec


def test_discover_files_returns_candidates_with_correct_metadata(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hello')", encoding="utf-8")
    (tmp_path / "utils.py").write_text("x = 1", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    candidates = discover_files(tmp_path, spec)

    names = {c.relative_path.name for c in candidates}
    assert "main.py" in names
    assert "utils.py" in names
    for c in candidates:
        assert c.size_bytes > 0
        assert c.path.exists()


def test_discover_files_skips_hidden_by_default(tmp_path: Path) -> None:
    (tmp_path / "visible.py").write_text("x = 1", encoding="utf-8")
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.py").write_text("secret", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    candidates = discover_files(tmp_path, spec)

    names = {c.relative_path.as_posix() for c in candidates}
    assert "visible.py" in names
    assert not any(".hidden" in n for n in names)


def test_discover_files_includes_hidden_when_flag_set(tmp_path: Path) -> None:
    (tmp_path / "visible.py").write_text("x = 1", encoding="utf-8")
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.py").write_text("secret", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    candidates = discover_files(tmp_path, spec, include_hidden=True)

    names = {c.relative_path.as_posix() for c in candidates}
    assert "visible.py" in names
    assert ".hidden/secret.py" in names


def test_discover_files_respects_gitignore(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*.log\nignored/\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "debug.log").write_text("log data", encoding="utf-8")
    ignored = tmp_path / "ignored"
    ignored.mkdir()
    (ignored / "skip.py").write_text("skip", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    candidates = discover_files(tmp_path, spec)

    names = {c.relative_path.as_posix() for c in candidates}
    assert "app.py" in names
    assert "debug.log" not in names
    assert not any("ignored/" in n for n in names)


def test_discover_files_handles_nested_directories(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "src" / "lib").mkdir()
    (tmp_path / "src" / "lib" / "utils.py").write_text("y = 2", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    candidates = discover_files(tmp_path, spec)

    paths = {c.relative_path.as_posix() for c in candidates}
    assert "src/main.py" in paths
    assert "src/lib/utils.py" in paths


def test_discover_files_skips_default_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("x = 1", encoding="utf-8")
    pycache = tmp_path / "__pycache__"
    pycache.mkdir()
    (pycache / "module.cpython-312.pyc").write_bytes(b"\x00")
    node_modules = tmp_path / "node_modules"
    node_modules.mkdir()
    (node_modules / "pkg").mkdir()
    (node_modules / "pkg" / "index.js").write_text("{}", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    candidates = discover_files(tmp_path, spec)

    paths = {c.relative_path.as_posix() for c in candidates}
    assert "main.py" in paths
    assert not any("__pycache__" in p for p in paths)
    assert not any("node_modules" in p for p in paths)
