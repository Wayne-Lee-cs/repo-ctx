from pathlib import Path

import pytest

from repo_ctx.chunker import build_chunks, normalize_chunk_config

try:
    import tree_sitter  # noqa: F401

    has_tree_sitter = True
except ImportError:
    has_tree_sitter = False

requires_tree_sitter = pytest.mark.skipif(not has_tree_sitter, reason="tree-sitter not installed")


def test_normalize_chunk_config_keeps_overlap_valid() -> None:
    chunk_lines, overlap_lines = normalize_chunk_config(10, 100)

    assert chunk_lines >= 20
    assert overlap_lines < chunk_lines


def test_build_chunks_splits_long_file_into_ranges() -> None:
    content = "\n".join(f"line {index}" for index in range(1, 61))

    chunks = build_chunks(Path("src/example.py"), content, chunk_lines=4, overlap_lines=1)

    assert len(chunks) >= 3
    assert chunks[0].line_start == 1
    assert chunks[0].line_end >= 20
    assert chunks[1].line_start > chunks[0].line_start
    assert chunks[0].chunk_kind == "window"


def test_python_chunks_prefer_definitions() -> None:
    content = """import os

def login_user(name, password):
    return name == password

class AuthService:
    def validate(self, token):
        return bool(token)
"""

    chunks = build_chunks(Path("src/auth.py"), content, chunk_lines=80, overlap_lines=10)
    chunk_kinds = {chunk.chunk_kind for chunk in chunks}

    assert "definition" in chunk_kinds or "definition_window" in chunk_kinds
    assert any("login_user" in chunk.content for chunk in chunks)
    assert any("class AuthService" in chunk.content for chunk in chunks)
    assert any(chunk.symbol_name == "login_user" for chunk in chunks if "login_user" in chunk.content)
    assert any(chunk.summary_text and "login_user" in chunk.summary_text for chunk in chunks)


def test_python_syntax_error_falls_back_to_window_chunks() -> None:
    # 缺失右括号，故意构造语法错误，验证不会中断切块流程。
    content = "def broken(\n    pass\n"
    chunks = build_chunks(Path("src/broken.py"), content, chunk_lines=40, overlap_lines=10)

    assert chunks
    assert all(chunk.chunk_kind == "window" for chunk in chunks)


def test_window_chunks_build_summary_from_first_meaningful_line() -> None:
    content = """# comment

value = 42
print(value)
"""

    chunks = build_chunks(Path("src/config.txt"), content, chunk_lines=40, overlap_lines=4)

    assert len(chunks) == 1
    assert chunks[0].summary_text == "value = 42"


@requires_tree_sitter
def test_js_chunks_extract_function_definitions() -> None:
    content = "function hello() {\n    return 1;\n}\n\nclass Foo {\n    bar() {\n        return 2;\n    }\n}\n"

    chunks = build_chunks(Path("src/app.js"), content, chunk_lines=80, overlap_lines=10)

    chunk_kinds = {chunk.chunk_kind for chunk in chunks}
    assert "definition" in chunk_kinds
    assert any(chunk.symbol_name == "hello" for chunk in chunks)
    assert any(chunk.symbol_name == "Foo" for chunk in chunks)


@requires_tree_sitter
def test_ts_chunks_extract_interface_and_class() -> None:
    content = "interface User {\n    name: string;\n}\n\nclass Foo implements User {\n    name: string;\n}\n"

    chunks = build_chunks(Path("src/types.ts"), content, chunk_lines=80, overlap_lines=10)

    symbols = {chunk.symbol_name for chunk in chunks if chunk.symbol_name}
    assert "User" in symbols
    assert "Foo" in symbols


@requires_tree_sitter
def test_go_chunks_extract_functions() -> None:
    content = "package main\n\nfunc hello() string {\n    return \"hi\"\n}\n\ntype Foo struct {\n    Bar int\n}\n"

    chunks = build_chunks(Path("main.go"), content, chunk_lines=80, overlap_lines=10)

    chunk_kinds = {chunk.chunk_kind for chunk in chunks}
    assert "definition" in chunk_kinds
    assert any(chunk.symbol_name == "hello" for chunk in chunks)


@requires_tree_sitter
def test_rust_chunks_extract_functions_and_structs() -> None:
    content = "fn hello() -> i32 {\n    42\n}\n\nstruct Foo {\n    bar: i32,\n}\n"

    chunks = build_chunks(Path("src/lib.rs"), content, chunk_lines=80, overlap_lines=10)

    symbols = {chunk.symbol_name for chunk in chunks if chunk.symbol_name}
    assert "hello" in symbols
    assert "Foo" in symbols


@requires_tree_sitter
def test_java_chunks_extract_class() -> None:
    content = "public class Foo {\n    public void bar() {\n        return;\n    }\n}\n"

    chunks = build_chunks(Path("src/Foo.java"), content, chunk_lines=80, overlap_lines=10)

    symbols = {chunk.symbol_name for chunk in chunks if chunk.symbol_name}
    assert "Foo" in symbols


def test_unsupported_language_falls_back_to_window() -> None:
    content = "line 1\nline 2\nline 3\n"

    chunks = build_chunks(Path("file.xyz"), content, chunk_lines=2, overlap_lines=0)

    assert all(chunk.chunk_kind == "window" for chunk in chunks)
