from __future__ import annotations

import pytest

pytest.importorskip("tree_sitter")

from repo_ctx.parsers import extract_structure_blocks, language_for_suffix


def test_language_for_suffix_javascript() -> None:
    assert language_for_suffix(".js") == "javascript"
    assert language_for_suffix(".jsx") == "javascript"
    assert language_for_suffix(".mjs") == "javascript"


def test_language_for_suffix_typescript() -> None:
    assert language_for_suffix(".ts") == "typescript"
    assert language_for_suffix(".tsx") == "typescript"


def test_language_for_suffix_go() -> None:
    assert language_for_suffix(".go") == "go"


def test_language_for_suffix_java() -> None:
    assert language_for_suffix(".java") == "java"


def test_language_for_suffix_rust() -> None:
    assert language_for_suffix(".rs") == "rust"


def test_language_for_suffix_unknown() -> None:
    assert language_for_suffix(".py") is None
    assert language_for_suffix(".rb") is None
    assert language_for_suffix(".txt") is None


def test_extract_js_function_and_class() -> None:
    code = "function hello() {\n    return 1;\n}\n\nclass Foo {\n    bar() {\n        return 2;\n    }\n}\n"
    blocks = extract_structure_blocks(code, language="javascript")

    defs = [(b[0], b[1], b[2], b[3]) for b in blocks if b[2] == "definition"]
    assert len(defs) == 2
    assert defs[0][3] == "hello"
    assert defs[1][3] == "Foo"


def test_extract_go_functions_and_types() -> None:
    code = "package main\n\nfunc hello() string {\n    return \"hi\"\n}\n\ntype Foo struct {\n    Bar int\n}\n"
    blocks = extract_structure_blocks(code, language="go")

    defs = [(b[0], b[1], b[2], b[3]) for b in blocks if b[2] == "definition"]
    symbols = [d[3] for d in defs]
    assert "hello" in symbols


def test_extract_java_class_and_methods() -> None:
    code = "public class Foo {\n    public void bar() {\n        return;\n    }\n    private int baz(int x) {\n        return x;\n    }\n}\n"
    blocks = extract_structure_blocks(code, language="java")

    defs = [(b[0], b[1], b[2], b[3]) for b in blocks if b[2] == "definition"]
    symbols = [d[3] for d in defs]
    assert "Foo" in symbols


def test_extract_rust_functions_and_structs() -> None:
    code = "fn hello() -> i32 {\n    42\n}\n\nstruct Foo {\n    bar: i32,\n}\n"
    blocks = extract_structure_blocks(code, language="rust")

    defs = [(b[0], b[1], b[2], b[3]) for b in blocks if b[2] == "definition"]
    symbols = [d[3] for d in defs]
    assert "hello" in symbols
    assert "Foo" in symbols


def test_extract_typescript_interface_and_class() -> None:
    code = "interface User {\n    name: string;\n}\n\nclass Foo implements User {\n    name: string;\n    greet() { return this.name; }\n}\n"
    blocks = extract_structure_blocks(code, language="typescript")

    defs = [(b[0], b[1], b[2], b[3]) for b in blocks if b[2] == "definition"]
    symbols = [d[3] for d in defs]
    assert "User" in symbols
    assert "Foo" in symbols


def test_extract_empty_source_returns_empty() -> None:
    assert extract_structure_blocks("", language="javascript") == []
    assert extract_structure_blocks("", language="go") == []


def test_extract_whitespace_only_returns_empty() -> None:
    assert extract_structure_blocks("   \n  \n  ", language="javascript") == []


def test_extract_preamble_before_first_definition() -> None:
    code = "const x = 1;\n\nfunction hello() {\n    return x;\n}\n"
    blocks = extract_structure_blocks(code, language="javascript")

    assert blocks[0][2] == "preamble"
    assert blocks[0][3] is None
    assert blocks[1][2] == "definition"
    assert blocks[1][3] == "hello"


def test_extract_unsupported_language_raises() -> None:
    with pytest.raises(ValueError, match="unsupported language"):
        extract_structure_blocks("code", language="brainfuck")
