from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node

StructureBlock = tuple[int, int, str, str | None]


def _node_name(node: Node, source: bytes) -> str | None:
    for child in node.children:
        if child.type in ("identifier", "type_identifier", "property_identifier"):
            return source[child.start_byte : child.end_byte].decode("utf-8", errors="replace")
    return None


def _has_content(lines: list[str], start: int, end: int) -> bool:
    return any(line.strip() for line in lines[start:end])


def extract_structure_blocks(
    source_code: str,
    *,
    language: str,
) -> list[StructureBlock]:
    from tree_sitter import Language, Parser

    lang_module = _import_language_module(language)
    if language == "typescript":
        lang_obj = Language(lang_module.language_typescript())
    else:
        lang_obj = Language(lang_module.language())
    parser = Parser(lang_obj)
    source_bytes = source_code.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    lines = source_code.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return []

    top_level_types = _top_level_node_types(language)
    blocks: list[StructureBlock] = []
    cursor = 0

    for node in root.children:
        if node.type not in top_level_types:
            continue

        start = max(0, node.start_point[0])
        end = min(total_lines, node.end_point[0] + 1)
        if end <= start:
            end = min(start + 1, total_lines)

        if start > cursor and _has_content(lines, cursor, start):
            blocks.append((cursor, start, "preamble", None))

        symbol = _node_name(node, source_bytes)
        blocks.append((start, end, "definition", symbol))
        cursor = max(cursor, end)

    if cursor < total_lines and _has_content(lines, cursor, total_lines):
        blocks.append((cursor, total_lines, "preamble", None))

    return blocks


def _import_language_module(language: str):
    if language == "javascript":
        import tree_sitter_javascript as mod
    elif language == "typescript":
        import tree_sitter_typescript as mod
    elif language == "go":
        import tree_sitter_go as mod
    elif language == "java":
        import tree_sitter_java as mod
    elif language == "rust":
        import tree_sitter_rust as mod
    else:
        raise ValueError(f"unsupported language: {language}")
    return mod


_TOP_LEVEL_TYPES: dict[str, set[str]] = {
    "javascript": {"function_declaration", "class_declaration", "export_statement"},
    "typescript": {
        "function_declaration", "class_declaration",
        "interface_declaration", "type_alias_declaration", "export_statement",
    },
    "go": {"function_declaration", "method_declaration", "type_declaration"},
    "java": {"class_declaration", "interface_declaration", "enum_declaration"},
    "rust": {
        "function_item", "struct_item", "impl_item",
        "enum_item", "trait_item", "type_item",
    },
}


def _top_level_node_types(language: str) -> set[str]:
    return _TOP_LEVEL_TYPES.get(language, set())


SUPPORTED_LANGUAGES: dict[str, set[str]] = {
    "javascript": {".js", ".jsx", ".mjs"},
    "typescript": {".ts", ".tsx", ".mts"},
    "go": {".go"},
    "java": {".java"},
    "rust": {".rs"},
}


def language_for_suffix(suffix: str) -> str | None:
    suffix = suffix.lower()
    for lang, extensions in SUPPORTED_LANGUAGES.items():
        if suffix in extensions:
            return lang
    return None
