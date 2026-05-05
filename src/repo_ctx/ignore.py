from __future__ import annotations

from pathlib import Path

import pathspec


DEFAULT_IGNORE_PATTERNS = (
    ".git/",
    ".hg/",
    ".svn/",
    ".idea/",
    ".vscode/",
    ".pytest_cache/",
    "__pycache__/",
    "node_modules/",
    "venv/",
    ".venv/",
    "dist/",
    "build/",
    ".env",
    "*.pyc",
    "*.pyo",
    "*.so",
    "*.dll",
    "*.exe",
    "*.bin",
)


def load_ignore_spec(root: Path) -> pathspec.PathSpec:
    patterns = list(DEFAULT_IGNORE_PATTERNS)
    gitignore_path = root / ".gitignore"
    if gitignore_path.exists():
        patterns.extend(gitignore_path.read_text(encoding="utf-8").splitlines())
    return pathspec.PathSpec.from_lines("gitwildmatch", patterns)


def is_hidden_path(relative_path: Path) -> bool:
    return any(part.startswith(".") for part in relative_path.parts if part not in {"", "."})


def should_ignore(
    relative_path: Path,
    is_dir: bool,
    spec: pathspec.PathSpec,
    include_hidden: bool = False,
) -> bool:
    normalized = relative_path.as_posix()
    if normalized in {"", "."}:
        return False
    if not include_hidden and is_hidden_path(relative_path):
        return True

    target = f"{normalized}/" if is_dir else normalized
    return spec.match_file(target)
