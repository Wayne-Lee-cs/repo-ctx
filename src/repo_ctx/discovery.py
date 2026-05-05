from __future__ import annotations

import os
from pathlib import Path

import pathspec

from repo_ctx.ignore import should_ignore
from repo_ctx.models import FileCandidate


def discover_files(
    root: Path,
    spec: pathspec.PathSpec,
    include_hidden: bool = False,
) -> list[FileCandidate]:
    candidates: list[FileCandidate] = []
    for current_root, dirs, files in os.walk(root):
        current_path = Path(current_root)
        relative_root = current_path.relative_to(root)

        dirs[:] = sorted(
            directory
            for directory in dirs
            if not should_ignore(relative_root / directory, True, spec, include_hidden)
        )

        for filename in sorted(files):
            relative_path = relative_root / filename
            if should_ignore(relative_path, False, spec, include_hidden):
                continue

            full_path = current_path / filename
            try:
                size_bytes = full_path.stat().st_size
            except OSError:
                continue

            candidates.append(
                FileCandidate(
                    path=full_path,
                    relative_path=relative_path,
                    size_bytes=size_bytes,
                )
            )

    return candidates
