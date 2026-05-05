"""Build a single-file binary of repo-ctx using PyInstaller.

Usage:
    python build.py

The output binary will be placed in the dist/ directory.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ENTRY_POINT = PROJECT_ROOT / "main.py"
DIST_DIR = PROJECT_ROOT / "dist"
BUILD_DIR = PROJECT_ROOT / "build"


def build() -> None:
    src_dir = PROJECT_ROOT / "src"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--name",
        "repo-ctx",
        "--clean",
        "--noconfirm",
        "--paths",
        str(src_dir),
        "--hidden-import",
        "tiktoken",
        "--hidden-import",
        "tiktoken_ext",
        "--hidden-import",
        "tiktoken_ext.openai_public",
        "--exclude-module",
        "sentence_transformers",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "transformers",
        "--exclude-module",
        "tree_sitter",
        str(ENTRY_POINT),
    ]

    print(f"Building binary: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"Build failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    binary_path = DIST_DIR / ("repo-ctx.exe" if sys.platform == "win32" else "repo-ctx")
    if binary_path.exists():
        size_mb = binary_path.stat().st_size / (1024 * 1024)
        print(f"Build succeeded: {binary_path} ({size_mb:.1f} MB)")
    else:
        print(f"Build completed but binary not found at {binary_path}")


if __name__ == "__main__":
    build()
