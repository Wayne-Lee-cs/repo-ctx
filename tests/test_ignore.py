from pathlib import Path

from repo_ctx.ignore import is_hidden_path, load_ignore_spec, should_ignore


def test_hidden_path_is_ignored_by_default(tmp_path: Path) -> None:
    spec = load_ignore_spec(tmp_path)
    assert should_ignore(Path(".secret/config.yml"), False, spec) is True


def test_gitignore_pattern_is_respected(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("generated/\n*.log\n", encoding="utf-8")
    spec = load_ignore_spec(tmp_path)

    assert should_ignore(Path("generated/output.txt"), False, spec) is True
    assert should_ignore(Path("app.log"), False, spec) is True
    assert should_ignore(Path("src/main.py"), False, spec) is False


def test_include_hidden_overrides_hidden_filter() -> None:
    spec = load_ignore_spec(Path("."))
    assert should_ignore(Path(".config/settings.json"), False, spec, include_hidden=True) is False
    assert is_hidden_path(Path(".config/settings.json")) is True
