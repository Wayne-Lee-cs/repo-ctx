from pathlib import Path

from repo_ctx.cli import (
    PackRuntimeOptions,
    build_benchmark_report_markdown,
    run_benchmark,
)


def test_run_benchmark_returns_metrics(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def handler(user):\n    return user\n",
        encoding="utf-8",
    )

    options = PackRuntimeOptions(
        query="handler",
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=1024 * 128,
        chunk_lines=40,
        chunk_overlap_lines=8,
    )
    report = run_benchmark(path=tmp_path, options=options, runs=2)

    assert report.runs == 2
    assert report.average_duration_seconds >= 0
    assert report.average_packed_chunks >= 1
    assert report.average_metrics.packed_chunks == report.average_packed_chunks
    assert report.average_metrics.total_tokens == report.average_tokens
    assert 0 <= report.average_token_utilization_ratio <= 1
    assert 0 <= report.truncation_rate <= 1


def test_build_benchmark_report_markdown_contains_core_fields(tmp_path: Path) -> None:
    options = PackRuntimeOptions(
        query=None,
        max_tokens=10000,
        include_hidden=False,
        max_file_bytes=1024 * 128,
        chunk_lines=40,
        chunk_overlap_lines=8,
    )
    report = run_benchmark(path=tmp_path, options=options, runs=1)
    markdown = build_benchmark_report_markdown(path=tmp_path, query=None, report=report)

    assert "# RepoContext Benchmark Report" in markdown
    assert "Average duration" in markdown
    assert "Average packed files" in markdown
    assert "Average packed chunks" in markdown
    assert "Truncation rate" in markdown
