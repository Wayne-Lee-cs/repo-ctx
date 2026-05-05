from pathlib import Path

from repo_ctx.models import BenchmarkReport, PackMetrics, PackResult


def test_pack_result_with_scan_stats_preserves_metric_compatibility() -> None:
    result = PackResult.from_metrics(
        output_path=Path("context.txt"),
        max_tokens=1000,
        metrics=PackMetrics(
            packed_files=2,
            packed_chunks=3,
            skipped_redundant_chunks=1,
            total_tokens=250,
            token_utilization_ratio=0.25,
        ),
        truncated=False,
        truncation_reason=None,
    ).with_scan_stats(
        scanned_files=8,
        skipped_binary_files=2,
        skipped_large_files=1,
    )

    assert result.packed_files == 2
    assert result.packed_chunks == 3
    assert result.total_tokens == 250
    assert result.scanned_files == 8
    assert result.skipped_binary_files == 2
    assert result.skipped_large_files == 1

    summary_lines = result.build_summary_lines(include_scan_counts=True)
    assert "- Packed files: `2`" in summary_lines
    assert "- Scanned files: `8`" in summary_lines


def test_benchmark_report_average_properties_delegate_to_average_metrics() -> None:
    report = BenchmarkReport(
        runs=3,
        average_duration_seconds=0.1,
        median_duration_seconds=0.09,
        average_metrics=PackMetrics(
            packed_files=1.5,
            packed_chunks=2.5,
            skipped_redundant_chunks=0.5,
            total_tokens=123.0,
            token_utilization_ratio=0.42,
        ),
        truncation_rate=1 / 3,
    )

    assert report.average_packed_files == 1.5
    assert report.average_packed_chunks == 2.5
    assert report.average_skipped_redundant_chunks == 0.5
    assert report.average_tokens == 123.0
    assert report.average_token_utilization_ratio == 0.42


def test_benchmark_report_from_results_aggregates_metrics() -> None:
    results = [
        PackResult.from_metrics(
            output_path=Path("context-a.txt"),
            max_tokens=1000,
            metrics=PackMetrics(
                packed_files=2,
                packed_chunks=4,
                skipped_redundant_chunks=1,
                total_tokens=500,
                token_utilization_ratio=0.5,
            ),
            truncated=False,
            truncation_reason=None,
        ),
        PackResult.from_metrics(
            output_path=Path("context-b.txt"),
            max_tokens=1000,
            metrics=PackMetrics(
                packed_files=4,
                packed_chunks=6,
                skipped_redundant_chunks=3,
                total_tokens=700,
                token_utilization_ratio=0.7,
            ),
            truncated=True,
            truncation_reason="token_limit_reached",
        ),
    ]

    report = BenchmarkReport.from_results(results=results, durations=[0.1, 0.3])

    assert report.runs == 2
    assert report.average_duration_seconds == 0.2
    assert report.average_packed_files == 3
    assert report.average_packed_chunks == 5
    assert report.average_skipped_redundant_chunks == 2
    assert report.average_tokens == 600
    assert report.average_token_utilization_ratio == 0.6
    assert report.truncation_rate == 0.5
