from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

Numeric = int | float
RankingMode = str


@dataclass(frozen=True)
class RankingRequest:
    query: str | None
    ranking_mode: RankingMode = "heuristic"


@dataclass(frozen=True)
class FileCandidate:
    path: Path
    relative_path: Path
    size_bytes: int


@dataclass(frozen=True)
class FileChunk:
    relative_path: Path
    content: str
    line_start: int
    line_end: int
    estimated_tokens: int
    chunk_kind: str = "window"
    symbol_name: str | None = None
    summary_text: str | None = None


@dataclass(frozen=True)
class PackMetrics:
    packed_files: Numeric
    packed_chunks: Numeric
    skipped_redundant_chunks: Numeric
    total_tokens: Numeric
    token_utilization_ratio: float

    @classmethod
    def from_chunks(
        cls,
        chunks: Iterable[FileChunk],
        *,
        skipped_redundant_chunks: int,
        total_tokens: int,
        max_tokens: int,
    ) -> "PackMetrics":
        chunk_list = list(chunks)
        packed_paths = {chunk.relative_path for chunk in chunk_list}
        return cls(
            packed_files=len(packed_paths),
            packed_chunks=len(chunk_list),
            skipped_redundant_chunks=skipped_redundant_chunks,
            total_tokens=total_tokens,
            token_utilization_ratio=(total_tokens / max_tokens if max_tokens > 0 else 0.0),
        )

    @classmethod
    def average(cls, metrics_list: Iterable["PackMetrics"]) -> "PackMetrics":
        metric_values = list(metrics_list)
        if not metric_values:
            raise ValueError("metrics_list must not be empty")

        return cls(
            packed_files=statistics.fmean(metric.packed_files for metric in metric_values),
            packed_chunks=statistics.fmean(metric.packed_chunks for metric in metric_values),
            skipped_redundant_chunks=statistics.fmean(
                metric.skipped_redundant_chunks for metric in metric_values
            ),
            total_tokens=statistics.fmean(metric.total_tokens for metric in metric_values),
            token_utilization_ratio=statistics.fmean(
                metric.token_utilization_ratio for metric in metric_values
            ),
        )


@dataclass(frozen=True)
class PackResult:
    scanned_files: int
    skipped_binary_files: int
    skipped_large_files: int
    max_tokens: int
    truncated: bool
    truncation_reason: str | None
    output_path: Path
    metrics: PackMetrics
    query_note: str | None = None

    @classmethod
    def from_metrics(
        cls,
        *,
        output_path: Path,
        max_tokens: int,
        metrics: PackMetrics,
        truncated: bool,
        truncation_reason: str | None,
        query_note: str | None = None,
        scanned_files: int = 0,
        skipped_binary_files: int = 0,
        skipped_large_files: int = 0,
    ) -> "PackResult":
        return cls(
            scanned_files=scanned_files,
            skipped_binary_files=skipped_binary_files,
            skipped_large_files=skipped_large_files,
            max_tokens=max_tokens,
            truncated=truncated,
            truncation_reason=truncation_reason,
            output_path=output_path,
            metrics=metrics,
            query_note=query_note,
        )

    def with_scan_stats(
        self,
        *,
        scanned_files: int,
        skipped_binary_files: int,
        skipped_large_files: int,
    ) -> "PackResult":
        return PackResult.from_metrics(
            output_path=self.output_path,
            max_tokens=self.max_tokens,
            metrics=self.metrics,
            truncated=self.truncated,
            truncation_reason=self.truncation_reason,
            query_note=self.query_note,
            scanned_files=scanned_files,
            skipped_binary_files=skipped_binary_files,
            skipped_large_files=skipped_large_files,
        )

    @property
    def packed_files(self) -> int | float:
        return self.metrics.packed_files

    @property
    def packed_chunks(self) -> int | float:
        return self.metrics.packed_chunks

    @property
    def skipped_redundant_chunks(self) -> int | float:
        return self.metrics.skipped_redundant_chunks

    @property
    def total_tokens(self) -> int | float:
        return self.metrics.total_tokens

    @property
    def token_utilization_ratio(self) -> float:
        return self.metrics.token_utilization_ratio

    def build_summary_lines(self, *, include_scan_counts: bool) -> list[str]:
        lines = [
            f"- Packed files: `{self.packed_files}`",
            f"- Packed chunks: `{self.packed_chunks}`",
            f"- Estimated tokens: `{self.total_tokens}` / `{self.max_tokens}`",
            f"- Token utilization: `{self.token_utilization_ratio:.2%}`",
            f"- Redundant chunks skipped: `{self.skipped_redundant_chunks}`",
            f"- Truncated: `{'yes' if self.truncated else 'no'}`",
        ]
        if self.truncation_reason:
            lines.append(f"- Truncation reason: `{self.truncation_reason}`")
        if include_scan_counts:
            lines.extend(
                [
                    f"- Scanned files: `{self.scanned_files}`",
                    f"- Skipped binary/unreadable files: `{self.skipped_binary_files}`",
                    f"- Skipped large files: `{self.skipped_large_files}`",
                ]
            )
        return lines


@dataclass(frozen=True)
class BenchmarkReport:
    runs: int
    average_duration_seconds: float
    median_duration_seconds: float
    average_metrics: PackMetrics
    truncation_rate: float

    @classmethod
    def from_results(
        cls,
        *,
        results: Iterable[PackResult],
        durations: Iterable[float],
    ) -> "BenchmarkReport":
        result_list = list(results)
        duration_list = list(durations)
        if not result_list or not duration_list:
            raise ValueError("results and durations must not be empty")
        if len(result_list) != len(duration_list):
            raise ValueError("results and durations must have the same length")

        truncated_count = sum(1 for result in result_list if result.truncated)
        return cls(
            runs=len(result_list),
            average_duration_seconds=statistics.fmean(duration_list),
            median_duration_seconds=statistics.median(duration_list),
            average_metrics=PackMetrics.average(result.metrics for result in result_list),
            truncation_rate=truncated_count / len(result_list),
        )

    @property
    def average_tokens(self) -> int | float:
        return self.average_metrics.total_tokens

    @property
    def average_token_utilization_ratio(self) -> float:
        return self.average_metrics.token_utilization_ratio

    @property
    def average_packed_files(self) -> int | float:
        return self.average_metrics.packed_files

    @property
    def average_packed_chunks(self) -> int | float:
        return self.average_metrics.packed_chunks

    @property
    def average_skipped_redundant_chunks(self) -> int | float:
        return self.average_metrics.skipped_redundant_chunks
