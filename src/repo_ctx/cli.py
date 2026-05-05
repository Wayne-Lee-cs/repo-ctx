from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from repo_ctx.assembler import assemble_output
from repo_ctx.chunker import DEFAULT_CHUNK_LINES, DEFAULT_CHUNK_OVERLAP, build_chunks
from repo_ctx.discovery import discover_files
from repo_ctx.ignore import load_ignore_spec
from repo_ctx.models import BenchmarkReport, FileChunk, PackResult, RankingMode, RankingRequest
from repo_ctx.ranker import (
    DEFAULT_RANKING_MODE,
    rank_candidates_for_request,
    rank_chunks_for_request,
    validate_ranking_mode,
)
from repo_ctx.reader import DEFAULT_MAX_FILE_BYTES, read_text_file


console = Console()


@dataclass(frozen=True)
class PackRuntimeOptions:
    query: str | None
    max_tokens: int
    include_hidden: bool
    max_file_bytes: int
    chunk_lines: int
    chunk_overlap_lines: int
    ranking_mode: RankingMode = DEFAULT_RANKING_MODE

    @property
    def ranking_request(self) -> RankingRequest:
        return RankingRequest(query=self.query, ranking_mode=self.ranking_mode)


def build_query_note(query: str | None, ranking_mode: RankingMode = "heuristic") -> str | None:
    if not query:
        return None
    if ranking_mode == "semantic":
        return (
            "已启用本地语义检索（all-MiniLM-L6-v2）：基于向量余弦相似度对代码块进行排序，"
            "优先保留与 query 语义最相关的内容。"
        )
    return (
        "当前版本已启用轻量规则排序：会优先保留与 query 在文件名、路径和常见入口文件上更相关的内容。"
    )


def build_runtime_options(
    *,
    query: str | None,
    ranking_mode: RankingMode,
    max_tokens: int,
    include_hidden: bool,
    max_file_kb: int,
    chunk_lines: int,
    chunk_overlap_lines: int,
) -> PackRuntimeOptions:
    return PackRuntimeOptions(
        query=query,
        ranking_mode=validate_ranking_mode(ranking_mode),
        max_tokens=max_tokens,
        include_hidden=include_hidden,
        max_file_bytes=max_file_kb * 1024,
        chunk_lines=chunk_lines,
        chunk_overlap_lines=chunk_overlap_lines,
    )


def resolve_target_dir(path: str) -> Path:
    target_dir = Path(path).resolve()
    if not target_dir.exists() or not target_dir.is_dir():
        console.print(f"[bold red]错误：[/bold red]路径 {target_dir} 不存在或不是目录")
        raise SystemExit(1)
    return target_dir


def add_common_runtime_arguments(parser: argparse.ArgumentParser, *, include_report_output: bool = False) -> None:
    parser.add_argument("path", nargs="?", default=".", help="目标代码库路径")
    parser.add_argument("-q", "--query", default=None, help="按 query 排序；配合 --ranking-mode semantic 使用本地语义检索")
    parser.add_argument(
        "--ranking-mode",
        default=DEFAULT_RANKING_MODE,
        choices=[DEFAULT_RANKING_MODE, "semantic"],
        help="排序模式：heuristic（默认）或 semantic（本地向量检索）",
    )
    parser.add_argument("-m", "--max-tokens", type=int, default=128000, help="最大 Token 限制")
    parser.add_argument("--include-hidden", action="store_true", help="是否包含隐藏文件和隐藏目录")
    parser.add_argument(
        "--max-file-kb",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES // 1024,
        help="单文件读取大小上限（KB）",
    )
    parser.add_argument(
        "--chunk-lines",
        type=int,
        default=DEFAULT_CHUNK_LINES,
        help="单个代码块的最大行数",
    )
    parser.add_argument(
        "--chunk-overlap-lines",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="相邻代码块之间的重叠行数",
    )
    if include_report_output:
        parser.add_argument(
            "--report-output",
            default="benchmark-report.md",
            help="基准报告输出路径",
        )


def collect_ranked_chunks(
    path: Path,
    options: PackRuntimeOptions,
) -> tuple[list[FileChunk], int, int, int]:
    spec = load_ignore_spec(path)
    files = discover_files(path, spec, include_hidden=options.include_hidden)
    ranked_files = rank_candidates_for_request(files, options.ranking_request)

    skipped_binary_files = 0
    skipped_large_files = 0
    chunks: list[FileChunk] = []

    for candidate in ranked_files:
        content, reason = read_text_file(candidate.path, max_file_bytes=options.max_file_bytes)
        if content is None:
            if reason == "too_large":
                skipped_large_files += 1
            else:
                skipped_binary_files += 1
            continue

        chunks.extend(
            build_chunks(
                candidate.relative_path,
                content,
                chunk_lines=options.chunk_lines,
                overlap_lines=options.chunk_overlap_lines,
            )
        )

    ranked_chunks = rank_chunks_for_request(chunks, options.ranking_request)
    return ranked_chunks, len(files), skipped_binary_files, skipped_large_files


def run_pack(path: Path, output: Path, options: PackRuntimeOptions) -> PackResult:
    ranked_chunks, scanned_files, skipped_binary_files, skipped_large_files = collect_ranked_chunks(path, options)

    result = assemble_output(
        chunks=ranked_chunks,
        output_path=output,
        max_tokens=options.max_tokens,
        query=options.query,
        query_note=build_query_note(options.query, options.ranking_mode),
    )
    return result.with_scan_stats(
        scanned_files=scanned_files,
        skipped_binary_files=skipped_binary_files,
        skipped_large_files=skipped_large_files,
    )


def run_benchmark(path: Path, options: PackRuntimeOptions, runs: int) -> BenchmarkReport:
    durations: list[float] = []
    results: list[PackResult] = []

    with tempfile.TemporaryDirectory(prefix="repo_ctx_benchmark_") as temp_dir:
        temp_path = Path(temp_dir)
        for run_index in range(runs):
            output_path = temp_path / f"run_{run_index}.md"
            started_at = time.perf_counter()
            result = run_pack(path=path, output=output_path, options=options)
            ended_at = time.perf_counter()

            durations.append(ended_at - started_at)
            results.append(result)

    return BenchmarkReport.from_results(results=results, durations=durations)


def build_benchmark_report_markdown(path: Path, query: str | None, report: BenchmarkReport) -> str:
    query_text = query if query else "(none)"
    return (
        "# RepoContext Benchmark Report\n\n"
        f"- Target path: `{path}`\n"
        f"- Query: `{query_text}`\n"
        f"- Runs: `{report.runs}`\n\n"
        "## Metrics\n\n"
        f"- Average duration (s): `{report.average_duration_seconds:.4f}`\n"
        f"- Median duration (s): `{report.median_duration_seconds:.4f}`\n"
        f"- Average tokens: `{report.average_tokens:.2f}`\n"
        f"- Average token utilization: `{report.average_token_utilization_ratio:.2%}`\n"
        f"- Average packed files: `{report.average_packed_files:.2f}`\n"
        f"- Average packed chunks: `{report.average_packed_chunks:.2f}`\n"
        f"- Average skipped redundant chunks: `{report.average_skipped_redundant_chunks:.2f}`\n"
        f"- Truncation rate: `{report.truncation_rate:.2%}`\n"
    )


def pack(
    path: str,
    output: str,
    query: str | None,
    ranking_mode: RankingMode,
    max_tokens: int,
    include_hidden: bool,
    max_file_kb: int,
    chunk_lines: int,
    chunk_overlap_lines: int,
) -> None:
    target_dir = resolve_target_dir(path)
    output_path = Path(output).resolve()
    console.print(Panel.fit(f"RepoContext 正在扫描: [green]{target_dir}[/green]", border_style="blue"))
    start_time = time.perf_counter()

    options = build_runtime_options(
        query=query,
        ranking_mode=ranking_mode,
        max_tokens=max_tokens,
        include_hidden=include_hidden,
        max_file_kb=max_file_kb,
        chunk_lines=chunk_lines,
        chunk_overlap_lines=chunk_overlap_lines,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task(description="扫描并整理文件...", total=None)
        result = run_pack(path=target_dir, output=output_path, options=options)

    elapsed = time.perf_counter() - start_time
    for line in result.build_summary_lines(include_scan_counts=True):
        console.print(f"[SUMMARY] {line}")
    if result.truncated:
        console.print(f"[yellow][WARN] 达到 Token 上限 ({max_tokens})，输出已截断[/yellow]")
    if result.query_note:
        console.print(f"[blue][INFO] {result.query_note}[/blue]")
    console.print(f"[OUTPUT] 输出文件: [bold underline]{result.output_path}[/bold underline]")
    console.print(f"[DONE] 完成，耗时 {elapsed:.2f}s")


def benchmark(
    path: str,
    query: str | None,
    ranking_mode: RankingMode,
    runs: int,
    max_tokens: int,
    include_hidden: bool,
    max_file_kb: int,
    chunk_lines: int,
    chunk_overlap_lines: int,
    report_output: str,
) -> None:
    target_dir = resolve_target_dir(path)
    if runs < 1:
        console.print("[bold red]错误：[/bold red]--runs 必须大于 0")
        raise SystemExit(1)

    options = build_runtime_options(
        query=query,
        ranking_mode=ranking_mode,
        max_tokens=max_tokens,
        include_hidden=include_hidden,
        max_file_kb=max_file_kb,
        chunk_lines=chunk_lines,
        chunk_overlap_lines=chunk_overlap_lines,
    )

    console.print(Panel.fit(f"RepoContext Benchmark: [green]{target_dir}[/green]", border_style="cyan"))
    report = run_benchmark(path=target_dir, options=options, runs=runs)
    report_markdown = build_benchmark_report_markdown(path=target_dir, query=query, report=report)

    report_path = Path(report_output).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_markdown, encoding="utf-8")

    console.print(f"[BENCH] Runs: [bold cyan]{report.runs}[/bold cyan]")
    console.print(f"[BENCH] Avg duration: [bold cyan]{report.average_duration_seconds:.4f}s[/bold cyan]")
    console.print(f"[BENCH] Avg tokens: [bold cyan]{report.average_tokens:.2f}[/bold cyan]")
    console.print(f"[BENCH] Avg token utilization: [bold cyan]{report.average_token_utilization_ratio:.2%}[/bold cyan]")
    console.print(f"[BENCH] Avg packed chunks: [bold cyan]{report.average_packed_chunks:.2f}[/bold cyan]")
    console.print(f"[BENCH] Truncation rate: [bold cyan]{report.truncation_rate:.2%}[/bold cyan]")
    console.print(f"[OUTPUT] 基准报告: [bold underline]{report_path}[/bold underline]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repo-ctx",
        description="RepoContext: 极速本地代码库智能上下文打包工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack_parser = subparsers.add_parser("pack", help="扫描代码库并打包为适合大模型阅读的上下文")
    pack_parser.add_argument("-o", "--output", default="context.txt", help="输出文件路径")
    add_common_runtime_arguments(pack_parser)

    benchmark_parser = subparsers.add_parser("benchmark", help="对打包流程做基准测试并输出报告")
    benchmark_parser.add_argument("--runs", type=int, default=5, help="基准运行次数")
    add_common_runtime_arguments(benchmark_parser, include_report_output=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "pack":
        pack(
            path=args.path,
            output=args.output,
            query=args.query,
            ranking_mode=args.ranking_mode,
            max_tokens=args.max_tokens,
            include_hidden=args.include_hidden,
            max_file_kb=args.max_file_kb,
            chunk_lines=args.chunk_lines,
            chunk_overlap_lines=args.chunk_overlap_lines,
        )
    elif args.command == "benchmark":
        benchmark(
            path=args.path,
            query=args.query,
            ranking_mode=args.ranking_mode,
            runs=args.runs,
            max_tokens=args.max_tokens,
            include_hidden=args.include_hidden,
            max_file_kb=args.max_file_kb,
            chunk_lines=args.chunk_lines,
            chunk_overlap_lines=args.chunk_overlap_lines,
            report_output=args.report_output,
        )
