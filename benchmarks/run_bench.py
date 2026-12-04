from __future__ import annotations

import argparse
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns
from types import TracebackType
from typing import Self

import numpy as np
import psutil
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table
from rich.text import Text

from benchmarks.synth_dataset import DEFAULT_SEED, generate_dataset
from omnilocal.config import AppConfig
from omnilocal.runtime import LocalRuntime
from omnilocal.schemas import SearchQuery

DEFAULT_REPORT = Path("benchmarks") / "latest_report.json"
_MB = 1_000_000
_WARMUPS = 10
_TARGET_MS = 50.0


class IndexBenchmark(BaseModel):
    indexed_files: int
    total_chunks: int
    duration_seconds: float
    files_per_second: float
    chunks_per_second: float
    rss_baseline_mb: float
    rss_peak_mb: float
    tracemalloc_peak_mb: float


class RetrievalBenchmark(BaseModel):
    warmup_queries: int
    measured_queries: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    target_ms: float
    status: str


class BenchmarkReport(BaseModel):
    seed: int
    num_files: int
    mock_embeddings: bool
    provider: str
    indexing: IndexBenchmark
    retrieval: RetrievalBenchmark


class _RssSampler:
    def __init__(self, interval_seconds: float = 0.005) -> None:
        self._process = psutil.Process()
        self._stop = Event()
        self._interval = interval_seconds
        self._thread = Thread(target=self._sample, name="benchmark-rss")
        self.baseline = self._process.memory_info().rss
        self.peak = self.baseline

    def _sample(self) -> None:
        while not self._stop.wait(self._interval):
            self.peak = max(self.peak, self._process.memory_info().rss)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._process.memory_info().rss)


def _index(runtime: LocalRuntime, root: Path) -> IndexBenchmark:
    traced_elsewhere = tracemalloc.is_tracing()
    if not traced_elsewhere:
        tracemalloc.start()
    try:
        with _RssSampler() as rss:
            start = perf_counter_ns()
            runtime.index(root)
            seconds = max((perf_counter_ns() - start) / 1_000_000_000, 1e-9)
            _, python_peak = tracemalloc.get_traced_memory()
    finally:
        if not traced_elsewhere:
            tracemalloc.stop()
    counts = runtime.manifest.stats()
    return IndexBenchmark(
        indexed_files=counts.indexed_files,
        total_chunks=counts.total_chunks,
        duration_seconds=seconds,
        files_per_second=counts.indexed_files / seconds,
        chunks_per_second=counts.total_chunks / seconds,
        rss_baseline_mb=rss.baseline / _MB,
        rss_peak_mb=rss.peak / _MB,
        tracemalloc_peak_mb=python_peak / _MB,
    )


def _retrieve(
    runtime: LocalRuntime, topics: tuple[str, ...], query_count: int
) -> RetrievalBenchmark:
    queries = [SearchQuery(query=topic, limit=10) for topic in topics]
    for index in range(_WARMUPS):
        runtime.search(queries[index % len(queries)])
    samples = []
    for index in range(query_count):
        query = queries[index % len(queries)]
        start = perf_counter_ns()
        runtime.search(query)
        samples.append((perf_counter_ns() - start) / 1_000_000)

    p50, p95, p99 = (float(value) for value in np.percentile(samples, [50, 95, 99]))
    return RetrievalBenchmark(
        warmup_queries=_WARMUPS,
        measured_queries=query_count,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        target_ms=_TARGET_MS,
        status="PASS" if p99 < _TARGET_MS else "WARN",
    )


def run_benchmark(
    *,
    num_files: int = 200,
    queries: int = 100,
    mock_embeddings: bool = False,
    config: AppConfig | None = None,
    report_path: Path = DEFAULT_REPORT,
    seed: int = DEFAULT_SEED,
) -> BenchmarkReport:
    if min(num_files, queries) < 1:
        raise ValueError("num_files and queries must be positive")
    source_config = config if config is not None else AppConfig()
    with TemporaryDirectory(prefix="omnilocal-bench-") as temporary:
        work = Path(temporary)
        root = work / "dataset"
        topics = generate_dataset(root, num_files, seed=seed)
        isolated_config = source_config.model_copy(update={"cache_dir": work / "cache"})
        with LocalRuntime(
            isolated_config, mock_embeddings=mock_embeddings, model_config=source_config
        ) as runtime:
            runtime.prepare()
            indexing = _index(runtime, root)
            retrieval = _retrieve(runtime, topics, queries)
            report = BenchmarkReport(
                seed=seed,
                num_files=num_files,
                mock_embeddings=mock_embeddings,
                provider=runtime.provider,
                indexing=indexing,
                retrieval=retrieval,
            )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def print_report(console: Console, report: BenchmarkReport, report_path: Path) -> None:
    table = Table(title="Omnilocal Benchmark")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("Target")
    indexing, retrieval = report.indexing, report.retrieval
    table.add_row("Provider", report.provider)
    table.add_row("Indexed files", str(indexing.indexed_files))
    table.add_row("Chunks", str(indexing.total_chunks))
    table.add_row("Index time", f"{indexing.duration_seconds:.3f} s")
    table.add_row("Index throughput", f"{indexing.files_per_second:.2f} files/sec")
    table.add_row("Chunk throughput", f"{indexing.chunks_per_second:.2f} chunks/sec")
    table.add_row("Peak RSS", f"{indexing.rss_peak_mb:.2f} MB")
    table.add_row("Peak Python allocations", f"{indexing.tracemalloc_peak_mb:.2f} MB")
    table.add_row("Measured queries", str(retrieval.measured_queries))
    for name, value in (
        ("P50", retrieval.p50_ms),
        ("P95", retrieval.p95_ms),
        ("P99", retrieval.p99_ms),
    ):
        status = "PASS" if value < retrieval.target_ms else "WARN"
        style = "green" if status == "PASS" else "yellow"
        table.add_row(
            name,
            f"{value:.3f} ms",
            Text(f"{status} < {retrieval.target_ms:g} ms", style=style),
        )
    console.print(table)
    console.print(Text(f"Report: {report_path.resolve()}"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the local indexing and hybrid retrieval pipeline"
    )
    parser.add_argument("--num-files", type=int, default=200)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--mock-embeddings", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    config = AppConfig.from_yaml(args.config) if args.config else AppConfig()
    report = run_benchmark(
        num_files=args.num_files,
        queries=args.queries,
        mock_embeddings=args.mock_embeddings,
        config=config,
        report_path=args.output,
    )
    print_report(Console(), report, args.output)


if __name__ == "__main__":
    main()
