from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from benchmarks.run_bench import BenchmarkReport
from benchmarks.synth_dataset import generate_dataset
from omnilocal.cli import app

runner = CliRunner()


def test_index_search_and_status_share_mock_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "150")
    root = tmp_path / "源 文件"
    root.mkdir()
    (root / "catalog.py").write_text(
        "def catalog():\n    return 'inventory'\n", encoding="utf-8"
    )
    cache = tmp_path / "cache"
    config = tmp_path / "custom.yaml"
    config.write_text(f"cache_dir: '{cache.as_posix()}'\n", encoding="utf-8")
    flags = ["--config", str(config)]

    indexed = runner.invoke(app, ["index", str(root), "--mock-embeddings", *flags])
    assert indexed.exit_code == 0, indexed.output
    for label in (
        "Index summary",
        "Added files",
        "Updated files",
        "Deleted files",
        "Total chunks",
        "Elapsed",
        "MockEmbeddingEngine",
    ):
        assert label in indexed.output

    result = runner.invoke(
        app, ["search", "inventory", "--top-k", "3", "--modality", "code", *flags]
    )
    assert result.exit_code == 0, result.output
    for label in (
        "RRF",
        "bm25 #1",
        "text_vectors #1",
        "catalog.py",
        "Lines 1–2",
        "inventory",
    ):
        assert label in result.output

    again = runner.invoke(app, ["index", str(root), *flags])
    assert again.exit_code == 0, again.output
    assert "MockEmbeddingEngine" in again.output

    state = runner.invoke(app, ["status", *flags])
    assert state.exit_code == 0, state.output
    for label in (
        "Hardware route",
        "Indexed files",
        "Chunks · code",
        "Chunks · pdf_text",
        "Disk usage",
        "MockEmbeddingEngine",
    ):
        assert label in state.output


def test_serve_explicitly_uses_asyncio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMNILOCAL_CACHE_DIR", str(tmp_path))
    with patch("omnilocal.cli.uvicorn.run") as serve:
        result = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "8766"])
    assert result.exit_code == 0, result.output
    serve.assert_called_once()
    assert serve.call_args.kwargs == {
        "host": "127.0.0.1",
        "port": 8766,
        "loop": "asyncio",
    }


def test_bench_cli_runs_thirty_files_and_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMNILOCAL_CACHE_DIR", str(tmp_path / "real-cache"))
    result = runner.invoke(
        app, ["bench", "--mock-embeddings", "--num-files", "30", "--queries", "30"]
    )
    assert result.exit_code == 0, result.output
    for label in (
        "Benchmark",
        "P50",
        "P95",
        "P99",
        "files/sec",
        "chunks/sec",
        "Peak RSS",
        "latest_report.json",
    ):
        assert label in result.output
    report = BenchmarkReport.model_validate_json(
        (tmp_path / "benchmarks" / "latest_report.json").read_text(encoding="utf-8")
    )
    assert report.mock_embeddings and report.num_files == 30
    assert report.indexing.indexed_files == 30 and report.indexing.total_chunks > 30
    assert report.indexing.duration_seconds > 0
    assert (
        report.indexing.files_per_second > 0 and report.indexing.chunks_per_second > 0
    )
    assert report.indexing.rss_peak_mb >= report.indexing.rss_baseline_mb > 0
    assert report.indexing.tracemalloc_peak_mb > 0
    assert (
        report.retrieval.measured_queries == 30
        and report.retrieval.warmup_queries == 10
    )
    assert (
        0
        <= report.retrieval.p50_ms
        <= report.retrieval.p95_ms
        <= report.retrieval.p99_ms
    )
    assert report.retrieval.target_ms == 50
    expected = (
        "PASS" if report.retrieval.p99_ms < report.retrieval.target_ms else "WARN"
    )
    assert report.retrieval.status == expected and expected in result.output
    assert not (tmp_path / "real-cache").exists()


def test_synthetic_dataset_reproducibly_covers_all_formats(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert generate_dataset(first, 6) == generate_dataset(second, 6)

    def contents(directory: Path) -> dict[str, str]:
        return {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.iterdir()
        }

    assert contents(first) == contents(second)
    assert {path.suffix for path in first.iterdir()} == {
        ".py",
        ".cpp",
        ".ts",
        ".js",
        ".pdf",
        ".png",
    }
