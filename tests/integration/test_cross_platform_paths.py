from __future__ import annotations

import os
import signal
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from omnilocal.config import AppConfig
from omnilocal.lifecycle import GracefulShutdown
from omnilocal.parsers.code_parser import CodeParser
from omnilocal.storage.manifest_store import ManifestStore


def test_unicode_and_space_paths_share_the_same_manifest_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "项目 根目录"
    root.mkdir()
    source = root / "用户 模块.py"
    source.write_text("def getUser():\n    return '用户'\n", encoding="utf-8")
    config = AppConfig(cache_dir=root / "缓存 目录")
    database = root / "索引 数据.sqlite"
    monkeypatch.chdir(tmp_path)
    relative_source = Path(root.name) / source.name

    [chunk] = CodeParser(config).parse(relative_source)
    store = ManifestStore(database, config)
    assert store.sync(Path(root.name)) == ([source.resolve()], [], [])
    assert chunk.file_path == source.resolve().as_posix()
    [hit] = store.search("用户")
    assert hit.chunk.file_path == chunk.file_path
    assert hit.chunk.chunk_id == chunk.chunk_id
    with closing(sqlite3.connect(database)) as connection:
        for table in ("files_manifest", "chunks_meta", "chunks_fts"):
            assert (
                connection.execute(f"SELECT file_path FROM {table}").fetchone()[0]
                == chunk.file_path
            )


def test_default_yaml(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config = AppConfig.from_yaml(root / "config.default.yaml")
    assert config.cache_dir.is_absolute()
    assert config.max_file_size_mb == 10
    assert config.fallback_chunk_lines == 60
    assert config.fallback_overlap_lines == 10
    assert config.pdf_max_image_dim == 1024

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(
        "fallback_chunk_lines: 10\nfallback_overlap_lines: 10\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be smaller"):
        AppConfig.from_yaml(invalid)


def test_shutdown_event_and_signal_restoration() -> None:
    previous_interrupt = signal.getsignal(signal.SIGINT)
    secondary = (
        signal.SIGTERM if os.name == "posix" else getattr(signal, "SIGBREAK", None)
    )
    previous_secondary = signal.getsignal(secondary) if secondary is not None else None
    with GracefulShutdown() as shutdown:
        assert not shutdown.event.is_set()
        signal.raise_signal(signal.SIGINT)
        assert shutdown.event.wait(timeout=1)
        if secondary is not None:
            shutdown.event.clear()
            handler = signal.getsignal(secondary)
            assert callable(handler)
            handler(secondary, None)
            assert shutdown.event.is_set()

    assert signal.getsignal(signal.SIGINT) == previous_interrupt
    if secondary is not None:
        assert signal.getsignal(secondary) == previous_secondary
