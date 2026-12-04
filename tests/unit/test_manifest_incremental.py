from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pymupdf as fitz
import pytest
from PIL import Image

from omnilocal.config import AppConfig
from omnilocal.parsers.base import compute_file_sha256
from omnilocal.parsers.code_parser import CodeParser
from omnilocal.parsers.image_parser import ImageParser
from omnilocal.retrieval.tokenizer_fts import tokenize_fts
from omnilocal.schemas import DocumentChunk, Modality, SearchQuery
from omnilocal.storage.manifest_store import ManifestStore


def _table_counts(database: Path) -> tuple[int, int, int]:
    with closing(sqlite3.connect(database)) as connection:
        return (
            connection.execute("SELECT count(*) FROM files_manifest").fetchone()[0],
            connection.execute("SELECT count(*) FROM chunks_meta").fetchone()[0],
            connection.execute("SELECT count(*) FROM chunks_fts").fetchone()[0],
        )


def test_full_index_then_incremental_update_and_delete(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    source = root / "source.py"
    source.write_text("def obsolete():\n    return 1\n", encoding="utf-8")
    root = root.resolve()
    source = source.resolve()
    config = AppConfig(cache_dir=tmp_path / "cache")
    database = tmp_path / "manifest.sqlite"
    parser = CodeParser(config)
    store = ManifestStore(database, config, [parser])

    assert store.compute_diff(root) == ([source], [], [])
    assert store.sync(root) == ([source], [], [])
    assert _table_counts(database) == (1, 1, 1)
    [before] = store.search("obsolete")

    with (
        patch.object(parser, "parse", wraps=parser.parse) as parse,
        patch(
            "omnilocal.storage.manifest_store.compute_file_sha256",
            wraps=compute_file_sha256,
        ) as digest,
    ):
        assert store.sync(root) == ([], [], [])
        digest.assert_not_called()
        parse.assert_not_called()

        before_touch = source.stat()
        os.utime(
            source,
            ns=(before_touch.st_atime_ns, before_touch.st_mtime_ns + 2_000_000_000),
        )
        assert store.sync(root) == ([], [], [])
        digest.assert_called_once_with(source)
        parse.assert_not_called()
        digest.reset_mock()
        assert store.sync(root) == ([], [], [])
        digest.assert_not_called()

        source.write_text("def replacement():\n    return 123\n", encoding="utf-8")
        assert store.compute_diff(root) == ([], [source], [])
        assert store.sync(root) == ([], [source], [])
        parse.assert_called_once_with(source, sha256=compute_file_sha256(source))

    assert store.search("obsolete") == []
    [after] = store.search("replacement")
    assert before.chunk.chunk_id != after.chunk.chunk_id
    assert _table_counts(database) == (1, 1, 1)
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []

    source.unlink()
    assert store.compute_diff(root) == ([], [], [source])
    assert store.sync(root) == ([], [], [source])
    assert _table_counts(database) == (0, 0, 0)
    assert store.search("replacement") == []


def test_bm25_search_for_chinese_and_identifiers(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "service.py").write_text(
        'def getUserById():\n    return "用户检索成功 user_profile"\n', encoding="utf-8"
    )
    (root / "other.py").write_text(
        'def getSettingsById():\n    return "系统检索"\n', encoding="utf-8"
    )
    assert tokenize_fts("getUserById") == "get user by id getuserbyid"
    assert tokenize_fts("user_profile") == "user profile userprofile"
    assert tokenize_fts("用户检索") == "用 户 检 索 用户 户检 检索"

    store = ManifestStore(tmp_path / "manifest.sqlite", AppConfig(cache_dir=tmp_path))
    store.sync(root)
    for query in (
        "用户检索",
        "getUserById",
        "getuserbyid",
        "user profile",
        "getUserById 用户",
    ):
        hits = store.search(query)
        assert Path(hits[0].chunk.file_path).name == "service.py"
        assert [hit.score for hit in hits] == sorted(hit.score for hit in hits)
    assert store.search(SearchQuery(query="用户", modalities=(Modality.IMAGE,))) == []
    assert len(store.search(SearchQuery(query="检索", limit=1))) == 1


def test_failed_replacement_rolls_back_manifest_and_fts(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    first = root / "first.py"
    second = root / "second.py"
    first.write_text("def originalFirst(): pass\n", encoding="utf-8")
    second.write_text("def originalSecond(): pass\n", encoding="utf-8")
    config = AppConfig(cache_dir=tmp_path / "cache")
    parser = CodeParser(config)
    store = ManifestStore(tmp_path / "manifest.sqlite", config, [parser])
    store.sync(root)

    first.write_text("def changedAlpha(): return 100\n", encoding="utf-8")
    second.write_text("def changedBeta(): return 200\n", encoding="utf-8")
    with (
        patch.object(
            parser, "parse", side_effect=[parser.parse(first), OSError("read failed")]
        ),
        pytest.raises(OSError, match="read failed"),
    ):
        store.sync(root)

    assert store.search("originalfirst")
    assert store.search("originalsecond")
    assert store.search("changedalpha") == []
    assert store.sync(root) == ([], [first.resolve(), second.resolve()], [])


def test_sibling_root_is_not_deleted(tmp_path: Path) -> None:
    first = tmp_path / "project"
    second = tmp_path / "project-other"
    first.mkdir()
    second.mkdir()
    (first / "first.py").write_text("def first(): pass\n", encoding="utf-8")
    (second / "second.py").write_text("def second(): pass\n", encoding="utf-8")
    store = ManifestStore(tmp_path / "manifest.sqlite", AppConfig(cache_dir=tmp_path))
    store.sync(first)
    store.sync(second)
    assert store.sync(first) == ([], [], [])
    assert store.search("second")


def test_size_limit_controls_parsing_and_can_be_changed(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    source = root / "large.py"
    source.write_text("def allowed(): pass\n#" + " " * (1024**2), encoding="utf-8")
    database = tmp_path / "manifest.sqlite"
    config = AppConfig(cache_dir=tmp_path, max_file_size_mb=1)
    parser = CodeParser(config)
    store = ManifestStore(database, config, [parser])
    with patch.object(parser, "parse", wraps=parser.parse) as parse:
        assert store.sync(root) == ([source.resolve()], [], [])
        parse.assert_not_called()
    assert _table_counts(database) == (1, 0, 0)

    larger_config = AppConfig(cache_dir=tmp_path, max_file_size_mb=2)
    store = ManifestStore(database, larger_config)
    assert store.sync(root) == ([], [source.resolve()], [])
    assert store.search("allowed")


def test_scan_ignores_default_directories_at_any_depth(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    for ignored in (root / ".git", root / "frontend" / "node_modules", root / ".venv"):
        ignored.mkdir(parents=True)
        (ignored / "ignored.py").write_text("def ignored(): pass\n", encoding="utf-8")
    source = root / "frontend" / "app.py"
    source.write_text("def visible(): pass\n", encoding="utf-8")
    store = ManifestStore(
        tmp_path / "manifest.sqlite", AppConfig(cache_dir=tmp_path / "cache")
    )

    assert list(store._scan(root.resolve())) == [source.resolve()]
    assert store.sync(root) == ([source.resolve()], [], [])
    assert not store.search("ignored")
    assert store.search("visible")


def test_media_update_and_source_deletion_remove_old_thumbnails(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    image_path = root / "sample.png"
    pdf_path = root / "sample.pdf"
    with Image.new("RGB", (16, 16), "red") as image:
        image.save(image_path)
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "searchable")
        document.save(pdf_path)

    config = AppConfig(cache_dir=tmp_path / "cache", pdf_max_image_dim=32)
    thumbnails = config.cache_dir / "thumbnails"
    database = tmp_path / "manifest.sqlite"
    store = ManifestStore(database, config)
    store.sync(root)
    old_thumbnails = set(thumbnails.iterdir())
    assert len(old_thumbnails) == 2

    with Image.new("RGB", (32, 16), "blue") as image:
        image.save(image_path)
    assert store.sync(root) == ([], [image_path.resolve()], [])
    current = set(thumbnails.iterdir())
    assert len(current) == 2
    assert len(old_thumbnails & current) == 1

    image_path.unlink()
    pdf_path.unlink()
    assert store.sync(root) == (
        [],
        [],
        sorted([image_path.resolve(), pdf_path.resolve()]),
    )
    assert list(thumbnails.iterdir()) == []
    assert _table_counts(database) == (0, 0, 0)


def test_public_batch_interfaces_and_thumbnail_reuse(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    source = root / "image.png"
    with Image.new("RGB", (16, 16), "red") as image:
        image.save(source)
    config = AppConfig(cache_dir=tmp_path / "cache")
    store = ManifestStore(tmp_path / "manifest.sqlite", config)
    [state] = store.plan_sync(root).added
    chunks = ImageParser(config).parse(source, sha256=state.sha256)
    [chunk] = chunks
    assert chunk.file_sha256 == state.sha256
    thumbnail = chunk.thumbnail_path
    assert thumbnail is not None
    store.upsert_file_chunks(state, chunks)
    store.upsert_file_chunks(state, chunks)
    assert thumbnail.is_file()

    # A failed replacement must keep its predecessor's thumbnail and rows.
    conflicting_chunk = chunk.model_copy(update={"file_path": "another-file.png"})
    with pytest.raises(ValueError, match="another file"):
        store.upsert_file_chunks(state, [conflicting_chunk])
    assert thumbnail.is_file()
    assert _table_counts(store.db_path) == (1, 1, 0)

    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    plan = store.plan_sync(root)
    assert len(plan.touched) == 1
    store.mark_touched(plan.touched)
    assert store.plan_sync(root).touched == []
    store.delete_files([source])
    assert not thumbnail.exists()
    assert _table_counts(store.db_path) == (0, 0, 0)


def test_shutdown_finishes_current_file_and_leaves_other_updates_pending(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    first = root / "a.py"
    second = root / "b.py"
    first.write_text("def originalalpha(): pass\n", encoding="utf-8")
    second.write_text("def originalbeta(): pass\n", encoding="utf-8")
    config = AppConfig(cache_dir=tmp_path / "cache")
    parser = CodeParser(config)
    store = ManifestStore(tmp_path / "manifest.sqlite", config, [parser])
    store.sync(root)

    first.write_text("def changedalpha(): return 100\n", encoding="utf-8")
    second.write_text("def changedbeta(): return 200\n", encoding="utf-8")
    stop = Event()
    original_parse = parser.parse

    def parse_and_stop(path: Path, *, sha256: str | None = None) -> list[DocumentChunk]:
        chunks = original_parse(path, sha256=sha256)
        stop.set()
        return chunks

    with patch.object(parser, "parse", side_effect=parse_and_stop) as parse:
        assert store.sync(root, shutdown_event=stop) == ([], [first.resolve()], [])
        parse.assert_called_once_with(
            first.resolve(), sha256=compute_file_sha256(first)
        )
        assert store.sync(root, shutdown_event=stop) == ([], [], [])
        assert parse.call_count == 1

    assert store.search("changedalpha")
    assert store.search("originalbeta")
    assert not store.search("originalalpha")
    assert not store.search("changedbeta")
    assert _table_counts(store.db_path) == (2, 2, 2)
    assert store.sync(root) == ([], [second.resolve()], [])
    assert store.search("changedbeta")


def test_shutdown_during_diff_cannot_delete_unvisited_files(tmp_path: Path) -> None:
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("def alpha(): pass\n", encoding="utf-8")
    b.write_text("def beta(): pass\n", encoding="utf-8")
    store = ManifestStore(
        tmp_path / "manifest.sqlite", AppConfig(cache_dir=tmp_path / "cache")
    )
    store.sync(tmp_path)
    a.write_text("def alpha_new(): return 100\n", encoding="utf-8")
    stop = Event()

    def hash_and_stop(path: Path) -> str:
        stop.set()
        return compute_file_sha256(path)

    with patch(
        "omnilocal.storage.manifest_store.compute_file_sha256",
        side_effect=hash_and_stop,
    ):
        assert store.sync(tmp_path, shutdown_event=stop) == ([], [], [])
    assert store.search("beta")
    assert _table_counts(store.db_path) == (2, 2, 2)
