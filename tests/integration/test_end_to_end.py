from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pymupdf as fitz
import pytest
from PIL import Image

from omnilocal.config import AppConfig
from omnilocal.inference.engine import (
    EmbeddingEngine,
    FloatMatrix,
    VisionEmbeddingEngine,
)
from omnilocal.retrieval.hybrid_retriever import RRFHybridRetriever
from omnilocal.schemas import DocumentChunk, Modality, SearchQuery
from omnilocal.storage.indexer import IncrementalIndexer
from omnilocal.storage.manifest_store import FileState, ManifestStore
from omnilocal.storage.vector_store import TEXT_TABLE, VISION_TABLE, LanceVectorStore


@pytest.fixture
def indexer(
    tmp_path: Path,
    text_engine: EmbeddingEngine,
    vision_engine: VisionEmbeddingEngine,
) -> IncrementalIndexer:
    config = AppConfig(cache_dir=tmp_path / "缓存", pdf_max_image_dim=64)
    manifest = ManifestStore(config.cache_dir / "manifest.sqlite", config)
    vectors = LanceVectorStore(
        config, text_dim=text_engine.dimension, vision_dim=vision_engine.dimension
    )
    return IncrementalIndexer(manifest, vectors, text_engine, vision_engine)


def _retriever(indexer: IncrementalIndexer) -> RRFHybridRetriever:
    return RRFHybridRetriever(
        indexer.manifest, indexer.vectors, indexer.text_engine, indexer.vision_engine
    )


def test_full_pipeline_update_and_delete(
    tmp_path: Path, indexer: IncrementalIndexer
) -> None:
    root = tmp_path / "资料 目录"
    root.mkdir()
    code = root / "users.py"
    pdf = root / "reader's guide.pdf"
    image = root / "头像.png"
    code.write_text("def getUserById():\n    return '用户检索'\n", encoding="utf-8")
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Operations handbook")
        document.save(pdf)
    with Image.new("RGB", (60, 30), "red") as picture:
        picture.save(image)

    paths = sorted(path.resolve() for path in [code, pdf, image])
    with patch.object(
        indexer.vectors, "replace_files", wraps=indexer.vectors.replace_files
    ) as flush:
        assert indexer.sync(root) == (paths, [], [])
    flush.assert_called_once()
    assert flush.call_args.args[0] == paths
    retriever = _retriever(indexer)
    hits = retriever.retrieve(SearchQuery(query="getUserById 用户", limit=6))
    assert hits[0].chunk.modality == Modality.CODE
    assert {"bm25", TEXT_TABLE}.issubset(hits[0].channel_ranks)
    assert hits[0].chunk.vector_dim == indexer.text_engine.dimension
    assert all(hit.chunk.vector is None for hit in hits)
    assert {hit.chunk.modality for hit in hits} == set(Modality)
    visual_hits = retriever.retrieve(
        SearchQuery(
            query="avatar", modalities=(Modality.IMAGE, Modality.PDF_PAGE_IMAGE)
        )
    )
    assert {hit.chunk.modality for hit in visual_hits} == {
        Modality.IMAGE,
        Modality.PDF_PAGE_IMAGE,
    }
    assert all(set(hit.channel_ranks) == {VISION_TABLE} for hit in visual_hits)
    pdf_ids = {
        hit.chunk.chunk_id
        for hit in hits
        if hit.chunk.file_path == pdf.resolve().as_posix()
    }
    thumbnails = [
        hit.chunk.thumbnail_path
        for hit in visual_hits
        if hit.chunk.modality == Modality.PDF_PAGE_IMAGE
    ]
    assert len(pdf_ids) == 2
    assert all(path is not None and path.exists() for path in thumbnails)

    with (
        patch.object(
            indexer.manifest, "parse_file", wraps=indexer.manifest.parse_file
        ) as parse,
        patch.object(
            indexer.text_engine, "encode_texts", wraps=indexer.text_engine.encode_texts
        ) as infer,
    ):
        assert indexer.sync(root) == ([], [], [])
        parse.assert_not_called()
        infer.assert_not_called()

    old_code = hits[0].chunk.chunk_id
    code.write_text("def replaceRecord():\n    return '新记录'\n", encoding="utf-8")
    assert indexer.sync(root) == ([], [code.resolve()], [])
    [text_query] = indexer.text_engine.encode_texts(["replaceRecord"])
    assert old_code not in {
        hit.chunk_id for hit in indexer.vectors.search(TEXT_TABLE, text_query)
    }
    assert indexer.manifest.get_chunks([old_code]) == {}

    pdf.unlink()
    assert indexer.sync(root) == ([], [], [pdf.resolve()])
    assert indexer.manifest.get_chunks(pdf_ids) == {}
    assert not indexer.manifest.search("Operations")
    [vision_query] = indexer.vision_engine.encode_texts(["avatar"])
    for table, vector in ((TEXT_TABLE, text_query), (VISION_TABLE, vision_query)):
        assert not pdf_ids.intersection(
            hit.chunk_id for hit in indexer.vectors.search(table, vector)
        )
    assert all(path is not None and not path.exists() for path in thumbnails)
    with closing(sqlite3.connect(indexer.manifest.db_path)) as connection:
        for table in ("files_manifest", "chunks_meta", "chunks_fts"):
            assert connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE file_path = ?",
                (pdf.resolve().as_posix(),),
            ).fetchone() == (0,)
    assert all(
        hit.chunk.file_path != pdf.resolve().as_posix()
        for hit in retriever.retrieve(SearchQuery(query="Operations"))
    )


def test_vector_write_failure_replays_committed_file_without_reembedding(
    tmp_path: Path, indexer: IncrementalIndexer
) -> None:
    source = tmp_path / "retry.py"
    source.write_text("def retryable(): pass\n", encoding="utf-8")
    with (
        patch.object(
            indexer.vectors,
            "replace_files",
            side_effect=OSError("injected Lance write failure"),
        ),
        pytest.raises(OSError, match="injected Lance"),
    ):
        indexer.sync(tmp_path)
    [hit] = indexer.manifest.search("retryable")
    assert hit.chunk.vector is not None
    assert indexer.manifest.pending_vector_paths() == [source.resolve()]
    assert indexer.vectors.search(TEXT_TABLE, hit.chunk.vector) == []

    with patch.object(
        indexer.text_engine,
        "encode_texts",
        side_effect=AssertionError("unexpected inference"),
    ):
        assert indexer.sync(tmp_path) == ([], [], [])
    assert indexer.manifest.pending_vector_paths() == []
    [restored] = indexer.vectors.search(TEXT_TABLE, hit.chunk.vector)
    assert restored.chunk_id == hit.chunk.chunk_id
    [persisted] = indexer.manifest.search("retryable")
    assert persisted.chunk.vector is None
    assert persisted.chunk.vector_dim == indexer.text_engine.dimension
    with closing(sqlite3.connect(indexer.manifest.db_path)) as connection:
        assert connection.execute(
            "SELECT json_type(payload_json, '$.vector') FROM chunks_meta"
        ).fetchone() == ("null",)

    source.unlink()
    with (
        patch.object(
            indexer.vectors,
            "replace_files",
            side_effect=OSError("injected delete failure"),
        ),
        pytest.raises(OSError, match="injected delete"),
    ):
        indexer.sync(tmp_path)
    assert indexer.manifest.pending_vector_paths() == [source.resolve()]
    # A stale Lance row is invisible in hybrid results without a current SQLite payload.
    assert _retriever(indexer).retrieve(SearchQuery(query="retryable")) == []
    assert indexer.sync(tmp_path) == ([], [], [])
    assert indexer.vectors.search(TEXT_TABLE, hit.chunk.vector) == []


def test_phase_one_upgrade_and_inference_without_sqlite_write_lock(
    tmp_path: Path, indexer: IncrementalIndexer
) -> None:
    source = tmp_path / "legacy.py"
    source.write_text("def legacy(): pass\n", encoding="utf-8")
    indexer.manifest.sync(tmp_path)
    [old] = indexer.manifest.search("legacy")
    assert old.chunk.vector is None
    original_encode = indexer.text_engine.encode_texts

    def encode(texts: Sequence[str]) -> FloatMatrix:
        with closing(
            sqlite3.connect(indexer.manifest.db_path, timeout=0)
        ) as connection:
            connection.execute("BEGIN IMMEDIATE")
        return original_encode(texts)

    with (
        patch.object(
            indexer.text_engine, "encode_texts", side_effect=encode
        ) as encode_spy,
        patch(
            "omnilocal.storage.manifest_store.compute_file_sha256",
            side_effect=AssertionError("unexpected hash"),
        ),
    ):
        assert indexer.sync(tmp_path) == ([], [source.resolve()], [])
    encode_spy.assert_called_once()
    [new] = indexer.manifest.search("legacy")
    assert new.chunk.chunk_id == old.chunk.chunk_id
    assert new.chunk.vector is None
    assert new.chunk.vector_dim == indexer.text_engine.dimension


def test_shutdown_commits_completed_files_and_resumes_pending_files(
    tmp_path: Path,
    indexer: IncrementalIndexer,
) -> None:
    root = tmp_path / "files"
    root.mkdir()
    a = root / "a.py"
    b = root / "b.py"
    a.write_text("def alpha(): pass\n", encoding="utf-8")
    b.write_text("def beta(): pass\n", encoding="utf-8")
    stop = Event()
    original_upsert = indexer.manifest.upsert_file_chunks

    def upsert_and_stop(
        state: FileState,
        chunks: Sequence[DocumentChunk],
        *,
        with_embeddings: bool = False,
    ) -> None:
        original_upsert(state, chunks, with_embeddings=with_embeddings)
        stop.set()

    with patch.object(
        indexer.manifest, "upsert_file_chunks", side_effect=upsert_and_stop
    ):
        assert indexer.sync(root, shutdown_event=stop) == ([a.resolve()], [], [])
        assert indexer.sync(root, shutdown_event=stop) == ([], [], [])
    assert indexer.manifest.search("alpha")
    assert not indexer.manifest.search("beta")
    assert indexer.manifest.pending_vector_paths() == []
    [query] = indexer.text_engine.encode_texts(["alpha"])
    assert indexer.vectors.search(TEXT_TABLE, query)
    assert indexer.sync(root) == ([b.resolve()], [], [])


def test_existing_manifest_strips_only_vectors_already_flushed(
    tmp_path: Path, indexer: IncrementalIndexer
) -> None:
    root = tmp_path / "files"
    root.mkdir()
    first = root / "first.py"
    second = root / "second.py"
    first.write_text("def first(): pass\n", encoding="utf-8")
    second.write_text("def second(): pass\n", encoding="utf-8")
    first_state, second_state = indexer.manifest.plan_sync(root).added
    for state in (first_state, second_state):
        chunks = indexer.manifest.parse_file(state)
        [chunk] = chunks
        [vector] = indexer.text_engine.encode_texts([chunk.content])
        chunk.vector = vector.tolist()
        chunk.vector_dim = indexer.text_engine.dimension
        indexer.manifest.upsert_file_chunks(state, chunks, with_embeddings=True)
    # Simulate a manifest from before flushed vectors were removed.
    with closing(sqlite3.connect(indexer.manifest.db_path)) as connection, connection:
        connection.execute("PRAGMA user_version = 0")
        connection.execute(
            "DELETE FROM pending_vector_files WHERE file_path = ?",
            (first_state.path.as_posix(),),
        )
    manifest = ManifestStore(indexer.manifest.db_path, indexer.manifest.config)
    [flushed] = manifest.search("first")
    [pending] = manifest.search("second")
    assert flushed.chunk.vector is None
    assert flushed.chunk.vector_dim == indexer.text_engine.dimension
    assert pending.chunk.vector is not None
    assert manifest.pending_vector_paths() == [second_state.path]


def test_batch_replay_keeps_payloads_until_lance_write_is_acknowledged(
    tmp_path: Path, indexer: IncrementalIndexer
) -> None:
    paths = [tmp_path / "alpha.py", tmp_path / "beta.py"]
    for path in paths:
        path.write_text(f"def {path.stem}(): pass\n", encoding="utf-8")
    original_replace = indexer.vectors.replace_files

    def write_then_fail(
        active: Sequence[Path], chunks: Sequence[DocumentChunk]
    ) -> None:
        original_replace(active, chunks)
        raise OSError("interrupted after writing vectors")

    with (
        patch.object(indexer.vectors, "replace_files", side_effect=write_then_fail),
        pytest.raises(OSError, match="interrupted after writing"),
    ):
        indexer.sync(tmp_path)

    expected = [path.resolve() for path in paths]
    assert indexer.manifest.pending_vector_paths() == expected
    before = indexer.manifest.search("alpha beta")
    assert len(before) == 2 and all(hit.chunk.vector is not None for hit in before)

    with (
        patch.object(
            indexer.vectors, "replace_files", wraps=original_replace
        ) as replay,
        patch.object(indexer.text_engine, "encode_texts") as encode,
    ):
        assert indexer.sync(tmp_path) == ([], [], [])
    replay.assert_called_once()
    assert replay.call_args.args[0] == expected
    encode.assert_not_called()

    assert indexer.manifest.pending_vector_paths() == []
    after = indexer.manifest.get_chunks(hit.chunk.chunk_id for hit in before)
    assert len(after) == 2 and all(chunk.vector is None for chunk in after.values())
    [query] = indexer.text_engine.encode_texts(["alpha beta"])
    matches = indexer.vectors.search(TEXT_TABLE, query)
    assert len(matches) == 2 and {match.chunk_id for match in matches} == set(after)
