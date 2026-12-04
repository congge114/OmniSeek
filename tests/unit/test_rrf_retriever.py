from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from omnilocal.config import AppConfig
from omnilocal.inference import engine
from omnilocal.inference.engine import (
    EmbeddingEngine,
    VisionEmbeddingEngine,
    run_with_oom_backoff,
)
from omnilocal.retrieval.hybrid_retriever import RRFHybridRetriever
from omnilocal.schemas import DocumentChunk, EmbeddingSpace, Modality, SearchQuery
from omnilocal.storage.manifest_store import ManifestStore
from omnilocal.storage.vector_store import TEXT_TABLE, VISION_TABLE, LanceVectorStore


def test_rrf_rewards_agreement_between_independent_channels(
    tmp_path: Path, text_engine: EmbeddingEngine, vision_engine: VisionEmbeddingEngine
) -> None:
    config = AppConfig(cache_dir=tmp_path)
    manifest = ManifestStore(tmp_path / "manifest.sqlite", config)
    vectors = LanceVectorStore(
        config, text_dim=text_engine.dimension, vision_dim=vision_engine.dimension
    )
    [target] = text_engine.encode_texts(["target"])
    texts = {
        "combined": ("target target target", np.roll(target, 1)),
        "bm25_only": ("target accompanied by several unrelated words", None),
        "vector_only": ("other", target),
    }
    for stem in texts:
        (tmp_path / f"{stem}.py").write_text("pass", encoding="utf-8")
    for state in manifest.plan_sync(tmp_path).added:
        stem = state.path.stem
        content, vector = texts[stem]
        chunk = DocumentChunk(
            chunk_id=stem,
            file_path=state.path.as_posix(),
            file_sha256=state.sha256,
            modality=Modality.CODE,
            embedding_space=EmbeddingSpace.TEXT,
            content=content,
            vector=vector.tolist() if vector is not None else None,
        )
        manifest.upsert_file_chunks(state, [chunk], with_embeddings=True)
        manifest.flush_vector_file(state.path, vectors.replace_file)

    retriever = RRFHybridRetriever(manifest, vectors, text_engine, vision_engine)
    hits = retriever.retrieve(
        SearchQuery(query="target", rrf_k=10, modalities=(Modality.CODE,))
    )
    assert [hit.chunk.chunk_id for hit in hits] == [
        "combined",
        "vector_only",
        "bm25_only",
    ]
    assert hits[0].channel_ranks == {"bm25": 1, TEXT_TABLE: 2}
    assert hits[0].score == pytest.approx(1 / 11 + 1 / 12)
    assert hits[1].channel_ranks == {TEXT_TABLE: 1}
    assert hits[1].score == pytest.approx(1 / 11)
    assert hits[2].channel_ranks == {"bm25": 2}
    assert hits[0].snippet == "target target target"
    assert hits[0].chunk.file_sha256


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        RuntimeError("BFCArena allocation failed"),
        RuntimeError("out of memory"),
    ],
)
def test_oom_retries_smaller_batches_without_repeating_completed_items(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int] = []
    collections: list[bool] = []

    def process(items: Sequence[int]) -> tuple[int, ...]:
        sizes.append(len(items))
        if len(items) > 2:
            raise error
        return tuple(items)

    monkeypatch.setattr(engine.gc, "collect", lambda: collections.append(True))
    assert run_with_oom_backoff(list(range(7)), 4, process) == [
        (0, 1),
        (2, 3),
        (4, 5),
        (6,),
    ]
    assert sizes == [4, 2, 2, 2, 1]
    assert collections == [True]


def test_oom_and_other_errors_propagate_when_retry_cannot_help() -> None:
    def crash(items: Sequence[int]) -> None:
        raise MemoryError("cannot fit one item")

    with pytest.raises(MemoryError, match="cannot fit"):
        run_with_oom_backoff([1], 1, crash)

    def invalid(items: Sequence[int]) -> None:
        raise RuntimeError("unexpected input")

    with pytest.raises(RuntimeError, match="unexpected input"):
        run_with_oom_backoff([1, 2], 2, invalid)


def test_modalities_are_filtered_in_the_correct_vector_space(
    tmp_path: Path, text_engine: EmbeddingEngine, vision_engine: VisionEmbeddingEngine
) -> None:
    config = AppConfig(cache_dir=tmp_path)
    manifest = ManifestStore(tmp_path / "manifest.sqlite", config)
    vectors = LanceVectorStore(
        config, text_dim=text_engine.dimension, vision_dim=vision_engine.dimension
    )
    [text] = text_engine.encode_texts(["query"])
    [vision] = vision_engine.encode_texts(["query"])
    source = tmp_path / "sample.py"
    source.write_text("pass", encoding="utf-8")
    [state] = manifest.plan_sync(tmp_path).added
    chunks = [
        DocumentChunk(
            chunk_id=modality.value,
            file_path=state.path.as_posix(),
            modality=modality,
            embedding_space=space,
            vector=vector.tolist(),
            content=content,
            page_number=1 if modality is Modality.PDF_PAGE_IMAGE else None,
        )
        for modality, space, vector, content in (
            (Modality.CODE, EmbeddingSpace.TEXT, text, "query code"),
            (Modality.IMAGE, EmbeddingSpace.IMAGE, vision, ""),
            (Modality.PDF_PAGE_IMAGE, EmbeddingSpace.IMAGE, vision, ""),
        )
    ]
    manifest.upsert_file_chunks(state, chunks, with_embeddings=True)
    manifest.flush_vector_file(source.resolve(), vectors.replace_file)
    retriever = RRFHybridRetriever(manifest, vectors, text_engine, vision_engine)
    visual = retriever.retrieve(
        SearchQuery(query="query", modalities=(Modality.IMAGE, Modality.PDF_PAGE_IMAGE))
    )
    assert {hit.chunk.modality for hit in visual} == {
        Modality.IMAGE,
        Modality.PDF_PAGE_IMAGE,
    }
    assert all(
        set(hit.channel_ranks) == {VISION_TABLE} and hit.snippet for hit in visual
    )
    [code] = retriever.retrieve(SearchQuery(query="query", modalities=(Modality.CODE,)))
    assert set(code.channel_ranks) == {"bm25", TEXT_TABLE}
    assert code.chunk.modality is Modality.CODE
    with pytest.raises(ValueError, match="dimension"):
        vectors.search(TEXT_TABLE, vision)


def test_empty_vector_tables_skip_embedding_and_still_return_bm25(
    tmp_path: Path, text_engine: EmbeddingEngine, vision_engine: VisionEmbeddingEngine
) -> None:
    config = AppConfig(cache_dir=tmp_path)
    manifest = ManifestStore(tmp_path / "manifest.sqlite", config)
    vectors = LanceVectorStore(
        config, text_dim=text_engine.dimension, vision_dim=vision_engine.dimension
    )
    (tmp_path / "example.py").write_text("def keyword(): pass\n", encoding="utf-8")
    manifest.sync(tmp_path)
    retriever = RRFHybridRetriever(manifest, vectors, text_engine, vision_engine)
    with (
        patch.object(text_engine, "encode_texts") as text,
        patch.object(vision_engine, "encode_texts") as vision,
        patch.object(vectors, "search") as search,
    ):
        [hit] = retriever.retrieve(SearchQuery(query="keyword"))
        text.assert_not_called()
        vision.assert_not_called()
        search.assert_not_called()
    assert hit.channel_ranks == {"bm25": 1}
