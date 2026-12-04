from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Event

import numpy as np

from omnilocal.inference.engine import EmbeddingEngine, VisionEmbeddingEngine
from omnilocal.schemas import DocumentChunk, EmbeddingSpace
from omnilocal.storage.manifest_store import FileState, ManifestStore
from omnilocal.storage.vector_store import LanceVectorStore


class IncrementalIndexer:
    def __init__(
        self,
        manifest: ManifestStore,
        vectors: LanceVectorStore,
        text_engine: EmbeddingEngine,
        vision_engine: VisionEmbeddingEngine,
        *,
        files_per_batch: int = 8,
    ) -> None:
        if files_per_batch < 1:
            raise ValueError("files_per_batch must be positive")
        if text_engine.dimension != vectors.dimension(
            EmbeddingSpace.TEXT
        ) or vision_engine.dimension != vectors.dimension(EmbeddingSpace.IMAGE):
            raise ValueError(
                "Embedding engine dimensions must match their LanceDB tables"
            )
        self.manifest = manifest
        self.vectors = vectors
        self.text_engine = text_engine
        self.vision_engine = vision_engine
        self.files_per_batch = files_per_batch

    def sync(
        self,
        root_dir: Path,
        shutdown_event: Event | None = None,
        *,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[Path], list[Path], list[Path]]:
        stop = shutdown_event if shutdown_event is not None else Event()
        added: list[Path] = []
        updated: list[Path] = []
        deleted: list[Path] = []
        completed = (added, updated, deleted)
        if stop.is_set():
            return completed
        pending = self.manifest.pending_vector_paths()
        for offset in range(0, len(pending), self.files_per_batch):
            if stop.is_set():
                return completed
            self._flush(pending[offset : offset + self.files_per_batch])

        plan = self.manifest.plan_sync(
            root_dir, require_embeddings=True, shutdown_event=stop
        )
        total = (
            len(plan.added) + len(plan.updated) + len(plan.deleted) + len(plan.touched)
        )
        processed = 0

        def advance(count: int) -> None:
            nonlocal processed
            processed += count
            if on_progress is not None:
                on_progress(processed, total)

        advance(0)
        for offset in range(0, len(plan.deleted), self.files_per_batch):
            if stop.is_set():
                return completed
            stale = plan.deleted[offset : offset + self.files_per_batch]
            self.manifest.delete_files(stale)
            self._flush(stale)
            deleted.extend(stale)
            advance(len(stale))

        for offset in range(0, len(plan.touched), self.files_per_batch):
            if stop.is_set():
                return completed
            touched = plan.touched[offset : offset + self.files_per_batch]
            self.manifest.mark_touched(touched)
            advance(len(touched))

        jobs = [(state, added) for state in plan.added] + [
            (state, updated) for state in plan.updated
        ]
        for offset in range(0, len(jobs), self.files_per_batch):
            files: list[tuple[FileState, list[DocumentChunk], list[Path]]] = []
            for state, paths in jobs[offset : offset + self.files_per_batch]:
                if stop.is_set():
                    return completed
                files.append((state, self.manifest.parse_file(state), paths))
            chunks = [chunk for _, file_chunks, _ in files for chunk in file_chunks]
            self._embed(chunks, stop)
            staged: list[tuple[Path, list[Path]]] = []
            for state, file_chunks, paths in files:
                if stop.is_set():
                    break
                self.manifest.upsert_file_chunks(
                    state, file_chunks, with_embeddings=True
                )
                staged.append((state.path, paths))
            if staged:
                self._flush([path for path, _ in staged])
                for path, paths in staged:
                    paths.append(path)
                advance(len(staged))
        return completed

    def _flush(self, paths: list[Path]) -> None:
        self.manifest.flush_vector_files(paths, self.vectors.replace_files)

    def _embed(self, chunks: list[DocumentChunk], stop: Event) -> None:
        batch_size = self.manifest.config.embedding_batch_size
        for space, engine in (
            (EmbeddingSpace.TEXT, self.text_engine),
            (EmbeddingSpace.IMAGE, self.vision_engine),
        ):
            candidates = [chunk for chunk in chunks if chunk.embedding_space == space]
            for offset in range(0, len(candidates), batch_size):
                if stop.is_set():
                    return
                batch = candidates[offset : offset + batch_size]
                if space is EmbeddingSpace.TEXT:
                    vectors = engine.encode_texts([chunk.content for chunk in batch])
                else:
                    paths: list[Path] = []
                    for chunk in batch:
                        if chunk.thumbnail_path is None:
                            raise ValueError(
                                f"Image chunk has no thumbnail: {chunk.chunk_id}"
                            )
                        paths.append(chunk.thumbnail_path)
                    vectors = self.vision_engine.encode_images(paths)
                if (
                    vectors.shape != (len(batch), engine.dimension)
                    or not np.isfinite(vectors).all()
                    or not np.all(np.any(vectors, axis=1))
                ):
                    raise ValueError(f"{space} engine returned invalid embeddings")
                for chunk, vector in zip(batch, vectors, strict=True):
                    chunk.vector = vector.tolist()
                    chunk.vector_dim = engine.dimension
