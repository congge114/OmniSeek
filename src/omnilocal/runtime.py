from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from types import TracebackType
from typing import Self

from omnilocal.config import AppConfig
from omnilocal.inference.engine import EmbeddingEngine, VisionEmbeddingEngine
from omnilocal.inference.hardware import HardwareRouter
from omnilocal.inference.mock import MockTextEmbeddingEngine, MockVisionEmbeddingEngine
from omnilocal.inference.text_onnx import BgeTextOnnxEngine
from omnilocal.inference.vision_onnx import ClipVisionOnnxEngine
from omnilocal.retrieval.hybrid_retriever import RRFHybridRetriever
from omnilocal.schemas import SearchHit, SearchQuery
from omnilocal.storage.indexer import IncrementalIndexer
from omnilocal.storage.manifest_store import ManifestStore
from omnilocal.storage.vector_store import LanceVectorStore


@dataclass(slots=True)
class _Services:
    indexer: IncrementalIndexer
    retriever: RRFHybridRetriever


class LocalRuntime:
    """Keep a manifest and the lazily loaded Phase 2 engines together."""

    def __init__(
        self,
        config: AppConfig,
        *,
        mock_embeddings: bool | None = None,
        model_config: AppConfig | None = None,
    ) -> None:
        self.config = config
        self.cache_dir = config.cache_dir.resolve()
        self.manifest = ManifestStore(self.cache_dir / "manifest.sqlite", config)
        self.profile = HardwareRouter.detect_profile()
        self._mock_requested = mock_embeddings
        self._model_config = model_config or config
        self._lock = Lock()
        self._services: _Services | None = None

    @property
    def embedding_mode(self) -> str:
        stored = self.manifest.embedding_mode()
        if self._mock_requested is None:
            return stored or "onnx"
        requested = "mock" if self._mock_requested else "onnx"
        if stored is not None and stored != requested:
            raise ValueError(
                f"Index uses {stored} embeddings; use a separate cache directory for {requested}"
            )
        return requested

    @property
    def provider(self) -> str:
        if self._services is not None:
            indexer = self._services.indexer
            providers = dict.fromkeys(
                indexer.text_engine.active_providers
                + indexer.vision_engine.active_providers
            )
            if providers:
                return ", ".join(providers)
        return (
            "MockEmbeddingEngine"
            if self.embedding_mode == "mock"
            else self.profile.selected_provider
        )

    def _open(self) -> _Services:
        with self._lock:
            if self._services is None:
                mode = self.embedding_mode
                text: EmbeddingEngine
                vision: VisionEmbeddingEngine
                if mode == "mock":
                    text = MockTextEmbeddingEngine()
                    vision = MockVisionEmbeddingEngine()
                else:
                    text = BgeTextOnnxEngine(self._model_config, self.profile)
                    try:
                        vision = ClipVisionOnnxEngine(self._model_config, self.profile)
                    except Exception:
                        text.close()
                        raise
                try:
                    vectors = LanceVectorStore(
                        self.config,
                        text_dim=text.dimension,
                        vision_dim=vision.dimension,
                    )
                    indexer = IncrementalIndexer(self.manifest, vectors, text, vision)
                    retriever = RRFHybridRetriever(self.manifest, vectors, text, vision)
                    self.manifest.record_embedding_mode(mode)
                except Exception:
                    text.close()
                    vision.close()
                    raise
                self._services = _Services(indexer, retriever)
            return self._services

    def prepare(self) -> None:
        """Load models and open vector tables before a measured indexing run."""
        self._open()

    def index(
        self,
        root: Path,
        shutdown_event: Event | None = None,
        *,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[Path], list[Path], list[Path]]:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        result = self._open().indexer.sync(
            root, shutdown_event, on_progress=on_progress
        )
        self.manifest.register_root(root)
        return result

    def search(self, query: SearchQuery) -> list[SearchHit]:
        if self._services is None and self.manifest.stats().total_chunks == 0:
            return []
        return self._open().retriever.retrieve(query)

    def close(self) -> None:
        with self._lock:
            if self._services is not None:
                self._services.indexer.text_engine.close()
                self._services.indexer.vision_engine.close()
                self._services = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
