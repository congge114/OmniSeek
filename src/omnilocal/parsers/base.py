from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from io import StringIO
from pathlib import Path
from typing import ClassVar

from omnilocal.config import AppConfig
from omnilocal.schemas import DocumentChunk, EmbeddingSpace, Modality


class BaseParser(ABC):
    extensions: ClassVar[frozenset[str]]

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config if config is not None else AppConfig()

        self.thumbnails_dir = (self.config.cache_dir / "thumbnails").resolve()

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    @abstractmethod
    def parse(self, path: Path, *, sha256: str | None = None) -> list[DocumentChunk]:
        """Parse a supported file, optionally using an already computed digest."""


def compute_file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def make_chunk_id(file_path: Path, modality: Modality, key: str, revision: str) -> str:
    identifier = f"{file_path.as_posix()}\x00{modality.value}\x00{key}\x00{revision}"
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def fallback_line_chunks(
    path: Path,
    source: str,
    chunk_lines: int = 60,
    overlap_lines: int = 10,
    *,
    parse_degraded: bool = True,
    sha256: str | None = None,
) -> list[DocumentChunk]:
    """Split source lines using the canonical path supplied by the parser."""
    if chunk_lines <= 0 or not 0 <= overlap_lines < chunk_lines:
        raise ValueError("overlap_lines must be in [0, chunk_lines)")
    revision = (
        sha256
        if sha256 is not None
        else hashlib.sha256(source.encode("utf-8")).hexdigest()
    )
    with StringIO(source) as stream:
        lines = stream.readlines()
    chunks: list[DocumentChunk] = []
    for start in range(0, len(lines), chunk_lines - overlap_lines):
        end = min(start + chunk_lines, len(lines))
        content = "".join(lines[start:end])
        if content.strip():
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(
                        path, Modality.CODE, f"lines:{start}:{end}", revision
                    ),
                    file_path=path.as_posix(),
                    file_sha256=revision,
                    modality=Modality.CODE,
                    embedding_space=EmbeddingSpace.TEXT,
                    content=content,
                    start_line=start + 1,
                    end_line=end,
                    parse_degraded=parse_degraded,
                )
            )
        if end == len(lines):
            break
    return chunks
