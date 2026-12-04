from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

from PIL import Image, ImageOps

from omnilocal.parsers._thumbnails import save_thumbnail
from omnilocal.parsers.base import BaseParser, compute_file_sha256, make_chunk_id
from omnilocal.schemas import DocumentChunk, EmbeddingSpace, Modality

_LOG = logging.getLogger(__name__)


class ImageParser(BaseParser):
    extensions: ClassVar[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

    def parse(self, path: Path, *, sha256: str | None = None) -> list[DocumentChunk]:
        if not self.supports(path):
            return []
        path = path.resolve()
        revision = sha256 if sha256 is not None else compute_file_sha256(path)
        chunk_id = make_chunk_id(path, Modality.IMAGE, "image", revision)
        try:
            with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as original:
                original.verify()
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            _LOG.warning("Skipping unreadable image %s (%s)", path, exc)
            return []
        with image:
            max_dim = self.config.pdf_max_image_dim
            thumbnail = save_thumbnail(
                image,
                self.thumbnails_dir,
                f"{chunk_id}-{max_dim}",
                max_dim,
            )
        return [
            DocumentChunk(
                chunk_id=chunk_id,
                file_path=path.as_posix(),
                file_sha256=revision,
                modality=Modality.IMAGE,
                embedding_space=EmbeddingSpace.IMAGE,
                thumbnail_path=thumbnail,
            )
        ]
