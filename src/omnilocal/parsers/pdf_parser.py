from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

import pymupdf as fitz
from PIL import Image

from omnilocal.parsers._thumbnails import save_thumbnail
from omnilocal.parsers.base import BaseParser, compute_file_sha256, make_chunk_id
from omnilocal.schemas import DocumentChunk, EmbeddingSpace, Modality

_LOG = logging.getLogger(__name__)
_PDF_ERRORS = (fitz.FileDataError, RuntimeError, ValueError, OverflowError)


class PdfParser(BaseParser):
    extensions: ClassVar[frozenset[str]] = frozenset({".pdf"})

    def parse(self, path: Path, *, sha256: str | None = None) -> list[DocumentChunk]:
        if not self.supports(path):
            return []
        path = path.resolve()
        revision = sha256 if sha256 is not None else compute_file_sha256(path)
        try:
            document = fitz.open(path, filetype="pdf")
        except _PDF_ERRORS as exc:
            _LOG.warning("Skipping unreadable PDF %s (%s)", path, exc)
            return []

        chunks: list[DocumentChunk] = []
        with document:
            try:
                if (
                    not document.is_pdf
                    or document.needs_pass
                    or document.is_encrypted
                    or document.xref_get_key(-1, "Encrypt")[0] != "null"
                ):
                    _LOG.warning("Skipping invalid or encrypted PDF %s", path)
                    return []
                page_count = document.page_count
                if page_count == 0:
                    return []
            except _PDF_ERRORS as exc:
                _LOG.warning("Skipping unreadable PDF %s (%s)", path, exc)
                return []
            for index in range(page_count):
                try:
                    page = document.load_page(index)
                except _PDF_ERRORS as exc:
                    _LOG.warning("Skipping %s page %s (%s)", path, index + 1, exc)
                    continue
                chunks.extend(self._page_chunks(path, page, index + 1, revision))
        return chunks

    def _page_chunks(
        self, path: Path, page: fitz.Page, page_number: int, revision: str
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        key = str(page_number)
        try:
            content = page.get_text("text")
        except _PDF_ERRORS as exc:
            _LOG.warning(
                "Could not extract text from %s page %s (%s)", path, page_number, exc
            )
        else:
            if content.strip():
                chunks.append(
                    DocumentChunk(
                        chunk_id=make_chunk_id(path, Modality.PDF_TEXT, key, revision),
                        file_path=path.as_posix(),
                        file_sha256=revision,
                        modality=Modality.PDF_TEXT,
                        embedding_space=EmbeddingSpace.TEXT,
                        content=content,
                        page_number=page_number,
                    )
                )

        max_dim = self.config.pdf_max_image_dim
        chunk_id = make_chunk_id(path, Modality.PDF_PAGE_IMAGE, key, revision)
        try:
            scale = min(1.0, max_dim / max(page.rect.width, page.rect.height))
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False
            )
            with Image.frombytes(
                "RGB", (pixmap.width, pixmap.height), pixmap.samples
            ) as image:
                thumbnail = save_thumbnail(
                    image,
                    self.thumbnails_dir,
                    f"{chunk_id}-{max_dim}",
                    max_dim,
                )
        except (*_PDF_ERRORS, ZeroDivisionError) as exc:
            _LOG.warning("Could not render %s page %s (%s)", path, page_number, exc)
        else:
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    file_path=path.as_posix(),
                    file_sha256=revision,
                    modality=Modality.PDF_PAGE_IMAGE,
                    embedding_space=EmbeddingSpace.IMAGE,
                    page_number=page_number,
                    thumbnail_path=thumbnail,
                )
            )
        return chunks
