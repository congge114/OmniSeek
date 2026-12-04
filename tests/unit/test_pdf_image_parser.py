from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image

from omnilocal.config import AppConfig
from omnilocal.parsers.base import compute_file_sha256
from omnilocal.parsers.image_parser import ImageParser
from omnilocal.parsers.pdf_parser import PdfParser
from omnilocal.schemas import Modality


def _create_pdf(path: Path, *, password: str | None = None) -> None:
    with fitz.open() as document:
        for index in range(2):
            page = document.new_page(width=1400.3, height=450.1)
            page.insert_text((72, 72), f"Page {index + 1} contains searchable words")
        if password is not None:
            document.save(
                path,
                encryption=fitz.PDF_ENCRYPT_AES_256,
                owner_pw="owner-pass",
                user_pw=password,
            )
        else:
            document.save(path)


def test_pdf_text_and_rendered_pages(tmp_path: Path) -> None:
    path = tmp_path / "valid.pdf"
    _create_pdf(path)
    config = AppConfig(cache_dir=tmp_path / "cache", pdf_max_image_dim=128)
    chunks = PdfParser(config).parse(path)
    assert [(chunk.modality, chunk.page_number) for chunk in chunks] == [
        (Modality.PDF_TEXT, 1),
        (Modality.PDF_PAGE_IMAGE, 1),
        (Modality.PDF_TEXT, 2),
        (Modality.PDF_PAGE_IMAGE, 2),
    ]
    assert {chunk.file_sha256 for chunk in chunks} == {compute_file_sha256(path)}
    for text, image in zip(chunks[::2], chunks[1::2]):
        assert f"Page {text.page_number}" in text.content
        assert image.thumbnail_path is not None
        assert image.thumbnail_path.parent == config.cache_dir / "thumbnails"
        with Image.open(image.thumbnail_path) as thumbnail:
            assert thumbnail.format == "PNG"
            assert thumbnail.mode == "RGB"
            assert max(thumbnail.size) == 128


def test_truncated_and_encrypted_pdfs_are_skipped(tmp_path: Path) -> None:
    valid = tmp_path / "valid.pdf"
    truncated = tmp_path / "truncated.pdf"
    encrypted = tmp_path / "encrypted.pdf"
    empty_password = tmp_path / "empty-password.pdf"
    _create_pdf(valid)
    _create_pdf(encrypted, password="user-pass")
    _create_pdf(empty_password, password="")
    truncated.write_bytes(valid.read_bytes()[:32])
    parser = PdfParser(AppConfig(cache_dir=tmp_path / "cache"))
    assert parser.parse(truncated) == []
    assert parser.parse(encrypted) == []
    assert parser.parse(empty_password) == []
    assert not (tmp_path / "cache").exists()


def test_pdf_page_failure_preserves_subsequent_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "partial.pdf"
    _create_pdf(path)
    get_pixmap = fitz.Page.get_pixmap

    def fail_first_page(page: fitz.Page, **kwargs: object) -> fitz.Pixmap:
        if page.number == 0:
            raise RuntimeError("simulated page render failure")
        return get_pixmap(page, **kwargs)

    monkeypatch.setattr(fitz.Page, "get_pixmap", fail_first_page)
    chunks = PdfParser(AppConfig(cache_dir=tmp_path / "cache")).parse(path)
    assert [(chunk.modality, chunk.page_number) for chunk in chunks] == [
        (Modality.PDF_TEXT, 1),
        (Modality.PDF_TEXT, 2),
        (Modality.PDF_PAGE_IMAGE, 2),
    ]


def test_image_verification_and_thumbnail(tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    with Image.new("RGBA", (1000, 400), (255, 0, 0, 255)) as original:
        original.save(path)
    parser = ImageParser(AppConfig(cache_dir=tmp_path / "cache", pdf_max_image_dim=64))
    [chunk] = parser.parse(path)
    assert chunk.modality == Modality.IMAGE
    assert chunk.thumbnail_path is not None
    with Image.open(chunk.thumbnail_path) as thumbnail:
        assert thumbnail.size == (64, 26)
        assert thumbnail.mode == "RGB"

    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(path.read_bytes()[:40])
    assert parser.parse(corrupt) == []


def test_repaired_pdf_with_readable_pages_is_indexed(tmp_path: Path) -> None:
    original = tmp_path / "original.pdf"
    _create_pdf(original)
    data = original.read_bytes()
    start_xref = data.rindex(b"\nxref\n")
    repaired = tmp_path / "repaired.pdf"
    repaired.write_bytes(data[:start_xref])
    with fitz.open(repaired) as document:
        assert document.is_repaired
        assert document.page_count == 2

    chunks = PdfParser(AppConfig(cache_dir=tmp_path / "cache")).parse(repaired)
    assert [
        chunk.page_number for chunk in chunks if chunk.modality is Modality.PDF_TEXT
    ] == [1, 2]
    assert len(chunks) == 4
