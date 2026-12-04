from __future__ import annotations

from pathlib import Path

import pytest

from omnilocal.config import AppConfig
from omnilocal.parsers.base import compute_file_sha256
from omnilocal.parsers.code_parser import CodeParser


@pytest.mark.parametrize(
    ("filename", "source", "symbol", "scope", "signature", "language"),
    [
        (
            "载入.py",
            "class User:\n    def load(self):\n        return 1\n",
            "load",
            "User",
            "def load(self):",
            "python",
        ),
        (
            "index.cpp",
            "struct User { int load(int id) { return id; } };\n",
            "load",
            "User",
            "int load(int id)",
            "cpp",
        ),
        (
            "index.hpp",
            "int User::load(int id) { return id; }\n",
            "load",
            "User",
            "int User::load(int id)",
            "cpp",
        ),
        (
            "index.ts",
            "class User { load(id: number): number { return id; } }\n",
            "load",
            "User",
            "load(id: number): number",
            "typescript",
        ),
        (
            "component.tsx",
            "export const Page = () => <main />;\n",
            "Page",
            None,
            "export const Page = () =>",
            "typescript",
        ),
        (
            "index.js",
            "function load(id) { return id; }\n",
            "load",
            None,
            "function load(id)",
            "javascript",
        ),
        (
            "component.jsx",
            "const Page = () => <main />;\n",
            "Page",
            None,
            "const Page = () =>",
            "javascript",
        ),
    ],
)
def test_ast_symbols(
    tmp_path: Path,
    filename: str,
    source: str,
    symbol: str,
    scope: str | None,
    signature: str,
    language: str,
) -> None:
    path = tmp_path / filename
    path.write_text(source, encoding="utf-8")
    chunks = CodeParser().parse(path)
    matches = [
        chunk
        for chunk in chunks
        if chunk.ast_metadata is not None and chunk.ast_metadata.symbol_name == symbol
    ]
    assert len(matches) == 1
    chunk = matches[0]
    metadata = chunk.ast_metadata
    assert metadata is not None
    assert metadata.parent_scope == scope
    assert metadata.signature == signature
    assert metadata.language == language
    assert chunk.file_sha256 == compute_file_sha256(path)
    assert metadata.start_line == chunk.start_line
    assert metadata.end_line == chunk.end_line
    assert chunk.file_path == path.resolve().as_posix()
    assert not chunk.parse_degraded


def test_severe_syntax_error_falls_back_with_overlap(tmp_path: Path) -> None:
    path = tmp_path / "broken.py"
    path.write_text("def broken(\n" + "    = ???\n" * 9, encoding="utf-8")
    config = AppConfig(
        cache_dir=tmp_path, fallback_chunk_lines=4, fallback_overlap_lines=1
    )
    chunks = CodeParser(config).parse(path)
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [
        (1, 4),
        (4, 7),
        (7, 10),
    ]
    assert all(chunk.parse_degraded and chunk.ast_metadata is None for chunk in chunks)
    assert {chunk.file_sha256 for chunk in chunks} == {compute_file_sha256(path)}


def test_minor_syntax_error_keeps_ast(tmp_path: Path) -> None:
    path = tmp_path / "partial.py"
    path.write_text("def good():\n    return 1\n???\n", encoding="utf-8")
    [chunk] = CodeParser().parse(path)
    assert not chunk.parse_degraded
    assert chunk.ast_metadata is not None
    assert chunk.ast_metadata.symbol_name == "good"


def test_large_symbol_splits_with_signature_and_source_lines(tmp_path: Path) -> None:
    path = tmp_path / "large.py"
    lines = (
        ["def large():"]
        + [f"    row_{i} = '中文内容'" for i in range(180)]
        + ["    return 1"]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    chunks = CodeParser().parse(path)
    assert len(chunks) >= 3
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == len(lines)
    for index, chunk in enumerate(chunks):
        assert chunk.content.startswith("def large():\n")
        assert len(chunk.content) <= 1500
        assert chunk.ast_metadata is not None
        assert chunk.ast_metadata.end_line == len(lines)
        assert chunk.start_line is not None
        if index:
            assert lines[chunk.start_line - 1] in chunk.content


def test_non_utf8_source_is_read_with_replacement(tmp_path: Path) -> None:
    path = tmp_path / "encoded.py"
    path.write_bytes(b"def code():\n    return '\xff'\n")
    [chunk] = CodeParser().parse(path)
    assert "�" in chunk.content
