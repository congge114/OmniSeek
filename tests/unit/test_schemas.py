from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from omnilocal.schemas import ASTMetadata, DocumentChunk, SearchHit, SearchQuery


def test_chunk_deserialization_uses_lexical_paths_and_legacy_defaults() -> None:
    payload = {
        "chunk_id": "stored",
        "file_path": r"C:\源码 目录\module.py",
        "modality": "code",
        "embedding_space": "text",
        "thumbnail_path": r"C:\缓存 目录\thumb.png",
        "ast_metadata": {
            "start_line": 1,
            "end_line": 2,
            "signature": "def load():",
            "symbol_name": "load",
        },
    }
    with patch.object(
        Path, "resolve", side_effect=AssertionError("unexpected resolve")
    ):
        chunk = DocumentChunk.model_validate_json(json.dumps(payload))
        assert chunk.file_path == "C:/源码 目录/module.py"
        assert chunk.file_sha256 == ""
        assert chunk.vector is None
        assert chunk.vector_dim is None
        assert chunk.ast_metadata is not None
        assert chunk.ast_metadata.language == ""
        assert (
            chunk.model_dump(mode="json")["thumbnail_path"] == "C:/缓存 目录/thumb.png"
        )
        assert chunk.model_dump()["thumbnail_path"] == "C:/缓存 目录/thumb.png"

        payload["file_path"] = relative = Path("源码 目录") / ".." / "file.py"
        assert DocumentChunk.model_validate(payload).file_path == relative.as_posix()


def test_phase_two_and_three_contract_round_trips() -> None:
    metadata = ASTMetadata(
        start_line=1,
        end_line=2,
        signature="def load():",
        symbol_name="load",
        language="python",
    )
    chunk = DocumentChunk(
        chunk_id="embedded",
        file_path="source.py",
        modality="code",
        embedding_space="text",
        ast_metadata=metadata,
        file_sha256="digest",
        vector=[0.25, -0.5],
        vector_dim=2,
    )
    hit = SearchHit(
        chunk=chunk,
        score=0.25,
        channel_ranks={"fts": 1, "vector": 3},
        snippet="def load",
    )
    assert SearchHit.model_validate_json(hit.model_dump_json()) == hit
    assert SearchHit(chunk=chunk, score=0).channel_ranks == {}
    assert SearchHit(chunk=chunk, score=0).snippet == ""
    assert SearchQuery(query="load").rrf_k == 60
    assert SearchQuery(query="load", rrf_k=1).rrf_k == 1
    with pytest.raises(ValidationError):
        SearchQuery(query="load", rrf_k=0)
