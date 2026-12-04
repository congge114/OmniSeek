from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from itertools import islice
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.table import Table
from numpy.typing import ArrayLike

from omnilocal.config import AppConfig
from omnilocal.schemas import DocumentChunk, EmbeddingSpace, Modality

TEXT_TABLE = "text_vectors"
VISION_TABLE = "vision_vectors"
_TABLE_NAMES = {EmbeddingSpace.TEXT: TEXT_TABLE, EmbeddingSpace.IMAGE: VISION_TABLE}


@dataclass(frozen=True, slots=True)
class VectorMatch:
    chunk_id: str
    distance: float


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class LanceVectorStore:
    def __init__(
        self,
        config: AppConfig,
        *,
        db_path: Path | None = None,
        text_dim: int = 512,
        vision_dim: int | None = None,
    ) -> None:
        cache_dir = config.cache_dir.resolve()
        self.db_path = (
            db_path if db_path is not None else cache_dir / "lancedb"
        ).resolve()
        if vision_dim is None:
            vision_dim = config.vision_embedding_dim or (
                768 if config.vision_model_family == "siglip" else 512
            )
        if min(text_dim, vision_dim) < 1:
            raise ValueError("Vector dimensions must be positive")
        self._dimensions = {TEXT_TABLE: text_dim, VISION_TABLE: vision_dim}
        self.db_path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(
            str(self.db_path), read_consistency_interval=timedelta(0)
        )
        self._tables = {
            name: self._open_table(name, dimension)
            for name, dimension in self._dimensions.items()
        }

    def _open_table(self, name: str, dimension: int) -> Table:
        schema = pa.schema(
            [
                pa.field("chunk_id", pa.string(), nullable=False),
                pa.field("file_path", pa.string(), nullable=False),
                pa.field("modality", pa.string(), nullable=False),
                pa.field("vector", pa.list_(pa.float32(), dimension), nullable=False),
            ]
        )
        table = self._db.create_table(name, schema=schema, exist_ok=True)
        if not table.schema.equals(schema):
            raise ValueError(
                f"{name} has a different vector schema; use a fresh manifest and LanceDB directory for a new embedding dimension"
            )
        return table

    def dimension(self, table: EmbeddingSpace | str) -> int:
        return self._dimensions[self._table_name(table)]

    def _table_name(self, table: EmbeddingSpace | str) -> str:
        name = _TABLE_NAMES.get(table, table)
        if name not in self._dimensions:
            raise ValueError(f"Unknown vector table: {table}")
        return name

    def _validate_vector(self, name: str, vector: ArrayLike) -> list[float]:
        values = np.asarray(vector, dtype=np.float32)
        dimension = self._dimensions[name]
        if (
            values.shape != (dimension,)
            or not np.isfinite(values).all()
            or not np.any(values)
        ):
            raise ValueError(
                f"{name} requires a finite nonzero vector with dimension {dimension}"
            )
        return values.tolist()

    def _rows(self, chunks: Sequence[DocumentChunk]) -> dict[str, pa.Table]:
        grouped: dict[str, list[dict[str, object]]] = {}
        for chunk in chunks:
            if chunk.vector is None:
                continue
            name = _TABLE_NAMES[chunk.embedding_space]
            if (
                chunk.vector_dim is not None
                and chunk.vector_dim != self._dimensions[name]
            ):
                raise ValueError(f"Invalid vector_dim for chunk {chunk.chunk_id}")
            grouped.setdefault(name, []).append(
                {
                    "chunk_id": chunk.chunk_id,
                    "file_path": chunk.file_path,
                    "modality": chunk.modality.value,
                    "vector": self._validate_vector(name, chunk.vector),
                }
            )
        return {
            name: pa.Table.from_pylist(rows, schema=self._tables[name].schema)
            for name, rows in grouped.items()
        }

    def upsert(self, chunks: Sequence[DocumentChunk]) -> None:
        self._upsert_rows(self._rows(chunks))

    def _upsert_rows(self, batches: dict[str, pa.Table]) -> None:
        for name, rows in batches.items():
            (
                self._tables[name]
                .merge_insert("chunk_id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )

    def delete_files(self, paths: Iterable[Path]) -> None:
        keys = dict.fromkeys(path.resolve().as_posix() for path in paths)
        self._delete_keys(keys)

    def _delete_keys(self, keys: Iterable[str]) -> None:
        iterator = iter(keys)
        while batch := tuple(islice(iterator, 250)):
            self._delete_batch(batch)

    def _delete_batch(self, keys: Iterable[str]) -> None:
        values = ", ".join(map(_literal, keys))
        for table in self._tables.values():
            table.delete(f"file_path IN ({values})")

    def replace_file(self, path: Path, chunks: Sequence[DocumentChunk]) -> None:
        """Mirror a canonical manifest key; safe to repeat after an interrupted write."""
        self.replace_files([path], chunks)

    def replace_files(
        self, paths: Sequence[Path], chunks: Sequence[DocumentChunk]
    ) -> None:
        """Replace canonical manifest keys together, deleting and merging once per table."""
        keys = dict.fromkeys(path.as_posix() for path in paths)
        if any(chunk.file_path not in keys for chunk in chunks):
            raise ValueError("Vector replacement contains chunks for a different file")
        if keys:
            batches = self._rows(chunks)
            self._delete_batch(keys)
            self._upsert_rows(batches)

    def is_empty(self, table: EmbeddingSpace | str) -> bool:
        return self._tables[self._table_name(table)].count_rows() == 0

    def search(
        self,
        table: EmbeddingSpace | str,
        vector: ArrayLike,
        *,
        limit: int = 20,
        modalities: Sequence[Modality] = (),
    ) -> list[VectorMatch]:
        if limit < 1:
            raise ValueError("limit must be positive")
        name = self._table_name(table)
        query = self._tables[name].search(
            self._validate_vector(name, vector),
            query_type="vector",
            vector_column_name="vector",
        )
        if hasattr(query, "distance_type"):
            query.distance_type("cosine").select(["chunk_id", "_distance"])
        else:
            query.metric("cosine").select(["chunk_id"])  # LanceDB 0.15 sync API.
        query.limit(limit)
        if modalities:
            values = ", ".join(_literal(modality.value) for modality in modalities)
            query = query.where(f"modality IN ({values})", prefilter=True)
        return [
            VectorMatch(row["chunk_id"], float(row["_distance"]))
            for row in query.to_list()
        ]
