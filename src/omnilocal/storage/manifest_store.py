from __future__ import annotations

import json
import logging
import sqlite3
import stat
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from threading import Event

from omnilocal.config import AppConfig
from omnilocal.parsers.base import BaseParser, compute_file_sha256
from omnilocal.parsers.code_parser import CodeParser
from omnilocal.parsers.image_parser import ImageParser
from omnilocal.parsers.pdf_parser import PdfParser
from omnilocal.retrieval.tokenizer_fts import tokenize_fts
from omnilocal.schemas import (
    DocumentChunk,
    IndexStats,
    Modality,
    SearchHit,
    SearchQuery,
)

_LOG = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files_manifest (
    file_path TEXT PRIMARY KEY,
    sha256 TEXT,
    mtime_ns INTEGER,
    size_bytes INTEGER,
    status TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks_meta (
    chunk_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    modality TEXT,
    embedding_space TEXT,
    payload_json TEXT,
    FOREIGN KEY (file_path) REFERENCES files_manifest(file_path) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_meta_file_path ON chunks_meta(file_path);
CREATE TABLE IF NOT EXISTS embedded_files (
    file_path TEXT PRIMARY KEY REFERENCES files_manifest(file_path) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS pending_vector_files (
    file_path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS indexed_roots (
    root_path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS index_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    file_path UNINDEXED,
    tokenized_content,
    tokenize = 'unicode61'
);
"""

_ManifestDiff = tuple[list[Path], list[Path], list[Path]]


class _SourceChangedError(OSError):
    """The source snapshot changed while it was being indexed."""


@dataclass(frozen=True, slots=True)
class FileState:
    """A source revision ready for metadata refresh or chunk replacement."""

    path: Path
    sha256: str
    mtime_ns: int
    size_bytes: int
    too_large: bool = False


@dataclass(slots=True)
class IndexPlan:
    """File states and deletions for one directory scan."""

    added: list[FileState] = field(default_factory=list)
    updated: list[FileState] = field(default_factory=list)
    touched: list[FileState] = field(default_factory=list)
    deleted: list[Path] = field(default_factory=list)

    def paths(self) -> _ManifestDiff:
        return (
            [file.path for file in self.added],
            [file.path for file in self.updated],
            self.deleted,
        )


class ManifestStore:
    def __init__(
        self,
        db_path: Path,
        config: AppConfig | None = None,
        parsers: Sequence[BaseParser] | None = None,
    ) -> None:
        self.db_path = db_path.resolve()
        self.config = config if config is not None else AppConfig()
        if parsers is None:
            parsers = (
                CodeParser(self.config),
                PdfParser(self.config),
                ImageParser(self.config),
            )
        self._parsers = {
            extension: parser for parser in parsers for extension in parser.extensions
        }
        self._thumbnails = (self.config.cache_dir / "thumbnails").resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
            if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
                self._strip_previously_flushed_vectors(connection)

    @staticmethod
    def _strip_previously_flushed_vectors(connection: sqlite3.Connection) -> None:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            UPDATE chunks_meta SET payload_json = json_set(payload_json, '$.vector', NULL)
            WHERE file_path IN (
                SELECT file_path FROM embedded_files
                EXCEPT SELECT file_path FROM pending_vector_files
            ) AND json_type(payload_json, '$.vector') = 'array'
            """
        )
        connection.execute("PRAGMA user_version = 1")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            with connection:
                yield connection
        finally:
            connection.close()

    @contextmanager
    def _write(self) -> Iterator[tuple[sqlite3.Connection, set[Path]]]:
        obsolete: set[Path] = set()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection, obsolete
        if obsolete:
            self._prune_thumbnails(obsolete)

    def _thumbnail_paths(
        self, connection: sqlite3.Connection, file_key: str | None = None
    ) -> set[Path]:
        statement = """
            SELECT json_extract(payload_json, '$.thumbnail_path') AS thumbnail
            FROM chunks_meta
            WHERE json_extract(payload_json, '$.thumbnail_path') IS NOT NULL
        """
        if file_key is not None:
            statement += " AND file_path = ?"
        params = () if file_key is None else (file_key,)
        return {Path(row["thumbnail"]) for row in connection.execute(statement, params)}

    def _prune_thumbnails(self, candidates: set[Path]) -> None:
        owned = {path for path in candidates if path.parent == self._thumbnails}
        if not owned:
            return
        # Hold the writer lock while checking for surviving references and unlinking.
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if self._thumbnails.is_symlink():
                return
            for path in owned - self._thumbnail_paths(connection):
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    _LOG.warning("Could not remove cached thumbnail %s (%s)", path, exc)

    def _scan(
        self, root_dir: Path, shutdown_event: Event | None = None
    ) -> Iterator[Path]:
        directories = [root_dir]
        seen: set[Path] = set()
        ignored = frozenset(Path(name) for name in self.config.ignored_dirs)
        while directories:
            if shutdown_event is not None and shutdown_event.is_set():
                return
            for entry in sorted(directories.pop().iterdir()):
                if shutdown_event is not None and shutdown_event.is_set():
                    return
                try:
                    mode = entry.lstat().st_mode
                    if stat.S_ISDIR(mode):
                        if (
                            entry != self._thumbnails
                            and Path(entry.name) not in ignored
                        ):
                            directories.append(entry)
                        continue
                    if entry.suffix.lower() not in self._parsers:
                        continue
                    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
                        continue
                    path = entry.resolve(strict=True)
                    if (
                        path in seen
                        or path == self.db_path
                        or not path.is_relative_to(root_dir)
                        or path.is_relative_to(self._thumbnails)
                        or any(
                            Path(part) in ignored
                            for part in path.relative_to(root_dir).parts[:-1]
                        )
                        or path.suffix.lower() not in self._parsers
                        or (
                            stat.S_ISLNK(mode) and not stat.S_ISREG(path.stat().st_mode)
                        )
                    ):
                        continue
                except FileNotFoundError:
                    continue
                seen.add(path)
                yield path

    def _diff(
        self,
        connection: sqlite3.Connection,
        root_dir: Path,
        shutdown_event: Event | None = None,
        *,
        require_embeddings: bool = False,
    ) -> IndexPlan:
        existing = {
            Path(row["file_path"]): row
            for row in connection.execute(
                """
                SELECT files_manifest.*, embedded_files.file_path IS NOT NULL AS embedded
                FROM files_manifest LEFT JOIN embedded_files USING (file_path)
                """
            )
            if Path(row["file_path"]).is_relative_to(root_dir)
        }
        max_bytes = self.config.max_file_size_mb * 1024**2
        diff = IndexPlan()
        for path in sorted(self._scan(root_dir, shutdown_event)):
            if shutdown_event is not None and shutdown_event.is_set():
                return IndexPlan()
            previous = existing.pop(path, None)
            before = path.stat()
            too_large = before.st_size > max_bytes
            limit_changed = (
                previous is not None
                and (previous["status"] == "too_large") != too_large
            )
            needs_embedding = (
                require_embeddings and previous is not None and not previous["embedded"]
            )
            same_stat = (
                previous is not None
                and previous["mtime_ns"] == before.st_mtime_ns
                and previous["size_bytes"] == before.st_size
            )
            if same_stat and not (limit_changed or needs_embedding):
                continue

            digest = previous["sha256"] if same_stat else compute_file_sha256(path)
            after = path.stat()
            if (before.st_mtime_ns, before.st_size) != (
                after.st_mtime_ns,
                after.st_size,
            ):
                raise _SourceChangedError(f"File changed while hashing: {path}")
            state = FileState(path, digest, after.st_mtime_ns, after.st_size, too_large)
            if previous is None:
                diff.added.append(state)
            elif digest != previous["sha256"] or limit_changed or needs_embedding:
                diff.updated.append(state)
            else:
                diff.touched.append(state)
        if shutdown_event is not None and shutdown_event.is_set():
            return IndexPlan()
        diff.deleted = sorted(existing)
        return diff

    def plan_sync(
        self,
        root_dir: Path,
        *,
        require_embeddings: bool = False,
        shutdown_event: Event | None = None,
    ) -> IndexPlan:
        """Prepare a read-only plan with digests for external batch indexing."""
        if shutdown_event is not None and shutdown_event.is_set():
            return IndexPlan()
        with self._connection() as connection:
            return self._diff(
                connection,
                root_dir.resolve(),
                shutdown_event,
                require_embeddings=require_embeddings,
            )

    def parse_file(self, state: FileState) -> list[DocumentChunk]:
        """Parse a planned revision using the same parser routing as Phase 1."""
        if state.too_large:
            return []
        return self._parsers[state.path.suffix.lower()].parse(
            state.path, sha256=state.sha256
        )

    def compute_diff(self, root_dir: Path) -> _ManifestDiff:
        """Return added, updated and deleted paths without changing the manifest."""
        return self.plan_sync(root_dir).paths()

    def sync(
        self, root_dir: Path, shutdown_event: Event | None = None
    ) -> _ManifestDiff:
        """Commit the completed files on shutdown and roll back on processing errors."""
        stop = shutdown_event if shutdown_event is not None else Event()
        if stop.is_set():
            return [], [], []
        added: list[Path] = []
        updated: list[Path] = []
        deleted: list[Path] = []
        completed = (added, updated, deleted)
        with self._write() as (connection, obsolete):
            diff = self._diff(connection, root_dir.resolve(), stop)
            for path in diff.deleted:
                if stop.is_set():
                    return completed
                self._delete_file(connection, path, obsolete)
                deleted.append(path)
            for state in diff.touched:
                if stop.is_set():
                    return completed
                self._mark_touched(connection, state)
            for states, indexed in ((diff.added, added), (diff.updated, updated)):
                for state in states:
                    if stop.is_set():
                        return completed
                    chunks = self.parse_file(state)
                    self._upsert_file_chunks(connection, state, chunks, obsolete)
                    indexed.append(state.path)
        return completed

    def delete_files(self, paths: Iterable[Path]) -> None:
        """Delete manifest entries, their chunks and unreferenced cached thumbnails."""
        with self._write() as (connection, obsolete):
            for path in paths:
                self._delete_file(connection, path.resolve(), obsolete)

    def mark_touched(self, states: Iterable[FileState]) -> None:
        """Refresh timestamps and sizes for matching content revisions."""
        with self._write() as (connection, _):
            for state in states:
                canonical = replace(state, path=state.path.resolve())
                self._mark_touched(connection, canonical)

    def upsert_file_chunks(
        self,
        state: FileState,
        chunks: Sequence[DocumentChunk],
        *,
        with_embeddings: bool = False,
    ) -> None:
        """Replace one file and its chunks as an atomic database operation."""
        canonical = replace(state, path=state.path.resolve())
        with self._write() as (connection, obsolete):
            self._upsert_file_chunks(
                connection, canonical, chunks, obsolete, with_embeddings=with_embeddings
            )

    def _delete_file(
        self, connection: sqlite3.Connection, path: Path, obsolete: set[Path]
    ) -> None:
        key = path.as_posix()
        self._invalidate_embeddings(connection, key)
        obsolete.update(self._thumbnail_paths(connection, key))
        connection.execute("DELETE FROM chunks_fts WHERE file_path = ?", (key,))
        connection.execute("DELETE FROM files_manifest WHERE file_path = ?", (key,))

    def _mark_touched(self, connection: sqlite3.Connection, state: FileState) -> None:
        connection.execute(
            """
            UPDATE files_manifest SET mtime_ns = ?, size_bytes = ?, updated_at = ?
            WHERE file_path = ? AND sha256 = ?
            """,
            (
                state.mtime_ns,
                state.size_bytes,
                datetime.now(UTC).isoformat(),
                state.path.as_posix(),
                state.sha256,
            ),
        )

    def _upsert_file_chunks(
        self,
        connection: sqlite3.Connection,
        state: FileState,
        chunks: Sequence[DocumentChunk],
        obsolete: set[Path],
        *,
        with_embeddings: bool = False,
    ) -> None:
        key = state.path.as_posix()
        after = state.path.stat()
        if (state.mtime_ns, state.size_bytes) != (after.st_mtime_ns, after.st_size):
            raise _SourceChangedError(f"File changed while parsing: {state.path}")

        exists = connection.execute(
            "SELECT 1 FROM files_manifest WHERE file_path = ?", (key,)
        ).fetchone()
        if exists is not None:
            self._invalidate_embeddings(connection, key)
            obsolete.update(self._thumbnail_paths(connection, key))
            connection.execute("DELETE FROM chunks_fts WHERE file_path = ?", (key,))
            connection.execute("DELETE FROM chunks_meta WHERE file_path = ?", (key,))
        status = "too_large" if state.too_large else "indexed" if chunks else "skipped"
        connection.execute(
            """
            INSERT INTO files_manifest (file_path, sha256, mtime_ns, size_bytes, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                sha256 = excluded.sha256, mtime_ns = excluded.mtime_ns,
                size_bytes = excluded.size_bytes, status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                key,
                state.sha256,
                state.mtime_ns,
                state.size_bytes,
                status,
                datetime.now(UTC).isoformat(),
            ),
        )
        if with_embeddings:
            connection.execute(
                "INSERT INTO embedded_files (file_path) VALUES (?)", (key,)
            )
            self._queue_vector_file(connection, key)
        for chunk in chunks:
            if chunk.file_path != key:
                raise ValueError(
                    f"Parser returned a chunk for another file: {chunk.file_path}"
                )
            connection.execute(
                "INSERT INTO chunks_meta VALUES (?, ?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    key,
                    chunk.modality,
                    chunk.embedding_space,
                    chunk.model_dump_json(),
                ),
            )
            tokens = tokenize_fts(chunk.content)
            if tokens:
                connection.execute(
                    "INSERT INTO chunks_fts VALUES (?, ?, ?)",
                    (chunk.chunk_id, key, tokens),
                )

    @staticmethod
    def _queue_vector_file(connection: sqlite3.Connection, key: str) -> None:
        connection.execute(
            "INSERT OR IGNORE INTO pending_vector_files (file_path) VALUES (?)", (key,)
        )

    def _invalidate_embeddings(self, connection: sqlite3.Connection, key: str) -> None:
        removed = connection.execute(
            "DELETE FROM embedded_files WHERE file_path = ?", (key,)
        )
        if removed.rowcount:
            self._queue_vector_file(connection, key)

    def pending_vector_paths(self) -> list[Path]:
        with self._connection() as connection:
            return [
                Path(row["file_path"])
                for row in connection.execute(
                    "SELECT file_path FROM pending_vector_files ORDER BY file_path"
                )
            ]

    def flush_vector_file(
        self,
        path: Path,
        replace_vectors: Callable[[Path, Sequence[DocumentChunk]], None],
    ) -> None:
        """Mirror one committed file to LanceDB; retain the journal entry on failure."""
        self.flush_vector_files(
            [path], lambda paths, chunks: replace_vectors(paths[0], chunks)
        )

    def flush_vector_files(
        self,
        paths: Sequence[Path],
        replace_vectors: Callable[[Sequence[Path], Sequence[DocumentChunk]], None],
    ) -> None:
        """Mirror pending files together and release their SQLite vector payloads on success."""
        if not paths:
            return
        by_key = {path.as_posix(): path for path in paths}
        with self._connection() as connection:
            # Serialize mirrors and SQLite writers for this manifest.
            connection.execute("BEGIN IMMEDIATE")
            pending = {
                row["file_path"]
                for row in connection.execute(
                    "SELECT file_path FROM pending_vector_files "
                    "WHERE file_path IN (SELECT value FROM json_each(?))",
                    (json.dumps(list(by_key)),),
                )
            }
            if not pending:
                return
            active = [path for key, path in by_key.items() if key in pending]
            keys = (json.dumps([path.as_posix() for path in active]),)
            rows = connection.execute(
                "SELECT payload_json FROM chunks_meta "
                "WHERE file_path IN (SELECT value FROM json_each(?))",
                keys,
            )
            chunks = [
                DocumentChunk.model_validate_json(row["payload_json"]) for row in rows
            ]
            replace_vectors(active, chunks)
            connection.execute(
                "DELETE FROM pending_vector_files WHERE file_path IN (SELECT value FROM json_each(?))",
                keys,
            )
            connection.execute(
                """
                UPDATE chunks_meta SET payload_json = json_set(payload_json, '$.vector', NULL)
                WHERE file_path IN (SELECT value FROM json_each(?))
                  AND json_type(payload_json, '$.vector') = 'array'
                """,
                keys,
            )

    def stats(self) -> IndexStats:
        """Get file and chunk counts from the same SQLite snapshot."""
        with self._connection() as connection:
            connection.execute("BEGIN")
            file_count = connection.execute(
                "SELECT count(*) FROM files_manifest WHERE status = 'indexed'"
            ).fetchone()[0]
            modalities = dict.fromkeys(Modality, 0)
            for row in connection.execute(
                "SELECT modality, count(*) AS count FROM chunks_meta GROUP BY modality"
            ):
                modalities[Modality(row["modality"])] = row["count"]
        return IndexStats(
            indexed_files=file_count,
            total_chunks=sum(modalities.values()),
            modalities=modalities,
        )

    def register_root(self, root: Path) -> None:
        """Persist a canonical directory explicitly selected for indexing."""
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        with self._connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO indexed_roots (root_path) VALUES (?)",
                (root.as_posix(),),
            )

    def indexed_roots(self) -> tuple[Path, ...]:
        with self._connection() as connection:
            return tuple(
                Path(row[0])
                for row in connection.execute("SELECT root_path FROM indexed_roots")
            )

    def embedding_mode(self) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT value FROM index_settings WHERE key = 'embedding_mode'"
            ).fetchone()
            return row[0] if row is not None else None

    def record_embedding_mode(self, mode: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO index_settings VALUES ('embedding_mode', ?)",
                (mode,),
            )
            stored = connection.execute(
                "SELECT value FROM index_settings WHERE key = 'embedding_mode'"
            ).fetchone()[0]
            if stored != mode:
                raise ValueError(
                    f"Index uses {stored} embeddings; use a separate cache directory for {mode}"
                )

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, DocumentChunk]:
        """Load current chunks by ID for vector-result hydration."""
        ids = iter(dict.fromkeys(chunk_ids))
        chunks: dict[str, DocumentChunk] = {}
        with self._connection() as connection:
            while batch := tuple(islice(ids, 500)):
                placeholders = ", ".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT chunk_id, payload_json FROM chunks_meta WHERE chunk_id IN ({placeholders})",
                    batch,
                )
                chunks.update(
                    (
                        row["chunk_id"],
                        DocumentChunk.model_validate_json(row["payload_json"]),
                    )
                    for row in rows
                )
        return chunks

    def search(self, query: SearchQuery | str) -> list[SearchHit]:
        """Return full-text hits ordered by SQLite FTS5 BM25 (lower is better)."""
        if isinstance(query, str):
            query = SearchQuery(query=query)
        tokens = dict.fromkeys(tokenize_fts(query.query).split())
        if not tokens:
            return []
        expression = " OR ".join(
            '"' + token.replace('"', '""') + '"' for token in tokens
        )
        params: list[str | int] = [expression]
        modality_clause = ""
        if query.modalities:
            placeholders = ", ".join("?" for _ in query.modalities)
            modality_clause = f"AND chunks_meta.modality IN ({placeholders})"
            params.extend(query.modalities)
        params.append(query.limit)
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT chunks_meta.payload_json, bm25(chunks_fts) AS score
                FROM chunks_fts JOIN chunks_meta USING (chunk_id)
                WHERE chunks_fts MATCH ? {modality_clause}
                ORDER BY score, chunks_fts.file_path, chunks_fts.chunk_id
                LIMIT ?
                """,
                params,
            )
            return [
                SearchHit(
                    chunk=DocumentChunk.model_validate_json(row["payload_json"]),
                    score=row["score"],
                )
                for row in rows
            ]
