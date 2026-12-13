"""Persistent local SQLite + FTS5 knowledge storage for Project Genesis."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genesis.library.chunker import chunk_section
from genesis.library.reader import BookMetadata, SecureDocumentReader, SecurityError

SCHEMA_VERSION = 1

PROVENANCE_EXTRACTED_FROM_BOOK = "EXTRACTED_FROM_BOOK"
PROVENANCE_USER_STATED = "USER_STATED"
PROVENANCE_LOCAL_TOOL_VERIFIED = "LOCAL_TOOL_VERIFIED"
PROVENANCE_UNVERIFIED_HYPOTHESIS = "UNVERIFIED_HYPOTHESIS"
PROVENANCE_CONTRADICTED = "CONTRADICTED"

VALID_PROVENANCE = frozenset(
    {
        PROVENANCE_EXTRACTED_FROM_BOOK,
        PROVENANCE_USER_STATED,
        PROVENANCE_LOCAL_TOOL_VERIFIED,
        PROVENANCE_UNVERIFIED_HYPOTHESIS,
        PROVENANCE_CONTRADICTED,
    }
)


@dataclass(frozen=True)
class IngestResult:
    book_id: str
    sha256: str
    title: str
    status: str  # "inserted" | "duplicate"
    chunks_inserted: int


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    book_id: str
    book_title: str
    author: str
    chapter_title: str
    page_number: int | None
    chunk_index: int
    text: str
    provenance: str
    score: float


def _sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens)


class KnowledgeStore:
    """Transactional SQLite + FTS5 store for books, chunks, claims, and evidence."""

    def __init__(self, db_path: str | Path, *, storage_root: str | Path | None = None) -> None:
        raw_path = Path(db_path)
        resolved = raw_path.resolve()
        if storage_root is not None:
            root_resolved = Path(storage_root).resolve()
            try:
                resolved.relative_to(root_resolved)
            except ValueError as exc:
                raise SecurityError(f"Database path {db_path} escapes storage_root {storage_root}") from exc

        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.fts5_enabled = self._check_fts5()
        self._migrate()

    def _check_fts5(self) -> bool:
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _fts5_probe USING fts5(x);")
            self.conn.execute("DROP TABLE IF EXISTS _fts5_probe;")
            return True
        except sqlite3.OperationalError:
            return False

    def _migrate(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_unix REAL NOT NULL
                );
                """
            )
            cur = self.conn.execute("SELECT MAX(version) AS v FROM schema_migrations;")
            row = cur.fetchone()
            current_version = int(row["v"]) if row is not None and row["v"] is not None else 0

            if current_version < 1:
                self._apply_v1()
                self.conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at_unix) VALUES (?, ?);",
                    (1, time.time()),
                )

    def _apply_v1(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS books (
                book_id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                author TEXT NOT NULL,
                format TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                total_pages INTEGER,
                total_chapters INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                imported_at_unix REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                section_index INTEGER NOT NULL,
                chapter_title TEXT NOT NULL,
                page_number INTEGER,
                text TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                provenance TEXT NOT NULL,
                UNIQUE(book_id, chunk_index)
            );
            CREATE INDEX IF NOT EXISTS idx_book_chunks_book ON book_chunks(book_id);
            CREATE INDEX IF NOT EXISTS idx_book_chunks_chapter ON book_chunks(book_id, chapter_title);

            CREATE TABLE IF NOT EXISTS concept_nodes (
                concept_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL,
                aliases_json TEXT NOT NULL,
                created_at_unix REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fact_claims (
                claim_id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL REFERENCES concept_nodes(concept_id) ON DELETE CASCADE,
                predicate TEXT NOT NULL,
                object_value TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                superseded_by TEXT,
                updated_at_unix REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_fact_claims_subject ON fact_claims(subject_id);

            CREATE TABLE IF NOT EXISTS relation_edges (
                edge_id TEXT PRIMARY KEY,
                src_concept_id TEXT NOT NULL REFERENCES concept_nodes(concept_id) ON DELETE CASCADE,
                relation_type TEXT NOT NULL,
                dst_concept_id TEXT NOT NULL REFERENCES concept_nodes(concept_id) ON DELETE CASCADE,
                weight REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evidence_records (
                evidence_id TEXT PRIMARY KEY,
                claim_id TEXT NOT NULL REFERENCES fact_claims(claim_id) ON DELETE CASCADE,
                book_id TEXT REFERENCES books(book_id) ON DELETE CASCADE,
                chunk_id INTEGER REFERENCES book_chunks(chunk_id) ON DELETE CASCADE,
                source_origin TEXT NOT NULL,
                content_excerpt TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                recorded_at_unix REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_evidence_book ON evidence_records(book_id);
            CREATE INDEX IF NOT EXISTS idx_evidence_claim ON evidence_records(claim_id);
            """
        )
        if self.fts5_enabled:
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS book_chunks_fts USING fts5(
                    text,
                    chapter_title,
                    content='book_chunks',
                    content_rowid='chunk_id'
                );
                """
            )
            self.conn.executescript(
                """
                CREATE TRIGGER IF NOT EXISTS book_chunks_ai AFTER INSERT ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(rowid, text, chapter_title)
                    VALUES (new.chunk_id, new.text, new.chapter_title);
                END;
                CREATE TRIGGER IF NOT EXISTS book_chunks_ad AFTER DELETE ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, text, chapter_title)
                    VALUES ('delete', old.chunk_id, old.text, old.chapter_title);
                END;
                """
            )

    def get_schema_version(self) -> int:
        row = self.conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()
        return int(row["v"]) if row is not None and row["v"] is not None else 0

    def ingest_book(
        self,
        reader: SecureDocumentReader,
        path: str | Path,
        *,
        max_chunk_chars: int = 800,
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        meta: BookMetadata = reader.read_metadata(path)
        existing = self.conn.execute(
            "SELECT book_id, title FROM books WHERE sha256 = ?;",
            (meta.sha256,),
        ).fetchone()
        if existing is not None:
            return IngestResult(
                book_id=str(existing["book_id"]),
                sha256=meta.sha256,
                title=str(existing["title"]),
                status="duplicate",
                chunks_inserted=0,
            )

        meta_json = json.dumps(extra_metadata or {}, sort_keys=True)
        chunks_inserted = 0
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO books (
                    book_id, sha256, title, author, format, file_size_bytes,
                    total_pages, total_chapters, metadata_json, imported_at_unix
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    meta.book_id,
                    meta.sha256,
                    meta.title,
                    meta.author,
                    meta.format,
                    meta.file_size_bytes,
                    meta.total_pages,
                    meta.total_chapters,
                    meta_json,
                    time.time(),
                ),
            )
            next_chunk_idx = 0
            for section in reader.iter_sections(path):
                chunks = chunk_section(section, start_chunk_index=next_chunk_idx, max_chars=max_chunk_chars)
                for ch in chunks:
                    self.conn.execute(
                        """
                        INSERT INTO book_chunks (
                            book_id, chunk_index, section_index, chapter_title,
                            page_number, text, char_count, provenance
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            meta.book_id,
                            ch.chunk_index,
                            ch.section_index,
                            ch.chapter_title,
                            ch.page_number,
                            ch.text,
                            ch.char_count,
                            PROVENANCE_EXTRACTED_FROM_BOOK,
                        ),
                    )
                    chunks_inserted += 1
                next_chunk_idx += len(chunks)

        return IngestResult(
            book_id=meta.book_id,
            sha256=meta.sha256,
            title=meta.title,
            status="inserted",
            chunks_inserted=chunks_inserted,
        )

    def list_books(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT b.*, COUNT(c.chunk_id) AS chunk_count
            FROM books b
            LEFT JOIN book_chunks c ON c.book_id = b.book_id
            GROUP BY b.book_id
            ORDER BY b.imported_at_unix DESC;
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_book(self, book_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT b.*, COUNT(c.chunk_id) AS chunk_count
            FROM books b
            LEFT JOIN book_chunks c ON c.book_id = b.book_id
            WHERE b.book_id = ?
            GROUP BY b.book_id;
            """,
            (book_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def search_chunks(
        self,
        query: str,
        *,
        book_id: str | None = None,
        chapter_title: str | None = None,
        limit: int = 10,
    ) -> list[SearchHit]:
        if not query or not query.strip():
            return []
        limit = max(1, min(int(limit), 100))

        filters: list[str] = []
        params: list[Any] = []
        if book_id is not None:
            filters.append("c.book_id = ?")
            params.append(book_id)
        if chapter_title is not None:
            filters.append("c.chapter_title LIKE ?")
            params.append(f"%{chapter_title}%")

        where_extra = (" AND " + " AND ".join(filters)) if filters else ""

        if self.fts5_enabled:
            fts_q = _sanitize_fts_query(query)
            if not fts_q:
                return []
            sql = f"""
                SELECT
                    c.chunk_id, c.book_id, b.title AS book_title, b.author,
                    c.chapter_title, c.page_number, c.chunk_index, c.text, c.provenance,
                    bm25(book_chunks_fts) AS rank_score
                FROM book_chunks_fts
                JOIN book_chunks c ON c.chunk_id = book_chunks_fts.rowid
                JOIN books b ON b.book_id = c.book_id
                WHERE book_chunks_fts MATCH ?{where_extra}
                ORDER BY rank_score ASC
                LIMIT ?;
            """
            rows = self.conn.execute(sql, [fts_q, *params, limit]).fetchall()
            return [
                SearchHit(
                    chunk_id=int(r["chunk_id"]),
                    book_id=str(r["book_id"]),
                    book_title=str(r["book_title"]),
                    author=str(r["author"]),
                    chapter_title=str(r["chapter_title"]),
                    page_number=r["page_number"],
                    chunk_index=int(r["chunk_index"]),
                    text=str(r["text"]),
                    provenance=str(r["provenance"]),
                    score=float(-r["rank_score"]),
                )
                for r in rows
            ]

        # Graceful fallback when FTS5 is unavailable
        sql = f"""
            SELECT
                c.chunk_id, c.book_id, b.title AS book_title, b.author,
                c.chapter_title, c.page_number, c.chunk_index, c.text, c.provenance
            FROM book_chunks c
            JOIN books b ON b.book_id = c.book_id
            WHERE c.text LIKE ?{where_extra}
            LIMIT ?;
        """
        rows = self.conn.execute(sql, [f"%{query.strip()}%", *params, limit]).fetchall()
        return [
            SearchHit(
                chunk_id=int(r["chunk_id"]),
                book_id=str(r["book_id"]),
                book_title=str(r["book_title"]),
                author=str(r["author"]),
                chapter_title=str(r["chapter_title"]),
                page_number=r["page_number"],
                chunk_index=int(r["chunk_index"]),
                text=str(r["text"]),
                provenance=str(r["provenance"]),
                score=1.0,
            )
            for r in rows
        ]

    def add_claim(
        self,
        *,
        subject_name: str,
        predicate: str,
        object_value: str,
        verification_status: str = PROVENANCE_EXTRACTED_FROM_BOOK,
        book_id: str | None = None,
        chunk_id: int | None = None,
        source_origin: str = "book_ingestion",
        content_excerpt: str = "",
    ) -> str:
        if verification_status not in VALID_PROVENANCE:
            raise ValueError(f"Invalid verification_status: {verification_status!r}")
        canonical = subject_name.strip().lower()
        if not canonical or not predicate.strip() or not object_value.strip():
            raise ValueError("subject_name, predicate, and object_value must be non-empty")

        now = time.time()
        claim_id = f"clm_{uuid.uuid4().hex[:12]}"
        excerpt = content_excerpt or f"{subject_name} {predicate} {object_value}"
        excerpt_sha = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()

        with self.conn:
            row = self.conn.execute(
                "SELECT concept_id FROM concept_nodes WHERE canonical_name = ?;",
                (canonical,),
            ).fetchone()
            if row is not None:
                concept_id = str(row["concept_id"])
            else:
                concept_id = f"cpt_{uuid.uuid4().hex[:12]}"
                self.conn.execute(
                    """
                    INSERT INTO concept_nodes (concept_id, canonical_name, kind, aliases_json, created_at_unix)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (concept_id, canonical, "entity", "[]", now),
                )

            self.conn.execute(
                """
                INSERT INTO fact_claims (
                    claim_id, subject_id, predicate, object_value,
                    verification_status, superseded_by, updated_at_unix
                ) VALUES (?, ?, ?, ?, ?, NULL, ?);
                """,
                (claim_id, concept_id, predicate.strip(), object_value.strip(), verification_status, now),
            )
            self.conn.execute(
                """
                INSERT INTO evidence_records (
                    evidence_id, claim_id, book_id, chunk_id,
                    source_origin, content_excerpt, content_sha256, recorded_at_unix
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    f"evd_{uuid.uuid4().hex[:12]}",
                    claim_id,
                    book_id,
                    chunk_id,
                    source_origin,
                    excerpt,
                    excerpt_sha,
                    now,
                ),
            )
        return claim_id

    def get_claims(self, subject_name: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT fc.claim_id, cn.canonical_name AS subject, fc.predicate, fc.object_value,
                   fc.verification_status, ev.book_id, ev.chunk_id, ev.source_origin, ev.content_excerpt
            FROM fact_claims fc
            JOIN concept_nodes cn ON cn.concept_id = fc.subject_id
            LEFT JOIN evidence_records ev ON ev.claim_id = fc.claim_id
            WHERE cn.canonical_name = ?
            ORDER BY fc.updated_at_unix ASC;
            """,
            (subject_name.strip().lower(),),
        ).fetchall()
        return [dict(r) for r in rows]

    def remove_book(self, book_id: str) -> bool:
        with self.conn:
            cur = self.conn.execute("DELETE FROM books WHERE book_id = ?;", (book_id,))
            if cur.rowcount == 0:
                return False
            # Clean up claims that now have zero remaining evidence records
            self.conn.execute(
                """
                DELETE FROM fact_claims
                WHERE claim_id NOT IN (SELECT DISTINCT claim_id FROM evidence_records);
                """
            )
            # Clean up concept nodes with zero remaining claims or edges
            self.conn.execute(
                """
                DELETE FROM concept_nodes
                WHERE concept_id NOT IN (SELECT DISTINCT subject_id FROM fact_claims)
                  AND concept_id NOT IN (SELECT DISTINCT src_concept_id FROM relation_edges)
                  AND concept_id NOT IN (SELECT DISTINCT dst_concept_id FROM relation_edges);
                """
            )
        return True

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> KnowledgeStore:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
