"""Tests for Phase 5 M1.2 Persistent Book & Knowledge Storage."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from genesis.library import (
    PROVENANCE_EXTRACTED_FROM_BOOK,
    PROVENANCE_USER_STATED,
    KnowledgeStore,
    SecureDocumentReader,
    SecurityError,
)


def test_db_init_and_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "memory_store" / "knowledge.sqlite"
    with KnowledgeStore(db_path, storage_root=tmp_path) as store:
        assert store.get_schema_version() == 1
        assert store.fts5_enabled is True
        tables = {
            r[0]
            for r in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view');"
            ).fetchall()
        }
        for expected in (
            "books",
            "book_chunks",
            "concept_nodes",
            "fact_claims",
            "relation_edges",
            "evidence_records",
            "schema_migrations",
        ):
            assert expected in tables


def test_ingest_duplicate_and_persistence_across_restart(tmp_path: Path) -> None:
    book = tmp_path / "mechanics.md"
    book.write_text(
        "# Classical Mechanics\nAuthor: I. Newton\n\n## Second Law\nForce equals mass times acceleration.\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "knowledge.sqlite"
    reader = SecureDocumentReader(allowed_root=tmp_path)

    with KnowledgeStore(db_path, storage_root=tmp_path) as store:
        res1 = store.ingest_book(reader, book)
        assert res1.status == "inserted"
        assert res1.chunks_inserted >= 2

        res2 = store.ingest_book(reader, book)
        assert res2.status == "duplicate"
        assert res2.book_id == res1.book_id
        assert res2.chunks_inserted == 0

    # Reopen from disk to verify persistence
    with KnowledgeStore(db_path, storage_root=tmp_path) as store2:
        books = store2.list_books()
        assert len(books) == 1
        assert books[0]["title"] == "Classical Mechanics"
        hits = store2.search_chunks("acceleration")
        assert len(hits) == 1
        assert hits[0].chapter_title == "Second Law"
        assert hits[0].provenance == PROVENANCE_EXTRACTED_FROM_BOOK


def test_multi_book_search_and_chapter_filter(tmp_path: Path) -> None:
    b1 = tmp_path / "physics.txt"
    b1.write_text("Chapter 1\nNewton Second Law states F = m * a.\n", encoding="utf-8")
    b2 = tmp_path / "optics.txt"
    b2.write_text("Chapter 2\nLight refracts according to Snell law.\n", encoding="utf-8")

    db_path = tmp_path / "knowledge.sqlite"
    reader = SecureDocumentReader(allowed_root=tmp_path)
    with KnowledgeStore(db_path, storage_root=tmp_path) as store:
        r1 = store.ingest_book(reader, b1)
        r2 = store.ingest_book(reader, b2)

        all_hits = store.search_chunks("law")
        assert len(all_hits) == 2
        assert {h.book_id for h in all_hits} == {r1.book_id, r2.book_id}

        filtered = store.search_chunks("law", book_id=r1.book_id, chapter_title="Chapter 1")
        assert len(filtered) == 1
        assert filtered[0].book_id == r1.book_id


def test_conflicting_claims_preserved_and_safe_book_removal(tmp_path: Path) -> None:
    b1 = tmp_path / "book_a.txt"
    b1.write_text("Light is a wave.", encoding="utf-8")
    b2 = tmp_path / "book_b.txt"
    b2.write_text("Light is a particle.", encoding="utf-8")

    db_path = tmp_path / "knowledge.sqlite"
    reader = SecureDocumentReader(allowed_root=tmp_path)
    with KnowledgeStore(db_path, storage_root=tmp_path) as store:
        ra = store.ingest_book(reader, b1)
        rb = store.ingest_book(reader, b2)

        store.add_claim(
            subject_name="light",
            predicate="nature",
            object_value="wave",
            verification_status=PROVENANCE_EXTRACTED_FROM_BOOK,
            book_id=ra.book_id,
            content_excerpt="Light is a wave.",
        )
        store.add_claim(
            subject_name="light",
            predicate="nature",
            object_value="particle",
            verification_status=PROVENANCE_EXTRACTED_FROM_BOOK,
            book_id=rb.book_id,
            content_excerpt="Light is a particle.",
        )
        store.add_claim(
            subject_name="gravity",
            predicate="constant",
            object_value="9.81 m/s^2",
            verification_status=PROVENANCE_USER_STATED,
        )

        claims = store.get_claims("light")
        assert len(claims) == 2
        assert {c["object_value"] for c in claims} == {"wave", "particle"}

        # Remove book A: book B's claim and user-stated gravity claim must remain
        assert store.remove_book(ra.book_id) is True
        assert store.remove_book("nonexistent") is False
        remaining_light = store.get_claims("light")
        assert len(remaining_light) == 1
        assert remaining_light[0]["object_value"] == "particle"
        assert len(store.get_claims("gravity")) == 1
        assert store.search_chunks("wave") == []
        assert len(store.search_chunks("particle")) == 1


def test_foreign_key_rollback_security_and_invalid_inputs(tmp_path: Path) -> None:
    outside = tmp_path.parent / "escape_db.sqlite"
    with pytest.raises(SecurityError):
        KnowledgeStore(outside, storage_root=tmp_path)

    db_path = tmp_path / "knowledge.sqlite"
    with KnowledgeStore(db_path, storage_root=tmp_path) as store:
        with pytest.raises(sqlite3.IntegrityError):
            with store.conn:
                store.conn.execute(
                    "INSERT INTO book_chunks (book_id, chunk_index, section_index, chapter_title, page_number, text, char_count, provenance) "
                    "VALUES ('missing_book', 0, 0, 'Ch1', 1, 'text', 4, 'EXTRACTED_FROM_BOOK');"
                )
        with pytest.raises(ValueError):
            store.add_claim(subject_name="x", predicate="y", object_value="z", verification_status="FAKE_STATUS")
        assert store.search_chunks("   ") == []
