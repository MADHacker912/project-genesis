# Project Genesis — Persistent Knowledge Storage (`M1.2`)

**Status:** Implemented & Verified (`src/genesis/library/chunker.py`, `src/genesis/library/storage.py`)  
**Storage Backend:** Local SQLite (`PRAGMA foreign_keys = ON`, `WAL` mode) + FTS5 full-text search

---

## 1. Implemented SQLite Schema (`schema_migrations` v1)

- `books`: `book_id` (PK, 16-char SHA-256 prefix), `sha256` (UNIQUE), `title`, `author`, `format`, `file_size_bytes`, `total_pages`, `total_chapters`, `metadata_json`, `imported_at_unix`.
- `book_chunks`: `chunk_id` (PK), `book_id` (FK `ON DELETE CASCADE`), `chunk_index`, `section_index`, `chapter_title`, `page_number`, `text`, `char_count`, `provenance`.
- `book_chunks_fts`: SQLite FTS5 virtual table synced via `AFTER INSERT` / `AFTER DELETE` triggers (with automatic `LIKE` fallback if FTS5 is unavailable).
- `concept_nodes`, `fact_claims`, `relation_edges`, `evidence_records`: Provenance-tracked relational graph (`EXTRACTED_FROM_BOOK`, `USER_STATED`, `LOCAL_TOOL_VERIFIED`, `UNVERIFIED_HYPOTHESIS`, `CONTRADICTED`).

---

## 2. Chunking & Provenance Rules

- `chunk_section()` deterministically splits sections on paragraph and sentence boundaries (`max_chars=800` default) without discarding text, preserving `chapter_title`, `page_number`, and `chunk_index`.
- Extracted book claims default to `EXTRACTED_FROM_BOOK` and are **never** auto-promoted to `LOCAL_TOOL_VERIFIED`. Conflicting claims from different books are preserved side-by-side.
- `remove_book(book_id)` runs inside a transaction, cascading `book_chunks` / `book_chunks_fts` / `evidence_records` and cleaning orphaned claims/concepts while leaving unrelated books intact.

---

## 3. Limitations

- Neural knowledge extraction and `genesis library` CLI commands are not yet wired (planned for M1.3/M1.4).
- Local SQLite databases (`memory_store/*.sqlite`) and imported books are excluded from Git via `.gitignore`.
