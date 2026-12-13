# Project Genesis — Rust Knowledge Storage (`R1.2`)

**Status:** Implemented & Verified (`crates/genesis-library/src/storage.rs`)

---

## 1. Implemented Capabilities

- **SQLite + FTS5 (`rusqlite` bundled)**: `PRAGMA foreign_keys = ON`, `WAL` mode, idempotent `schema_migrations` (`v1`).
- **Tables**: `books`, `book_chunks`, `book_chunks_fts` (synced via `AFTER INSERT`/`AFTER DELETE` triggers), `concept_nodes`, `fact_claims`, `relation_edges`, `evidence_records`.
- **Provenance**: `EXTRACTED_FROM_BOOK`, `USER_STATED`, `LOCAL_TOOL_VERIFIED`, `UNVERIFIED_HYPOTHESIS`, `CONTRADICTED`.
- **Operations**: `ingest_book` (SHA-256 duplicate check + transactional chunking), `list_books`, `search_chunks` (FTS5 BM25 + `book_id`/`chapter_title` filtering), `add_claim`/`get_claims` (conflicting claims preserved), and `remove_book` (transactional cascade + orphan cleanup).
