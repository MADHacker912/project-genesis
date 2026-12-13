# Project Genesis — Rust Sparse BM25 Retrieval (`R2` / `M1.3`)

**Status:** Implemented & Verified (`crates/genesis-library/src/bm25.rs`)

---

## 1. Retrieval Architecture & Design Choice

```text
SQLite KnowledgeStore (book_chunks)
        |  build_from_store() / rebuild_from_store()
        v
SparseBm25Index (in-RAM inverted index: term -> [(chunk_id, tf)])
        |  search(query, book_id, chapter_title, top_k, min_score)
        v
Ranked SearchHit[] (book_title, author, chapter, page, text, score, provenance)
```

- **Rebuildable In-Memory Inverted Index:** `SparseBm25Index` is rebuilt on demand from SQLite `book_chunks` (`load_all_chunks()`) in milliseconds for local libraries, keeping SQLite as the single source of truth without duplicating persistent index state.
- **Okapi BM25 Formula:** `k1 = 1.5`, `b = 0.75`, `phrase_boost = 0.5` (configurable via `Bm25Config`). Scores are strictly lexical relevance scores—not probabilities or factual confidence.

---

## 2. FTS5 vs. Native Rust BM25

- **SQLite FTS5 (`KnowledgeStore::search_chunks`)** uses SQLite's built-in unicode61 tokenizer and negative-rank `bm25()`.
- **Native Rust `SparseBm25Index`** provides explicit `k1`/`b` control, exact-phrase boosting, deterministic `(score DESC, chunk_id ASC)` tie-breaking, and direct `is_consistent_with(&store)` verification. Both share the same `SearchHit` output contract.
