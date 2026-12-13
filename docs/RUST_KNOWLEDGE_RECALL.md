# Project Genesis — Rust Knowledge Recall & CLI (`R3` / `M1.4`)

**Status:** Implemented & Verified (`crates/genesis-cognitive/src/recall.rs`, `crates/genesis-cli/src/main.rs`)

---

## 1. CLI Commands (`genesis library`)

- `genesis library add <file> [--db <path>]` — validates path/format, extracts chapters/pages, chunks, stores in SQLite, updates BM25 index.
- `genesis library list [--db <path>]` — lists imported books with ID, title, author, format, chapter count, chunk count.
- `genesis library info <book_id> [--db <path>]` — displays full metadata & SHA-256.
- `genesis library search <query> [--top-k N] [--min-score F] [--book ID] [--chapter TITLE] [--provenance P] [--db <path>]` — ranked BM25 retrieval with source attribution and contradiction surfacing.
- `genesis library remove <book_id> [--yes] [--db <path>]` — interactive confirmation (or `--yes`) + transactional deletion and index update.

---

## 2. Knowledge Recall API (`genesis-cognitive`)

`KnowledgeRecall` exposes `recall(&RecallRequest) -> Result<RecallResult, GenesisError>`, returning `RecallStatus` (`Found`, `InsufficientEvidence`, `EmptyLibrary`, `InvalidQuery`) and `GroundedAnswerScaffold` (strictly separating `retrieved_evidence` and `contradictory_claims` from `generated_explanation: None`).

---

## 3. Limitations & Chat Lab Readiness

- `generated_explanation` remains `None` until Rust Transformer migration (`R4–R5`) and neural grounding are complete.
- Existing Python `GENESIS CHAT LAB` remains untouched.
