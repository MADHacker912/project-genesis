# Project Genesis — Book Reading & Knowledge Acquisition Engine (`M1.1–M1.2`)

**Status:** M1.1 (Document Reader) & M1.2 (Persistent SQLite + FTS5 Storage) Complete

---

## 1. Supported Formats & Security (`src/genesis/library/reader.py`)

`SecureDocumentReader` streams documents incrementally in pure Python stdlib:
- **PDF**: `zlib` `FlateDecode` and uncompressed `BT...ET` (`Tj`/`TJ`) text extraction with page numbers and `/Title` / `/Author` metadata.
- **EPUB**: `zipfile` + `xml.etree.ElementTree` + `HTMLParser` reading `META-INF/container.xml`, Dublin Core metadata, and `<spine>` chapters.
- **TXT & Markdown**: Streaming line-by-line reader splitting on `#` / `Chapter N` headings.

Security controls enforce `allowed_root` containment, symlink escape blocking, `50 MiB` file size cap, EPUB entry/uncompressed size limits, zip-slip (`..`) rejection, and streaming `64 KiB` SHA-256 duplicate detection.

---

## 2. Persistent Storage & Retrieval (`src/genesis/library/storage.py`)

`KnowledgeStore` stores books, deterministic chunks (`chunker.py`), and provenance-tagged claims in local SQLite with FTS5 BM25 ranking (`search_chunks()`), book/chapter filtering, and transactional `remove_book()`.

---

## 3. Current Scope

- M1.1 and M1.2 are implemented and tested (`tests/test_book_reader.py`, `tests/test_knowledge_storage.py`).
- Sparse NumPy BM25 hybrid ranking (M1.3), `genesis library` CLI / recall interface (M1.4), and evaluation integration (M1.5) are the next milestones.
