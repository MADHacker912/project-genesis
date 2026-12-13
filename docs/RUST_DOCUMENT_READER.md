# Project Genesis — Rust Document Reader (`R1.1`)

**Status:** Implemented & Verified (`crates/genesis-library/src/reader.rs`, `crates/genesis-library/src/chunker.rs`)

---

## 1. Implemented Capabilities

- **PDF**: `flate2` `FlateDecode` and uncompressed `BT...ET` (`Tj`/`TJ`) text extraction preserving page numbers, `/Title`, and `/Author`.
- **EPUB**: `zip` + `quick-xml` reading `META-INF/container.xml`, Dublin Core metadata, `<spine>` chapter order, and HTML text stripping.
- **TXT & Markdown**: Streaming `BufReader` line-by-line ingestion with `#` / `Chapter N` heading detection.
- **Chunking**: Deterministic `chunk_section()` preferring paragraph and sentence boundaries (`chunk_index`, `chapter_title`, `page_number`).
- **Security**: `allowed_root` canonicalization, extension allowlist, `50 MiB` file cap, EPUB entry (`<= 2000`) and uncompressed size (`<= 100 MiB`) limits, zip-slip (`..`) rejection, and streaming `64 KiB` SHA-256 hashing.
