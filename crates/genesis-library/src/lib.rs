//! Book reading, SQLite knowledge storage, and sparse BM25 retrieval for Project Genesis.

pub mod bm25;
pub mod chunker;
pub mod reader;
pub mod storage;

pub use bm25::{tokenize, Bm25Config, SparseBm25Index};
pub use chunker::{chunk_section, TextChunk};
pub use genesis_core::{GenesisError, Provenance};
pub use reader::{
    compute_file_sha256, BookFormat, BookMetadata, BookSection, IngestionProgress,
    SecureDocumentReader,
};
pub use storage::{
    BookRecord, ClaimRecord, IngestResult, IngestStatus, KnowledgeStore, SearchHit, SCHEMA_VERSION,
};
