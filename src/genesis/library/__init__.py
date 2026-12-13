"""Project Genesis Phase 5: Book Reading & Knowledge Acquisition Engine."""

from genesis.library.chunker import TextChunk, chunk_section
from genesis.library.reader import (
    BookMetadata,
    BookSection,
    IngestionProgress,
    MalformedDocumentError,
    SecureDocumentReader,
    SecurityError,
    UnsupportedFormatError,
    compute_file_sha256,
)
from genesis.library.storage import (
    PROVENANCE_CONTRADICTED,
    PROVENANCE_EXTRACTED_FROM_BOOK,
    PROVENANCE_LOCAL_TOOL_VERIFIED,
    PROVENANCE_UNVERIFIED_HYPOTHESIS,
    PROVENANCE_USER_STATED,
    IngestResult,
    KnowledgeStore,
    SearchHit,
)

__all__ = [
    "BookMetadata",
    "BookSection",
    "IngestResult",
    "IngestionProgress",
    "KnowledgeStore",
    "MalformedDocumentError",
    "PROVENANCE_CONTRADICTED",
    "PROVENANCE_EXTRACTED_FROM_BOOK",
    "PROVENANCE_LOCAL_TOOL_VERIFIED",
    "PROVENANCE_UNVERIFIED_HYPOTHESIS",
    "PROVENANCE_USER_STATED",
    "SearchHit",
    "SecureDocumentReader",
    "SecurityError",
    "TextChunk",
    "UnsupportedFormatError",
    "chunk_section",
    "compute_file_sha256",
]
