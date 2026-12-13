//! Knowledge Recall interface and evidence-grounded response scaffolding.

use std::path::Path;

use genesis_core::{GenesisError, Provenance};
use genesis_library::{
    tokenize, Bm25Config, BookRecord, ClaimRecord, IngestResult, KnowledgeStore, SearchHit,
    SecureDocumentReader, SparseBm25Index,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallStatus {
    Found,
    InsufficientEvidence,
    EmptyLibrary,
    InvalidQuery,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecallRequest {
    pub query: String,
    pub book_id: Option<String>,
    pub chapter_title: Option<String>,
    pub provenance: Option<Provenance>,
    pub top_k: usize,
    pub min_score: f64,
}

impl RecallRequest {
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            book_id: None,
            chapter_title: None,
            provenance: None,
            top_k: 5,
            min_score: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedEvidence {
    pub book_id: String,
    pub book_title: String,
    pub author: String,
    pub chunk_id: i64,
    pub chapter_title: String,
    pub page_number: Option<i64>,
    pub text: String,
    pub score: f64,
    pub provenance: String,
}

impl From<SearchHit> for RetrievedEvidence {
    fn from(h: SearchHit) -> Self {
        Self {
            book_id: h.book_id,
            book_title: h.book_title,
            author: h.author,
            chunk_id: h.chunk_id,
            chapter_title: h.chapter_title,
            page_number: h.page_number,
            text: h.text,
            score: h.score,
            provenance: h.provenance,
        }
    }
}

/// Structured scaffold separating retrieved evidence from future neural generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundedAnswerScaffold {
    pub retrieved_evidence: Vec<RetrievedEvidence>,
    pub generated_explanation: Option<String>,
    pub unsupported_notice: Option<String>,
    pub contradictory_claims: Vec<ClaimRecord>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecallResult {
    pub status: RecallStatus,
    pub query: String,
    pub scaffold: GroundedAnswerScaffold,
}

pub struct KnowledgeRecall {
    store: KnowledgeStore,
    index: SparseBm25Index,
}

impl KnowledgeRecall {
    pub fn open(db_path: &Path, storage_root: Option<&Path>) -> Result<Self, GenesisError> {
        let store = KnowledgeStore::open(db_path, storage_root)?;
        let index = SparseBm25Index::build_from_store(&store, Bm25Config::default())?;
        Ok(Self { store, index })
    }

    pub fn store(&self) -> &KnowledgeStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut KnowledgeStore {
        &mut self.store
    }

    pub fn index(&self) -> &SparseBm25Index {
        &self.index
    }

    pub fn ensure_index_consistent(&mut self) -> Result<(), GenesisError> {
        if !self.index.is_consistent_with(&self.store)? {
            self.index.rebuild_from_store(&self.store)?;
        }
        Ok(())
    }

    pub fn ingest_book(
        &mut self,
        reader: &SecureDocumentReader,
        path: &Path,
        max_chunk_chars: usize,
    ) -> Result<IngestResult, GenesisError> {
        let res = self.store.ingest_book(reader, path, max_chunk_chars)?;
        self.index.rebuild_from_store(&self.store)?;
        Ok(res)
    }

    pub fn remove_book(&mut self, book_id: &str) -> Result<bool, GenesisError> {
        let removed = self.store.remove_book(book_id)?;
        if removed {
            self.index.remove_book(book_id);
        }
        Ok(removed)
    }

    pub fn list_books(&self) -> Result<Vec<BookRecord>, GenesisError> {
        self.store.list_books()
    }

    pub fn get_book(&self, book_id: &str) -> Result<Option<BookRecord>, GenesisError> {
        self.store.get_book(book_id)
    }

    pub fn recall(&mut self, req: &RecallRequest) -> Result<RecallResult, GenesisError> {
        let trimmed = req.query.trim();
        if trimmed.is_empty() || tokenize(trimmed).is_empty() {
            return Ok(RecallResult {
                status: RecallStatus::InvalidQuery,
                query: req.query.clone(),
                scaffold: GroundedAnswerScaffold {
                    retrieved_evidence: Vec::new(),
                    generated_explanation: None,
                    unsupported_notice: Some(
                        "Query is empty or contains no searchable terms.".into(),
                    ),
                    contradictory_claims: Vec::new(),
                },
            });
        }

        self.ensure_index_consistent()?;

        if self.index.doc_count() == 0 {
            return Ok(RecallResult {
                status: RecallStatus::EmptyLibrary,
                query: req.query.clone(),
                scaffold: GroundedAnswerScaffold {
                    retrieved_evidence: Vec::new(),
                    generated_explanation: None,
                    unsupported_notice: Some(
                        "Knowledge library is empty. Import a book first.".into(),
                    ),
                    contradictory_claims: Vec::new(),
                },
            });
        }

        let raw_hits = self.index.search(
            trimmed,
            req.book_id.as_deref(),
            req.chapter_title.as_deref(),
            req.top_k.max(1) * 2,
            req.min_score,
        );

        let mut evidence: Vec<RetrievedEvidence> = raw_hits
            .into_iter()
            .filter(|h| match req.provenance {
                Some(p) => h.provenance == p.as_str(),
                None => true,
            })
            .take(req.top_k)
            .map(RetrievedEvidence::from)
            .collect();

        // Collect any stored claims matching query tokens to surface contradictions honestly
        let mut contradictory_claims = Vec::new();
        for tok in tokenize(trimmed) {
            if let Ok(claims) = self.store.get_claims(&tok) {
                if claims.len() > 1 {
                    contradictory_claims.extend(claims);
                }
            }
        }

        if evidence.is_empty() {
            return Ok(RecallResult {
                status: RecallStatus::InsufficientEvidence,
                query: req.query.clone(),
                scaffold: GroundedAnswerScaffold {
                    retrieved_evidence: Vec::new(),
                    generated_explanation: None,
                    unsupported_notice: Some(
                        "No sufficient evidence found in the local library for this query.".into(),
                    ),
                    contradictory_claims,
                },
            });
        }

        // Preserve deterministic order
        evidence.truncate(req.top_k);
        Ok(RecallResult {
            status: RecallStatus::Found,
            query: req.query.clone(),
            scaffold: GroundedAnswerScaffold {
                retrieved_evidence: evidence,
                generated_explanation: None,
                unsupported_notice: None,
                contradictory_claims,
            },
        })
    }
}
