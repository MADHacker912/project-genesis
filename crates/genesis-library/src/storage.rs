//! Persistent local SQLite + FTS5 knowledge storage for Project Genesis.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use genesis_core::{GenesisError, Provenance};
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};

use crate::chunker::chunk_section;
use crate::reader::SecureDocumentReader;

pub const SCHEMA_VERSION: i64 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestStatus {
    Inserted,
    Duplicate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestResult {
    pub book_id: String,
    pub sha256: String,
    pub title: String,
    pub status: IngestStatus,
    pub chunks_inserted: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BookRecord {
    pub book_id: String,
    pub sha256: String,
    pub title: String,
    pub author: String,
    pub format: String,
    pub file_size_bytes: i64,
    pub total_pages: Option<i64>,
    pub total_chapters: i64,
    pub imported_at_unix: f64,
    pub chunk_count: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub chunk_id: i64,
    pub book_id: String,
    pub book_title: String,
    pub author: String,
    pub chapter_title: String,
    pub page_number: Option<i64>,
    pub chunk_index: i64,
    pub text: String,
    pub provenance: String,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimRecord {
    pub claim_id: String,
    pub subject: String,
    pub predicate: String,
    pub object_value: String,
    pub verification_status: String,
    pub book_id: Option<String>,
    pub chunk_id: Option<i64>,
    pub source_origin: String,
    pub content_excerpt: String,
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn sha256_hex(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    let mut out = String::with_capacity(64);
    for b in h.finalize() {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn sanitize_fts_query(query: &str) -> String {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in query.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(format!("\"{cur}\""));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        tokens.push(format!("\"{cur}\""));
    }
    tokens.join(" ")
}

pub struct KnowledgeStore {
    conn: Connection,
    pub db_path: PathBuf,
    pub fts5_enabled: bool,
}

impl KnowledgeStore {
    pub fn open(db_path: &Path, storage_root: Option<&Path>) -> Result<Self, GenesisError> {
        let parent = db_path
            .parent()
            .ok_or_else(|| GenesisError::InvalidInput("Database path has no parent".into()))?;
        fs::create_dir_all(parent).map_err(|e| GenesisError::Storage(e.to_string()))?;

        let resolved_parent =
            fs::canonicalize(parent).map_err(|e| GenesisError::Storage(e.to_string()))?;
        let file_name = db_path
            .file_name()
            .ok_or_else(|| GenesisError::InvalidInput("Database path has no file name".into()))?;
        let resolved = resolved_parent.join(file_name);

        if let Some(root) = storage_root {
            let resolved_root =
                fs::canonicalize(root).map_err(|e| GenesisError::Storage(e.to_string()))?;
            if !resolved.starts_with(&resolved_root) {
                return Err(GenesisError::SecurityViolation(format!(
                    "Database path {} escapes storage_root {}",
                    db_path.display(),
                    root.display()
                )));
            }
        }

        let conn = Connection::open(&resolved).map_err(|e| GenesisError::Storage(e.to_string()))?;
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;")
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let fts5_enabled = Self::check_fts5(&conn);
        let mut store = Self {
            conn,
            db_path: resolved,
            fts5_enabled,
        };
        store.migrate()?;
        Ok(store)
    }

    fn check_fts5(conn: &Connection) -> bool {
        let ok = conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS _fts5_probe USING fts5(x); DROP TABLE IF EXISTS _fts5_probe;",
        );
        ok.is_ok()
    }

    fn migrate(&mut self) -> Result<(), GenesisError> {
        let tx = self
            .conn
            .transaction()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at_unix REAL NOT NULL);",
        )
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let current: Option<i64> = tx
            .query_row("SELECT MAX(version) FROM schema_migrations;", [], |r| {
                r.get(0)
            })
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        if current.unwrap_or(0) < 1 {
            tx.execute_batch(
                "
                CREATE TABLE IF NOT EXISTS books (
                    book_id TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    format TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    total_pages INTEGER,
                    total_chapters INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    imported_at_unix REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS book_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    section_index INTEGER NOT NULL,
                    chapter_title TEXT NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    provenance TEXT NOT NULL,
                    UNIQUE(book_id, chunk_index)
                );
                CREATE INDEX IF NOT EXISTS idx_book_chunks_book ON book_chunks(book_id);
                CREATE INDEX IF NOT EXISTS idx_book_chunks_chapter ON book_chunks(book_id, chapter_title);
                CREATE TABLE IF NOT EXISTS concept_nodes (
                    concept_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    created_at_unix REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS fact_claims (
                    claim_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL REFERENCES concept_nodes(concept_id) ON DELETE CASCADE,
                    predicate TEXT NOT NULL,
                    object_value TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    superseded_by TEXT,
                    updated_at_unix REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fact_claims_subject ON fact_claims(subject_id);
                CREATE TABLE IF NOT EXISTS relation_edges (
                    edge_id TEXT PRIMARY KEY,
                    src_concept_id TEXT NOT NULL REFERENCES concept_nodes(concept_id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL,
                    dst_concept_id TEXT NOT NULL REFERENCES concept_nodes(concept_id) ON DELETE CASCADE,
                    weight REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evidence_records (
                    evidence_id TEXT PRIMARY KEY,
                    claim_id TEXT NOT NULL REFERENCES fact_claims(claim_id) ON DELETE CASCADE,
                    book_id TEXT REFERENCES books(book_id) ON DELETE CASCADE,
                    chunk_id INTEGER REFERENCES book_chunks(chunk_id) ON DELETE CASCADE,
                    source_origin TEXT NOT NULL,
                    content_excerpt TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    recorded_at_unix REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evidence_book ON evidence_records(book_id);
                CREATE INDEX IF NOT EXISTS idx_evidence_claim ON evidence_records(claim_id);
                ",
            )
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

            if self.fts5_enabled {
                tx.execute_batch(
                    "
                    CREATE VIRTUAL TABLE IF NOT EXISTS book_chunks_fts USING fts5(
                        text,
                        chapter_title,
                        content='book_chunks',
                        content_rowid='chunk_id'
                    );
                    CREATE TRIGGER IF NOT EXISTS book_chunks_ai AFTER INSERT ON book_chunks BEGIN
                        INSERT INTO book_chunks_fts(rowid, text, chapter_title)
                        VALUES (new.chunk_id, new.text, new.chapter_title);
                    END;
                    CREATE TRIGGER IF NOT EXISTS book_chunks_ad AFTER DELETE ON book_chunks BEGIN
                        INSERT INTO book_chunks_fts(book_chunks_fts, rowid, text, chapter_title)
                        VALUES ('delete', old.chunk_id, old.text, old.chapter_title);
                    END;
                    ",
                )
                .map_err(|e| GenesisError::Storage(e.to_string()))?;
            }

            tx.execute(
                "INSERT INTO schema_migrations (version, applied_at_unix) VALUES (?1, ?2);",
                params![1i64, now_unix()],
            )
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        }

        tx.commit()
            .map_err(|e| GenesisError::Storage(e.to_string()))
    }

    pub fn get_schema_version(&self) -> Result<i64, GenesisError> {
        let v: Option<i64> = self
            .conn
            .query_row("SELECT MAX(version) FROM schema_migrations;", [], |r| {
                r.get(0)
            })
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        Ok(v.unwrap_or(0))
    }

    pub fn ingest_book(
        &mut self,
        reader: &SecureDocumentReader,
        path: &Path,
        max_chunk_chars: usize,
    ) -> Result<IngestResult, GenesisError> {
        let meta = reader.read_metadata(path)?;
        let existing: Option<(String, String)> = self
            .conn
            .query_row(
                "SELECT book_id, title FROM books WHERE sha256 = ?1;",
                params![&meta.sha256],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        if let Some((book_id, title)) = existing {
            return Ok(IngestResult {
                book_id,
                sha256: meta.sha256,
                title,
                status: IngestStatus::Duplicate,
                chunks_inserted: 0,
            });
        }

        let sections = reader.read_sections::<fn(_)>(path, None)?;
        let tx = self
            .conn
            .transaction()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        tx.execute(
            "INSERT INTO books (book_id, sha256, title, author, format, file_size_bytes, total_pages, total_chapters, metadata_json, imported_at_unix)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);",
            params![
                &meta.book_id,
                &meta.sha256,
                &meta.title,
                &meta.author,
                meta.format.as_str(),
                meta.file_size_bytes as i64,
                meta.total_pages.map(|p| p as i64),
                meta.total_chapters as i64,
                "{}",
                now_unix(),
            ],
        )
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let mut chunks_inserted = 0usize;
        let mut next_idx = 0usize;
        for sec in &sections {
            let chunks = chunk_section(sec, next_idx, max_chunk_chars)?;
            for ch in &chunks {
                tx.execute(
                    "INSERT INTO book_chunks (book_id, chunk_index, section_index, chapter_title, page_number, text, char_count, provenance)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8);",
                    params![
                        &meta.book_id,
                        ch.chunk_index as i64,
                        ch.section_index as i64,
                        &ch.chapter_title,
                        ch.page_number.map(|p| p as i64),
                        &ch.text,
                        ch.char_count as i64,
                        Provenance::ExtractedFromBook.as_str(),
                    ],
                )
                .map_err(|e| GenesisError::Storage(e.to_string()))?;
                chunks_inserted += 1;
            }
            next_idx += chunks.len();
        }

        tx.commit()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        Ok(IngestResult {
            book_id: meta.book_id,
            sha256: meta.sha256,
            title: meta.title,
            status: IngestStatus::Inserted,
            chunks_inserted,
        })
    }

    pub fn list_books(&self) -> Result<Vec<BookRecord>, GenesisError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT b.book_id, b.sha256, b.title, b.author, b.format, b.file_size_bytes,
                        b.total_pages, b.total_chapters, b.imported_at_unix, COUNT(c.chunk_id) AS chunk_count
                 FROM books b
                 LEFT JOIN book_chunks c ON c.book_id = b.book_id
                 GROUP BY b.book_id
                 ORDER BY b.imported_at_unix DESC;",
            )
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let rows = stmt
            .query_map([], |r| {
                Ok(BookRecord {
                    book_id: r.get(0)?,
                    sha256: r.get(1)?,
                    title: r.get(2)?,
                    author: r.get(3)?,
                    format: r.get(4)?,
                    file_size_bytes: r.get(5)?,
                    total_pages: r.get(6)?,
                    total_chapters: r.get(7)?,
                    imported_at_unix: r.get(8)?,
                    chunk_count: r.get(9)?,
                })
            })
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| GenesisError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn get_book(&self, book_id: &str) -> Result<Option<BookRecord>, GenesisError> {
        self.conn
            .query_row(
                "SELECT b.book_id, b.sha256, b.title, b.author, b.format, b.file_size_bytes,
                        b.total_pages, b.total_chapters, b.imported_at_unix, COUNT(c.chunk_id) AS chunk_count
                 FROM books b
                 LEFT JOIN book_chunks c ON c.book_id = b.book_id
                 WHERE b.book_id = ?1
                 GROUP BY b.book_id;",
                params![book_id],
                |r| {
                    Ok(BookRecord {
                        book_id: r.get(0)?,
                        sha256: r.get(1)?,
                        title: r.get(2)?,
                        author: r.get(3)?,
                        format: r.get(4)?,
                        file_size_bytes: r.get(5)?,
                        total_pages: r.get(6)?,
                        total_chapters: r.get(7)?,
                        imported_at_unix: r.get(8)?,
                        chunk_count: r.get(9)?,
                    })
                },
            )
            .optional()
            .map_err(|e| GenesisError::Storage(e.to_string()))
    }

    pub fn search_chunks(
        &self,
        query: &str,
        book_id: Option<&str>,
        chapter_title: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>, GenesisError> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let lim = limit.clamp(1, 100) as i64;
        let fts_q = sanitize_fts_query(query);
        if fts_q.is_empty() {
            return Ok(Vec::new());
        }

        let mut sql = String::from(
            "SELECT c.chunk_id, c.book_id, b.title, b.author, c.chapter_title, c.page_number,
                    c.chunk_index, c.text, c.provenance, bm25(book_chunks_fts) AS rank_score
             FROM book_chunks_fts
             JOIN book_chunks c ON c.chunk_id = book_chunks_fts.rowid
             JOIN books b ON b.book_id = c.book_id
             WHERE book_chunks_fts MATCH ?1",
        );

        let mut bind_vals: Vec<rusqlite::types::Value> = vec![fts_q.into()];
        if let Some(bid) = book_id {
            sql.push_str(&format!(" AND c.book_id = ?{}", bind_vals.len() + 1));
            bind_vals.push(bid.to_string().into());
        }
        if let Some(ch) = chapter_title {
            sql.push_str(&format!(
                " AND c.chapter_title LIKE ?{}",
                bind_vals.len() + 1
            ));
            bind_vals.push(format!("%{ch}%").into());
        }
        sql.push_str(&format!(
            " ORDER BY rank_score ASC LIMIT ?{};",
            bind_vals.len() + 1
        ));
        bind_vals.push(lim.into());

        let mut stmt = self
            .conn
            .prepare(&sql)
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(bind_vals), |r| {
                let rank: f64 = r.get(9)?;
                Ok(SearchHit {
                    chunk_id: r.get(0)?,
                    book_id: r.get(1)?,
                    book_title: r.get(2)?,
                    author: r.get(3)?,
                    chapter_title: r.get(4)?,
                    page_number: r.get(5)?,
                    chunk_index: r.get(6)?,
                    text: r.get(7)?,
                    provenance: r.get(8)?,
                    score: -rank,
                })
            })
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| GenesisError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_claim(
        &mut self,
        subject_name: &str,
        predicate: &str,
        object_value: &str,
        provenance: Provenance,
        book_id: Option<&str>,
        chunk_id: Option<i64>,
        source_origin: &str,
        content_excerpt: &str,
    ) -> Result<String, GenesisError> {
        let canonical = subject_name.trim().to_ascii_lowercase();
        if canonical.is_empty() || predicate.trim().is_empty() || object_value.trim().is_empty() {
            return Err(GenesisError::InvalidInput(
                "subject_name, predicate, and object_value must be non-empty".into(),
            ));
        }

        let now = now_unix();
        let seed_hex = sha256_hex(&format!("{canonical}:{predicate}:{object_value}:{now}"));
        let claim_id = format!("clm_{}", &seed_hex[..12]);
        let excerpt = if content_excerpt.is_empty() {
            format!("{subject_name} {predicate} {object_value}")
        } else {
            content_excerpt.to_string()
        };
        let excerpt_sha = sha256_hex(&excerpt);

        let tx = self
            .conn
            .transaction()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let existing_cpt: Option<String> = tx
            .query_row(
                "SELECT concept_id FROM concept_nodes WHERE canonical_name = ?1;",
                params![&canonical],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let concept_id = if let Some(cid) = existing_cpt {
            cid
        } else {
            let cid = format!("cpt_{}", &sha256_hex(&canonical)[..12]);
            tx.execute(
                "INSERT INTO concept_nodes (concept_id, canonical_name, kind, aliases_json, created_at_unix)
                 VALUES (?1, ?2, 'entity', '[]', ?3);",
                params![&cid, &canonical, now],
            )
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
            cid
        };

        tx.execute(
            "INSERT INTO fact_claims (claim_id, subject_id, predicate, object_value, verification_status, superseded_by, updated_at_unix)
             VALUES (?1, ?2, ?3, ?4, ?5, NULL, ?6);",
            params![
                &claim_id,
                &concept_id,
                predicate.trim(),
                object_value.trim(),
                provenance.as_str(),
                now
            ],
        )
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let evd_id = format!(
            "evd_{}",
            &sha256_hex(&format!("{claim_id}:{excerpt_sha}"))[..12]
        );
        tx.execute(
            "INSERT INTO evidence_records (evidence_id, claim_id, book_id, chunk_id, source_origin, content_excerpt, content_sha256, recorded_at_unix)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8);",
            params![
                &evd_id,
                &claim_id,
                book_id,
                chunk_id,
                source_origin,
                &excerpt,
                &excerpt_sha,
                now
            ],
        )
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

        tx.commit()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        Ok(claim_id)
    }

    pub fn get_claims(&self, subject_name: &str) -> Result<Vec<ClaimRecord>, GenesisError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT fc.claim_id, cn.canonical_name, fc.predicate, fc.object_value,
                        fc.verification_status, ev.book_id, ev.chunk_id, ev.source_origin, ev.content_excerpt
                 FROM fact_claims fc
                 JOIN concept_nodes cn ON cn.concept_id = fc.subject_id
                 LEFT JOIN evidence_records ev ON ev.claim_id = fc.claim_id
                 WHERE cn.canonical_name = ?1
                 ORDER BY fc.updated_at_unix ASC;",
            )
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let rows = stmt
            .query_map(params![subject_name.trim().to_ascii_lowercase()], |r| {
                Ok(ClaimRecord {
                    claim_id: r.get(0)?,
                    subject: r.get(1)?,
                    predicate: r.get(2)?,
                    object_value: r.get(3)?,
                    verification_status: r.get(4)?,
                    book_id: r.get(5)?,
                    chunk_id: r.get(6)?,
                    source_origin: r.get(7)?,
                    content_excerpt: r.get(8)?,
                })
            })
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| GenesisError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn remove_book(&mut self, book_id: &str) -> Result<bool, GenesisError> {
        let tx = self
            .conn
            .transaction()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        let deleted = tx
            .execute("DELETE FROM books WHERE book_id = ?1;", params![book_id])
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        if deleted == 0 {
            return Ok(false);
        }

        tx.execute(
            "DELETE FROM fact_claims WHERE claim_id NOT IN (SELECT DISTINCT claim_id FROM evidence_records);",
            [],
        )
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

        tx.execute(
            "DELETE FROM concept_nodes
             WHERE concept_id NOT IN (SELECT DISTINCT subject_id FROM fact_claims)
               AND concept_id NOT IN (SELECT DISTINCT src_concept_id FROM relation_edges)
               AND concept_id NOT IN (SELECT DISTINCT dst_concept_id FROM relation_edges);",
            [],
        )
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

        tx.commit()
            .map_err(|e| GenesisError::Storage(e.to_string()))?;
        Ok(true)
    }

    pub fn load_all_chunks(&self) -> Result<Vec<SearchHit>, GenesisError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.chunk_id, c.book_id, b.title, b.author, c.chapter_title, c.page_number,
                        c.chunk_index, c.text, c.provenance
                 FROM book_chunks c
                 JOIN books b ON b.book_id = c.book_id
                 ORDER BY c.chunk_id ASC;",
            )
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let rows = stmt
            .query_map([], |r| {
                Ok(SearchHit {
                    chunk_id: r.get(0)?,
                    book_id: r.get(1)?,
                    book_title: r.get(2)?,
                    author: r.get(3)?,
                    chapter_title: r.get(4)?,
                    page_number: r.get(5)?,
                    chunk_index: r.get(6)?,
                    text: r.get(7)?,
                    provenance: r.get(8)?,
                    score: 0.0,
                })
            })
            .map_err(|e| GenesisError::Storage(e.to_string()))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| GenesisError::Storage(e.to_string()))?);
        }
        Ok(out)
    }
}
