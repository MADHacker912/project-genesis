//! Native Rust sparse BM25 retrieval engine over SQLite KnowledgeStore chunks.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use genesis_core::GenesisError;

use crate::storage::{KnowledgeStore, SearchHit};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Config {
    pub k1: f64,
    pub b: f64,
    pub phrase_boost: f64,
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self {
            k1: 1.5,
            b: 0.75,
            phrase_boost: 0.5,
        }
    }
}

/// Deterministic ASCII-lowercased alphanumeric/underscore tokenizer.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

#[derive(Debug, Clone)]
struct IndexedDoc {
    hit: SearchHit,
    doc_len: usize,
}

#[derive(Debug, Clone)]
pub struct SparseBm25Index {
    config: Bm25Config,
    docs: HashMap<i64, IndexedDoc>,
    postings: HashMap<String, Vec<(i64, usize)>>,
    doc_freq: HashMap<String, usize>,
    total_doc_len: usize,
}

impl SparseBm25Index {
    pub fn new(config: Bm25Config) -> Self {
        Self {
            config,
            docs: HashMap::new(),
            postings: HashMap::new(),
            doc_freq: HashMap::new(),
            total_doc_len: 0,
        }
    }

    pub fn build_from_store(
        store: &KnowledgeStore,
        config: Bm25Config,
    ) -> Result<Self, GenesisError> {
        let mut idx = Self::new(config);
        for chunk in store.load_all_chunks()? {
            idx.index_chunk(chunk);
        }
        Ok(idx)
    }

    pub fn rebuild_from_store(&mut self, store: &KnowledgeStore) -> Result<(), GenesisError> {
        self.docs.clear();
        self.postings.clear();
        self.doc_freq.clear();
        self.total_doc_len = 0;
        for chunk in store.load_all_chunks()? {
            self.index_chunk(chunk);
        }
        Ok(())
    }

    pub fn doc_count(&self) -> usize {
        self.docs.len()
    }

    pub fn avg_doc_len(&self) -> f64 {
        if self.docs.is_empty() {
            0.0
        } else {
            self.total_doc_len as f64 / self.docs.len() as f64
        }
    }

    pub fn doc_freq(&self, term: &str) -> usize {
        self.doc_freq
            .get(&term.to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
    }

    pub fn index_chunk(&mut self, chunk: SearchHit) {
        if self.docs.contains_key(&chunk.chunk_id) {
            self.remove_chunk(chunk.chunk_id);
        }
        let tokens = tokenize(&chunk.text);
        let doc_len = tokens.len();
        let mut tf_map: HashMap<String, usize> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok).or_insert(0) += 1;
        }
        for (term, tf) in tf_map {
            *self.doc_freq.entry(term.clone()).or_insert(0) += 1;
            self.postings
                .entry(term)
                .or_default()
                .push((chunk.chunk_id, tf));
        }
        self.total_doc_len += doc_len;
        self.docs.insert(
            chunk.chunk_id,
            IndexedDoc {
                hit: chunk,
                doc_len,
            },
        );
    }

    pub fn remove_chunk(&mut self, chunk_id: i64) -> bool {
        let Some(removed) = self.docs.remove(&chunk_id) else {
            return false;
        };
        self.total_doc_len = self.total_doc_len.saturating_sub(removed.doc_len);
        let unique_terms: HashSet<String> = tokenize(&removed.hit.text).into_iter().collect();
        for term in unique_terms {
            if let Some(list) = self.postings.get_mut(&term) {
                list.retain(|(cid, _)| *cid != chunk_id);
                if list.is_empty() {
                    self.postings.remove(&term);
                    self.doc_freq.remove(&term);
                } else {
                    self.doc_freq.insert(term, list.len());
                }
            }
        }
        true
    }

    pub fn remove_book(&mut self, book_id: &str) -> usize {
        let to_remove: Vec<i64> = self
            .docs
            .iter()
            .filter(|(_, d)| d.hit.book_id == book_id)
            .map(|(cid, _)| *cid)
            .collect();
        let count = to_remove.len();
        for cid in to_remove {
            self.remove_chunk(cid);
        }
        count
    }

    pub fn is_consistent_with(&self, store: &KnowledgeStore) -> Result<bool, GenesisError> {
        let stored = store.load_all_chunks()?;
        if stored.len() != self.docs.len() {
            return Ok(false);
        }
        Ok(stored.iter().all(|c| self.docs.contains_key(&c.chunk_id)))
    }

    pub fn search(
        &self,
        query: &str,
        book_id: Option<&str>,
        chapter_title: Option<&str>,
        top_k: usize,
        min_score: f64,
    ) -> Vec<SearchHit> {
        if self.docs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_tokens = tokenize(query);
        if q_tokens.is_empty() {
            return Vec::new();
        }

        let n_docs = self.docs.len() as f64;
        let avgdl = self.avg_doc_len().max(1.0);
        let mut scores: HashMap<i64, f64> = HashMap::new();

        for term in &q_tokens {
            let Some(postings) = self.postings.get(term) else {
                continue;
            };
            let df = postings.len() as f64;
            let idf = (((n_docs - df + 0.5) / (df + 0.5)) + 1.0).ln().max(0.0);

            for &(chunk_id, tf) in postings {
                let Some(doc) = self.docs.get(&chunk_id) else {
                    continue;
                };
                if let Some(bid) = book_id {
                    if doc.hit.book_id != bid {
                        continue;
                    }
                }
                if let Some(ch) = chapter_title {
                    if !doc
                        .hit
                        .chapter_title
                        .to_ascii_lowercase()
                        .contains(&ch.to_ascii_lowercase())
                    {
                        continue;
                    }
                }
                let tf_f = tf as f64;
                let dl_norm = 1.0 - self.config.b + self.config.b * (doc.doc_len as f64 / avgdl);
                let tf_part = (tf_f * (self.config.k1 + 1.0)) / (tf_f + self.config.k1 * dl_norm);
                *scores.entry(chunk_id).or_insert(0.0) += idf * tf_part;
            }
        }

        let phrase_lower = if q_tokens.len() > 1 {
            Some(query.trim().to_ascii_lowercase())
        } else {
            None
        };

        let mut results: Vec<SearchHit> = scores
            .into_iter()
            .filter_map(|(cid, mut score)| {
                let doc = self.docs.get(&cid)?;
                if let Some(ref phrase) = phrase_lower {
                    if doc.hit.text.to_ascii_lowercase().contains(phrase) {
                        score += self.config.phrase_boost;
                    }
                }
                if score < min_score {
                    return None;
                }
                let mut hit = doc.hit.clone();
                hit.score = score;
                Some(hit)
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        results.truncate(top_k);
        results
    }
}
