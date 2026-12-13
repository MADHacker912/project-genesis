//! Deterministic, boundary-aware text chunking for ingested book sections.

use genesis_core::GenesisError;

use crate::reader::BookSection;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    pub chunk_index: usize,
    pub section_index: usize,
    pub chapter_title: String,
    pub page_number: Option<usize>,
    pub text: String,
    pub char_count: usize,
}

fn split_long_unit(text: &str, max_chars: usize) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut cur_len = 0usize;

    for w in text.split(' ') {
        if w.chars().count() > max_chars {
            if !cur.is_empty() {
                parts.push(cur.join(" "));
                cur.clear();
                cur_len = 0;
            }
            let chars: Vec<char> = w.chars().collect();
            for chunk in chars.chunks(max_chars) {
                parts.push(chunk.iter().collect());
            }
            continue;
        }
        let w_len = w.chars().count();
        let add_len = if cur.is_empty() { w_len } else { w_len + 1 };
        if cur_len + add_len > max_chars && !cur.is_empty() {
            parts.push(cur.join(" "));
            cur = vec![w];
            cur_len = w_len;
        } else {
            cur.push(w);
            cur_len += add_len;
        }
    }
    if !cur.is_empty() {
        parts.push(cur.join(" "));
    }
    parts
}

fn split_sentences(para: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = para.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if (bytes[i] == b'.' || bytes[i] == b'!' || bytes[i] == b'?')
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_whitespace()
        {
            let slice = para[start..=i].trim();
            if !slice.is_empty() {
                out.push(slice.to_string());
            }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            start = i;
            continue;
        }
        i += 1;
    }
    let tail = para[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Deterministically split a `BookSection` into chunks preferring paragraph/sentence boundaries.
pub fn chunk_section(
    section: &BookSection,
    start_chunk_index: usize,
    max_chars: usize,
) -> Result<Vec<TextChunk>, GenesisError> {
    if max_chars < 64 {
        return Err(GenesisError::InvalidInput("max_chars must be >= 64".into()));
    }
    let raw = section.text.trim();
    if raw.is_empty() {
        return Ok(Vec::new());
    }

    let mut units = Vec::new();
    for para in raw.split("\n\n").map(str::trim).filter(|s| !s.is_empty()) {
        if para.chars().count() <= max_chars {
            units.push(para.to_string());
        } else {
            for sent in split_sentences(para) {
                if sent.chars().count() <= max_chars {
                    units.push(sent);
                } else {
                    units.extend(split_long_unit(&sent, max_chars));
                }
            }
        }
    }

    let mut chunks = Vec::new();
    let mut buf: Vec<String> = Vec::new();
    let mut buf_len = 0usize;
    let mut idx = start_chunk_index;

    for unit in units {
        let u_len = unit.chars().count();
        let sep_len = if buf.is_empty() { 0 } else { 2 };
        if buf_len + sep_len + u_len > max_chars && !buf.is_empty() {
            let joined = buf.join("\n\n");
            let char_count = joined.chars().count();
            chunks.push(TextChunk {
                chunk_index: idx,
                section_index: section.section_index,
                chapter_title: section.title.clone(),
                page_number: section.page_number,
                text: joined,
                char_count,
            });
            idx += 1;
            buf = vec![unit];
            buf_len = u_len;
        } else {
            buf.push(unit);
            buf_len += sep_len + u_len;
        }
    }

    if !buf.is_empty() {
        let joined = buf.join("\n\n");
        let char_count = joined.chars().count();
        chunks.push(TextChunk {
            chunk_index: idx,
            section_index: section.section_index,
            chapter_title: section.title.clone(),
            page_number: section.page_number,
            text: joined,
            char_count,
        });
    }

    Ok(chunks)
}
