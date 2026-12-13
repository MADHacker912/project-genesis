//! Lossless 256-byte Byte-Level BPE tokenizer compatible with Python Genesis checkpoints.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use genesis_core::GenesisError;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedSpecial {
    None,
    All,
}

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    merges: Vec<[serde_json::Value; 3]>,
    #[serde(default)]
    special_tokens: Vec<String>,
    #[serde(default = "default_true")]
    pretokenize: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
pub struct ByteLevelBPETokenizer {
    merges: Vec<((usize, usize), usize)>,
    merge_ranks: HashMap<(usize, usize), (usize, usize)>, // (a, b) -> (rank, new_id)
    vocab_bytes: HashMap<usize, Vec<u8>>,
    special_tokens: HashMap<String, usize>,
    id_to_special: HashMap<usize, String>,
    pub pretokenize: bool,
}

impl ByteLevelBPETokenizer {
    pub fn from_json_file(path: &Path) -> Result<Self, GenesisError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            GenesisError::MalformedDocument(format!(
                "Cannot read tokenizer {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, GenesisError> {
        let parsed: TokenizerJson = serde_json::from_str(raw)
            .map_err(|e| GenesisError::MalformedDocument(format!("Invalid tokenizer JSON: {e}")))?;

        let mut vocab_bytes: HashMap<usize, Vec<u8>> =
            (0..256).map(|b| (b, vec![b as u8])).collect();
        let mut merges = Vec::with_capacity(parsed.merges.len());
        let mut merge_ranks = HashMap::with_capacity(parsed.merges.len());

        for (rank, entry) in parsed.merges.iter().enumerate() {
            let a = entry[0]
                .as_u64()
                .ok_or_else(|| GenesisError::MalformedDocument("Invalid merge[0]".into()))?
                as usize;
            let b = entry[1]
                .as_u64()
                .ok_or_else(|| GenesisError::MalformedDocument("Invalid merge[1]".into()))?
                as usize;
            let new_id = entry[2]
                .as_u64()
                .ok_or_else(|| GenesisError::MalformedDocument("Invalid merge[2]".into()))?
                as usize;
            let mut combined = vocab_bytes.get(&a).cloned().unwrap_or_default();
            combined.extend_from_slice(vocab_bytes.get(&b).map(Vec::as_slice).unwrap_or(&[]));
            vocab_bytes.insert(new_id, combined);
            merges.push(((a, b), new_id));
            merge_ranks.insert((a, b), (rank, new_id));
        }

        let mut special_tokens = HashMap::new();
        let mut id_to_special = HashMap::new();
        let base_special_id = 256 + merges.len();
        for (idx, tok) in parsed.special_tokens.into_iter().enumerate() {
            let id = base_special_id + idx;
            special_tokens.insert(tok.clone(), id);
            id_to_special.insert(id, tok);
        }

        Ok(Self {
            merges,
            merge_ranks,
            vocab_bytes,
            special_tokens,
            id_to_special,
            pretokenize: parsed.pretokenize,
        })
    }

    pub fn vocab_size(&self) -> usize {
        256 + self.merges.len() + self.special_tokens.len()
    }

    pub fn bos_token_id(&self) -> Option<usize> {
        self.special_tokens.get("<|bos|>").copied()
    }

    pub fn eos_token_id(&self) -> Option<usize> {
        self.special_tokens.get("<|eos|>").copied()
    }

    pub fn pad_token_id(&self) -> Option<usize> {
        self.special_tokens.get("<|pad|>").copied()
    }

    fn pretokenize_text(&self, text: &str) -> Vec<String> {
        if !self.pretokenize || text.is_empty() {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![text.to_string()]
            };
        }
        // Deterministic GPT-2-style whitespace/word/punctuation chunking
        let mut pieces = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                pieces.push(ch.to_string());
            } else if ch == ' ' {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                cur.push(ch);
            } else if cur == " "
                || cur.is_empty()
                || (ch.is_alphanumeric() && cur.chars().last().is_some_and(char::is_alphanumeric))
            {
                cur.push(ch);
            } else {
                pieces.push(std::mem::take(&mut cur));
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }
        pieces
    }

    fn encode_chunk_bytes(&self, raw: &[u8]) -> Vec<usize> {
        let mut ids: Vec<usize> = raw.iter().map(|&b| b as usize).collect();
        if self.merge_ranks.is_empty() || ids.len() < 2 {
            return ids;
        }
        while ids.len() >= 2 {
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_rank: Option<(usize, usize)> = None;
            for w in ids.windows(2) {
                let pair = (w[0], w[1]);
                if let Some(&(rank, new_id)) = self.merge_ranks.get(&pair) {
                    if best_rank.is_none_or(|(br, _)| rank < br) {
                        best_rank = Some((rank, new_id));
                        best_pair = Some(pair);
                    }
                }
            }
            let (Some(bp), Some((_, new_id))) = (best_pair, best_rank) else {
                break;
            };
            let mut merged = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == bp.0 && ids[i + 1] == bp.1 {
                    merged.push(new_id);
                    i += 2;
                } else {
                    merged.push(ids[i]);
                    i += 1;
                }
            }
            ids = merged;
        }
        ids
    }

    pub fn encode(&self, text: &str, allowed_special: AllowedSpecial) -> Vec<usize> {
        if text.is_empty() {
            return Vec::new();
        }
        if allowed_special == AllowedSpecial::None || self.special_tokens.is_empty() {
            let mut out = Vec::new();
            for piece in self.pretokenize_text(text) {
                out.extend(self.encode_chunk_bytes(piece.as_bytes()));
            }
            return out;
        }

        let mut specials: Vec<(&String, &usize)> = self.special_tokens.iter().collect();
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some((tok_str, &tok_id)) =
                specials.iter().find(|(s, _)| rest.starts_with(s.as_str()))
            {
                out.push(tok_id);
                pos += tok_str.len();
            } else {
                // Advance to next special token or end
                let mut next_special = rest.len();
                for (s, _) in &specials {
                    if let Some(idx) = rest.find(s.as_str()) {
                        if idx < next_special {
                            next_special = idx;
                        }
                    }
                }
                let plain = &rest[..next_special];
                for piece in self.pretokenize_text(plain) {
                    out.extend(self.encode_chunk_bytes(piece.as_bytes()));
                }
                pos += next_special;
            }
        }
        out
    }

    pub fn decode(&self, ids: &[usize], skip_special_tokens: bool) -> String {
        let mut buf = Vec::new();
        for &id in ids {
            if let Some(sp) = self.id_to_special.get(&id) {
                if !skip_special_tokens {
                    buf.extend_from_slice(sp.as_bytes());
                }
                continue;
            }
            if let Some(bytes) = self.vocab_bytes.get(&id) {
                buf.extend_from_slice(bytes);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}
