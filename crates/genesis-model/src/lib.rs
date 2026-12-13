//! Scalable Pre-Norm Decoder-Only Transformer with RoPE, SwiGLU, RMSNorm, and NPZ checkpoint loading.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use genesis_core::GenesisError;
use serde::Deserialize;
use zip::ZipArchive;

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: Option<usize>,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_base")]
    pub rope_base: f32,
    #[serde(default = "default_true")]
    pub tie_embeddings: bool,
}

fn default_eps() -> f32 {
    1e-5
}
fn default_rope_base() -> f32 {
    10000.0
}
fn default_true() -> bool {
    true
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), GenesisError> {
        if self.vocab_size == 0
            || self.max_seq_len == 0
            || self.d_model == 0
            || self.n_layers == 0
            || self.n_heads == 0
        {
            return Err(GenesisError::InvalidInput(
                "Model dimensions must be > 0".into(),
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(GenesisError::InvalidInput(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        if !(self.d_model / self.n_heads).is_multiple_of(2) {
            return Err(GenesisError::InvalidInput(
                "d_head must be even for RoPE".into(),
            ));
        }
        Ok(())
    }

    pub fn d_head(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn resolved_d_ff(&self) -> usize {
        if let Some(d) = self.d_ff {
            return d;
        }
        let raw = (8 * self.d_model) / 3;
        raw.div_ceil(8) * 8
    }
}

#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub norm1: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DecoderOnlyTransformer {
    pub config: TransformerConfig,
    pub tok_emb: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub final_norm: Vec<f32>,
}

fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, GenesisError> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(GenesisError::MalformedDocument("Invalid NPY header".into()));
    }
    let major = bytes[6];
    let (hdr_len, data_start) = if major == 1 {
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (len, 10 + len)
    } else {
        if bytes.len() < 12 {
            return Err(GenesisError::MalformedDocument(
                "Truncated NPY v2 header".into(),
            ));
        }
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (len, 12 + len)
    };
    let _ = hdr_len;
    let payload = &bytes[data_start..];
    if !payload.len().is_multiple_of(4) {
        return Err(GenesisError::MalformedDocument(
            "NPY payload not float32 aligned".into(),
        ));
    }
    let mut out = Vec::with_capacity(payload.len() / 4);
    for chunk in payload.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn load_npz_f32(path: &Path) -> Result<HashMap<String, Vec<f32>>, GenesisError> {
    let file = File::open(path).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
    let mut archive =
        ZipArchive::new(file).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
    let mut map = HashMap::new();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        let name = entry.name().trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        map.insert(name, parse_npy_f32(&buf)?);
    }
    Ok(map)
}

fn rms_norm(x: &[f32], weight: &[f32], seq_len: usize, d_model: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * d_model];
    for t in 0..seq_len {
        let row = &x[t * d_model..(t + 1) * d_model];
        let mean_sq: f32 = row.iter().map(|&v| v * v).sum::<f32>() / d_model as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for d in 0..d_model {
            out[t * d_model + d] = row[d] * inv_rms * weight[d];
        }
    }
    out
}

fn matmul_2d(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

fn silu_f32(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        x * ex / (1.0 + ex)
    }
}

impl DecoderOnlyTransformer {
    pub fn load_checkpoint(ckpt_dir: &Path) -> Result<Self, GenesisError> {
        let cfg_raw = fs::read_to_string(ckpt_dir.join("config.json")).map_err(|e| {
            GenesisError::MalformedDocument(format!("Cannot read config.json: {e}"))
        })?;
        let config: TransformerConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| GenesisError::MalformedDocument(format!("Invalid config.json: {e}")))?;
        config.validate()?;

        let mut weights = load_npz_f32(&ckpt_dir.join("weights.npz"))?;
        let tok_emb = weights
            .remove("tok_emb")
            .ok_or_else(|| GenesisError::MalformedDocument("Missing tok_emb".into()))?;
        let final_norm = weights
            .remove("final_norm.weight")
            .ok_or_else(|| GenesisError::MalformedDocument("Missing final_norm.weight".into()))?;

        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let get = |w: &mut HashMap<String, Vec<f32>>,
                       suffix: &str|
             -> Result<Vec<f32>, GenesisError> {
                let key = format!("block_{i}.{suffix}");
                w.remove(&key)
                    .ok_or_else(|| GenesisError::MalformedDocument(format!("Missing weight {key}")))
            };
            blocks.push(BlockWeights {
                norm1: get(&mut weights, "norm1.weight")?,
                w_q: get(&mut weights, "attn.w_q")?,
                w_k: get(&mut weights, "attn.w_k")?,
                w_v: get(&mut weights, "attn.w_v")?,
                w_o: get(&mut weights, "attn.w_o")?,
                norm2: get(&mut weights, "norm2.weight")?,
                w_gate: get(&mut weights, "ffn.w_gate")?,
                w_up: get(&mut weights, "ffn.w_up")?,
                w_down: get(&mut weights, "ffn.w_down")?,
            });
        }

        Ok(Self {
            config,
            tok_emb,
            blocks,
            final_norm,
        })
    }

    pub fn parameter_count(&self) -> usize {
        let mut total = self.tok_emb.len() + self.final_norm.len();
        for b in &self.blocks {
            total += b.norm1.len()
                + b.w_q.len()
                + b.w_k.len()
                + b.w_v.len()
                + b.w_o.len()
                + b.norm2.len()
                + b.w_gate.len()
                + b.w_up.len()
                + b.w_down.len();
        }
        total
    }

    pub fn forward(&self, token_ids: &[usize]) -> Result<Vec<f32>, GenesisError> {
        let t_len = token_ids.len();
        if t_len == 0 || t_len > self.config.max_seq_len {
            return Err(GenesisError::InvalidInput(format!(
                "Sequence length {t_len} out of bounds [1, {}]",
                self.config.max_seq_len
            )));
        }
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_head = self.config.d_head();
        let half_head = d_head / 2;
        let d_ff = self.config.resolved_d_ff();
        let v = self.config.vocab_size;

        // 1. Token embeddings
        let mut x = vec![0.0f32; t_len * d];
        for (t, &tid) in token_ids.iter().enumerate() {
            if tid >= v {
                return Err(GenesisError::InvalidInput(format!(
                    "Token id {tid} >= vocab_size {v}"
                )));
            }
            x[t * d..(t + 1) * d].copy_from_slice(&self.tok_emb[tid * d..(tid + 1) * d]);
        }

        // Precompute RoPE cos/sin for [t_len, half_head]
        let mut cos_tab = vec![0.0f32; t_len * half_head];
        let mut sin_tab = vec![0.0f32; t_len * half_head];
        for pos in 0..t_len {
            for i in 0..half_head {
                let inv_freq = 1.0 / self.config.rope_base.powf((2 * i) as f32 / d_head as f32);
                let angle = pos as f32 * inv_freq;
                cos_tab[pos * half_head + i] = angle.cos();
                sin_tab[pos * half_head + i] = angle.sin();
            }
        }

        // 2. Transformer blocks
        for blk in &self.blocks {
            let xn1 = rms_norm(&x, &blk.norm1, t_len, d, self.config.rms_norm_eps);
            let mut q = matmul_2d(&xn1, &blk.w_q, t_len, d, d);
            let mut k = matmul_2d(&xn1, &blk.w_k, t_len, d, d);
            let val = matmul_2d(&xn1, &blk.w_v, t_len, d, d);

            // Apply RoPE per head
            for t in 0..t_len {
                for h in 0..n_heads {
                    let base = t * d + h * d_head;
                    for i in 0..half_head {
                        let c = cos_tab[t * half_head + i];
                        let s = sin_tab[t * half_head + i];
                        let q0 = q[base + i];
                        let q1 = q[base + i + half_head];
                        q[base + i] = q0 * c - q1 * s;
                        q[base + i + half_head] = q0 * s + q1 * c;

                        let k0 = k[base + i];
                        let k1 = k[base + i + half_head];
                        k[base + i] = k0 * c - k1 * s;
                        k[base + i + half_head] = k0 * s + k1 * c;
                    }
                }
            }

            // Causal multi-head attention
            let scale = 1.0 / (d_head as f32).sqrt();
            let mut context = vec![0.0f32; t_len * d];
            for h in 0..n_heads {
                for i in 0..t_len {
                    let mut scores = vec![0.0f32; i + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for (j, score_slot) in scores.iter_mut().enumerate().take(i + 1) {
                        let mut dot = 0.0f32;
                        for hd in 0..d_head {
                            dot += q[i * d + h * d_head + hd] * k[j * d + h * d_head + hd];
                        }
                        let s = dot * scale;
                        *score_slot = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    for s in &mut scores {
                        *s /= sum_exp;
                    }
                    for (j, &prob) in scores.iter().enumerate() {
                        for hd in 0..d_head {
                            context[i * d + h * d_head + hd] += prob * val[j * d + h * d_head + hd];
                        }
                    }
                }
            }

            let attn_out = matmul_2d(&context, &blk.w_o, t_len, d, d);
            for (xi, &ai) in x.iter_mut().zip(attn_out.iter()) {
                *xi += ai;
            }

            // SwiGLU FFN
            let xn2 = rms_norm(&x, &blk.norm2, t_len, d, self.config.rms_norm_eps);
            let gate = matmul_2d(&xn2, &blk.w_gate, t_len, d, d_ff);
            let up = matmul_2d(&xn2, &blk.w_up, t_len, d, d_ff);
            let mut hidden = vec![0.0f32; t_len * d_ff];
            for idx in 0..hidden.len() {
                hidden[idx] = silu_f32(gate[idx]) * up[idx];
            }
            let ffn_out = matmul_2d(&hidden, &blk.w_down, t_len, d_ff, d);
            for (xi, &fi) in x.iter_mut().zip(ffn_out.iter()) {
                *xi += fi;
            }
        }

        // 3. Final RMSNorm & tied LM head (x @ tok_emb^T)
        let x_final = rms_norm(&x, &self.final_norm, t_len, d, self.config.rms_norm_eps);
        let mut logits = vec![0.0f32; t_len * v];
        for t in 0..t_len {
            for wid in 0..v {
                let mut dot = 0.0f32;
                for dim in 0..d {
                    dot += x_final[t * d + dim] * self.tok_emb[wid * d + dim];
                }
                logits[t * v + wid] = dot;
            }
        }
        Ok(logits)
    }
}
