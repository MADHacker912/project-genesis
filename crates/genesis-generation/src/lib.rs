//! Autoregressive Rust text generation engine with greedy/temperature/top-k sampling and token telemetry.

use std::time::Instant;

use genesis_core::GenesisError;
use genesis_model::DecoderOnlyTransformer;
use genesis_tokenizer::{AllowedSpecial, ByteLevelBPETokenizer};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub stop_on_eos: bool,
    pub seed: u64,
    pub top_candidates: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 36,
            temperature: 0.7,
            top_k: 5,
            stop_on_eos: true,
            seed: 42,
            top_candidates: 5,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenCandidate {
    pub token_id: usize,
    pub token: String,
    pub prob: f32,
    pub logit: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GeneratedTokenStep {
    pub step_index: usize,
    pub token_id: usize,
    pub token_text: String,
    pub probability: f32,
    pub raw_probability: f32,
    pub entropy: f32,
    pub top_candidates: Vec<TokenCandidate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerationResult {
    pub prompt: String,
    pub generated_text: String,
    pub generated_ids: Vec<usize>,
    pub tokens_generated: usize,
    pub stop_reason: String,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    pub steps: Vec<GeneratedTokenStep>,
}

struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e3779b97f4a7c15,
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for p in &mut exps {
        *p /= sum;
    }
    exps
}

pub fn generate_text(
    model: &DecoderOnlyTransformer,
    tokenizer: &ByteLevelBPETokenizer,
    prompt: &str,
    cfg: &GenerationConfig,
) -> Result<GenerationResult, GenesisError> {
    if prompt.trim().is_empty() {
        return Err(GenesisError::InvalidInput("Prompt cannot be empty".into()));
    }

    let mut tokens = tokenizer.encode(prompt, AllowedSpecial::All);
    if tokens.is_empty() {
        if let Some(bos) = tokenizer.bos_token_id() {
            tokens.push(bos);
        } else {
            return Err(GenesisError::InvalidInput(
                "Prompt encoded to zero tokens".into(),
            ));
        }
    }

    let eos_id = if cfg.stop_on_eos {
        tokenizer.eos_token_id()
    } else {
        None
    };

    let mut rng = SimpleRng::new(cfg.seed);
    let mut gen_ids = Vec::new();
    let mut steps = Vec::new();
    let mut stop_reason = if cfg.max_new_tokens == 0 {
        "zero_tokens".to_string()
    } else {
        "max_length".to_string()
    };

    let t0 = Instant::now();
    let v = model.config.vocab_size;

    for step_idx in 0..cfg.max_new_tokens {
        let start = tokens.len().saturating_sub(model.config.max_seq_len);
        let ctx = &tokens[start..];
        let all_logits = model.forward(ctx)?;
        let last_logits = &all_logits[(ctx.len() - 1) * v..ctx.len() * v];

        let raw_probs = softmax(last_logits);
        let entropy: f32 = -raw_probs
            .iter()
            .filter(|&&p| p > 1e-12)
            .map(|&p| p * p.ln())
            .sum::<f32>();

        let mut indexed: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let top_candidates: Vec<TokenCandidate> = indexed
            .iter()
            .take(cfg.top_candidates)
            .map(|&(tid, l)| TokenCandidate {
                token_id: tid,
                token: tokenizer.decode(&[tid], false),
                prob: raw_probs[tid],
                logit: l,
            })
            .collect();

        let (next_id, sel_prob) = if cfg.temperature <= 0.0 {
            let best = indexed[0].0;
            (best, raw_probs[best])
        } else {
            let k = if cfg.top_k > 0 { cfg.top_k.min(v) } else { v };
            let mut cand_logits: Vec<f32> = indexed[..k]
                .iter()
                .map(|&(_, l)| l / cfg.temperature)
                .collect();
            let cand_probs = softmax(&cand_logits);
            let _ = &mut cand_logits;
            let r = rng.next_f32();
            let mut acc = 0.0f32;
            let mut chosen = indexed[0].0;
            let mut chosen_p = cand_probs[0];
            for (idx_c, &p) in cand_probs.iter().enumerate() {
                acc += p;
                if r <= acc || idx_c + 1 == cand_probs.len() {
                    chosen = indexed[idx_c].0;
                    chosen_p = p;
                    break;
                }
            }
            (chosen, chosen_p)
        };

        tokens.push(next_id);
        gen_ids.push(next_id);
        steps.push(GeneratedTokenStep {
            step_index: step_idx,
            token_id: next_id,
            token_text: tokenizer.decode(&[next_id], false),
            probability: sel_prob,
            raw_probability: raw_probs[next_id],
            entropy,
            top_candidates,
        });

        if eos_id == Some(next_id) {
            stop_reason = "eos".into();
            break;
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tokens_per_sec = if elapsed_ms > 0.0 {
        (gen_ids.len() as f64) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };

    Ok(GenerationResult {
        prompt: prompt.to_string(),
        generated_text: tokenizer.decode(&gen_ids, true),
        tokens_generated: gen_ids.len(),
        generated_ids: gen_ids,
        stop_reason,
        elapsed_ms,
        tokens_per_sec,
        steps,
    })
}
