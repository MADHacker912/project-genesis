//! Rust training engine: AdamW, LR schedules, gradient clipping, autograd Transformer training, and atomic checkpoints.

use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use genesis_autograd::{apply_rope, cross_entropy, embedding_lookup, Tensor};
use genesis_core::GenesisError;
use genesis_model::{BlockWeights, DecoderOnlyTransformer, TransformerConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

pub struct AdamW {
    pub cfg: AdamWConfig,
    pub step_count: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(params: &[Tensor], cfg: AdamWConfig) -> Self {
        let m = params.iter().map(|p| vec![0.0; p.data().len()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.data().len()]).collect();
        Self {
            cfg,
            step_count: 0,
            m,
            v,
        }
    }

    pub fn zero_grad(params: &[Tensor]) {
        for p in params {
            p.zero_grad();
        }
    }

    pub fn step(
        &mut self,
        params: &[Tensor],
        lr_override: Option<f32>,
    ) -> Result<(), GenesisError> {
        self.step_count += 1;
        let lr = lr_override.unwrap_or(self.cfg.lr);
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let bc1 = 1.0 - b1.powi(self.step_count as i32);
        let bc2 = 1.0 - b2.powi(self.step_count as i32);

        for (idx, p) in params.iter().enumerate() {
            let Some(grad) = p.grad() else {
                continue;
            };
            let mut data = p.data();
            let decay_1d = p.shape().len() > 1;
            let m_vec = &mut self.m[idx];
            let v_vec = &mut self.v[idx];

            for i in 0..data.len() {
                let g = grad[i];
                if !g.is_finite() {
                    return Err(GenesisError::InvalidInput(
                        "Non-finite gradient in AdamW".into(),
                    ));
                }
                if decay_1d && self.cfg.weight_decay > 0.0 {
                    data[i] -= lr * self.cfg.weight_decay * data[i];
                }
                m_vec[i] = b1 * m_vec[i] + (1.0 - b1) * g;
                v_vec[i] = b2 * v_vec[i] + (1.0 - b2) * g * g;
                let m_hat = m_vec[i] / bc1;
                let v_hat = v_vec[i] / bc2;
                data[i] -= lr * m_hat / (v_hat.sqrt() + self.cfg.eps);
            }
            p.set_data(data)?;
        }
        Ok(())
    }
}

pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let mut sq_sum = 0.0f32;
    for p in params {
        if let Some(g) = p.grad() {
            for v in g {
                sq_sum += v * v;
            }
        }
    }
    let norm = sq_sum.sqrt();
    if max_norm > 0.0 && norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(mut g) = p.grad() {
                for v in &mut g {
                    *v *= scale;
                }
                p.set_grad(g);
            }
        }
        let _ = scale;
    }
    norm
}

pub fn cosine_lr_with_warmup(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * (step + 1) as f32 / warmup_steps as f32;
    }
    if total_steps <= warmup_steps {
        return max_lr;
    }
    let progress =
        ((step - warmup_steps) as f32 / (total_steps - warmup_steps) as f32).clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (PI * progress).cos())
}

pub struct TrainableBlock {
    pub norm1: Tensor,
    pub w_q: Tensor,
    pub w_k: Tensor,
    pub w_v: Tensor,
    pub w_o: Tensor,
    pub norm2: Tensor,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
}

pub struct TrainableTransformer {
    pub config: TransformerConfig,
    pub tok_emb: Tensor,
    pub blocks: Vec<TrainableBlock>,
    pub final_norm: Tensor,
}

impl TrainableTransformer {
    pub fn from_model(m: &DecoderOnlyTransformer) -> Result<Self, GenesisError> {
        let d = m.config.d_model;
        let d_ff = m.config.resolved_d_ff();
        let v = m.config.vocab_size;

        let tok_emb = Tensor::new(m.tok_emb.clone(), vec![v, d], true)?;
        let final_norm = Tensor::new(m.final_norm.clone(), vec![d], true)?;
        let mut blocks = Vec::with_capacity(m.blocks.len());
        for b in &m.blocks {
            blocks.push(TrainableBlock {
                norm1: Tensor::new(b.norm1.clone(), vec![d], true)?,
                w_q: Tensor::new(b.w_q.clone(), vec![d, d], true)?,
                w_k: Tensor::new(b.w_k.clone(), vec![d, d], true)?,
                w_v: Tensor::new(b.w_v.clone(), vec![d, d], true)?,
                w_o: Tensor::new(b.w_o.clone(), vec![d, d], true)?,
                norm2: Tensor::new(b.norm2.clone(), vec![d], true)?,
                w_gate: Tensor::new(b.w_gate.clone(), vec![d, d_ff], true)?,
                w_up: Tensor::new(b.w_up.clone(), vec![d, d_ff], true)?,
                w_down: Tensor::new(b.w_down.clone(), vec![d_ff, d], true)?,
            });
        }
        Ok(Self {
            config: m.config.clone(),
            tok_emb,
            blocks,
            final_norm,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut out = vec![self.tok_emb.clone()];
        for b in &self.blocks {
            out.push(b.norm1.clone());
            out.push(b.w_q.clone());
            out.push(b.w_k.clone());
            out.push(b.w_v.clone());
            out.push(b.w_o.clone());
            out.push(b.norm2.clone());
            out.push(b.w_gate.clone());
            out.push(b.w_up.clone());
            out.push(b.w_down.clone());
        }
        out.push(self.final_norm.clone());
        out
    }

    pub fn to_model(&self) -> DecoderOnlyTransformer {
        let blocks = self
            .blocks
            .iter()
            .map(|b| BlockWeights {
                norm1: b.norm1.data(),
                w_q: b.w_q.data(),
                w_k: b.w_k.data(),
                w_v: b.w_v.data(),
                w_o: b.w_o.data(),
                norm2: b.norm2.data(),
                w_gate: b.w_gate.data(),
                w_up: b.w_up.data(),
                w_down: b.w_down.data(),
            })
            .collect();
        DecoderOnlyTransformer {
            config: self.config.clone(),
            tok_emb: self.tok_emb.data(),
            blocks,
            final_norm: self.final_norm.data(),
        }
    }

    fn rms_norm_tensor(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, GenesisError> {
        let sq = x.mul(x)?;
        let mean_sq = sq.mean_last_dim()?;
        let inv_rms = mean_sq.add_scalar(self.config.rms_norm_eps).rsqrt();
        x.mul(&inv_rms)?.mul(w)
    }

    pub fn forward_logits(&self, token_ids: &[usize]) -> Result<Tensor, GenesisError> {
        let t_len = token_ids.len();
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_head = self.config.d_head();
        let half_head = d_head / 2;

        let mut x = embedding_lookup(&self.tok_emb, token_ids)?; // [T, D]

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

        let mut causal_mask = vec![false; n_heads * t_len * t_len];
        for h in 0..n_heads {
            for i in 0..t_len {
                for j in (i + 1)..t_len {
                    causal_mask[(h * t_len + i) * t_len + j] = true;
                }
            }
        }
        let scale = 1.0 / (d_head as f32).sqrt();

        for blk in &self.blocks {
            let xn1 = self.rms_norm_tensor(&x, &blk.norm1)?;
            let q = xn1
                .matmul(&blk.w_q)?
                .reshape(vec![1, t_len, n_heads, d_head])?
                .swapaxes(1, 2)?;
            let k = xn1
                .matmul(&blk.w_k)?
                .reshape(vec![1, t_len, n_heads, d_head])?
                .swapaxes(1, 2)?;
            let v = xn1
                .matmul(&blk.w_v)?
                .reshape(vec![1, t_len, n_heads, d_head])?
                .swapaxes(1, 2)?;

            let q_rot = apply_rope(&q, &cos_tab, &sin_tab)?;
            let k_rot = apply_rope(&k, &cos_tab, &sin_tab)?;
            let k_t = k_rot.swapaxes(2, 3)?;

            let scores = q_rot
                .matmul(&k_t)?
                .scale(scale)
                .masked_fill(&causal_mask, -1e9)?;
            let probs = scores.softmax_last_dim()?;
            let ctx = probs.matmul(&v)?.swapaxes(1, 2)?.reshape(vec![t_len, d])?;
            let attn_out = ctx.matmul(&blk.w_o)?;
            x = x.add(&attn_out)?;

            let xn2 = self.rms_norm_tensor(&x, &blk.norm2)?;
            let gate = xn2.matmul(&blk.w_gate)?.silu();
            let up = xn2.matmul(&blk.w_up)?;
            let ffn_out = gate.mul(&up)?.matmul(&blk.w_down)?;
            x = x.add(&ffn_out)?;
        }

        let x_final = self.rms_norm_tensor(&x, &self.final_norm)?;
        let emb_t = self.tok_emb.swapaxes(0, 1)?;
        x_final.matmul(&emb_t)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainMetrics {
    pub step: usize,
    pub train_loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub tokens_processed: usize,
    pub elapsed_ms: f64,
}

pub fn train_steps(
    model: &TrainableTransformer,
    opt: &mut AdamW,
    input_ids: &[usize],
    target_ids: &[i64],
    steps: usize,
    max_lr: f32,
    min_lr: f32,
) -> Result<Vec<TrainMetrics>, GenesisError> {
    let params = model.parameters();
    let mut history = Vec::with_capacity(steps);
    let t0 = Instant::now();

    for step in 0..steps {
        AdamW::zero_grad(&params);
        let logits = model.forward_logits(input_ids)?;
        let loss = cross_entropy(&logits, target_ids, -100)?;
        let loss_val = loss.item()?;
        loss.backward()?;
        let grad_norm = clip_grad_norm(&params, 1.0);
        let lr = cosine_lr_with_warmup(step, steps, (steps / 10).max(1), max_lr, min_lr);
        opt.step(&params, Some(lr))?;

        history.push(TrainMetrics {
            step: step + 1,
            train_loss: loss_val,
            lr,
            grad_norm,
            tokens_processed: (step + 1) * input_ids.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }
    Ok(history)
}

pub fn save_rust_checkpoint(
    dir: &Path,
    model: &DecoderOnlyTransformer,
    step: usize,
    last_loss: f32,
) -> Result<String, GenesisError> {
    let tmp_dir = dir.with_extension("tmp_ckpt");
    if tmp_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    fs::create_dir_all(&tmp_dir).map_err(|e| GenesisError::Storage(e.to_string()))?;

    let mut raw_weights = Vec::new();
    let push_slice = |buf: &mut Vec<u8>, s: &[f32]| {
        for &v in s {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    push_slice(&mut raw_weights, &model.tok_emb);
    for b in &model.blocks {
        push_slice(&mut raw_weights, &b.norm1);
        push_slice(&mut raw_weights, &b.w_q);
        push_slice(&mut raw_weights, &b.w_k);
        push_slice(&mut raw_weights, &b.w_v);
        push_slice(&mut raw_weights, &b.w_o);
        push_slice(&mut raw_weights, &b.norm2);
        push_slice(&mut raw_weights, &b.w_gate);
        push_slice(&mut raw_weights, &b.w_up);
        push_slice(&mut raw_weights, &b.w_down);
    }
    push_slice(&mut raw_weights, &model.final_norm);

    let mut hasher = Sha256::new();
    hasher.update(&raw_weights);
    let mut sha = String::with_capacity(64);
    for b in hasher.finalize() {
        use std::fmt::Write;
        let _ = write!(&mut sha, "{b:02x}");
    }

    fs::write(tmp_dir.join("weights.bin"), &raw_weights)
        .map_err(|e| GenesisError::Storage(e.to_string()))?;

    let cfg_json = serde_json::json!({
        "vocab_size": model.config.vocab_size,
        "max_seq_len": model.config.max_seq_len,
        "d_model": model.config.d_model,
        "n_layers": model.config.n_layers,
        "n_heads": model.config.n_heads,
        "d_ff": model.config.d_ff,
        "rms_norm_eps": model.config.rms_norm_eps,
        "rope_base": model.config.rope_base,
        "tie_embeddings": model.config.tie_embeddings,
    });
    fs::write(
        tmp_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .map_err(|e| GenesisError::Storage(e.to_string()))?;

    let meta_json = serde_json::json!({
        "step": step,
        "last_loss": last_loss,
        "weights_sha256": sha,
        "parameter_count": model.parameter_count(),
    });
    fs::write(
        tmp_dir.join("meta.json"),
        serde_json::to_string_pretty(&meta_json).unwrap(),
    )
    .map_err(|e| GenesisError::Storage(e.to_string()))?;

    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| GenesisError::Storage(e.to_string()))?;
    }
    fs::rename(&tmp_dir, dir).map_err(|e| GenesisError::Storage(e.to_string()))?;
    Ok(sha)
}
