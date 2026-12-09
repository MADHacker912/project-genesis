"""Pure-NumPy Pre-Norm Decoder-Only Transformer built from scratch.

Architecture (reproducing modern Transformer building blocks independently):
- Token embeddings (with optional weight tying to the LM output head)
- Rotary Position Embeddings (RoPE, Su et al., 2021)
- RMSNorm (Zhang & Sennrich, 2019)
- Multi-Head Causal Self-Attention (Vaswani et al., 2017)
- SwiGLU Feed-Forward Network (Shazeer, 2020)
- Pre-norm residual connections (He et al., 2015)

Zero pretrained weights: all parameters initialize deterministically from a
seeded random number generator.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.autograd.tensor import Tensor, concatenate, embedding_lookup, no_grad


@dataclass(frozen=True)
class TransformerConfig:
    """Hyperparameters defining a DecoderOnlyTransformer instance."""

    vocab_size: int
    max_seq_len: int = 64
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int | None = None
    rms_norm_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    dropout: float = 0.0
    seed: int = 42
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be >= 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        d_head = self.d_model // self.n_heads
        if d_head % 2 != 0:
            raise ValueError(f"d_head ({d_head}) must be even for RoPE")
        if self.dtype not in ("float32", "float64"):
            raise ValueError(f"dtype must be 'float32' or 'float64', got {self.dtype!r}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def resolved_d_ff(self) -> int:
        if self.d_ff is not None:
            return self.d_ff
        raw = (8 * self.d_model) // 3
        return max(self.d_head, ((raw + 7) // 8) * 8)

    @property
    def np_dtype(self) -> type[np.floating]:
        return np.float64 if self.dtype == "float64" else np.float32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_rope_tables(
    max_seq_len: int,
    d_head: int,
    base: float,
    dtype: type[np.floating],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute cosine and sine rotation tables for RoPE."""
    half = d_head // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(d_head)))
    positions = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(positions, inv_freq)  # (max_seq_len, half)
    cos = np.cos(angles).astype(dtype)[None, None, :, :]  # (1, 1, T, half)
    sin = np.sin(angles).astype(dtype)[None, None, :, :]
    return cos, sin


def apply_rope(x: Tensor, cos: np.ndarray, sin: np.ndarray) -> Tensor:
    """Apply rotary position embeddings to tensor of shape ``(B, H, T, d_head)``."""
    t_len = x.shape[2]
    half = x.shape[3] // 2
    cos_t = cos[:, :, :t_len, :]
    sin_t = sin[:, :, :t_len, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot1 = x1 * cos_t - x2 * sin_t
    rot2 = x1 * sin_t + x2 * cos_t
    return concatenate([rot1, rot2], axis=-1)


class RMSNorm:
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        label: str = "rms_norm",
        dtype: type[np.floating] = np.float32,
    ) -> None:
        self.eps = eps
        self.dtype = dtype
        self.weight = Tensor(
            np.ones((d_model,), dtype=dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"{label}.weight",
        )

    def parameters(self) -> list[Tensor]:
        return [self.weight]

    def forward(self, x: Tensor) -> Tensor:
        mean_sq = (x * x).mean(axis=-1, keepdims=True)
        inv_rms = (mean_sq + np.asarray(self.eps, dtype=self.dtype)).rsqrt()
        return (x * inv_rms) * self.weight


class CausalSelfAttention:
    """Multi-head causal self-attention with RoPE and explicit future masking."""

    def __init__(
        self,
        cfg: TransformerConfig,
        rng: np.random.Generator,
        layer_idx: int,
    ) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.d_model = cfg.d_model
        self.d_head = cfg.d_head
        dtype = cfg.np_dtype

        proj_std = 0.02
        out_std = 0.02 / float(np.sqrt(2.0 * cfg.n_layers))

        self.w_q = Tensor(
            rng.normal(0.0, proj_std, (cfg.d_model, cfg.d_model)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.attn.w_q",
        )
        self.w_k = Tensor(
            rng.normal(0.0, proj_std, (cfg.d_model, cfg.d_model)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.attn.w_k",
        )
        self.w_v = Tensor(
            rng.normal(0.0, proj_std, (cfg.d_model, cfg.d_model)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.attn.w_v",
        )
        self.w_o = Tensor(
            rng.normal(0.0, out_std, (cfg.d_model, cfg.d_model)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.attn.w_o",
        )

        self.last_attn_probs: np.ndarray | None = None
        self.last_output: Tensor | None = None

    def parameters(self) -> list[Tensor]:
        return [self.w_q, self.w_k, self.w_v, self.w_o]

    def forward(
        self,
        x: Tensor,
        cos: np.ndarray,
        sin: np.ndarray,
        causal_mask: np.ndarray,
    ) -> Tensor:
        bsz, seq_len, _ = x.shape

        q = (x @ self.w_q).reshape(bsz, seq_len, self.n_heads, self.d_head).swapaxes(1, 2)
        k = (x @ self.w_k).reshape(bsz, seq_len, self.n_heads, self.d_head).swapaxes(1, 2)
        v = (x @ self.w_v).reshape(bsz, seq_len, self.n_heads, self.d_head).swapaxes(1, 2)

        q_rot = apply_rope(q, cos, sin)
        k_rot = apply_rope(k, cos, sin)

        scale = float(1.0 / np.sqrt(float(self.d_head)))
        scores = (q_rot @ k_rot.swapaxes(-1, -2)) * np.asarray(scale, dtype=self.cfg.np_dtype)
        scores = scores.masked_fill(causal_mask[:, :, :seq_len, :seq_len], -1e9)
        probs = scores.softmax(axis=-1)
        self.last_attn_probs = probs.data.copy()

        context = (probs @ v).swapaxes(1, 2).reshape(bsz, seq_len, self.d_model)
        out = context @ self.w_o
        self.last_output = out
        return out


class SwiGLUFFN:
    """SwiGLU Feed-Forward Network: ``(SiLU(x W_gate) * (x W_up)) W_down``."""

    def __init__(
        self,
        cfg: TransformerConfig,
        rng: np.random.Generator,
        layer_idx: int,
    ) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        d_ff = cfg.resolved_d_ff
        dtype = cfg.np_dtype

        proj_std = 0.02
        out_std = 0.02 / float(np.sqrt(2.0 * cfg.n_layers))

        self.w_gate = Tensor(
            rng.normal(0.0, proj_std, (cfg.d_model, d_ff)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.ffn.w_gate",
        )
        self.w_up = Tensor(
            rng.normal(0.0, proj_std, (cfg.d_model, d_ff)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.ffn.w_up",
        )
        self.w_down = Tensor(
            rng.normal(0.0, out_std, (d_ff, cfg.d_model)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label=f"block_{layer_idx}.ffn.w_down",
        )

        self.last_gate_acts: np.ndarray | None = None
        self.last_output: Tensor | None = None

    def parameters(self) -> list[Tensor]:
        return [self.w_gate, self.w_up, self.w_down]

    def forward(self, x: Tensor) -> Tensor:
        gate = (x @ self.w_gate).silu()
        up = x @ self.w_up
        hidden = gate * up
        self.last_gate_acts = hidden.data.copy()
        out = hidden @ self.w_down
        self.last_output = out
        return out


class TransformerBlock:
    """Single Pre-Norm Decoder Transformer Block with residual connections."""

    def __init__(
        self,
        cfg: TransformerConfig,
        rng: np.random.Generator,
        layer_idx: int,
    ) -> None:
        self.layer_idx = layer_idx
        self.dropout = cfg.dropout
        dtype = cfg.np_dtype
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, label=f"block_{layer_idx}.norm1", dtype=dtype)
        self.attn = CausalSelfAttention(cfg, rng, layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, label=f"block_{layer_idx}.norm2", dtype=dtype)
        self.ffn = SwiGLUFFN(cfg, rng, layer_idx)
        self.last_output: Tensor | None = None

    def parameters(self) -> list[Tensor]:
        return (
            self.norm1.parameters()
            + self.attn.parameters()
            + self.norm2.parameters()
            + self.ffn.parameters()
        )

    def forward(
        self,
        x: Tensor,
        cos: np.ndarray,
        sin: np.ndarray,
        causal_mask: np.ndarray,
        training: bool = False,
        drop_rng: np.random.Generator | None = None,
    ) -> Tensor:
        attn_out = self.attn.forward(self.norm1.forward(x), cos, sin, causal_mask)
        if training and self.dropout > 0.0 and drop_rng is not None:
            attn_out = _apply_dropout(attn_out, self.dropout, drop_rng)
        h = x + attn_out
        ffn_out = self.ffn.forward(self.norm2.forward(h))
        if training and self.dropout > 0.0 and drop_rng is not None:
            ffn_out = _apply_dropout(ffn_out, self.dropout, drop_rng)
        out = h + ffn_out
        self.last_output = out
        return out


def _apply_dropout(x: Tensor, p: float, rng: np.random.Generator) -> Tensor:
    """Inverted dropout applied strictly during training when ``p > 0.0``."""
    keep_prob = 1.0 - p
    mask = (rng.random(x.shape) < keep_prob).astype(x.dtype) / np.asarray(keep_prob, dtype=x.dtype)
    return x * Tensor(mask, requires_grad=False, dtype=x.dtype)


class DecoderOnlyTransformer:
    """Complete Pre-Norm Decoder-Only Language Model implemented in pure NumPy."""

    def __init__(self, config: TransformerConfig) -> None:
        self.config = config
        dtype = config.np_dtype
        rng = np.random.Generator(np.random.PCG64(config.seed))

        self.tok_emb = Tensor(
            rng.normal(0.0, 0.02, (config.vocab_size, config.d_model)).astype(dtype),
            requires_grad=True,
            dtype=dtype,
            label="tok_emb",
        )
        self.blocks = [
            TransformerBlock(config, rng, idx) for idx in range(config.n_layers)
        ]
        self.final_norm = RMSNorm(
            config.d_model,
            eps=config.rms_norm_eps,
            label="final_norm",
            dtype=dtype,
        )
        self.lm_head: Tensor | None = (
            None
            if config.tie_embeddings
            else Tensor(
                rng.normal(0.0, 0.02, (config.d_model, config.vocab_size)).astype(dtype),
                requires_grad=True,
                dtype=dtype,
                label="lm_head",
            )
        )

        self.rope_cos, self.rope_sin = _compute_rope_tables(
            config.max_seq_len, config.d_head, config.rope_base, dtype
        )
        self.causal_mask = np.triu(
            np.ones((1, 1, config.max_seq_len, config.max_seq_len), dtype=bool), k=1
        )
        self.last_emb_output: Tensor | None = None
        self.last_final_norm_output: Tensor | None = None
        self.training: bool = True
        self._dropout_rng = np.random.Generator(np.random.PCG64(config.seed + 1009))

    def train(self, mode: bool = True) -> DecoderOnlyTransformer:
        """Enable or disable training-only regularization layers (e.g., dropout)."""
        self.training = bool(mode)
        return self

    def eval(self) -> DecoderOnlyTransformer:
        """Switch model into deterministic evaluation mode."""
        self.training = False
        return self

    def parameters(self) -> list[Tensor]:
        params = [self.tok_emb]
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.final_norm.parameters())
        if self.lm_head is not None:
            params.append(self.lm_head)
        return params

    def parameter_count(self) -> int:
        return sum(p.size for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def snapshot_weights(self) -> dict[str, np.ndarray]:
        return {p.label: p.data.copy() for p in self.parameters()}

    def forward(self, token_ids: np.ndarray) -> Tensor:
        """Forward pass over integer ``token_ids`` of shape ``(B, T)`` -> ``(B, T, V)``."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids (B, T), got shape {ids.shape}")
        _, seq_len = ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        h = embedding_lookup(self.tok_emb, ids)
        if self.training and self.config.dropout > 0.0:
            h = _apply_dropout(h, self.config.dropout, self._dropout_rng)
        self.last_emb_output = h
        for block in self.blocks:
            h = block.forward(
                h,
                self.rope_cos,
                self.rope_sin,
                self.causal_mask,
                training=self.training,
                drop_rng=self._dropout_rng,
            )
        h = self.final_norm.forward(h)
        self.last_final_norm_output = h

        if self.lm_head is not None:
            return h @ self.lm_head
        return h @ self.tok_emb.T

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
        eos_token_id: int | None = None,
        seed: int = 42,
    ) -> list[int]:
        """Autoregressively generate token IDs from a prompt sequence."""
        if not prompt_ids:
            raise ValueError("prompt_ids must contain at least one token")
        rng = np.random.Generator(np.random.PCG64(seed))
        tokens = list(prompt_ids)
        prev_training = self.training
        self.eval()
        try:
            with no_grad():
                for _ in range(max_new_tokens):
                    ctx = tokens[-self.config.max_seq_len :]
                    logits = self.forward(np.array([ctx], dtype=np.int64)).data[0, -1, :]

                    if temperature <= 0.0:
                        next_id = int(np.argmax(logits))
                    else:
                        scaled = logits.astype(np.float64) / float(temperature)
                        if top_k > 0 and top_k < scaled.size:
                            keep_idx = np.argpartition(scaled, -top_k)[-top_k:]
                            filtered = np.full_like(scaled, -np.inf)
                            filtered[keep_idx] = scaled[keep_idx]
                            scaled = filtered
                        shifted = scaled - np.max(scaled)
                        probs = np.exp(shifted)
                        probs /= np.sum(probs)
                        next_id = int(rng.choice(scaled.size, p=probs))

                    tokens.append(next_id)
                    if eos_token_id is not None and next_id == eos_token_id:
                        break
        finally:
            self.train(prev_training)
        return tokens

    def save_checkpoint(
        self,
        checkpoint_dir: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save model config, numpy weights (`.npz`), and metadata safely without pickle."""
        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        weight_map = {p.label: p.data for p in self.parameters()}
        np.savez(out_dir / "weights.npz", **weight_map)
        if metadata is not None:
            (out_dir / "meta.json").write_text(
                json.dumps(metadata, indent=2) + "\n",
                encoding="utf-8",
            )
        return out_dir

    @classmethod
    def load_checkpoint(
        cls, checkpoint_dir: str | Path
    ) -> tuple[DecoderOnlyTransformer, dict[str, Any]]:
        """Reload model weights and optional metadata from a saved checkpoint directory."""
        in_dir = Path(checkpoint_dir)
        cfg_dict = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(TransformerConfig(**cfg_dict))

        with np.load(in_dir / "weights.npz", allow_pickle=False) as archive:
            expected_labels = {p.label for p in model.parameters()}
            if set(archive.files) != expected_labels:
                raise ValueError(
                    f"Checkpoint weight keys mismatch: expected {sorted(expected_labels)}, got {sorted(archive.files)}"
                )
            for p in model.parameters():
                arr = archive[p.label]
                if arr.shape != p.shape:
                    raise ValueError(
                        f"Shape mismatch for {p.label}: expected {p.shape}, got {arr.shape}"
                    )
                p.data = arr.astype(model.config.np_dtype, copy=True)

        meta: dict[str, Any] = {}
        meta_path = in_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return model, meta
