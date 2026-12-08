"""Tests for pure-NumPy DecoderOnlyTransformer modules, gradients, causality, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from genesis.autograd.tensor import Tensor, cross_entropy
from genesis.models.transformer import (
    DecoderOnlyTransformer,
    RMSNorm,
    TransformerConfig,
    apply_rope,
    _compute_rope_tables,
)


def _numerical_grad(fn, param: Tensor, eps: float = 1e-6) -> np.ndarray:
    num_grad = np.zeros_like(param.data, dtype=np.float64)
    flat = param.data.reshape(-1)
    flat_g = num_grad.reshape(-1)
    for idx in range(flat.size):
        orig = float(flat[idx])
        flat[idx] = orig + eps
        lp = fn().item()
        flat[idx] = orig - eps
        ln = fn().item()
        flat[idx] = orig
        flat_g[idx] = (lp - ln) / (2.0 * eps)
    return num_grad


def test_rmsnorm_and_rope_gradients_and_relativity() -> None:
    rng = np.random.default_rng(31)
    x = Tensor(rng.normal(size=(2, 4, 8)), requires_grad=True, dtype=np.float64)
    norm = RMSNorm(8, dtype=np.float64)
    norm.weight.data = rng.uniform(0.5, 1.5, size=(8,))

    def forward_norm() -> Tensor:
        return (norm.forward(x) * 1.3).sum()

    forward_norm().backward()
    for p in (x, norm.weight):
        np.testing.assert_allclose(p.grad, _numerical_grad(forward_norm, p), rtol=1e-5, atol=1e-6)

    # RoPE preserves Euclidean norm and produces relative-distance-dependent dot products.
    cos, sin = _compute_rope_tables(16, 8, 10000.0, np.float64)
    q = Tensor(rng.normal(size=(1, 1, 6, 8)), requires_grad=True, dtype=np.float64)
    k = Tensor(rng.normal(size=(1, 1, 6, 8)), requires_grad=False, dtype=np.float64)
    q_rot = apply_rope(q, cos, sin)
    np.testing.assert_allclose(
        np.linalg.norm(q_rot.data, axis=-1),
        np.linalg.norm(q.data, axis=-1),
        atol=1e-10,
    )

    # Identical query/key vectors placed at positions (1, 3) vs (3, 5) have equal rotated dot product.
    vec = rng.normal(size=(8,))
    pair = np.zeros((1, 1, 6, 8), dtype=np.float64)
    pair[0, 0, 1] = vec
    pair[0, 0, 3] = vec
    pair[0, 0, 5] = vec
    rot_pair = apply_rope(Tensor(pair, dtype=np.float64), cos, sin).data[0, 0]
    dot_1_3 = float(np.dot(rot_pair[1], rot_pair[3]))
    dot_3_5 = float(np.dot(rot_pair[3], rot_pair[5]))
    np.testing.assert_allclose(dot_1_3, dot_3_5, atol=1e-10)

    def forward_rope() -> Tensor:
        qr = apply_rope(q, cos, sin)
        return (qr * k.data).sum()

    q.zero_grad()
    forward_rope().backward()
    np.testing.assert_allclose(q.grad, _numerical_grad(forward_rope, q), rtol=1e-5, atol=1e-6)


def test_full_transformer_numerical_gradients_every_parameter() -> None:
    # Small float64 model so central finite-difference checks run across every single weight.
    cfg = TransformerConfig(
        vocab_size=5,
        max_seq_len=4,
        d_model=4,
        n_layers=1,
        n_heads=2,
        d_ff=4,
        tie_embeddings=True,
        seed=12,
        dtype="float64",
    )
    model = DecoderOnlyTransformer(cfg)
    tokens = np.array([[1, 2, 3, 4], [0, 2, 1, 3]], dtype=np.int64)
    x_ids = tokens[:, :-1]
    y_ids = tokens[:, 1:].reshape(-1)

    def forward_loss() -> Tensor:
        logits = model.forward(x_ids)
        bsz, seq_len, vocab = logits.shape
        return cross_entropy(logits.reshape(bsz * seq_len, vocab), y_ids)

    model.zero_grad()
    loss = forward_loss()
    loss.backward()

    for param in model.parameters():
        num = _numerical_grad(forward_loss, param)
        assert param.grad is not None
        np.testing.assert_allclose(
            param.grad,
            num,
            rtol=1e-4,
            atol=1e-6,
            err_msg=f"Gradient mismatch in {param.label}",
        )


def test_causal_mask_blocks_future_token_leakage() -> None:
    cfg = TransformerConfig(
        vocab_size=16,
        max_seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=4,
        seed=99,
    )
    model = DecoderOnlyTransformer(cfg)

    seq_a = np.array([[1, 4, 7, 2, 9, 3]], dtype=np.int64)
    seq_b = np.array([[1, 4, 7, 12, 14, 0]], dtype=np.int64)  # Differs from index 3 onward

    logits_a = model.forward(seq_a).data
    logits_b = model.forward(seq_b).data

    # Positions 0, 1, 2 must produce identical logits regardless of tokens at >= 3.
    np.testing.assert_allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-6)
    # Position 3 must differ because input token at index 3 changed (2 -> 12).
    assert not np.allclose(logits_a[:, 3, :], logits_b[:, 3, :])

    # Verify causal attention weights strictly zero out future positions (j > i).
    for block in model.blocks:
        probs = block.attn.last_attn_probs
        assert probs is not None
        upper = np.triu(np.ones((6, 6), dtype=bool), k=1)
        np.testing.assert_allclose(probs[:, :, upper], 0.0, atol=1e-7)


def test_checkpoint_save_and_reload_exact_parity(tmp_path: Path) -> None:
    cfg = TransformerConfig(
        vocab_size=32,
        max_seq_len=12,
        d_model=16,
        n_layers=2,
        n_heads=4,
        seed=5,
    )
    model = DecoderOnlyTransformer(cfg)
    probe = np.array([[1, 5, 9, 2, 7]], dtype=np.int64)
    orig_logits = model.forward(probe).data.copy()

    ckpt_dir = tmp_path / "ckpt_step_10"
    model.save_checkpoint(ckpt_dir, metadata={"step": 10, "loss": 1.23})

    reloaded, meta = DecoderOnlyTransformer.load_checkpoint(ckpt_dir)
    assert meta == {"step": 10, "loss": 1.23}
    assert reloaded.parameter_count() == model.parameter_count()
    reloaded_logits = reloaded.forward(probe).data
    np.testing.assert_array_equal(orig_logits, reloaded_logits)
