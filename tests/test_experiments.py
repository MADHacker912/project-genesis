"""Tests for masked cross-entropy gradients, dropout train/eval behavior, and controlled experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from genesis.autograd.tensor import Tensor, cross_entropy
from genesis.evaluation import (
    GeneralizationConfig,
    build_compositional_stories_split,
    run_generalization_experiment,
)
from genesis.models.transformer import DecoderOnlyTransformer, TransformerConfig
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def test_masked_cross_entropy_finite_difference_gradients() -> None:
    rng = np.random.default_rng(13)
    logits = Tensor(rng.normal(size=(4, 5)), requires_grad=True, dtype=np.float64)
    targets = np.array([1, -100, 3, -100], dtype=np.int64)

    def forward() -> Tensor:
        return cross_entropy(logits, targets, ignore_index=-100)

    loss = forward()
    loss.backward()
    assert logits.grad is not None

    eps = 1e-6
    num_grad = np.zeros_like(logits.data, dtype=np.float64)
    flat_x = logits.data.reshape(-1)
    flat_g = num_grad.reshape(-1)
    for i in range(flat_x.size):
        orig = float(flat_x[i])
        flat_x[i] = orig + eps
        lp = forward().item()
        flat_x[i] = orig - eps
        ln = forward().item()
        flat_x[i] = orig
        flat_g[i] = (lp - ln) / (2.0 * eps)

    np.testing.assert_allclose(logits.grad, num_grad, rtol=1e-5, atol=1e-6)
    # Ignored rows (indices 1 and 3) receive strictly zero gradient:
    np.testing.assert_allclose(logits.grad[[1, 3]], 0.0, atol=1e-12)


def test_dropout_train_vs_eval_mode_and_grad() -> None:
    cfg = TransformerConfig(vocab_size=32, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, dropout=0.25, seed=7, dtype="float64")
    model = DecoderOnlyTransformer(cfg)
    x = np.array([[1, 5, 8, 2]], dtype=np.int64)

    model.eval()
    e1 = model.forward(x).data.copy()
    e2 = model.forward(x).data.copy()
    np.testing.assert_allclose(e1, e2, atol=0.0)

    model.train()
    t1 = model.forward(x)
    t2 = model.forward(x)
    assert not np.allclose(t1.data, t2.data)

    # Confirm autograd backpropagates cleanly with dropout enabled:
    loss = cross_entropy(t1.reshape(-1, cfg.vocab_size), np.array([5, 8, 2, 0]))
    loss.backward()
    assert model.tok_emb.grad is not None and np.any(model.tok_emb.grad != 0.0)


def test_experiment_reproducibility_and_best_checkpoint_selection(tmp_path: Path) -> None:
    split = build_compositional_stories_split(seed=19, n_docs=45)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=320)
    cfg = GeneralizationConfig(
        experiment_id="repro_smoke",
        vocab_size=320,
        n_layers=1,
        n_heads=2,
        d_model=32,
        seq_len=24,
        batch_size=4,
        steps=24,
        eval_interval=12,
        seed=19,
    )
    ckpt_dir = tmp_path / "ckpt"
    r1 = run_generalization_experiment(cfg, split=split, tokenizer=tok, checkpoint_dir=ckpt_dir)
    r2 = run_generalization_experiment(cfg, split=split, tokenizer=tok)

    assert r1.final_train["loss"] == r2.final_train["loss"]
    assert r1.final_val["loss"] == r2.final_val["loss"]
    assert r1.final_test["loss"] == r2.final_test["loss"]
    assert r1.best_ckpt_val["loss"] <= r1.final_val["loss"] + 1e-6
    assert (ckpt_dir / "best" / "weights.npz").exists()
    assert (ckpt_dir / "latest" / "weights.npz").exists()
    assert (ckpt_dir / "tokenizer.json").exists()


def test_early_stopping_patience_triggers_cleanly() -> None:
    split = build_compositional_stories_split(seed=23, n_docs=24)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=280)
    # Deliberately large min_delta guarantees no eval interval passes improvement threshold -> stops at patience*eval_interval.
    cfg = GeneralizationConfig(
        experiment_id="es_trigger_unit",
        vocab_size=280,
        n_layers=1,
        n_heads=2,
        d_model=16,
        seq_len=16,
        batch_size=2,
        steps=20,
        eval_interval=4,
        early_stopping_patience=2,
        min_delta=50.0,
        seed=23,
    )
    res = run_generalization_experiment(cfg, split=split, tokenizer=tok)
    assert res.early_stopped is True
    assert res.steps_completed == 8
    assert res.best_val_step == 0
