"""Tests for Phase 3 atomic checkpoint serialization, optimizer resume parity, and experiment registry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from genesis.autograd.tensor import cross_entropy
from genesis.engine import AdamW, load_full_checkpoint, save_full_checkpoint
from genesis.evaluation import (
    ExperimentRegistry,
    GeneralizationConfig,
    build_compositional_stories_split,
    encode_split_documents,
    evaluate_documents,
    run_generalization_experiment,
)
from genesis.models.transformer import DecoderOnlyTransformer, TransformerConfig
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def test_full_checkpoint_serialization_eval_parity_and_resume_determinism(tmp_path: Path) -> None:
    split = build_compositional_stories_split(seed=31, n_docs=40)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=300)
    tr_docs, _ = encode_split_documents(split.train_docs, tok)
    va_docs, _ = encode_split_documents(split.val_docs, tok)

    cfg = TransformerConfig(vocab_size=tok.vocab_size, max_seq_len=24, d_model=32, n_layers=1, n_heads=2, seed=31)
    model = DecoderOnlyTransformer(cfg)
    optimizer = AdamW(model.parameters(), lr=4e-3, weight_decay=0.05)

    train_cfg = {"steps": 12, "lr": 4e-3, "weight_decay": 0.05, "batch_size": 2}
    rng = np.random.Generator(np.random.PCG64(31))

    # Train 6 steps initially.
    for _ in range(6):
        doc = tr_docs[int(rng.integers(0, len(tr_docs)))]
        seg = doc[: min(len(doc), 25)]
        optimizer.zero_grad()
        logits = model.forward(seg[:-1][None, :])
        loss = cross_entropy(logits.reshape(-1, cfg.vocab_size), seg[1:])
        loss.backward()
        optimizer.step()

    pre_eval = evaluate_documents(model, va_docs, seq_len=24)

    ckpt_dir = tmp_path / "ckpt_step6"
    save_full_checkpoint(
        ckpt_dir,
        model=model,
        tokenizer=tok,
        step=6,
        seed=31,
        dataset_id=split.dataset_id,
        dataset_hash=split.dataset_hash,
        training_config=train_cfg,
        optimizer=optimizer,
    )

    loaded = load_full_checkpoint(ckpt_dir, load_optimizer=True)
    assert loaded.step == 6
    assert loaded.seed == 31
    assert loaded.dataset_id == split.dataset_id
    assert loaded.dataset_hash == split.dataset_hash
    assert loaded.training_config == train_cfg
    assert loaded.tokenizer_config["vocab_size"] == tok.vocab_size
    assert loaded.optimizer is not None and loaded.optimizer.t == 6

    post_eval = evaluate_documents(loaded.model, va_docs, seq_len=24)
    assert post_eval == pre_eval

    # Resuming 4 more identical steps on both original and reloaded models/optimizers produces identical weights!
    for step_offset in range(4):
        idx = int(step_offset % len(tr_docs))
        seg = tr_docs[idx][: min(len(tr_docs[idx]), 25)]

        optimizer.zero_grad()
        cross_entropy(model.forward(seg[:-1][None, :]).reshape(-1, cfg.vocab_size), seg[1:]).backward()
        optimizer.step()

        loaded.optimizer.zero_grad()
        cross_entropy(loaded.model.forward(seg[:-1][None, :]).reshape(-1, cfg.vocab_size), seg[1:]).backward()
        loaded.optimizer.step()

    for p_orig, p_resumed in zip(model.parameters(), loaded.model.parameters()):
        np.testing.assert_allclose(p_resumed.data, p_orig.data, rtol=1e-6, atol=1e-6)


def test_checkpoint_integrity_detects_corrupted_weights(tmp_path: Path) -> None:
    split = build_compositional_stories_split(seed=5, n_docs=24)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=280)
    model = DecoderOnlyTransformer(TransformerConfig(vocab_size=tok.vocab_size, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, seed=5))
    ckpt_dir = tmp_path / "tamper_test"
    save_full_checkpoint(
        ckpt_dir,
        model=model,
        tokenizer=tok,
        step=0,
        seed=5,
        dataset_id=split.dataset_id,
        dataset_hash=split.dataset_hash,
        training_config={"steps": 0},
    )

    # Corrupt one weight entry directly in weights.npz without updating checkpoint_manifest.json.
    weights_path = ckpt_dir / "weights.npz"
    with np.load(weights_path, allow_pickle=False) as arch:
        mutated = {k: arch[k].copy() for k in arch.files}
    mutated["tok_emb"][0, 0] += 1.0
    np.savez(weights_path, **mutated)

    with pytest.raises(ValueError, match="integrity mismatch"):
        load_full_checkpoint(ckpt_dir)


def test_experiment_registry_records_reproducible_runs_and_best_checkpoint(tmp_path: Path) -> None:
    split = build_compositional_stories_split(seed=41, n_docs=36)
    tok = ByteLevelBPETokenizer.train(split.train_text, vocab_size=300)
    registry_path = tmp_path / "runs" / "registry.json"
    registry = ExperimentRegistry(registry_path)

    r1 = run_generalization_experiment(
        GeneralizationConfig(experiment_id="exp_lr_low", lr=1e-3, min_lr=1e-4, steps=16, eval_interval=8, d_model=32, n_layers=1, n_heads=2, seq_len=24, seed=41),
        split=split,
        tokenizer=tok,
        checkpoint_dir=tmp_path / "ckpts" / "exp_lr_low",
        registry=registry,
        report_dir=tmp_path / "runs" / "exp_lr_low",
    )
    r2 = run_generalization_experiment(
        GeneralizationConfig(experiment_id="exp_lr_good", lr=6e-3, min_lr=6e-4, steps=16, eval_interval=8, d_model=32, n_layers=1, n_heads=2, seq_len=24, seed=41),
        split=split,
        tokenizer=tok,
        checkpoint_dir=tmp_path / "ckpts" / "exp_lr_good",
        registry=registry,
        report_dir=tmp_path / "runs" / "exp_lr_good",
    )

    reloaded_registry = ExperimentRegistry(registry_path)
    all_recs = reloaded_registry.load_all()
    assert len(all_recs) == 2
    assert {rec["experiment_id"] for rec in all_recs} == {"exp_lr_low", "exp_lr_good"}

    best = reloaded_registry.best_by_val_loss()
    assert best is not None
    assert best["experiment_id"] == "exp_lr_good"
    assert best["dataset_hash"] == split.dataset_hash
    assert best["seed"] == 41
    assert best["training_steps"] == 16
    assert "final_test" in best["evaluation_metrics"]

    # Confirm individual JSON report + full checkpoint exist cleanly.
    report_file = tmp_path / "runs" / "exp_lr_good" / "experiment_report.json"
    assert report_file.exists()
    rep = json.loads(report_file.read_text(encoding="utf-8"))
    assert rep["val_loss"] == r2.final_val["loss"]

    ckpt = load_full_checkpoint(best["checkpoint_ref"])
    assert ckpt.step == r2.best_val_step
    assert ckpt.optimizer is not None
