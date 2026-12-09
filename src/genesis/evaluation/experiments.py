"""Reproducible Phase 3 generalization, overfitting, and regularization experiments."""

from __future__ import annotations

import json
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.autograd.tensor import cross_entropy
from genesis.engine.checkpoints import save_full_checkpoint
from genesis.engine.optimizers import AdamW, clip_grad_norm
from genesis.engine.schedules import cosine_lr
from genesis.evaluation.datasets import (
    DatasetSplit,
    build_compositional_stories_split,
    compute_dataset_statistics,
    encode_split_documents,
    split_documents,
)
from genesis.evaluation.evaluator import (
    SplitEvalResult,
    analyze_sequence_lengths,
    evaluate_documents,
)
from genesis.evaluation.registry import ExperimentRecord, ExperimentRegistry
from genesis.models.transformer import DecoderOnlyTransformer, TransformerConfig
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


@dataclass(frozen=True)
class GeneralizationConfig:
    """Hyperparameters for a single reproducible generalization experiment."""

    experiment_id: str
    vocab_size: int = 384
    n_layers: int = 2
    n_heads: int = 4
    d_model: int = 64
    seq_len: int = 32
    batch_size: int = 8
    steps: int = 120
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 12
    weight_decay: float = 0.01
    dropout: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 20
    early_stopping_patience: int = 0
    min_delta: float = 1e-3
    seed: int = 42
    max_train_docs: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GeneralizationResult:
    """Measured train/validation/test performance and resource profile for an experiment."""

    config: dict[str, Any]
    dataset: dict[str, Any]
    dataset_stats: dict[str, Any]
    parameter_count: int
    steps_completed: int
    early_stopped: bool
    best_val_step: int
    best_val_loss: float
    final_train: dict[str, Any]
    final_val: dict[str, Any]
    final_test: dict[str, Any]
    best_ckpt_train: dict[str, Any]
    best_ckpt_val: dict[str, Any]
    best_ckpt_test: dict[str, Any]
    train_val_gap_final: float
    train_test_gap_final: float
    train_test_gap_best_ckpt: float
    sequence_length_analysis: list[dict[str, Any]]
    eval_curve: list[dict[str, Any]]
    sample_generation: str
    avg_tokens_per_sec: float
    elapsed_sec: float
    peak_traced_mib: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_padded_doc_batch(
    docs: Sequence[np.ndarray],
    batch_size: int,
    seq_len: int,
    pad_token_id: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample document-aligned segments padded cleanly without cross-document bleeding."""
    doc_indices = rng.integers(0, len(docs), size=(batch_size,))
    x = np.full((batch_size, seq_len), pad_token_id, dtype=np.int64)
    y = np.full((batch_size, seq_len), pad_token_id, dtype=np.int64)

    valid_tokens = 0
    for row, d_idx in enumerate(doc_indices):
        doc = docs[int(d_idx)]
        max_start = max(0, len(doc) - (seq_len + 1))
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        seg = doc[start : min(len(doc), start + seq_len + 1)]
        t_len = len(seg) - 1
        if t_len > 0:
            x[row, :t_len] = seg[:-1]
            y[row, :t_len] = seg[1:]
            valid_tokens += t_len
    return x, y, valid_tokens


def _restore_snapshot(model: DecoderOnlyTransformer, snap: dict[str, np.ndarray]) -> None:
    for p in model.parameters():
        p.data = snap[p.label].astype(model.config.np_dtype, copy=True)


def run_generalization_experiment(
    config: GeneralizationConfig,
    split: DatasetSplit,
    tokenizer: ByteLevelBPETokenizer | None = None,
    checkpoint_dir: Path | None = None,
    registry: ExperimentRegistry | None = None,
    report_dir: Path | None = None,
) -> GeneralizationResult:
    """Train and strictly evaluate a model across train, validation, and held-out test splits."""
    split.assert_no_leakage(check_normalized=True)

    active_split = split
    if config.max_train_docs is not None and config.max_train_docs < len(split.train_docs):
        # Preserve identical held-out val/test while deterministically subsampling train only.
        active_split = DatasetSplit(
            dataset_id=f"{split.dataset_id}_sub{config.max_train_docs}",
            train_docs=split.train_docs[: config.max_train_docs],
            val_docs=split.val_docs,
            test_docs=split.test_docs,
            seed=split.seed,
            split_ratios=split.split_ratios,
            dataset_hash=split.dataset_hash,
            train_hash=split.train_hash,
            val_hash=split.val_hash,
            test_hash=split.test_hash,
            probe_prompt=split.probe_prompt,
        )
        active_split.assert_no_leakage(check_normalized=True)

    tok = (
        tokenizer
        if tokenizer is not None
        else ByteLevelBPETokenizer.train(active_split.train_text, vocab_size=config.vocab_size)
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    stats = compute_dataset_statistics(active_split, tok)

    tr_docs, tr_flat = encode_split_documents(active_split.train_docs, tok)
    va_docs, _ = encode_split_documents(active_split.val_docs, tok)
    te_docs, _ = encode_split_documents(active_split.test_docs, tok)
    train_vocab = set(int(i) for i in tr_flat.tolist())

    model_cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        max_seq_len=config.seq_len,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        tie_embeddings=True,
        dropout=config.dropout,
        seed=config.seed,
        dtype="float32",
    )
    model = DecoderOnlyTransformer(model_cfg)
    optimizer = AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        decay_1d=False,
    )
    batch_rng = np.random.Generator(np.random.PCG64(config.seed))

    eval_curve: list[dict[str, Any]] = []
    tr_eval_subset = tr_docs[: min(len(va_docs), len(tr_docs))]
    model.eval()
    init_tr = evaluate_documents(model, tr_eval_subset, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="train_subset")
    init_va = evaluate_documents(model, va_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="validation")
    eval_curve.append(
        {
            "step": 0,
            "train_loss": init_tr.loss,
            "val_loss": init_va.loss,
            "train_acc": init_tr.token_accuracy,
            "val_acc": init_va.token_accuracy,
        }
    )

    best_val_loss = init_va.loss
    best_val_step = 0
    best_snapshot = model.snapshot_weights()
    best_opt_state = optimizer.state_dict()
    no_improve_count = 0
    early_stopped = False
    steps_done = 0
    total_tokens = 0

    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        model.train()
        for step in range(1, config.steps + 1):
            lr_now = cosine_lr(
                step - 1,
                total_steps=config.steps,
                max_lr=config.lr,
                min_lr=config.min_lr,
                warmup_steps=config.warmup_steps,
            )
            optimizer.lr = lr_now

            xb, yb, valid_toks = _sample_padded_doc_batch(
                tr_docs, config.batch_size, config.seq_len, pad_id, batch_rng
            )
            optimizer.zero_grad()
            logits = model.forward(xb)
            bsz, t_len, v_sz = logits.shape
            loss = cross_entropy(logits.reshape(bsz * t_len, v_sz), yb.reshape(-1), ignore_index=pad_id)
            loss.backward()
            clip_grad_norm(model.parameters(), config.grad_clip)
            optimizer.step()

            steps_done = step
            total_tokens += valid_toks

            is_eval = (step % config.eval_interval == 0) or (step == config.steps)
            if is_eval:
                tr_ev = evaluate_documents(
                    model, tr_eval_subset, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="train_subset"
                )
                va_ev = evaluate_documents(
                    model, va_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="validation"
                )
                eval_curve.append(
                    {
                        "step": step,
                        "train_loss": tr_ev.loss,
                        "val_loss": va_ev.loss,
                        "train_acc": tr_ev.token_accuracy,
                        "val_acc": va_ev.token_accuracy,
                    }
                )
                if va_ev.loss < best_val_loss - config.min_delta:
                    best_val_loss = va_ev.loss
                    best_val_step = step
                    best_snapshot = model.snapshot_weights()
                    best_opt_state = optimizer.state_dict()
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                    if config.early_stopping_patience > 0 and no_improve_count >= config.early_stopping_patience:
                        early_stopped = True
                        break
    finally:
        elapsed_sec = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    final_snap = model.snapshot_weights()
    final_opt_state = optimizer.state_dict()
    final_tr = evaluate_documents(model, tr_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="train")
    final_va = evaluate_documents(model, va_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="validation")
    final_te = evaluate_documents(model, te_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="test")

    _restore_snapshot(model, best_snapshot)
    best_tr = evaluate_documents(model, tr_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="train")
    best_va = evaluate_documents(model, va_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="validation")
    best_te = evaluate_documents(model, te_docs, seq_len=config.seq_len, batch_size=config.batch_size, train_token_vocab=train_vocab, split_name="test")
    seq_rows = analyze_sequence_lengths(model, te_docs, lengths=(4, 8, 16, 24, config.seq_len), batch_size=config.batch_size)

    prompt_ids = tok.encode(active_split.probe_prompt, allowed_special="all")
    sample_gen = tok.decode(
        model.generate(prompt_ids, max_new_tokens=24, temperature=0.0, eos_token_id=tok.eos_token_id, seed=config.seed)
    )

    if checkpoint_dir is not None:
        tok.save(checkpoint_dir / "tokenizer.json")
        optimizer.load_state_dict(best_opt_state)
        save_full_checkpoint(
            checkpoint_dir / "best",
            model=model,
            tokenizer=tok,
            step=best_val_step,
            seed=config.seed,
            dataset_id=active_split.dataset_id,
            dataset_hash=active_split.dataset_hash,
            training_config=config.to_dict(),
            optimizer=optimizer,
            extra_metadata={
                "experiment_id": config.experiment_id,
                "val_loss": best_va.loss,
                "test_loss": best_te.loss,
                "is_best_val": True,
            },
        )
        _restore_snapshot(model, final_snap)
        optimizer.load_state_dict(final_opt_state)
        save_full_checkpoint(
            checkpoint_dir / "latest",
            model=model,
            tokenizer=tok,
            step=steps_done,
            seed=config.seed,
            dataset_id=active_split.dataset_id,
            dataset_hash=active_split.dataset_hash,
            training_config=config.to_dict(),
            optimizer=optimizer,
            extra_metadata={
                "experiment_id": config.experiment_id,
                "val_loss": final_va.loss,
                "test_loss": final_te.loss,
                "is_best_val": bool(best_val_step == steps_done),
            },
        )

    result = GeneralizationResult(
        config=config.to_dict(),
        dataset=active_split.to_dict(),
        dataset_stats=stats.to_dict(),
        parameter_count=model.parameter_count(),
        steps_completed=steps_done,
        early_stopped=early_stopped,
        best_val_step=best_val_step,
        best_val_loss=best_val_loss,
        final_train=final_tr.to_dict(),
        final_val=final_va.to_dict(),
        final_test=final_te.to_dict(),
        best_ckpt_train=best_tr.to_dict(),
        best_ckpt_val=best_va.to_dict(),
        best_ckpt_test=best_te.to_dict(),
        train_val_gap_final=round(final_va.loss - final_tr.loss, 6),
        train_test_gap_final=round(final_te.loss - final_tr.loss, 6),
        train_test_gap_best_ckpt=round(best_te.loss - best_tr.loss, 6),
        sequence_length_analysis=seq_rows,
        eval_curve=eval_curve,
        sample_generation=sample_gen,
        avg_tokens_per_sec=round(float(total_tokens) / elapsed_sec, 1),
        elapsed_sec=round(elapsed_sec, 3),
        peak_traced_mib=round(peak_bytes / (1024.0 * 1024.0), 2),
    )

    if registry is not None:
        ckpt_ref = str(checkpoint_dir / "best") if checkpoint_dir is not None else ""
        rec = ExperimentRecord.from_generalization_result(
            result,
            tokenizer_version=f"byte_level_bpe_v1.0_V{tok.vocab_size}",
            checkpoint_ref=ckpt_ref,
        )
        registry.register(rec, report_dir=report_dir)

    return result


def run_controlled_generalization_suite(
    output_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run controlled pure-NumPy generalization & overfitting ablations on T420 CPU."""
    base_split = build_compositional_stories_split(seed=seed, n_docs=450)
    shared_tok = ByteLevelBPETokenizer.train(base_split.train_text, vocab_size=384)

    # Note: Shared held-out validation (67 docs) & test (68 docs) ensure apples-to-apples comparisons
    # across all 315-doc hyperparameter/capacity runs. `seq_len_16` modifies context length; `data_size_*`
    # vary training document count cleanly using shared byte-level BPE IDs to isolate sample complexity.
    experiments: list[tuple[GeneralizationConfig, ByteLevelBPETokenizer | None]] = [
        (GeneralizationConfig(experiment_id="baseline_2L_d64_T32_120steps", eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="duration_60steps", steps=60, eval_interval=20, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="duration_240steps", steps=240, eval_interval=40, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="early_stop_patience2", steps=240, eval_interval=20, early_stopping_patience=2, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="lr_1e-3", lr=1e-3, min_lr=1e-4, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="lr_6e-3", lr=6e-3, min_lr=6e-4, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="weight_decay_0.0", weight_decay=0.0, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="weight_decay_0.10", weight_decay=0.10, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="batch_size_4", batch_size=4, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="batch_size_16", batch_size=16, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="depth_1L_d48", n_layers=1, n_heads=2, d_model=48, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="depth_3L_d64", n_layers=3, n_heads=4, d_model=64, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="seq_len_16", seq_len=16, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="dropout_0.10", dropout=0.10, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="data_size_12docs", max_train_docs=12, steps=120, eval_interval=20, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="data_size_24docs", max_train_docs=24, steps=120, eval_interval=20, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="data_size_90docs", max_train_docs=90, steps=120, eval_interval=30, seed=seed), shared_tok),
        (GeneralizationConfig(experiment_id="data_size_200docs", max_train_docs=200, steps=120, eval_interval=30, seed=seed), shared_tok),
    ]

    results: list[dict[str, Any]] = []
    suite_t0 = time.perf_counter()
    for cfg, tok in experiments:
        res = run_generalization_experiment(cfg, split=base_split, tokenizer=tok)
        results.append(res.to_dict())

    suite_payload = {
        "schema_version": "1.0",
        "suite_name": "phase3_controlled_generalization_suite",
        "seed": seed,
        "shared_dataset_id": base_split.dataset_id,
        "shared_dataset_hash": base_split.dataset_hash,
        "shared_tokenizer_vocab_size": shared_tok.vocab_size,
        "total_suite_elapsed_sec": round(time.perf_counter() - suite_t0, 2),
        "experiments": results,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(suite_payload, indent=2) + "\n", encoding="utf-8")
    return suite_payload
