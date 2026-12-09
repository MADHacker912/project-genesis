"""Deterministic pure-NumPy evaluation engine, reporting, and Phase 2 gap diagnostics."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.autograd.tensor import no_grad
from genesis.evaluation.datasets import (
    DatasetSplit,
    DatasetStats,
    compute_dataset_statistics,
    encode_split_documents,
    split_documents,
)
from genesis.evaluation.metrics import perplexity_from_loss
from genesis.models.transformer import DecoderOnlyTransformer
from genesis.telemetry.transformer_runner import build_tiny_language_corpus
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


@dataclass(frozen=True)
class SplitEvalResult:
    """Exact token-weighted metrics on a single evaluation split."""

    split_name: str
    loss: float
    perplexity: float
    token_accuracy: float
    top5_accuracy: float
    num_tokens: int
    num_documents: int
    mean_target_prob: float
    mean_entropy: float
    oots_token_count: int
    oots_mean_loss: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _window_pairs_for_sequence(
    ids: Sequence[int] | np.ndarray,
    seq_len: int,
    stride: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    arr = np.asarray(ids, dtype=np.int64)
    if len(arr) < 2:
        return []
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pos = 0
    last_start = len(arr) - 2
    while pos <= last_start:
        end = min(len(arr), pos + seq_len + 1)
        chunk = arr[pos:end]
        if len(chunk) >= 2:
            pairs.append((chunk[:-1], chunk[1:]))
        if end >= len(arr):
            break
        pos += stride
    return pairs


def _evaluate_window_pairs(
    model: DecoderOnlyTransformer,
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    batch_size: int = 8,
    train_token_vocab: set[int] | None = None,
    split_name: str = "eval",
    num_documents: int = 0,
) -> SplitEvalResult:
    """Evaluate aligned ``(x, y)`` pairs under ``no_grad()`` with tight length-sorted batching."""
    if not pairs:
        raise ValueError(f"No valid evaluation token pairs in split {split_name!r}")

    # Sort descending by sequence length so equal/similar chunks fill full BLAS batches
    # while right-padding tail slots (which causal attention ignores cleanly).
    ordered = sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)

    total_nll = 0.0
    total_tokens = 0
    total_top1 = 0
    total_top5 = 0
    total_prob = 0.0
    total_entropy = 0.0
    oots_nll = 0.0
    oots_count = 0

    prev_training = getattr(model, "training", None)
    if hasattr(model, "eval"):
        model.eval()
    try:
        with no_grad():
            for start in range(0, len(ordered), batch_size):
                batch = ordered[start : start + batch_size]
                max_len = len(batch[0][0])
                bsz = len(batch)
                if all(len(item[0]) == max_len for item in batch):
                    xb = np.stack([item[0] for item in batch], axis=0)
                    yb = np.stack([item[1] for item in batch], axis=0)
                    logits = model.forward(xb).data
                    f_logits = logits.reshape(-1, logits.shape[-1]).astype(np.float64)
                    f_targets = yb.reshape(-1)
                else:
                    xb = np.zeros((bsz, max_len), dtype=np.int64)
                    yb = np.full((bsz, max_len), -1, dtype=np.int64)
                    for row, (px, py) in enumerate(batch):
                        t_l = len(px)
                        xb[row, :t_l] = px
                        yb[row, :t_l] = py
                    logits = model.forward(xb).data
                    valid_mask = yb.reshape(-1) >= 0
                    f_logits = logits.reshape(-1, logits.shape[-1]).astype(np.float64)[valid_mask]
                    f_targets = yb.reshape(-1)[valid_mask]

                n_tok = int(f_targets.shape[0])
                vocab_size = f_logits.shape[1]
                shifted = f_logits - np.max(f_logits, axis=1, keepdims=True)
                exp_s = np.exp(shifted)
                sum_exp = np.sum(exp_s, axis=1, keepdims=True)
                probs = exp_s / sum_exp
                log_probs = shifted - np.log(sum_exp)

                row_idx = np.arange(n_tok)
                tgt_probs = probs[row_idx, f_targets]
                tgt_nll = -log_probs[row_idx, f_targets]
                total_nll += float(np.sum(tgt_nll))
                total_tokens += n_tok
                total_top1 += int(np.sum(np.argmax(f_logits, axis=1) == f_targets))
                k_eff = min(5, vocab_size)
                if k_eff == vocab_size:
                    total_top5 += n_tok
                else:
                    top_k_idx = np.argpartition(f_logits, -k_eff, axis=1)[:, -k_eff:]
                    total_top5 += int(np.sum(np.any(top_k_idx == f_targets[:, None], axis=1)))

                total_prob += float(np.sum(tgt_probs))
                total_entropy += float(-np.sum(probs * log_probs))

                if train_token_vocab is not None:
                    for tid_idx, tid in enumerate(f_targets.tolist()):
                        if tid not in train_token_vocab:
                            oots_count += 1
                            oots_nll += float(tgt_nll[tid_idx])
    finally:
        if prev_training is True and hasattr(model, "train"):
            model.train()

    avg_loss = float(total_nll / total_tokens)
    return SplitEvalResult(
        split_name=split_name,
        loss=round(avg_loss, 6),
        perplexity=round(perplexity_from_loss(avg_loss), 4),
        token_accuracy=round(float(total_top1 / total_tokens), 6),
        top5_accuracy=round(float(total_top5 / total_tokens), 6),
        num_tokens=total_tokens,
        num_documents=num_documents,
        mean_target_prob=round(float(total_prob / total_tokens), 6),
        mean_entropy=round(float(total_entropy / total_tokens), 6),
        oots_token_count=oots_count,
        oots_mean_loss=round(float(oots_nll / oots_count), 6) if oots_count > 0 else None,
    )


def evaluate_documents(
    model: DecoderOnlyTransformer,
    doc_token_ids: Sequence[Sequence[int] | np.ndarray],
    seq_len: int | None = None,
    stride: int | None = None,
    batch_size: int = 8,
    train_token_vocab: set[int] | None = None,
    split_name: str = "eval",
) -> SplitEvalResult:
    """Evaluate a list of document token sequences without cross-document leakage."""
    eff_seq = min(seq_len or model.config.max_seq_len, model.config.max_seq_len)
    if eff_seq < 1:
        raise ValueError(f"seq_len must be >= 1, got {eff_seq}")
    eff_stride = stride if stride is not None else eff_seq
    if eff_stride < 1:
        raise ValueError(f"stride must be >= 1, got {eff_stride}")

    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    valid_docs = 0
    for doc in doc_token_ids:
        doc_pairs = _window_pairs_for_sequence(doc, seq_len=eff_seq, stride=eff_stride)
        if doc_pairs:
            valid_docs += 1
            pairs.extend(doc_pairs)

    return _evaluate_window_pairs(
        model=model,
        pairs=pairs,
        batch_size=batch_size,
        train_token_vocab=train_token_vocab,
        split_name=split_name,
        num_documents=valid_docs,
    )


def evaluate_token_stream(
    model: DecoderOnlyTransformer,
    token_ids: Sequence[int] | np.ndarray,
    seq_len: int | None = None,
    stride: int | None = None,
    batch_size: int = 8,
    train_token_vocab: set[int] | None = None,
    split_name: str = "stream",
) -> SplitEvalResult:
    """Deterministically evaluate a continuous token stream (stride == seq_len avoids double counting)."""
    eff_seq = min(seq_len or model.config.max_seq_len, model.config.max_seq_len)
    if eff_seq < 1:
        raise ValueError(f"seq_len must be >= 1, got {eff_seq}")
    eff_stride = stride if stride is not None else eff_seq
    if eff_stride < 1:
        raise ValueError(f"stride must be >= 1, got {eff_stride}")
    pairs = _window_pairs_for_sequence(token_ids, seq_len=eff_seq, stride=eff_stride)
    return _evaluate_window_pairs(
        model=model,
        pairs=pairs,
        batch_size=batch_size,
        train_token_vocab=train_token_vocab,
        split_name=split_name,
        num_documents=1,
    )


def analyze_sequence_lengths(
    model: DecoderOnlyTransformer,
    doc_token_ids: Sequence[Sequence[int] | np.ndarray],
    lengths: Sequence[int] = (4, 8, 16, 24, 32),
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Measure loss, perplexity, and accuracy across capped context window lengths."""
    results: list[dict[str, Any]] = []
    seen_lengths: set[int] = set()
    for raw_len in lengths:
        eff_len = min(int(raw_len), model.config.max_seq_len)
        if eff_len < 1 or eff_len in seen_lengths:
            continue
        seen_lengths.add(eff_len)
        res = evaluate_documents(
            model=model,
            doc_token_ids=doc_token_ids,
            seq_len=eff_len,
            stride=eff_len,
            batch_size=batch_size,
            split_name=f"ctx_{eff_len}",
        )
        results.append(
            {
                "context_length": eff_len,
                "loss": res.loss,
                "perplexity": res.perplexity,
                "token_accuracy": res.token_accuracy,
                "top5_accuracy": res.top5_accuracy,
                "num_tokens": res.num_tokens,
            }
        )
    return results


@dataclass(frozen=True)
class EvaluationReport:
    """Comprehensive, reproducible train/val/test evaluation artifact."""

    run_id: str
    checkpoint_dir: str
    dataset: dict[str, Any]
    dataset_stats: dict[str, Any]
    model_config: dict[str, Any]
    parameter_count: int
    train_metrics: SplitEvalResult
    val_metrics: SplitEvalResult
    test_metrics: SplitEvalResult
    train_val_gap: float
    train_test_gap: float
    val_test_gap: float
    sequence_length_analysis: list[dict[str, Any]]
    diagnosis_notes: tuple[str, ...]
    seed: int
    evaluated_at_unix: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "checkpoint_dir": self.checkpoint_dir,
            "evaluated_at_unix": self.evaluated_at_unix,
            "seed": self.seed,
            "parameter_count": self.parameter_count,
            "model_config": self.model_config,
            "dataset": self.dataset,
            "dataset_stats": self.dataset_stats,
            "splits": {
                "train": self.train_metrics.to_dict(),
                "validation": self.val_metrics.to_dict(),
                "test": self.test_metrics.to_dict(),
            },
            "gaps": {
                "train_val_loss_gap": self.train_val_gap,
                "train_test_loss_gap": self.train_test_gap,
                "val_test_loss_gap": self.val_test_gap,
            },
            "sequence_length_analysis": self.sequence_length_analysis,
            "diagnosis_notes": list(self.diagnosis_notes),
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Evaluation Report — {self.run_id}",
            "",
            f"- **Checkpoint:** `{self.checkpoint_dir}`",
            f"- **Dataset:** `{self.dataset['dataset_id']}` (sha256: `{self.dataset['hashes']['dataset_sha256'][:12]}...`, leak_free=`{self.dataset_stats['leak_free']}`)",
            f"- **Parameters:** `{self.parameter_count:,}` (`d_model={self.model_config['d_model']}`, `n_layers={self.model_config['n_layers']}`, `n_heads={self.model_config['n_heads']}`, `max_seq_len={self.model_config['max_seq_len']}`)",
            "",
            "| Split | Loss | Perplexity | Token Acc | Top-5 Acc | Tokens | Mean Entropy |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in (self.train_metrics, self.val_metrics, self.test_metrics):
            lines.append(
                f"| {s.split_name} | {s.loss:.4f} | {s.perplexity:.2f} | "
                f"{s.token_accuracy:.2%} | {s.top5_accuracy:.2%} | {s.num_tokens} | {s.mean_entropy:.3f} |"
            )
        lines.extend(
            [
                "",
                f"- **Train → Validation Gap:** `{self.train_val_gap:+.4f}` nats",
                f"- **Train → Test Gap:** `{self.train_test_gap:+.4f}` nats",
                f"- **Validation → Test Gap:** `{self.val_test_gap:+.4f}` nats",
                f"- **Active Vocab Utilization:** `{self.dataset_stats['train_unique_tokens']}/{self.dataset_stats['vocab_size']}` (`{self.dataset_stats['active_vocab_ratio']:.1%}`)",
                f"- **Unseen Bigram Rate (Val / Test):** `{self.dataset_stats['val_unseen_bigram_rate']:.1%}` / `{self.dataset_stats['test_unseen_bigram_rate']:.1%}`",
                "",
                "## Sequence-Length Analysis (Test Split)",
                "",
                "| Context Length | Loss | Perplexity | Token Acc | Tokens |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in self.sequence_length_analysis:
            lines.append(
                f"| {row['context_length']} | {row['loss']:.4f} | {row['perplexity']:.2f} | "
                f"{row['token_accuracy']:.2%} | {row['num_tokens']} |"
            )
        if self.diagnosis_notes:
            lines.extend(["", "## Diagnostic Findings", ""])
            for note in self.diagnosis_notes:
                lines.append(f"- {note}")
        return "\n".join(lines) + "\n"

    def save(self, json_path: str | Path, markdown_path: str | Path | None = None) -> Path:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        if markdown_path is not None:
            mp = Path(markdown_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(self.to_markdown(), encoding="utf-8")
        return jp


def _build_diagnostic_notes(
    model: DecoderOnlyTransformer,
    stats: DatasetStats,
    tr_res: SplitEvalResult,
    va_res: SplitEvalResult,
    te_res: SplitEvalResult,
) -> tuple[str, ...]:
    notes: list[str] = []
    if not stats.leak_free:
        notes.append("WARNING: Split leakage check failed; validation/test metrics are compromised.")
    if stats.train_docs_total > stats.train_docs_unique * 2:
        dup = stats.train_docs_total / max(1, stats.train_docs_unique)
        notes.append(
            f"Heavy corpus repetition detected ({stats.train_docs_unique} unique docs repeated {dup:.1f}x avg); model can memorize verbatim templates."
        )
    params_per_tok = model.parameter_count() / max(1, stats.train_tokens)
    if params_per_tok > 20.0:
        notes.append(
            f"Over-parameterized regime relative to unique tokens ({model.parameter_count():,} params vs {stats.train_tokens:,} train tokens, {params_per_tok:.1f} params/token)."
        )
    if stats.active_vocab_ratio < 0.4:
        notes.append(
            f"Sparse vocabulary support: only {stats.train_unique_tokens}/{stats.vocab_size} ({stats.active_vocab_ratio:.1%}) tokens appear in training data."
        )
    if va_res.oots_token_count > 0 or te_res.oots_token_count > 0:
        notes.append(
            f"Out-of-training-support subwords present: val_oots={va_res.oots_token_count} (mean_loss={va_res.oots_mean_loss}), "
            f"test_oots={te_res.oots_token_count} (mean_loss={te_res.oots_mean_loss})."
        )
    if te_res.loss - tr_res.loss > 0.75:
        notes.append(
            f"Substantial train-test generalization gap ({te_res.loss - tr_res.loss:+.4f} nats): model has memorized training patterns better than unseen text."
        )
    return tuple(notes)


def evaluate_model_on_split(
    model: DecoderOnlyTransformer,
    tokenizer: ByteLevelBPETokenizer,
    split: DatasetSplit,
    run_id: str = "eval",
    checkpoint_dir: str | Path = "",
    batch_size: int = 8,
    seq_len: int | None = None,
    context_lengths: Sequence[int] = (4, 8, 16, 24, 32),
    seed: int = 42,
) -> EvaluationReport:
    """Run leak-checked deterministic train/val/test evaluation + sequence-length breakdown."""
    split.assert_no_leakage(check_normalized=True)
    stats = compute_dataset_statistics(split, tokenizer)

    tr_docs, tr_flat = encode_split_documents(split.train_docs, tokenizer)
    va_docs, _ = encode_split_documents(split.val_docs, tokenizer)
    te_docs, _ = encode_split_documents(split.test_docs, tokenizer)
    train_vocab = set(int(x) for x in tr_flat.tolist())

    tr_res = evaluate_documents(
        model, tr_docs, seq_len=seq_len, batch_size=batch_size, train_token_vocab=train_vocab, split_name="train"
    )
    va_res = evaluate_documents(
        model, va_docs, seq_len=seq_len, batch_size=batch_size, train_token_vocab=train_vocab, split_name="validation"
    )
    te_res = evaluate_documents(
        model, te_docs, seq_len=seq_len, batch_size=batch_size, train_token_vocab=train_vocab, split_name="test"
    )
    seq_analysis = analyze_sequence_lengths(
        model, te_docs, lengths=context_lengths, batch_size=batch_size
    )
    notes = _build_diagnostic_notes(model, stats, tr_res, va_res, te_res)

    return EvaluationReport(
        run_id=run_id,
        checkpoint_dir=str(checkpoint_dir),
        dataset=split.to_dict(),
        dataset_stats=stats.to_dict(),
        model_config=model.config.to_dict(),
        parameter_count=model.parameter_count(),
        train_metrics=tr_res,
        val_metrics=va_res,
        test_metrics=te_res,
        train_val_gap=round(va_res.loss - tr_res.loss, 6),
        train_test_gap=round(te_res.loss - tr_res.loss, 6),
        val_test_gap=round(te_res.loss - va_res.loss, 6),
        sequence_length_analysis=seq_analysis,
        diagnosis_notes=notes,
        seed=seed,
        evaluated_at_unix=round(time.time(), 3),
    )


def audit_legacy_nursery_run(
    checkpoint_dir: str | Path,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Forensic audit of the Phase 2 nursery run comparing legacy eval vs leak-free unseen test."""
    ckpt = Path(checkpoint_dir)
    tok_p = Path(tokenizer_path) if tokenizer_path else ckpt.parent / "tokenizer.json"
    model, meta = DecoderOnlyTransformer.load_checkpoint(ckpt)
    tok = ByteLevelBPETokenizer.load(tok_p)
    legacy = build_tiny_language_corpus("nursery")

    unique_train = [line.strip() for line in dict.fromkeys(legacy.train_text.splitlines()) if line.strip()]
    unique_val = [line.strip() for line in dict.fromkeys(legacy.val_text.splitlines()) if line.strip()]
    # Strictly disjoint unseen nursery-domain test sentences containing zero train/val lines:
    unseen_test = [
        "<|bos|>a small fox saw the bright moon above a dark river.<|eos|>",
        "<|bos|>the little bird jumped over the warm oak log at dawn.<|eos|>",
        "<|bos|>the cat barked softly while the dog watched the sweet stars.<|eos|>",
    ]
    split = split_documents(
        unique_train + unique_val + unseen_test,
        dataset_id="nursery_audit_disjoint",
        seed=42,
        deduplicate=True,
    )
    # Also construct exact legacy docs vs unseen test directly:
    legacy_tr_docs, legacy_tr_flat = encode_split_documents(legacy.train_text.splitlines(), tok)
    legacy_va_docs, _ = encode_split_documents(legacy.val_text.splitlines(), tok)
    unseen_te_docs, _ = encode_split_documents(unseen_test, tok)
    train_vocab = set(int(x) for x in legacy_tr_flat.tolist())

    tr_full = evaluate_documents(model, legacy_tr_docs, train_token_vocab=train_vocab, split_name="legacy_train")
    va_full = evaluate_documents(model, legacy_va_docs, train_token_vocab=train_vocab, split_name="legacy_val")
    te_unseen = evaluate_documents(model, unseen_te_docs, train_token_vocab=train_vocab, split_name="unseen_test")

    return {
        "checkpoint_meta": meta,
        "legacy_unique_train_lines": len(unique_train),
        "legacy_total_train_lines": len(legacy.train_text.splitlines()),
        "legacy_unique_val_lines": len(unique_val),
        "legacy_total_val_lines": len(legacy.val_text.splitlines()),
        "active_train_vocab_count": len(train_vocab),
        "total_vocab_size": tok.vocab_size,
        "val_oots_tokens": [tok.token_to_display(tid) for tid in sorted(set().union(*[set(d.tolist()) for d in legacy_va_docs]) - train_vocab)],
        "legacy_train_exact": tr_full.to_dict(),
        "legacy_val_exact": va_full.to_dict(),
        "unseen_test_exact": te_unseen.to_dict(),
        "disjoint_split_check": split.dataset_hash,
    }
