"""Mathematically exact pure-NumPy language-model evaluation metrics."""

from __future__ import annotations

import numpy as np


def _validate_logits_targets(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    if logits_arr.ndim < 2:
        raise ValueError(f"Expected logits with ndim >= 2, got shape {logits_arr.shape}")
    expected_prefix = logits_arr.shape[:-1]
    if targets_arr.shape != expected_prefix:
        raise ValueError(
            f"Targets shape {targets_arr.shape} must match logits prefix {expected_prefix}"
        )
    vocab_size = logits_arr.shape[-1]
    flat_logits = logits_arr.reshape(-1, vocab_size)
    flat_targets = targets_arr.reshape(-1)
    return flat_logits, flat_targets


def cross_entropy_stats(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int | None = None,
) -> tuple[float, int, int, int]:
    """Return ``(total_nll, valid_tokens, top1_correct, top5_correct)`` in float64."""
    flat_logits, flat_targets = _validate_logits_targets(logits, targets)
    if ignore_index is not None:
        mask = flat_targets != ignore_index
        flat_logits = flat_logits[mask]
        flat_targets = flat_targets[mask]

    n_valid = int(flat_targets.shape[0])
    if n_valid == 0:
        raise ValueError("No valid targets available for evaluation")

    vocab_size = flat_logits.shape[1]
    if int(np.min(flat_targets)) < 0 or int(np.max(flat_targets)) >= vocab_size:
        raise ValueError(f"Target token IDs out of bounds for vocab_size={vocab_size}")

    max_logits = np.max(flat_logits, axis=1, keepdims=True)
    shifted = flat_logits - max_logits
    log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_z

    row_idx = np.arange(n_valid)
    nll = -log_probs[row_idx, flat_targets]
    total_nll = float(np.sum(nll))

    top1_preds = np.argmax(flat_logits, axis=1)
    top1_correct = int(np.sum(top1_preds == flat_targets))

    k = min(5, vocab_size)
    if k == vocab_size:
        top5_correct = n_valid
    else:
        top_k_idx = np.argpartition(flat_logits, -k, axis=1)[:, -k:]
        top5_correct = int(np.sum(np.any(top_k_idx == flat_targets[:, None], axis=1)))

    return total_nll, n_valid, top1_correct, top5_correct


def cross_entropy_from_logits(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int | None = None,
) -> float:
    """Compute exact token-averaged cross-entropy loss in nats."""
    total_nll, n_valid, _, _ = cross_entropy_stats(logits, targets, ignore_index=ignore_index)
    return float(total_nll / n_valid)


def perplexity_from_loss(loss: float) -> float:
    """Convert cross-entropy loss (nats) cleanly to perplexity = exp(loss)."""
    if loss < 0.0:
        raise ValueError(f"Cross-entropy loss cannot be negative, got {loss}")
    if loss > 709.0:
        return float("inf")
    return float(np.exp(float(loss)))


def token_accuracy(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int | None = None,
) -> float:
    """Compute exact top-1 next-token prediction accuracy in [0, 1]."""
    _, n_valid, top1_correct, _ = cross_entropy_stats(logits, targets, ignore_index=ignore_index)
    return float(top1_correct / n_valid)


def top_k_accuracy(
    logits: np.ndarray,
    targets: np.ndarray,
    k: int = 5,
    ignore_index: int | None = None,
) -> float:
    """Compute exact top-k next-token accuracy in [0, 1]."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    flat_logits, flat_targets = _validate_logits_targets(logits, targets)
    if ignore_index is not None:
        mask = flat_targets != ignore_index
        flat_logits = flat_logits[mask]
        flat_targets = flat_targets[mask]
    n_valid = int(flat_targets.shape[0])
    if n_valid == 0:
        raise ValueError("No valid targets available for evaluation")
    k_eff = min(k, flat_logits.shape[1])
    if k_eff == flat_logits.shape[1]:
        return 1.0
    top_idx = np.argpartition(flat_logits, -k_eff, axis=1)[:, -k_eff:]
    hits = int(np.sum(np.any(top_idx == flat_targets[:, None], axis=1)))
    return float(hits / n_valid)
