"""Structured telemetry schemas matching docs/NEURAL_VISUALIZATION_SPEC.md."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from genesis.models.micro_mlp import MicroMLP
from genesis.models.toy_tasks import ToyTaskDataset
from genesis.models.transformer import DecoderOnlyTransformer
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def _round_list(arr: np.ndarray, decimals: int = 6) -> list[Any]:
    return np.round(arr.astype(np.float64), decimals).tolist()


def _compute_predictions(logits: np.ndarray, task_type: str) -> np.ndarray:
    if task_type == "binary":
        pos = logits >= 0
        out = np.empty_like(logits, dtype=np.float64)
        out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
        exp_x = np.exp(logits[~pos])
        out[~pos] = exp_x / (1.0 + exp_x)
        return out
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def build_run_manifest(
    run_id: str,
    git_sha: str,
    task: ToyTaskDataset,
    model: MicroMLP,
    optimizer_name: str,
    lr: float,
    seed: int,
    steps: int,
) -> dict[str, Any]:
    """Build immutable metadata header for a reproducible experiment run."""
    return {
        "schema_version": "1.0",
        "mode": "microscope",
        "run_id": run_id,
        "git_sha": git_sha,
        "created_at_unix": round(time.time(), 3),
        "task": task.name,
        "task_type": task.task_type,
        "layer_sizes": model.layer_sizes,
        "hidden_activation": model.hidden_activation,
        "output_activation": model.output_activation,
        "parameter_count": model.parameter_count(),
        "optimizer": optimizer_name,
        "learning_rate": lr,
        "seed": seed,
        "planned_steps": steps,
    }


def build_microscope_event(
    run_id: str,
    git_sha: str,
    step: int,
    loss_val: float,
    accuracy_val: float,
    logits_data: np.ndarray,
    task: ToyTaskDataset,
    model: MicroMLP,
    weight_deltas: list[np.ndarray],
    source: str = "train",
) -> dict[str, Any]:
    """Extract real weights, deltas, activations, and backprop gradients."""
    layers_payload: list[dict[str, Any]] = []
    grad_sq_sum = 0.0

    for layer, delta in zip(model.layers, weight_deltas):
        assert layer.last_pre_activation is not None
        assert layer.last_output is not None

        w_grad = (
            layer.weight.grad
            if layer.weight.grad is not None
            else np.zeros_like(layer.weight.data)
        )
        b_grad = (
            layer.bias.grad
            if layer.bias.grad is not None
            else np.zeros_like(layer.bias.data)
        )
        a_grad = (
            layer.last_output.grad
            if layer.last_output.grad is not None
            else np.zeros_like(layer.last_output.data)
        )
        grad_sq_sum += float(np.sum(w_grad * w_grad) + np.sum(b_grad * b_grad))

        layers_payload.append(
            {
                "layer_id": layer.layer_id,
                "activation_fn": layer.activation,
                "in_features": layer.in_features,
                "out_features": layer.out_features,
                "pre_activations": _round_list(layer.last_pre_activation.data),
                "activations": _round_list(layer.last_output.data),
                "grad_activations": _round_list(a_grad),
                "weights": _round_list(layer.weight.data),
                "weight_deltas": _round_list(delta),
                "grad_weights": _round_list(w_grad),
                "biases": _round_list(layer.bias.data),
                "grad_biases": _round_list(b_grad),
            }
        )

    preds = _compute_predictions(logits_data, task.task_type)
    targets_list = (
        task.targets.reshape(-1, 1).tolist()
        if task.task_type == "binary"
        else task.targets.tolist()
    )

    return {
        "schema_version": "1.0",
        "mode": "microscope",
        "run_id": run_id,
        "git_sha": git_sha,
        "step": step,
        "timestamp_ns": time.monotonic_ns(),
        "source": source,
        "task": task.name,
        "task_type": task.task_type,
        "loss": round(float(loss_val), 6),
        "accuracy": round(float(accuracy_val), 6),
        "grad_norm": round(float(np.sqrt(grad_sq_sum)), 6),
        "input_labels": task.input_labels,
        "output_labels": task.output_labels,
        "sample_labels": task.sample_labels,
        "inputs": _round_list(task.inputs),
        "targets": targets_list,
        "predictions": _round_list(preds),
        "layers": layers_payload,
    }


def _tensor_l2(arr: np.ndarray | None) -> float:
    if arr is None:
        return 0.0
    return round(float(np.sqrt(np.sum(arr.astype(np.float64) ** 2))), 6)


def _act_stats(arr: np.ndarray | None) -> dict[str, float]:
    if arr is None:
        return {"mean": 0.0, "std": 0.0, "l2": 0.0}
    f64 = arr.astype(np.float64)
    return {
        "mean": round(float(np.mean(f64)), 6),
        "std": round(float(np.std(f64)), 6),
        "l2": round(float(np.sqrt(np.sum(f64 * f64))), 6),
    }


def _weight_histogram(arrays: list[np.ndarray], num_bins: int = 16) -> dict[str, Any]:
    flat = np.concatenate([a.reshape(-1).astype(np.float64) for a in arrays])
    counts, edges = np.histogram(flat, bins=num_bins)
    return {
        "bins": [round(float(x), 5) for x in edges.tolist()],
        "counts": [int(c) for c in counts.tolist()],
    }


def build_architecture_manifest(
    run_id: str,
    git_sha: str,
    corpus: str,
    model: DecoderOnlyTransformer,
    lr: float,
    seed: int,
    steps: int,
    batch_size: int,
    seq_len: int,
) -> dict[str, Any]:
    """Build immutable metadata header for an Architecture Mode Transformer run."""
    return {
        "schema_version": "1.0",
        "mode": "architecture",
        "run_id": run_id,
        "git_sha": git_sha,
        "created_at_unix": round(time.time(), 3),
        "corpus": corpus,
        "model_config": model.config.to_dict(),
        "parameter_count": model.parameter_count(),
        "optimizer": "adamw",
        "learning_rate": lr,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "seed": seed,
        "planned_steps": steps,
    }


def build_architecture_event(
    run_id: str,
    git_sha: str,
    step: int,
    corpus: str,
    loss_val: float,
    val_loss_val: float | None,
    lr_val: float,
    grad_norm: float,
    tokens_per_sec: float,
    model: DecoderOnlyTransformer,
    tokenizer: ByteLevelBPETokenizer,
    probe_input_ids: np.ndarray,
    probe_generated_text: str | None = None,
    checkpoint_saved: bool = False,
    max_attn_tokens: int = 24,
    source: str = "train",
) -> dict[str, Any]:
    """Extract real Transformer block, attention head, activation, and weight telemetry."""
    probe_row = probe_input_ids[0].tolist()[:max_attn_tokens]
    probe_tokens = [tokenizer.token_to_display(int(tid)) for tid in probe_row]
    attn_len = len(probe_tokens)

    blocks_payload: list[dict[str, Any]] = []
    for block in model.blocks:
        attn_params = block.attn.parameters()
        ffn_params = block.ffn.parameters()
        attn_w_l2 = round(
            float(np.sqrt(sum(float(np.sum(p.data.astype(np.float64) ** 2)) for p in attn_params))),
            6,
        )
        attn_g_l2 = round(
            float(
                np.sqrt(
                    sum(
                        float(np.sum((p.grad if p.grad is not None else 0.0) ** 2))
                        for p in attn_params
                    )
                )
            ),
            6,
        )
        ffn_w_l2 = round(
            float(np.sqrt(sum(float(np.sum(p.data.astype(np.float64) ** 2)) for p in ffn_params))),
            6,
        )
        ffn_g_l2 = round(
            float(
                np.sqrt(
                    sum(
                        float(np.sum((p.grad if p.grad is not None else 0.0) ** 2))
                        for p in ffn_params
                    )
                )
            ),
            6,
        )

        gate_acts = block.ffn.last_gate_acts
        dead_ratio = (
            round(float(np.mean(np.abs(gate_acts) < 1e-3)), 6)
            if gate_acts is not None
            else 0.0
        )

        attn_probs = block.attn.last_attn_probs
        if attn_probs is not None:
            sliced = attn_probs[0, :, :attn_len, :attn_len]
            attn_heads = np.round(sliced.astype(np.float64), 4).tolist()
        else:
            attn_heads = []

        block_weights = [p.data for p in attn_params + ffn_params]
        blocks_payload.append(
            {
                "block_idx": block.layer_idx,
                "norm1_weight_mean": round(float(np.mean(block.norm1.weight.data)), 6),
                "norm2_weight_mean": round(float(np.mean(block.norm2.weight.data)), 6),
                "attn_weight_l2": attn_w_l2,
                "attn_grad_l2": attn_g_l2,
                "attn_act_stats": _act_stats(
                    block.attn.last_output.data if block.attn.last_output is not None else None
                ),
                "ffn_weight_l2": ffn_w_l2,
                "ffn_grad_l2": ffn_g_l2,
                "ffn_act_stats": _act_stats(
                    block.ffn.last_output.data if block.ffn.last_output is not None else None
                ),
                "ffn_dead_ratio": dead_ratio,
                "block_out_stats": _act_stats(
                    block.last_output.data if block.last_output is not None else None
                ),
                "weight_hist": _weight_histogram(block_weights, num_bins=16),
                "attention_heads": attn_heads,
            }
        )

    lm_weight = model.lm_head if model.lm_head is not None else model.tok_emb
    perplexity = round(float(np.exp(min(float(loss_val), 20.0))), 4)
    val_ppl = (
        round(float(np.exp(min(float(val_loss_val), 20.0))), 4)
        if val_loss_val is not None
        else None
    )

    return {
        "schema_version": "1.0",
        "mode": "architecture",
        "run_id": run_id,
        "git_sha": git_sha,
        "step": step,
        "timestamp_ns": time.monotonic_ns(),
        "source": source,
        "corpus": corpus,
        "vocab_size": model.config.vocab_size,
        "parameter_count": model.parameter_count(),
        "n_layers": model.config.n_layers,
        "n_heads": model.config.n_heads,
        "d_model": model.config.d_model,
        "loss": round(float(loss_val), 6),
        "val_loss": round(float(val_loss_val), 6) if val_loss_val is not None else None,
        "perplexity": perplexity,
        "val_perplexity": val_ppl,
        "learning_rate": round(float(lr_val), 8),
        "grad_norm": round(float(grad_norm), 6),
        "tokens_per_sec": round(float(tokens_per_sec), 1),
        "probe_tokens": probe_tokens,
        "attn_seq_len": attn_len,
        "probe_generated": probe_generated_text,
        "checkpoint_saved": checkpoint_saved,
        "embedding": {
            "weight_l2": _tensor_l2(model.tok_emb.data),
            "grad_l2": _tensor_l2(model.tok_emb.grad),
            "act_stats": _act_stats(
                model.last_emb_output.data if model.last_emb_output is not None else None
            ),
        },
        "final_norm": {
            "weight_mean": round(float(np.mean(model.final_norm.weight.data)), 6),
            "act_stats": _act_stats(
                model.last_final_norm_output.data
                if model.last_final_norm_output is not None
                else None
            ),
        },
        "lm_head": {
            "weight_l2": _tensor_l2(lm_weight.data),
            "grad_l2": _tensor_l2(lm_weight.grad),
            "tied_embeddings": model.config.tie_embeddings,
        },
        "blocks": blocks_payload,
    }
