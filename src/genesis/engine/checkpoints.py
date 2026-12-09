"""Reliable, atomic Phase 3 checkpoint persistence with full training provenance."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.engine.optimizers import AdamW
from genesis.models.transformer import DecoderOnlyTransformer
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
    with tmp.open("wb") as fp:
        np.savez(fp, **arrays)
    os.replace(tmp, path)


def _weights_sha256(weight_map: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(weight_map.keys()):
        arr = np.ascontiguousarray(weight_map[name])
        h.update(name.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Complete reloaded checkpoint bundle verified for integrity and provenance."""

    checkpoint_dir: Path
    model: DecoderOnlyTransformer
    tokenizer: ByteLevelBPETokenizer
    optimizer: AdamW | None
    step: int
    seed: int
    dataset_id: str
    dataset_hash: str
    training_config: dict[str, Any]
    tokenizer_config: dict[str, Any]
    manifest: dict[str, Any]


def save_full_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model: DecoderOnlyTransformer,
    tokenizer: ByteLevelBPETokenizer,
    step: int,
    seed: int,
    dataset_id: str,
    dataset_hash: str,
    training_config: dict[str, Any],
    optimizer: AdamW | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically persist weights, model/tokenizer/training configs, optimizer state, and provenance."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model configuration and numpy weights
    _atomic_write_text(out_dir / "config.json", json.dumps(model.config.to_dict(), indent=2) + "\n")
    weight_map = {p.label: p.data for p in model.parameters()}
    _atomic_savez(out_dir / "weights.npz", weight_map)
    weights_digest = _weights_sha256(weight_map)

    # 2. Tokenizer artifacts and config metadata
    tok_tmp = out_dir / f".tokenizer.tmp.{os.getpid()}.json"
    tokenizer.save(tok_tmp)
    tok_json_text = tok_tmp.read_text(encoding="utf-8")
    os.replace(tok_tmp, out_dir / "tokenizer.json")
    tok_sha = hashlib.sha256(tok_json_text.encode("utf-8")).hexdigest()
    tok_payload = json.loads(tok_json_text)
    tok_summary = {
        "schema_version": tok_payload.get("schema_version", "1.0"),
        "type": tok_payload.get("type", "byte_level_bpe"),
        "vocab_size": tokenizer.vocab_size,
        "num_merges": len(tokenizer.merges),
        "pretokenize": tokenizer.pretokenize,
        "special_tokens": [
            tok for tok, _ in sorted(tokenizer.special_tokens.items(), key=lambda x: x[1])
        ],
        "tokenizer_sha256": tok_sha,
    }

    # 3. Optimizer state (moments & AdamW timestep safely stored without pickle)
    opt_meta: dict[str, Any] = {"saved": False}
    if optimizer is not None:
        opt_state = optimizer.state_dict()
        moments_arrays: dict[str, np.ndarray] = {}
        for p_label, pair in opt_state["moments"].items():
            moments_arrays[f"{p_label}::m"] = pair["m"]
            moments_arrays[f"{p_label}::v"] = pair["v"]
        _atomic_savez(out_dir / "optimizer_state.npz", moments_arrays)
        opt_meta = {
            "saved": True,
            "optimizer": opt_state["optimizer"],
            "lr": opt_state["lr"],
            "betas": opt_state["betas"],
            "eps": opt_state["eps"],
            "weight_decay": opt_state["weight_decay"],
            "decay_1d": opt_state["decay_1d"],
            "t": opt_state["t"],
        }
        _atomic_write_text(out_dir / "optimizer_meta.json", json.dumps(opt_meta, indent=2) + "\n")

    # 4. Complete provenance manifest & backward-compatible meta.json
    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "step": int(step),
        "seed": int(seed),
        "dataset_id": dataset_id,
        "dataset_hash": dataset_hash,
        "weights_sha256": weights_digest,
        "parameter_count": model.parameter_count(),
        "model_config": model.config.to_dict(),
        "tokenizer_config": tok_summary,
        "training_config": dict(training_config),
        "optimizer_config": opt_meta,
        "saved_at_unix": round(time.time(), 3),
    }
    if extra_metadata:
        manifest["extra"] = dict(extra_metadata)

    _atomic_write_text(out_dir / "checkpoint_manifest.json", json.dumps(manifest, indent=2) + "\n")

    meta_payload = {
        "step": int(step),
        "seed": int(seed),
        "dataset_id": dataset_id,
        "dataset_hash": dataset_hash,
        "weights_sha256": weights_digest,
    }
    if extra_metadata:
        meta_payload.update(extra_metadata)
    _atomic_write_text(out_dir / "meta.json", json.dumps(meta_payload, indent=2) + "\n")
    return out_dir


def load_full_checkpoint(
    checkpoint_dir: str | Path,
    load_optimizer: bool = True,
) -> LoadedCheckpoint:
    """Reload model, tokenizer, optional AdamW state, and verify SHA-256 weight integrity."""
    in_dir = Path(checkpoint_dir)
    manifest_path = in_dir / "checkpoint_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing checkpoint_manifest.json in {in_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    model, _ = DecoderOnlyTransformer.load_checkpoint(in_dir)
    current_digest = _weights_sha256({p.label: p.data for p in model.parameters()})
    expected_digest = manifest.get("weights_sha256")
    if expected_digest and current_digest != expected_digest:
        raise ValueError(
            f"Checkpoint weight integrity mismatch in {in_dir}: expected {expected_digest}, got {current_digest}"
        )

    tok_path = in_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path = in_dir.parent / "tokenizer.json"
    tokenizer = ByteLevelBPETokenizer.load(tok_path)

    optimizer: AdamW | None = None
    opt_npz = in_dir / "optimizer_state.npz"
    opt_meta_path = in_dir / "optimizer_meta.json"
    if load_optimizer and opt_npz.exists() and opt_meta_path.exists():
        opt_meta = json.loads(opt_meta_path.read_text(encoding="utf-8"))
        optimizer = AdamW(
            model.parameters(),
            lr=float(opt_meta["lr"]),
            betas=(float(opt_meta["betas"][0]), float(opt_meta["betas"][1])),
            eps=float(opt_meta["eps"]),
            weight_decay=float(opt_meta["weight_decay"]),
            decay_1d=bool(opt_meta["decay_1d"]),
        )
        moments_dict: dict[str, dict[str, np.ndarray]] = {}
        with np.load(opt_npz, allow_pickle=False) as archive:
            for p in model.parameters():
                m_key = f"{p.label}::m"
                v_key = f"{p.label}::v"
                if m_key not in archive.files or v_key not in archive.files:
                    raise ValueError(f"Missing optimizer moment arrays for {p.label}")
                moments_dict[p.label] = {"m": archive[m_key], "v": archive[v_key]}
        optimizer.load_state_dict({**opt_meta, "moments": moments_dict})

    return LoadedCheckpoint(
        checkpoint_dir=in_dir,
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        step=int(manifest["step"]),
        seed=int(manifest["seed"]),
        dataset_id=str(manifest["dataset_id"]),
        dataset_hash=str(manifest["dataset_hash"]),
        training_config=dict(manifest.get("training_config", {})),
        tokenizer_config=dict(manifest.get("tokenizer_config", {})),
        manifest=manifest,
    )
