"""Autoregressive decoding engine (greedy, temperature, top-k, EOS, token probabilities)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.autograd.tensor import no_grad
from genesis.models.transformer import DecoderOnlyTransformer
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling and stopping settings for autoregressive decoding."""

    max_new_tokens: int = 40
    temperature: float = 0.0
    top_k: int = 0
    stop_on_eos: bool = True
    seed: int = 42
    top_candidates: int = 5

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.top_candidates < 1:
            raise ValueError(f"top_candidates must be >= 1, got {self.top_candidates}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GeneratedTokenStep:
    """Real probability distribution snapshot for one decoded token."""

    step_index: int
    token_id: int
    token_text: str
    probability: float
    raw_probability: float
    entropy: float
    top_candidates: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "token_id": self.token_id,
            "token_text": self.token_text,
            "probability": self.probability,
            "raw_probability": self.raw_probability,
            "entropy": self.entropy,
            "top_candidates": list(self.top_candidates),
        }


@dataclass(frozen=True)
class GenerationResult:
    """Complete output and provenance metadata from TextGenerator.generate."""

    prompt: str
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    full_ids: tuple[int, ...]
    generated_text: str
    full_text: str
    stop_reason: str
    config: dict[str, Any]
    checkpoint_dir: str | None
    model_parameter_count: int
    elapsed_ms: float
    tokens_per_sec: float
    token_steps: tuple[GeneratedTokenStep, ...]

    def to_dict(self, include_steps: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": self.prompt,
            "prompt_ids": list(self.prompt_ids),
            "generated_ids": list(self.generated_ids),
            "full_ids": list(self.full_ids),
            "generated_text": self.generated_text,
            "full_text": self.full_text,
            "tokens_generated": len(self.generated_ids),
            "stop_reason": self.stop_reason,
            "config": self.config,
            "checkpoint_dir": self.checkpoint_dir,
            "model_parameter_count": self.model_parameter_count,
            "elapsed_ms": self.elapsed_ms,
            "tokens_per_sec": self.tokens_per_sec,
        }
        if include_steps:
            payload["token_steps"] = [s.to_dict() for s in self.token_steps]
        return payload


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s)


def sample_next_token(
    logits: np.ndarray,
    temperature: float,
    top_k: int,
    rng: np.random.Generator,
    top_candidates: int = 5,
) -> tuple[int, float, float, float, list[tuple[int, float, float]]]:
    """Select next token ID and compute probabilities cleanly in float64.

    Returns ``(next_id, sampling_prob, raw_prob, raw_entropy, top_candidates_list)``
    where each candidate entry is ``(token_id, post_filter_prob, logit)``.
    """
    logits_f64 = np.asarray(logits, dtype=np.float64).reshape(-1)
    if logits_f64.size == 0:
        raise ValueError("logits must be non-empty")

    raw_probs = _stable_softmax(logits_f64)
    raw_entropy = float(-np.sum(raw_probs * np.log(np.maximum(raw_probs, 1e-12))))

    if temperature <= 0.0:
        next_id = int(np.argmax(logits_f64))
        sampling_probs = np.zeros_like(raw_probs)
        sampling_probs[next_id] = 1.0
        display_probs = raw_probs
    else:
        scaled = logits_f64 / float(temperature)
        if 0 < top_k < scaled.size:
            keep_idx = np.argpartition(scaled, -top_k)[-top_k:]
            filtered = np.full_like(scaled, -np.inf)
            filtered[keep_idx] = scaled[keep_idx]
            scaled = filtered
        sampling_probs = _stable_softmax(scaled)
        next_id = int(rng.choice(scaled.size, p=sampling_probs))
        display_probs = sampling_probs

    cand_k = min(top_candidates, logits_f64.size)
    top_order = np.argsort(display_probs)[::-1][:cand_k]
    candidates = [
        (int(tid), round(float(display_probs[int(tid)]), 6), round(float(logits_f64[int(tid)]), 4))
        for tid in top_order
    ]
    return (
        next_id,
        round(float(display_probs[next_id]), 6),
        round(float(raw_probs[next_id]), 6),
        round(raw_entropy, 6),
        candidates,
    )


def resolve_tokenizer_path(checkpoint_dir: Path, tokenizer_path: str | Path | None = None) -> Path:
    """Locate tokenizer JSON beside checkpoint_dir or in its parent run directory."""
    if tokenizer_path is not None:
        return Path(tokenizer_path)
    inside = checkpoint_dir / "tokenizer.json"
    if inside.exists():
        return inside
    parent_tok = checkpoint_dir.parent / "tokenizer.json"
    if parent_tok.exists():
        return parent_tok
    raise FileNotFoundError(
        f"tokenizer.json not found in {checkpoint_dir} or {checkpoint_dir.parent}; pass --tokenizer explicitly"
    )


class TextGenerator:
    """High-level autoregressive inference wrapper around DecoderOnlyTransformer."""

    def __init__(
        self,
        model: DecoderOnlyTransformer,
        tokenizer: ByteLevelBPETokenizer,
        checkpoint_dir: str | Path | None = None,
        checkpoint_meta: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_dir = str(checkpoint_dir) if checkpoint_dir is not None else None
        self.checkpoint_meta = dict(checkpoint_meta) if checkpoint_meta else {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        tokenizer_path: str | Path | None = None,
    ) -> TextGenerator:
        """Load saved model weights and paired BPE tokenizer safely without pickle."""
        ckpt_path = Path(checkpoint_dir)
        tok_path = resolve_tokenizer_path(ckpt_path, tokenizer_path=tokenizer_path)
        tokenizer = ByteLevelBPETokenizer.load(tok_path)
        model, meta = DecoderOnlyTransformer.load_checkpoint(ckpt_path)
        return cls(
            model=model,
            tokenizer=tokenizer,
            checkpoint_dir=ckpt_path,
            checkpoint_meta=meta,
        )

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        stop_on_eos: bool | None = None,
        seed: int | None = None,
    ) -> GenerationResult:
        """Generate text autoregressively strictly from local model weights."""
        base = config if config is not None else GenerationConfig()
        eff_cfg = GenerationConfig(
            max_new_tokens=base.max_new_tokens if max_new_tokens is None else max_new_tokens,
            temperature=base.temperature if temperature is None else temperature,
            top_k=base.top_k if top_k is None else top_k,
            stop_on_eos=base.stop_on_eos if stop_on_eos is None else stop_on_eos,
            seed=base.seed if seed is None else seed,
            top_candidates=base.top_candidates,
        )

        prompt_ids = self.tokenizer.encode(prompt, allowed_special="all")
        if not prompt_ids:
            if self.tokenizer.bos_token_id is not None:
                prompt_ids = [self.tokenizer.bos_token_id]
            else:
                raise ValueError("Prompt encoded to zero tokens and tokenizer has no BOS token")

        rng = np.random.Generator(np.random.PCG64(eff_cfg.seed))
        eos_id = self.tokenizer.eos_token_id if eff_cfg.stop_on_eos else None
        tokens = list(prompt_ids)
        gen_ids: list[int] = []
        step_records: list[GeneratedTokenStep] = []
        stop_reason = "zero_tokens" if eff_cfg.max_new_tokens == 0 else "max_length"

        prev_training = self.model.training
        self.model.eval()
        t0 = time.perf_counter()
        try:
            with no_grad():
                for step_idx in range(eff_cfg.max_new_tokens):
                    ctx = tokens[-self.model.config.max_seq_len :]
                    logits = self.model.forward(np.array([ctx], dtype=np.int64)).data[0, -1, :]
                    next_id, prob, raw_prob, ent, cands = sample_next_token(
                        logits,
                        temperature=eff_cfg.temperature,
                        top_k=eff_cfg.top_k,
                        rng=rng,
                        top_candidates=eff_cfg.top_candidates,
                    )
                    tokens.append(next_id)
                    gen_ids.append(next_id)

                    cand_dicts = tuple(
                        {
                            "token_id": cid,
                            "token": self.tokenizer.token_to_display(cid),
                            "prob": cprob,
                            "logit": clogit,
                        }
                        for cid, cprob, clogit in cands
                    )
                    step_records.append(
                        GeneratedTokenStep(
                            step_index=step_idx,
                            token_id=next_id,
                            token_text=self.tokenizer.token_to_display(next_id),
                            probability=prob,
                            raw_probability=raw_prob,
                            entropy=ent,
                            top_candidates=cand_dicts,
                        )
                    )
                    if eos_id is not None and next_id == eos_id:
                        stop_reason = "eos"
                        break
        finally:
            self.model.train(prev_training)

        elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-6)
        tps = float(len(gen_ids)) / (elapsed_ms / 1000.0) if gen_ids else 0.0

        return GenerationResult(
            prompt=prompt,
            prompt_ids=tuple(prompt_ids),
            generated_ids=tuple(gen_ids),
            full_ids=tuple(tokens),
            generated_text=self.tokenizer.decode(gen_ids, skip_special_tokens=False),
            full_text=self.tokenizer.decode(tokens, skip_special_tokens=False),
            stop_reason=stop_reason,
            config=eff_cfg.to_dict(),
            checkpoint_dir=self.checkpoint_dir,
            model_parameter_count=self.model.parameter_count(),
            elapsed_ms=round(elapsed_ms, 2),
            tokens_per_sec=round(tps, 1),
            token_steps=tuple(step_records),
        )
