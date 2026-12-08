"""Pure-NumPy Transformer pretraining runner on tiny deterministic corpora."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from genesis.autograd.tensor import cross_entropy
from genesis.engine.optimizers import AdamW, clip_grad_norm
from genesis.engine.schedules import cosine_lr
from genesis.models.transformer import DecoderOnlyTransformer, TransformerConfig
from genesis.telemetry.emitter import (
    TelemetryBroker,
    TelemetryEmitter,
    resolve_git_sha,
    validate_run_id,
)
from genesis.telemetry.schemas import (
    build_architecture_event,
    build_architecture_manifest,
)
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


@dataclass(frozen=True)
class TinyCorpus:
    name: str
    train_text: str
    val_text: str
    probe_prompt: str


def build_tiny_language_corpus(name: str) -> TinyCorpus:
    """Return a clean deterministic train/val corpus for Phase 2 CPU learning."""
    key = name.strip().lower()
    if key == "nursery":
        base_train = (
            "<|bos|>the cat sat on the warm mat. the cat saw a small bird.<|eos|>\n"
            "<|bos|>the dog ran to the big oak tree. the dog barked at the moon.<|eos|>\n"
            "<|bos|>a bright star shone in the dark sky. the wind blew softly.<|eos|>\n"
            "<|bos|>the little fox jumped over the log. the river flowed fast.<|eos|>\n"
            "<|bos|>dawn came early and the birds sang a sweet morning song.<|eos|>\n"
        )
        base_val = (
            "<|bos|>the cat sat on the warm mat. the bird sang a soft song.<|eos|>\n"
            "<|bos|>the dog ran to the oak tree under the bright star.<|eos|>\n"
        )
        return TinyCorpus(
            name="nursery",
            train_text=base_train * 14,
            val_text=base_val * 4,
            probe_prompt="<|bos|>the cat sat",
        )
    if key == "patterns":
        base_train = (
            "<|bos|>step one: read input. step two: think clearly. step three: check work.<|eos|>\n"
            "<|bos|>alpha leads to beta. beta leads to gamma. gamma closes the loop.<|eos|>\n"
            "<|bos|>sun rises in east. sun sets in west. night follows day.<|eos|>\n"
            "<|bos|>one plus one is two. two plus two is four. four plus four is eight.<|eos|>\n"
        )
        base_val = (
            "<|bos|>alpha leads to beta. beta leads to gamma. night follows day.<|eos|>\n"
            "<|bos|>one plus one is two. step one: read input.<|eos|>\n"
        )
        return TinyCorpus(
            name="patterns",
            train_text=base_train * 16,
            val_text=base_val * 4,
            probe_prompt="<|bos|>alpha leads",
        )
    raise ValueError(f"Unknown tiny corpus {name!r}; expected 'nursery' or 'patterns'")


@dataclass(frozen=True)
class TransformerTrainConfig:
    corpus: str = "nursery"
    vocab_size: int = 320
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
    grad_clip: float = 1.0
    eval_interval: int = 20
    telemetry_interval: int = 1
    seed: int = 42
    run_id: str | None = None
    step_delay_ms: int = 0


@dataclass(frozen=True)
class TransformerTrainSummary:
    run_id: str
    corpus: str
    vocab_size: int
    parameter_count: int
    steps_completed: int
    initial_loss: float
    final_loss: float
    initial_val_loss: float
    final_val_loss: float
    final_perplexity: float
    avg_tokens_per_sec: float
    sample_generation: str
    checkpoint_dir: Path
    tokenizer_path: Path
    events_path: Path


def _sample_batch(
    token_stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    max_start = len(token_stream) - (seq_len + 1)
    if max_start <= 0:
        raise ValueError(
            f"Token stream length ({len(token_stream)}) too short for seq_len={seq_len}"
        )
    starts = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([token_stream[s : s + seq_len] for s in starts], axis=0)
    y = np.stack([token_stream[s + 1 : s + 1 + seq_len] for s in starts], axis=0)
    return x, y


def _evaluate_loss(
    model: DecoderOnlyTransformer,
    val_stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    eval_batches: int = 2,
) -> float:
    rng = np.random.Generator(np.random.PCG64(999))
    losses: list[float] = []
    for _ in range(eval_batches):
        vx, vy = _sample_batch(val_stream, batch_size, seq_len, rng)
        logits = model.forward(vx)
        bsz, t_len, v_sz = logits.shape
        loss = cross_entropy(logits.reshape(bsz * t_len, v_sz), vy.reshape(-1))
        losses.append(loss.item())
    return float(np.mean(losses))


def run_transformer_training(
    config: TransformerTrainConfig,
    repo_root: Path,
    runs_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    broker: TelemetryBroker | None = None,
) -> TransformerTrainSummary:
    """Train a Byte-Level BPE + DecoderOnlyTransformer from random initialization."""
    corpus = build_tiny_language_corpus(config.corpus)
    run_id = (
        validate_run_id(config.run_id)
        if config.run_id
        else f"tf-{corpus.name}-seed{config.seed}-{int(time.time())}"
    )
    target_runs_dir = runs_dir if runs_dir is not None else (repo_root / "experiments" / "runs")
    target_ckpt_root = checkpoints_dir if checkpoints_dir is not None else (repo_root / "checkpoints")
    ckpt_dir = target_ckpt_root / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(repo_root)

    # 1. Train deterministic BPE tokenizer strictly on training split.
    tokenizer = ByteLevelBPETokenizer.train(corpus.train_text, vocab_size=config.vocab_size)
    tokenizer_path = tokenizer.save(ckpt_dir / "tokenizer.json")

    train_ids = np.array(
        tokenizer.encode(corpus.train_text, allowed_special="all"), dtype=np.int64
    )
    val_ids = np.array(
        tokenizer.encode(corpus.val_text, allowed_special="all"), dtype=np.int64
    )
    prompt_ids = tokenizer.encode(corpus.probe_prompt, allowed_special="all")

    # 2. Initialize DecoderOnlyTransformer from random weights.
    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=config.seq_len,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        tie_embeddings=True,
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

    manifest = build_architecture_manifest(
        run_id=run_id,
        git_sha=git_sha,
        corpus=corpus.name,
        model=model,
        lr=config.lr,
        seed=config.seed,
        steps=config.steps,
        batch_size=config.batch_size,
        seq_len=config.seq_len,
    )
    emitter = TelemetryEmitter(
        run_id=run_id,
        runs_dir=target_runs_dir,
        manifest=manifest,
        broker=broker,
    )

    batch_rng = np.random.Generator(np.random.PCG64(config.seed))
    probe_x, _ = _sample_batch(val_ids, 1, min(config.seq_len, max(8, len(val_ids) - 2)), np.random.Generator(np.random.PCG64(1)))

    t_start = time.perf_counter()
    tokens_per_step = config.batch_size * config.seq_len
    total_tokens = 0

    try:
        # Step 0: untrained baseline forward + backward + val eval + initial generation.
        x0, y0 = _sample_batch(train_ids, config.batch_size, config.seq_len, batch_rng)
        model.zero_grad()
        logits0 = model.forward(x0)
        bsz0, t0, v0 = logits0.shape
        loss0 = cross_entropy(logits0.reshape(bsz0 * t0, v0), y0.reshape(-1))
        loss0.backward()
        gnorm0 = clip_grad_norm(model.parameters(), config.grad_clip)
        initial_loss = loss0.item()
        initial_val_loss = _evaluate_loss(model, val_ids, config.batch_size, config.seq_len)

        # Probe forward pass ensures attention maps correspond to readable validation tokens.
        _ = model.forward(probe_x)
        init_gen = tokenizer.decode(
            model.generate(prompt_ids, max_new_tokens=20, temperature=0.0, eos_token_id=tokenizer.eos_token_id)
        )
        emitter.emit(
            build_architecture_event(
                run_id=run_id,
                git_sha=git_sha,
                step=0,
                corpus=corpus.name,
                loss_val=initial_loss,
                val_loss_val=initial_val_loss,
                lr_val=0.0,
                grad_norm=gnorm0,
                tokens_per_sec=0.0,
                model=model,
                tokenizer=tokenizer,
                probe_input_ids=probe_x,
                probe_generated_text=init_gen,
                checkpoint_saved=False,
            )
        )

        last_loss = initial_loss
        last_val_loss = initial_val_loss
        last_gen = init_gen
        ckpt_step_dir = ckpt_dir / "latest"

        for step in range(1, config.steps + 1):
            step_t0 = time.perf_counter()
            lr_now = cosine_lr(
                step - 1,
                total_steps=config.steps,
                max_lr=config.lr,
                min_lr=config.min_lr,
                warmup_steps=config.warmup_steps,
            )
            optimizer.lr = lr_now

            xb, yb = _sample_batch(train_ids, config.batch_size, config.seq_len, batch_rng)
            optimizer.zero_grad()
            logits = model.forward(xb)
            bsz, t_len, v_sz = logits.shape
            loss = cross_entropy(logits.reshape(bsz * t_len, v_sz), yb.reshape(-1))
            loss.backward()
            grad_norm = clip_grad_norm(model.parameters(), config.grad_clip)
            optimizer.step()

            step_elapsed = max(time.perf_counter() - step_t0, 1e-9)
            step_tps = float(tokens_per_step) / step_elapsed
            total_tokens += tokens_per_step
            last_loss = loss.item()

            is_eval_step = (step % config.eval_interval == 0) or (step == config.steps)
            val_loss_step: float | None = None
            gen_step: str | None = None
            saved_ckpt = False

            if is_eval_step:
                val_loss_step = _evaluate_loss(model, val_ids, config.batch_size, config.seq_len)
                last_val_loss = val_loss_step
                gen_ids = model.generate(
                    prompt_ids,
                    max_new_tokens=20,
                    temperature=0.0,
                    eos_token_id=tokenizer.eos_token_id,
                )
                gen_step = tokenizer.decode(gen_ids)
                last_gen = gen_step
                model.save_checkpoint(
                    ckpt_step_dir,
                    metadata={
                        "run_id": run_id,
                        "step": step,
                        "loss": round(last_loss, 6),
                        "val_loss": round(last_val_loss, 6),
                        "seed": config.seed,
                    },
                )
                saved_ckpt = True

            if (step % config.telemetry_interval == 0) or is_eval_step:
                # Forward probe sequence so attention maps always match probe_tokens.
                _ = model.forward(probe_x)
                emitter.emit(
                    build_architecture_event(
                        run_id=run_id,
                        git_sha=git_sha,
                        step=step,
                        corpus=corpus.name,
                        loss_val=last_loss,
                        val_loss_val=val_loss_step,
                        lr_val=lr_now,
                        grad_norm=grad_norm,
                        tokens_per_sec=step_tps,
                        model=model,
                        tokenizer=tokenizer,
                        probe_input_ids=probe_x,
                        probe_generated_text=gen_step,
                        checkpoint_saved=saved_ckpt,
                    )
                )

            if config.step_delay_ms > 0:
                time.sleep(config.step_delay_ms / 1000.0)

        total_elapsed = max(time.perf_counter() - t_start, 1e-9)
        avg_tps = float(total_tokens) / total_elapsed
        final_ppl = float(np.exp(min(last_loss, 20.0)))
        emitter.update_manifest(
            {
                "status": "completed",
                "steps_completed": config.steps,
                "final_loss": round(last_loss, 6),
                "final_val_loss": round(last_val_loss, 6),
                "final_perplexity": round(final_ppl, 4),
                "avg_tokens_per_sec": round(avg_tps, 1),
                "checkpoint_dir": str(ckpt_step_dir),
                "elapsed_ms": round(total_elapsed * 1000.0, 2),
            }
        )
    finally:
        emitter.close()

    return TransformerTrainSummary(
        run_id=run_id,
        corpus=corpus.name,
        vocab_size=tokenizer.vocab_size,
        parameter_count=model.parameter_count(),
        steps_completed=config.steps,
        initial_loss=initial_loss,
        final_loss=last_loss,
        initial_val_loss=initial_val_loss,
        final_val_loss=last_val_loss,
        final_perplexity=float(np.exp(min(last_loss, 20.0))),
        avg_tokens_per_sec=round(avg_tps, 1),
        sample_generation=last_gen,
        checkpoint_dir=ckpt_step_dir,
        tokenizer_path=tokenizer_path,
        events_path=emitter.events_path,
    )
