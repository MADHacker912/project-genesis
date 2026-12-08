"""Shared MicroMLP training runner emitting real step-by-step telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from genesis.autograd.tensor import (
    Tensor,
    binary_cross_entropy_with_logits,
    cross_entropy,
)
from genesis.engine.optimizers import SGD, AdamW
from genesis.models.micro_mlp import MicroMLP
from genesis.models.toy_tasks import ToyTaskDataset, build_toy_task
from genesis.telemetry.emitter import (
    TelemetryBroker,
    TelemetryEmitter,
    resolve_git_sha,
    validate_run_id,
)
from genesis.telemetry.schemas import build_microscope_event, build_run_manifest


@dataclass(frozen=True)
class MicroTrainConfig:
    task: str = "xor"
    steps: int = 120
    lr: float = 0.08
    optimizer: str = "adamw"
    hidden_activation: str = "tanh"
    seed: int = 42
    run_id: str | None = None
    step_delay_ms: int = 0


@dataclass(frozen=True)
class MicroTrainSummary:
    run_id: str
    task: str
    steps_completed: int
    final_loss: float
    final_accuracy: float
    elapsed_ms: float
    events_path: Path


def _compute_accuracy(logits_data: np.ndarray, task: ToyTaskDataset) -> float:
    if task.task_type == "binary":
        preds = (logits_data >= 0.0).astype(np.float32)
        return float(np.mean(preds == task.targets))
    pred_ids = np.argmax(logits_data, axis=-1)
    return float(np.mean(pred_ids == task.targets))


def _compute_loss(logits: Tensor, task: ToyTaskDataset) -> Tensor:
    if task.task_type == "binary":
        return binary_cross_entropy_with_logits(logits, task.targets)
    return cross_entropy(logits, task.targets)


def run_micro_training(
    config: MicroTrainConfig,
    repo_root: Path,
    runs_dir: Path | None = None,
    broker: TelemetryBroker | None = None,
) -> MicroTrainSummary:
    """Train a random-init MicroMLP end-to-end while logging real tensor telemetry."""
    task = build_toy_task(config.task)
    run_id = (
        validate_run_id(config.run_id)
        if config.run_id
        else f"{task.name}-seed{config.seed}-{int(time.time())}"
    )
    target_runs_dir = runs_dir if runs_dir is not None else (repo_root / "experiments" / "runs")
    git_sha = resolve_git_sha(repo_root)

    model = MicroMLP(
        layer_sizes=task.default_layers,
        hidden_activation=config.hidden_activation,
        output_activation="linear",
        seed=config.seed,
    )
    opt_name = config.optimizer.strip().lower()
    if opt_name == "adamw":
        optimizer: AdamW | SGD = AdamW(model.parameters(), lr=config.lr, weight_decay=0.0)
    elif opt_name == "sgd":
        optimizer = SGD(model.parameters(), lr=config.lr, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer {config.optimizer!r}; expected 'adamw' or 'sgd'")

    manifest = build_run_manifest(
        run_id=run_id,
        git_sha=git_sha,
        task=task,
        model=model,
        optimizer_name=opt_name,
        lr=config.lr,
        seed=config.seed,
        steps=config.steps,
    )
    emitter = TelemetryEmitter(run_id=run_id, runs_dir=target_runs_dir, manifest=manifest, broker=broker)

    x_tensor = Tensor(task.inputs, requires_grad=False, label="inputs")
    t_start = time.perf_counter()
    last_loss = 0.0
    last_acc = 0.0

    try:
        # Step 0 captures the untrained random initialization and its initial gradients.
        model.zero_grad()
        logits0 = model.forward(x_tensor)
        loss0 = _compute_loss(logits0, task)
        loss0.backward()
        last_loss = loss0.item()
        last_acc = _compute_accuracy(logits0.data, task)
        zero_deltas = [np.zeros_like(layer.weight.data) for layer in model.layers]
        emitter.emit(
            build_microscope_event(
                run_id=run_id,
                git_sha=git_sha,
                step=0,
                loss_val=last_loss,
                accuracy_val=last_acc,
                logits_data=logits0.data,
                task=task,
                model=model,
                weight_deltas=zero_deltas,
                source="train",
            )
        )

        for step in range(1, config.steps + 1):
            optimizer.zero_grad()
            logits = model.forward(x_tensor)
            loss = _compute_loss(logits, task)
            loss.backward()

            prev_weights = model.snapshot_weights()
            optimizer.step()
            deltas = [
                layer.weight.data - prev_w
                for layer, prev_w in zip(model.layers, prev_weights)
            ]

            last_loss = loss.item()
            last_acc = _compute_accuracy(logits.data, task)
            emitter.emit(
                build_microscope_event(
                    run_id=run_id,
                    git_sha=git_sha,
                    step=step,
                    loss_val=last_loss,
                    accuracy_val=last_acc,
                    logits_data=logits.data,
                    task=task,
                    model=model,
                    weight_deltas=deltas,
                    source="train",
                )
            )
            if config.step_delay_ms > 0:
                time.sleep(config.step_delay_ms / 1000.0)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        emitter.update_manifest(
            {
                "status": "completed",
                "steps_completed": config.steps,
                "final_loss": round(last_loss, 6),
                "final_accuracy": round(last_acc, 6),
                "elapsed_ms": elapsed_ms,
            }
        )
    finally:
        emitter.close()

    return MicroTrainSummary(
        run_id=run_id,
        task=task.name,
        steps_completed=config.steps,
        final_loss=last_loss,
        final_accuracy=last_acc,
        elapsed_ms=elapsed_ms,
        events_path=emitter.events_path,
    )
