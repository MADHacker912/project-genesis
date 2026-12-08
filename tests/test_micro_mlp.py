"""Tests for random initialization determinism, convergence, and optimizers."""

from __future__ import annotations

import numpy as np

from genesis.autograd.tensor import Tensor, binary_cross_entropy_with_logits, cross_entropy
from genesis.engine.optimizers import SGD, AdamW
from genesis.models.micro_mlp import MicroMLP
from genesis.models.toy_tasks import build_toy_task


def test_deterministic_seed_reproducibility() -> None:
    task = build_toy_task("xor")
    x = Tensor(task.inputs, requires_grad=False)

    def run_once(seed: int) -> tuple[list[np.ndarray], list[float]]:
        model = MicroMLP(task.default_layers, hidden_activation="tanh", seed=seed)
        opt = AdamW(model.parameters(), lr=0.05)
        losses: list[float] = []
        for _ in range(15):
            opt.zero_grad()
            loss = binary_cross_entropy_with_logits(model.forward(x), task.targets)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return model.snapshot_weights(), losses

    w1, l1 = run_once(123)
    w2, l2 = run_once(123)
    w3, _ = run_once(999)

    assert l1 == l2
    for a, b in zip(w1, w2):
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(w1[0], w3[0])


def test_xor_convergence_from_random_init() -> None:
    task = build_toy_task("xor")
    model = MicroMLP(task.default_layers, hidden_activation="tanh", seed=42)
    opt = AdamW(model.parameters(), lr=0.08, weight_decay=0.0)
    x = Tensor(task.inputs, requires_grad=False)

    initial_loss = binary_cross_entropy_with_logits(model.forward(x), task.targets).item()
    final_loss = initial_loss
    for _ in range(120):
        opt.zero_grad()
        logits = model.forward(x)
        loss = binary_cross_entropy_with_logits(logits, task.targets)
        loss.backward()
        opt.step()
        final_loss = loss.item()

    preds = (model.forward(x).data >= 0.0).astype(np.float32)
    accuracy = float(np.mean(preds == task.targets))
    assert final_loss < initial_loss * 0.2
    assert final_loss < 0.05
    assert accuracy == 1.0


def test_bigram_convergence_with_sgd() -> None:
    task = build_toy_task("bigram")
    model = MicroMLP(task.default_layers, hidden_activation="tanh", seed=7)
    opt = SGD(model.parameters(), lr=0.2, momentum=0.9)
    x = Tensor(task.inputs, requires_grad=False)

    initial_loss = cross_entropy(model.forward(x), task.targets).item()
    final_loss = initial_loss
    for _ in range(150):
        opt.zero_grad()
        loss = cross_entropy(model.forward(x), task.targets)
        loss.backward()
        opt.step()
        final_loss = loss.item()

    # Bayes-optimal entropy on 'ababacaba.' is ~0.528 nats (exact deterministic 'b'/'c'->'a', stochastic 'a').
    assert final_loss < initial_loss - 0.5
    assert final_loss < 0.65


def test_adamw_decoupled_weight_decay_skips_1d_bias() -> None:
    w = Tensor(np.array([[2.0, -2.0]], dtype=np.float32), requires_grad=True)
    b = Tensor(np.array([2.0, -2.0], dtype=np.float32), requires_grad=True)
    opt = AdamW([w, b], lr=0.1, weight_decay=0.5, decay_1d=False)

    # Zero gradients isolate decoupled weight decay behavior cleanly.
    w.grad = np.zeros_like(w.data)
    b.grad = np.zeros_like(b.data)
    opt.step()

    np.testing.assert_allclose(w.data, np.array([[1.9, -1.9]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(b.data, np.array([2.0, -2.0], dtype=np.float32), atol=1e-6)
