"""Finite-difference gradient verification for genesis.autograd.Tensor."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from genesis.autograd.tensor import (
    Tensor,
    binary_cross_entropy_with_logits,
    concatenate,
    cross_entropy,
    embedding_lookup,
    mse_loss,
)
from genesis.models.micro_mlp import MicroMLP


def _numerical_grad(
    fn: Callable[[], Tensor],
    param: Tensor,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite differences ``(f(x+eps) - f(x-eps)) / (2*eps)``."""
    num_grad = np.zeros_like(param.data, dtype=np.float64)
    flat_data = param.data.reshape(-1)
    flat_grad = num_grad.reshape(-1)

    for idx in range(flat_data.size):
        orig = float(flat_data[idx])
        flat_data[idx] = orig + eps
        loss_pos = fn().item()
        flat_data[idx] = orig - eps
        loss_neg = fn().item()
        flat_data[idx] = orig
        flat_grad[idx] = (loss_pos - loss_neg) / (2.0 * eps)
    return num_grad


def test_elementwise_and_broadcasting_gradients() -> None:
    rng = np.random.default_rng(7)
    a = Tensor(rng.normal(size=(3, 4)), requires_grad=True, dtype=np.float64)
    b = Tensor(rng.normal(size=(1, 4)), requires_grad=True, dtype=np.float64)
    c = Tensor(rng.uniform(0.8, 2.0, size=(3, 1)), requires_grad=True, dtype=np.float64)

    def forward() -> Tensor:
        return (((a + b) * (a - 0.5)) / c).sum()

    out = forward()
    out.backward()

    for tensor in (a, b, c):
        num = _numerical_grad(forward, tensor)
        assert tensor.grad is not None
        np.testing.assert_allclose(tensor.grad, num, rtol=1e-5, atol=1e-6)


def test_matmul_transpose_and_reductions() -> None:
    rng = np.random.default_rng(11)
    x = Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True, dtype=np.float64)
    w = Tensor(rng.normal(size=(4, 5)), requires_grad=True, dtype=np.float64)

    def forward() -> Tensor:
        y = x @ w
        return y.transpose(0, 2, 1).mean(axis=1).sum()

    out = forward()
    out.backward()

    for tensor in (x, w):
        num = _numerical_grad(forward, tensor)
        assert tensor.grad is not None
        np.testing.assert_allclose(tensor.grad, num, rtol=1e-5, atol=1e-6)


def test_nonlinear_activations_gradients() -> None:
    rng = np.random.default_rng(19)
    # Avoid 0.0 exactly for ReLU finite-difference non-differentiability boundary.
    raw = rng.choice([-1.2, -0.4, 0.4, 1.3], size=(3, 3))

    for act_name in ("relu", "tanh", "sigmoid", "silu", "exp", "log"):
        src = Tensor(np.abs(raw) + 0.5 if act_name == "log" else raw, requires_grad=True, dtype=np.float64)

        def forward(op: str = act_name, inp: Tensor = src) -> Tensor:
            return getattr(inp, op)().mean()

        src.zero_grad()
        loss = forward()
        loss.backward()
        num = _numerical_grad(forward, src)
        assert src.grad is not None
        np.testing.assert_allclose(src.grad, num, rtol=1e-5, atol=1e-6)


def test_losses_and_micro_mlp_chain_rule() -> None:
    rng = np.random.default_rng(23)
    x = Tensor(rng.normal(size=(4, 3)), requires_grad=False, dtype=np.float64)
    y_reg = rng.normal(size=(4, 3))
    y_bin = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)
    y_cls = np.array([0, 2, 1, 2], dtype=np.int64)

    mlp = MicroMLP([3, 4, 3], hidden_activation="silu", seed=101, dtype=np.float64)
    for fn_name in ("mse", "ce"):
        mlp.zero_grad()

        def forward(kind: str = fn_name) -> Tensor:
            logits = mlp.forward(x)
            if kind == "mse":
                return mse_loss(logits, y_reg)
            return cross_entropy(logits, y_cls)

        loss = forward()
        loss.backward()
        for param in mlp.parameters():
            num = _numerical_grad(forward, param)
            assert param.grad is not None
            np.testing.assert_allclose(param.grad, num, rtol=1e-5, atol=1e-6)

    mlp_bin = MicroMLP([3, 4, 1], hidden_activation="tanh", seed=202, dtype=np.float64)

    def forward_bin() -> Tensor:
        return binary_cross_entropy_with_logits(mlp_bin.forward(x), y_bin)

    mlp_bin.zero_grad()
    forward_bin().backward()
    for param in mlp_bin.parameters():
        num = _numerical_grad(forward_bin, param)
        assert param.grad is not None
        np.testing.assert_allclose(param.grad, num, rtol=1e-5, atol=1e-6)


def test_vectorized_transformer_primitives_gradients() -> None:
    rng = np.random.default_rng(77)
    emb = Tensor(rng.normal(size=(5, 4)), requires_grad=True, dtype=np.float64)
    idx = np.array([[0, 2, 1], [4, 2, 0]], dtype=np.int64)
    scale = Tensor(rng.uniform(0.5, 1.5, size=(4,)), requires_grad=True, dtype=np.float64)
    mask = np.triu(np.ones((2, 3, 3), dtype=bool), k=1)

    def forward() -> Tensor:
        h = embedding_lookup(emb, idx)  # (2, 3, 4)
        h_part = h[:, :, :2]
        h_rest = h[:, :, 2:]
        h_cat = concatenate([h_part, h_rest], axis=-1)
        rms = ((h_cat * h_cat).mean(axis=-1, keepdims=True) + 1e-5).rsqrt()
        h_norm = (h_cat * rms) * scale
        scores = (h_norm @ h_norm.swapaxes(-1, -2)).sqrt() if False else (h_norm @ h_norm.swapaxes(-1, -2))
        probs = scores.masked_fill(mask, -1e9).softmax(axis=-1)
        return probs.reshape(2, 9).sum() + (h_norm * h_norm).sqrt().mean()

    loss = forward()
    loss.backward()

    for p in (emb, scale):
        assert p.grad is not None
        np.testing.assert_allclose(p.grad, _numerical_grad(forward, p), rtol=1e-5, atol=1e-6)
