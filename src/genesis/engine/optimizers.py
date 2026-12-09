"""From-scratch parameter optimizers with explicit weight-update math."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from genesis.autograd.tensor import Tensor


def clip_grad_norm(params: Iterable[Tensor], max_norm: float = 1.0) -> float:
    """Scale parameter gradients if their global L2 norm exceeds ``max_norm``."""
    tracked = [p for p in params if p.requires_grad and p.grad is not None]
    total_sq = sum(float(np.sum(p.grad * p.grad)) for p in tracked if p.grad is not None)
    total_norm = float(np.sqrt(total_sq))
    if max_norm > 0.0 and total_norm > max_norm:
        scale = np.asarray(max_norm / (total_norm + 1e-6), dtype=np.float32)
        for p in tracked:
            if p.grad is not None:
                p.grad = p.grad * scale.astype(p.dtype, copy=False)
    return total_norm


class SGD:
    """Stochastic Gradient Descent with optional momentum and L2 weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.1,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        self.params: list[Tensor] = [p for p in params if p.requires_grad]
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._velocities: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if self.weight_decay != 0.0:
                grad = grad + self.weight_decay * p.data
            if self.momentum != 0.0:
                self._velocities[idx] = self.momentum * self._velocities[idx] + grad
                update = self._velocities[idx]
            else:
                update = grad
            p.data = p.data - np.asarray(self.lr * update, dtype=p.dtype)


class AdamW:
    """AdamW optimizer implementing decoupled weight decay (Loshchilov & Hutter, 2017)."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        decay_1d: bool = False,
    ) -> None:
        self.params: list[Tensor] = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.decay_1d = decay_1d
        self.t: int = 0
        self._m: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]
        self._v: list[np.ndarray] = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        self.t += 1
        bias_corr1 = 1.0 - (self.beta1 ** self.t)
        bias_corr2 = 1.0 - (self.beta2 ** self.t)

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad

            # Decoupled weight decay applies directly to weights, not adaptive moments.
            if self.weight_decay != 0.0 and (self.decay_1d or p.ndim >= 2):
                p.data = p.data * np.asarray(1.0 - self.lr * self.weight_decay, dtype=p.dtype)

            self._m[idx] = self.beta1 * self._m[idx] + (1.0 - self.beta1) * g
            self._v[idx] = self.beta2 * self._v[idx] + (1.0 - self.beta2) * (g * g)

            m_hat = self._m[idx] / bias_corr1
            v_hat = self._v[idx] / bias_corr2

            step_update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            p.data = p.data - np.asarray(step_update, dtype=p.dtype)

    def state_dict(self) -> dict[str, Any]:
        """Return serializable optimizer configuration, step count, and moment buffers."""
        return {
            "optimizer": "adamw",
            "lr": float(self.lr),
            "betas": [float(self.beta1), float(self.beta2)],
            "eps": float(self.eps),
            "weight_decay": float(self.weight_decay),
            "decay_1d": bool(self.decay_1d),
            "t": int(self.t),
            "moments": {
                (p.label or f"param_{idx}"): {
                    "m": self._m[idx].copy(),
                    "v": self._v[idx].copy(),
                }
                for idx, p in enumerate(self.params)
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore optimizer step count, hyperparameters, and exact moment arrays."""
        if state.get("optimizer") != "adamw":
            raise ValueError(f"Expected adamw optimizer state, got {state.get('optimizer')!r}")
        self.lr = float(state["lr"])
        betas = state["betas"]
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(state["eps"])
        self.weight_decay = float(state["weight_decay"])
        self.decay_1d = bool(state["decay_1d"])
        self.t = int(state["t"])
        moments = state["moments"]
        for idx, p in enumerate(self.params):
            key = p.label or f"param_{idx}"
            if key not in moments:
                raise ValueError(f"Missing optimizer state for parameter {key!r}")
            m_arr = np.asarray(moments[key]["m"], dtype=p.dtype)
            v_arr = np.asarray(moments[key]["v"], dtype=p.dtype)
            if m_arr.shape != p.shape or v_arr.shape != p.shape:
                raise ValueError(f"Optimizer moment shape mismatch for {key!r}: expected {p.shape}")
            self._m[idx] = m_arr.copy()
            self._v[idx] = v_arr.copy()
