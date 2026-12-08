"""Inspectable MicroMLP built on Project Genesis's pure-NumPy autograd Tensor.

Every weight starts from deterministic random initialization (no pretrained
weights). Each forward pass retains references to real intermediate tensors so
the telemetry emitter can record exact activations and backprop gradients.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from genesis.autograd.tensor import Tensor


def _init_scale(in_features: int, out_features: int, activation: str) -> float:
    """Compute Xavier or Kaiming initialization scale based on activation."""
    if activation in ("relu", "silu"):
        return float(np.sqrt(2.0 / float(in_features)))
    if activation in ("tanh", "sigmoid"):
        return float(np.sqrt(2.0 / float(in_features + out_features)))
    return float(np.sqrt(1.0 / float(in_features)))


def _apply_activation(x: Tensor, activation: str) -> Tensor:
    if activation == "tanh":
        return x.tanh()
    if activation == "relu":
        return x.relu()
    if activation == "sigmoid":
        return x.sigmoid()
    if activation == "silu":
        return x.silu()
    if activation == "linear":
        return x
    raise ValueError(f"Unsupported activation: {activation!r}")


class LinearLayer:
    """Single fully connected layer ``y = act(x @ W + b)`` with telemetry hooks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "tanh",
        rng: np.random.Generator | None = None,
        layer_id: str = "layer",
        dtype: type[np.floating] = np.float32,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.layer_id = layer_id
        self.dtype = dtype

        gen = rng if rng is not None else np.random.default_rng(42)
        scale = _init_scale(in_features, out_features, activation)
        w_init = gen.normal(0.0, scale, size=(in_features, out_features)).astype(dtype)
        b_init = np.zeros((out_features,), dtype=dtype)

        self.weight = Tensor(w_init, requires_grad=True, dtype=dtype, label=f"{layer_id}.W")
        self.bias = Tensor(b_init, requires_grad=True, dtype=dtype, label=f"{layer_id}.b")

        self.last_input: Tensor | None = None
        self.last_pre_activation: Tensor | None = None
        self.last_output: Tensor | None = None

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]

    def forward(self, x: Tensor) -> Tensor:
        self.last_input = x
        pre = x @ self.weight + self.bias
        self.last_pre_activation = pre
        out = _apply_activation(pre, self.activation)
        self.last_output = out
        return out


class MicroMLP:
    """Small multi-layer perceptron designed for Microscope Mode inspection."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        hidden_activation: str = "tanh",
        output_activation: str = "linear",
        seed: int = 42,
        dtype: type[np.floating] = np.float32,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output sizes")

        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.seed = seed
        self.dtype = dtype

        rng = np.random.Generator(np.random.PCG64(seed))
        self.layers: list[LinearLayer] = []
        num_layers = len(self.layer_sizes) - 1
        for idx in range(num_layers):
            act = output_activation if idx == num_layers - 1 else hidden_activation
            layer_id = "output" if idx == num_layers - 1 else f"hidden_{idx}"
            self.layers.append(
                LinearLayer(
                    in_features=self.layer_sizes[idx],
                    out_features=self.layer_sizes[idx + 1],
                    activation=act,
                    rng=rng,
                    layer_id=layer_id,
                    dtype=dtype,
                )
            )

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def parameter_count(self) -> int:
        return sum(p.size for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(self, x: Tensor) -> Tensor:
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def snapshot_weights(self) -> list[np.ndarray]:
        """Return deep copies of current weight matrices for computing real deltas."""
        return [layer.weight.data.copy() for layer in self.layers]
