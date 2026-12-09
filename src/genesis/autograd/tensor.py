"""Minimal, transparent NumPy-backed Tensor with reverse-mode autograd.

Designed for Phase 1 so beginners can trace every forward operation and
backward chain-rule step, and verify analytical gradients against finite
differences without opaque framework magic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

_GRAD_ENABLED: bool = True


def _noop_backward() -> None:
    return None


def is_grad_enabled() -> bool:
    """Return True when reverse-mode autograd graph recording is active."""
    return _GRAD_ENABLED


@contextmanager
def no_grad() -> Iterator[None]:
    """Context manager disabling autograd graph construction to reduce inference/eval memory."""
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


def _unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Sum out broadcasted axes so ``grad`` matches ``target_shape``."""
    if grad.shape == target_shape:
        return grad

    if target_shape == ():
        return np.asarray(grad.sum(), dtype=grad.dtype)

    res = grad
    while res.ndim > len(target_shape):
        res = res.sum(axis=0)

    for axis, dim in enumerate(target_shape):
        if dim == 1 and res.shape[axis] > 1:
            res = res.sum(axis=axis, keepdims=True)

    return np.asarray(res, dtype=grad.dtype)


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute elementwise sigmoid without overflow on large negative inputs."""
    pos_mask = x >= 0
    neg_mask = ~pos_mask
    out = np.empty_like(x, dtype=x.dtype)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[neg_mask])
    out[neg_mask] = exp_x / (1.0 + exp_x)
    return out


class Tensor:
    """Multi-dimensional floating-point array with reverse-mode autograd."""

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        dtype: DTypeLike | None = None,
        label: str = "",
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        arr = np.asarray(data, dtype=dtype if dtype is not None else np.float32)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        self.data: np.ndarray = arr
        effective_req = bool(requires_grad and (_GRAD_ENABLED or not _children))
        self.requires_grad: bool = effective_req
        self.label: str = label
        self.grad: np.ndarray | None = (
            np.zeros_like(self.data) if effective_req else None
        )
        self._prev: tuple[Tensor, ...] = _children if effective_req else ()
        self._op: str = _op if effective_req else ""
        self._backward: Callable[[], None] = _noop_backward

    def _set_backward(self, fn: Callable[[], None]) -> None:
        """Bind backward closure only when tracking gradients to avoid cyclic retention."""
        if self.requires_grad:
            self._backward = fn

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.data.dtype

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def _ensure_tensor(self, other: Tensor | ArrayLike) -> Tensor:
        if isinstance(other, Tensor):
            return other
        return Tensor(other, requires_grad=False, dtype=self.data.dtype)

    def _accumulate_grad(self, grad: np.ndarray) -> None:
        """Add ``grad`` into ``self.grad`` only when tracking gradients."""
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad = self.grad + grad

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = np.zeros_like(self.data)
        else:
            self.grad = None

    def item(self) -> float:
        return float(self.data.item())

    def detach(self) -> Tensor:
        return Tensor(self.data.copy(), requires_grad=False, dtype=self.data.dtype)

    def __repr__(self) -> str:
        name = f" label={self.label!r}" if self.label else ""
        return f"Tensor(shape={self.shape}, dtype={self.dtype}, requires_grad={self.requires_grad}{name})"

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        out = Tensor(
            self.data + rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            dtype=np.result_type(self.data.dtype, rhs.data.dtype),
            _children=(self, rhs),
            _op="add",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(_unbroadcast(out.grad, self.shape))
            if rhs.requires_grad:
                rhs._accumulate_grad(_unbroadcast(out.grad, rhs.shape))

        out._set_backward(_backward)
        return out

    def __radd__(self, other: Tensor | ArrayLike) -> Tensor:
        return self + other

    def __neg__(self) -> Tensor:
        out = Tensor(
            -self.data,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="neg",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(-out.grad)

        out._set_backward(_backward)
        return out

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        return self + (-self._ensure_tensor(other))

    def __rsub__(self, other: Tensor | ArrayLike) -> Tensor:
        return self._ensure_tensor(other) - self

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        out = Tensor(
            self.data * rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            dtype=np.result_type(self.data.dtype, rhs.data.dtype),
            _children=(self, rhs),
            _op="mul",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(_unbroadcast(out.grad * rhs.data, self.shape))
            if rhs.requires_grad:
                rhs._accumulate_grad(_unbroadcast(out.grad * self.data, rhs.shape))

        out._set_backward(_backward)
        return out

    def __rmul__(self, other: Tensor | ArrayLike) -> Tensor:
        return self * other

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        out = Tensor(
            self.data / rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            dtype=np.result_type(self.data.dtype, rhs.data.dtype),
            _children=(self, rhs),
            _op="div",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(_unbroadcast(out.grad / rhs.data, self.shape))
            if rhs.requires_grad:
                d_rhs = -out.grad * self.data / (rhs.data * rhs.data)
                rhs._accumulate_grad(_unbroadcast(d_rhs, rhs.shape))

        out._set_backward(_backward)
        return out

    def __rtruediv__(self, other: Tensor | ArrayLike) -> Tensor:
        return self._ensure_tensor(other) / self

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        if self.ndim < 2 or rhs.ndim < 2:
            raise ValueError(
                f"matmul requires >=2D tensors, got shapes {self.shape} and {rhs.shape}"
            )
        out = Tensor(
            self.data @ rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            dtype=np.result_type(self.data.dtype, rhs.data.dtype),
            _children=(self, rhs),
            _op="matmul",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                rhs_t = np.swapaxes(rhs.data, -1, -2)
                self._accumulate_grad(_unbroadcast(out.grad @ rhs_t, self.shape))
            if rhs.requires_grad:
                lhs_t = np.swapaxes(self.data, -1, -2)
                rhs._accumulate_grad(_unbroadcast(lhs_t @ out.grad, rhs.shape))

        out._set_backward(_backward)
        return out

    def transpose(self, *axes: int) -> Tensor:
        perm = axes if axes else None
        out = Tensor(
            np.transpose(self.data, axes=perm),
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="transpose",
        )

        def _backward() -> None:
            assert out.grad is not None
            if not self.requires_grad:
                return
            if perm is None:
                self._accumulate_grad(np.transpose(out.grad))
            else:
                inv = np.argsort(perm)
                self._accumulate_grad(np.transpose(out.grad, axes=inv))

        out._set_backward(_backward)
        return out

    def swapaxes(self, axis1: int, axis2: int) -> Tensor:
        out = Tensor(
            np.swapaxes(self.data, axis1, axis2),
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="swapaxes",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(np.swapaxes(out.grad, axis1, axis2))

        out._set_backward(_backward)
        return out

    def reshape(self, *shape: int) -> Tensor:
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        orig_shape = self.shape
        out = Tensor(
            np.reshape(self.data, target),
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="reshape",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(np.reshape(out.grad, orig_shape))

        out._set_backward(_backward)
        return out

    def __getitem__(self, key: Any) -> Tensor:
        out = Tensor(
            self.data[key],
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="slice",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                d_self = np.zeros_like(self.data)
                np.add.at(d_self, key, out.grad)
                self._accumulate_grad(d_self)

        out._set_backward(_backward)
        return out

    def masked_fill(self, mask: np.ndarray, value: float) -> Tensor:
        bool_mask = np.asarray(mask, dtype=bool)
        out = Tensor(
            np.where(bool_mask, np.asarray(value, dtype=self.data.dtype), self.data),
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="masked_fill",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(
                    np.where(bool_mask, np.asarray(0.0, dtype=self.data.dtype), out.grad)
                )

        out._set_backward(_backward)
        return out

    def sqrt(self) -> Tensor:
        s = np.sqrt(self.data)
        out = Tensor(
            s,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="sqrt",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad * (0.5 / s))

        out._set_backward(_backward)
        return out

    def rsqrt(self) -> Tensor:
        inv_s = 1.0 / np.sqrt(self.data)
        out = Tensor(
            inv_s,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="rsqrt",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad * (-0.5 * (inv_s * inv_s * inv_s)))

        out._set_backward(_backward)
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / np.sum(exp_s, axis=axis, keepdims=True)
        out = Tensor(
            probs,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="softmax",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
                self._accumulate_grad(probs * (out.grad - dot))

        out._set_backward(_backward)
        return out

    def sum(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        out_arr = np.sum(self.data, axis=axis, keepdims=keepdims)
        out = Tensor(
            out_arr,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="sum",
        )

        def _backward() -> None:
            assert out.grad is not None
            if not self.requires_grad:
                return
            grad = out.grad
            if not keepdims and axis is not None:
                axes = (axis,) if isinstance(axis, int) else axis
                norm_axes = sorted(ax % self.ndim for ax in axes)
                for ax in norm_axes:
                    grad = np.expand_dims(grad, axis=ax)
            self._accumulate_grad(
                np.broadcast_to(grad, self.shape).astype(self.data.dtype, copy=False)
            )

        out._set_backward(_backward)
        return out

    def mean(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        summed = self.sum(axis=axis, keepdims=keepdims)
        count = max(self.size // max(summed.size, 1), 1)
        return summed / float(count)

    def relu(self) -> Tensor:
        mask = self.data > 0
        out = Tensor(
            np.where(mask, self.data, 0.0),
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="relu",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad * mask.astype(self.data.dtype))

        out._set_backward(_backward)
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = Tensor(
            t,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="tanh",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad * (1.0 - t * t))

        out._set_backward(_backward)
        return out

    def sigmoid(self) -> Tensor:
        s = _stable_sigmoid(self.data)
        out = Tensor(
            s,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="sigmoid",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad * s * (1.0 - s))

        out._set_backward(_backward)
        return out

    def silu(self) -> Tensor:
        s = _stable_sigmoid(self.data)
        y = self.data * s
        out = Tensor(
            y,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="silu",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                grad_silu = s + y * (1.0 - s)
                self._accumulate_grad(out.grad * grad_silu)

        out._set_backward(_backward)
        return out

    def exp(self) -> Tensor:
        e = np.exp(self.data)
        out = Tensor(
            e,
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="exp",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad * e)

        out._set_backward(_backward)
        return out

    def log(self) -> Tensor:
        out = Tensor(
            np.log(self.data),
            requires_grad=self.requires_grad,
            dtype=self.data.dtype,
            _children=(self,),
            _op="log",
        )

        def _backward() -> None:
            assert out.grad is not None
            if self.requires_grad:
                self._accumulate_grad(out.grad / self.data)

        out._set_backward(_backward)
        return out

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Compute reverse-mode gradients across the autograd DAG."""
        if not self.requires_grad:
            raise RuntimeError("Called backward() on a Tensor with requires_grad=False")

        # Iterative post-order traversal prevents recursion-depth failures.
        topo: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            node_id = id(node)
            if expanded:
                topo.append(node)
                continue
            if node_id in visited:
                continue
            visited.add(node_id)
            stack.append((node, True))
            for child in node._prev:
                if id(child) not in visited and child.requires_grad:
                    stack.append((child, False))

        for node in topo:
            if node.grad is None:
                node.grad = np.zeros_like(node.data)

        if grad is None:
            if self.size != 1:
                raise RuntimeError("grad must be supplied for non-scalar Tensor.backward()")
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.asarray(grad, dtype=self.data.dtype)

        for node in reversed(topo):
            node._backward()


def mse_loss(predictions: Tensor, targets: Tensor | ArrayLike) -> Tensor:
    """Mean squared error: ``mean((predictions - targets)^2)``."""
    target_t = (
        targets
        if isinstance(targets, Tensor)
        else Tensor(targets, requires_grad=False, dtype=predictions.dtype)
    )
    diff = predictions - target_t
    return (diff * diff).mean()


def binary_cross_entropy_with_logits(
    logits: Tensor, targets: Tensor | ArrayLike
) -> Tensor:
    """Numerically stable binary cross-entropy computed directly from logits."""
    target_arr = np.asarray(
        targets.data if isinstance(targets, Tensor) else targets,
        dtype=logits.dtype,
    )
    x = logits.data
    loss_per_elem = np.maximum(x, 0.0) - x * target_arr + np.log1p(np.exp(-np.abs(x)))
    loss_val = float(np.mean(loss_per_elem))

    out = Tensor(
        np.asarray(loss_val, dtype=logits.dtype),
        requires_grad=logits.requires_grad,
        dtype=logits.dtype,
        _children=(logits,),
        _op="bce_with_logits",
    )

    def _backward() -> None:
        assert out.grad is not None
        if logits.requires_grad:
            probs = _stable_sigmoid(x)
            n = max(x.size, 1)
            logits._accumulate_grad(out.grad * ((probs - target_arr) / float(n)))

    out._set_backward(_backward)
    return out


def concatenate(tensors: Iterable[Tensor], axis: int = -1) -> Tensor:
    """Concatenate tensors along ``axis`` with exact slice backward propagation."""
    items = list(tensors)
    if not items:
        raise ValueError("concatenate requires at least one Tensor")
    out_dtype = np.result_type(*(t.data.dtype for t in items))
    out = Tensor(
        np.concatenate([t.data for t in items], axis=axis),
        requires_grad=any(t.requires_grad for t in items),
        dtype=out_dtype,
        _children=tuple(items),
        _op="concat",
    )

    norm_axis = axis if axis >= 0 else out.ndim + axis
    sizes = [t.shape[norm_axis] for t in items]

    def _backward() -> None:
        assert out.grad is not None
        offset = 0
        for t, sz in zip(items, sizes):
            if t.requires_grad:
                slc = [slice(None)] * out.ndim
                slc[norm_axis] = slice(offset, offset + sz)
                t._accumulate_grad(out.grad[tuple(slc)])
            offset += sz

    out._set_backward(_backward)
    return out


def embedding_lookup(weight: Tensor, indices: np.ndarray) -> Tensor:
    """Differentiable token embedding gather ``weight[indices]``."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    out = Tensor(
        weight.data[idx_arr],
        requires_grad=weight.requires_grad,
        dtype=weight.data.dtype,
        _children=(weight,),
        _op="embedding",
    )

    def _backward() -> None:
        assert out.grad is not None
        if weight.requires_grad:
            d_weight = np.zeros_like(weight.data)
            np.add.at(d_weight, idx_arr, out.grad)
            weight._accumulate_grad(d_weight)

    out._set_backward(_backward)
    return out


def cross_entropy(
    logits: Tensor,
    targets: Iterable[int] | np.ndarray,
    ignore_index: int | None = None,
) -> Tensor:
    """Numerically stable multi-class cross-entropy from logits of shape (B, C)."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (batch, classes), got shape {logits.shape}")
    target_idx = np.asarray(list(targets) if not isinstance(targets, np.ndarray) else targets, dtype=np.int64)
    if target_idx.shape != (logits.shape[0],):
        raise ValueError(
            f"Expected targets of shape ({logits.shape[0]},), got {target_idx.shape}"
        )

    batch_n = logits.shape[0]
    if ignore_index is None:
        valid_mask = np.ones((batch_n,), dtype=bool)
        safe_targets = target_idx
    else:
        valid_mask = target_idx != ignore_index
        safe_targets = np.where(valid_mask, target_idx, 0)

    valid_count = int(np.sum(valid_mask))
    if valid_count == 0:
        raise ValueError("cross_entropy received zero non-ignored target tokens")

    shifted = logits.data - np.max(logits.data, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    probs = exp_s / sum_exp
    log_probs = shifted - np.log(sum_exp)

    nll = -log_probs[np.arange(batch_n), safe_targets]
    nll = np.where(valid_mask, nll, 0.0)
    loss_val = float(np.sum(nll) / float(valid_count))

    out = Tensor(
        np.asarray(loss_val, dtype=logits.dtype),
        requires_grad=logits.requires_grad,
        dtype=logits.dtype,
        _children=(logits,),
        _op="cross_entropy",
    )

    def _backward() -> None:
        assert out.grad is not None
        if logits.requires_grad:
            d_logits = probs.copy()
            d_logits[np.arange(batch_n), safe_targets] -= 1.0
            if ignore_index is not None:
                d_logits *= valid_mask[:, None].astype(d_logits.dtype)
            d_logits /= float(valid_count)
            logits._accumulate_grad(out.grad * d_logits)

    out._set_backward(_backward)
    return out


def concatenate(tensors: Iterable[Tensor], axis: int = -1) -> Tensor:
    """Concatenate tensors along ``axis`` with exact slice backward propagation."""
    items = list(tensors)
    if not items:
        raise ValueError("concatenate requires at least one Tensor")
    out_dtype = np.result_type(*(t.data.dtype for t in items))
    out = Tensor(
        np.concatenate([t.data for t in items], axis=axis),
        requires_grad=any(t.requires_grad for t in items),
        dtype=out_dtype,
        _children=tuple(items),
        _op="concat",
    )

    norm_axis = axis if axis >= 0 else out.ndim + axis
    sizes = [t.shape[norm_axis] for t in items]

    def _backward() -> None:
        assert out.grad is not None
        offset = 0
        for t, sz in zip(items, sizes):
            if t.requires_grad:
                slc = [slice(None)] * out.ndim
                slc[norm_axis] = slice(offset, offset + sz)
                t._accumulate_grad(out.grad[tuple(slc)])
            offset += sz

    out._set_backward(_backward)
    return out


def embedding_lookup(weight: Tensor, indices: np.ndarray) -> Tensor:
    """Differentiable token embedding gather ``weight[indices]``."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    out = Tensor(
        weight.data[idx_arr],
        requires_grad=weight.requires_grad,
        dtype=weight.data.dtype,
        _children=(weight,),
        _op="embedding",
    )

    def _backward() -> None:
        assert out.grad is not None
        if weight.requires_grad:
            d_weight = np.zeros_like(weight.data)
            np.add.at(d_weight, idx_arr, out.grad)
            weight._accumulate_grad(d_weight)

    out._set_backward(_backward)
    return out
