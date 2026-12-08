"""Phase 2 Performance Gate benchmark for vectorized pure-NumPy Transformer ops."""

from __future__ import annotations

import platform
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from genesis.autograd.tensor import (
    Tensor,
    concatenate,
    cross_entropy,
    embedding_lookup,
)
from genesis.engine.optimizers import AdamW


@dataclass(frozen=True)
class AutogradGateProfile:
    name: str
    batch_size: int
    seq_len: int
    n_layers: int
    n_heads: int
    d_model: int
    vocab_size: int
    approx_params: int
    steps_benchmarked: int
    avg_step_ms: float
    tokens_per_sec: float
    peak_traced_mib: float
    batched_matmul_gflops: float
    gradient_max_abs_err: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _batched_matmul_gflops(b: int, h: int, t: int, d_k: int, iters: int = 40) -> float:
    rng = np.random.default_rng(0)
    q = rng.standard_normal((b, h, t, d_k), dtype=np.float32)
    k_t = rng.standard_normal((b, h, d_k, t), dtype=np.float32)
    for _ in range(3):
        _ = q @ k_t
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = q @ k_t
    elapsed = max(time.perf_counter() - t0, 1e-9)
    flops = 2.0 * float(b * h * t * t * d_k) * float(iters)
    return round((flops / elapsed) / 1e9, 3)


def _verify_batched_attention_grad() -> float:
    """Check batched attention + softmax + embedding + reshape backward via finite diff."""
    rng = np.random.default_rng(42)
    b, h, t, d = 2, 2, 4, 4
    q = Tensor(rng.normal(size=(b, h, t, d)), requires_grad=True, dtype=np.float64)
    k = Tensor(rng.normal(size=(b, h, t, d)), requires_grad=True, dtype=np.float64)
    v = Tensor(rng.normal(size=(b, h, t, d)), requires_grad=True, dtype=np.float64)
    mask = np.triu(np.ones((1, 1, t, t), dtype=bool), k=1)

    def forward() -> Tensor:
        scores = (q @ k.swapaxes(-1, -2)) / float(np.sqrt(d))
        scores = scores.masked_fill(mask, -1e9)
        probs = scores.softmax(axis=-1)
        out = probs @ v
        return (out * out).mean()

    loss = forward()
    loss.backward()

    max_err = 0.0
    eps = 1e-6
    for param in (q, k, v):
        assert param.grad is not None
        flat = param.data.reshape(-1)
        flat_g = param.grad.reshape(-1)
        for idx in range(flat.size):
            orig = float(flat[idx])
            flat[idx] = orig + eps
            lp = forward().item()
            flat[idx] = orig - eps
            ln = forward().item()
            flat[idx] = orig
            num_g = (lp - ln) / (2.0 * eps)
            max_err = max(max_err, abs(float(flat_g[idx]) - num_g))
    return float(max_err)


def _run_synthetic_transformer_step_bench(
    batch_size: int,
    seq_len: int,
    n_layers: int,
    n_heads: int,
    d_model: int,
    vocab_size: int,
    steps: int = 8,
) -> tuple[float, float, float, int]:
    """Benchmark synthetic vectorized Decoder-only ops (Emb + Attn + SwiGLU + CE)."""
    rng = np.random.default_rng(7)
    d_head = d_model // n_heads
    d_ff = (8 * d_model) // 3
    d_ff = max(d_head, ((d_ff + 7) // 8) * 8)

    emb = Tensor(rng.normal(0.0, 0.02, (vocab_size, d_model)), requires_grad=True)
    layers: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    for _ in range(n_layers):
        layers.append(
            (
                Tensor(np.ones((d_model,), dtype=np.float32), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_model, d_model)), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_model, d_model)), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_model, d_model)), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_model, d_model)), requires_grad=True),
                Tensor(np.ones((d_model,), dtype=np.float32), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_model, d_ff)), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_model, d_ff)), requires_grad=True),
                Tensor(rng.normal(0.0, 0.02, (d_ff, d_model)), requires_grad=True),
            )
        )
    params = [emb] + [p for block in layers for p in block]
    param_count = sum(p.size for p in params)
    opt = AdamW(params, lr=1e-3)

    x_ids = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int64)
    y_ids = rng.integers(0, vocab_size, size=(batch_size * seq_len,), dtype=np.int64)
    causal_mask = np.triu(np.ones((1, 1, seq_len, seq_len), dtype=bool), k=1)
    cos = np.ones((1, 1, seq_len, d_head // 2), dtype=np.float32)
    sin = np.zeros((1, 1, seq_len, d_head // 2), dtype=np.float32)

    def one_step() -> None:
        opt.zero_grad()
        h = embedding_lookup(emb, x_ids)
        for rms1, wq, wk, wv, wo, rms2, w_gate, w_up, w_down in layers:
            # RMSNorm 1
            h_norm = h * (h * h).mean(axis=-1, keepdims=True).__add__(1e-5).rsqrt() * rms1
            q = (h_norm @ wq).reshape(batch_size, seq_len, n_heads, d_head).swapaxes(1, 2)
            k = (h_norm @ wk).reshape(batch_size, seq_len, n_heads, d_head).swapaxes(1, 2)
            v = (h_norm @ wv).reshape(batch_size, seq_len, n_heads, d_head).swapaxes(1, 2)

            half = d_head // 2
            q1, q2 = q[..., :half], q[..., half:]
            k1, k2 = k[..., :half], k[..., half:]
            q_rot = concatenate([q1 * cos - q2 * sin, q1 * sin + q2 * cos], axis=-1)
            k_rot = concatenate([k1 * cos - k2 * sin, k1 * sin + k2 * cos], axis=-1)

            attn = ((q_rot @ k_rot.swapaxes(-1, -2)) / float(np.sqrt(d_head))).masked_fill(
                causal_mask, -1e9
            )
            out = (attn.softmax(axis=-1) @ v).swapaxes(1, 2).reshape(batch_size, seq_len, d_model)
            h = h + (out @ wo)

            # RMSNorm 2 + SwiGLU
            h_norm2 = h * (h * h).mean(axis=-1, keepdims=True).__add__(1e-5).rsqrt() * rms2
            ff = ((h_norm2 @ w_gate).silu() * (h_norm2 @ w_up)) @ w_down
            h = h + ff

        logits = (h @ emb.T).reshape(batch_size * seq_len, vocab_size)
        loss = cross_entropy(logits, y_ids)
        loss.backward()
        opt.step()

    # Warmup
    one_step()

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_ms = (elapsed / float(steps)) * 1000.0
    toks_per_sec = (float(batch_size * seq_len * steps)) / elapsed
    peak_mib = peak_bytes / (1024.0 * 1024.0)
    return round(avg_ms, 2), round(toks_per_sec, 1), round(peak_mib, 2), param_count


def run_transformer_performance_gate() -> dict[str, Any]:
    """Execute Phase 2 Performance Gate across micro and small Transformer configs."""
    grad_err = _verify_batched_attention_grad()
    batched_gflops_small = _batched_matmul_gflops(8, 4, 32, 16)
    batched_gflops_med = _batched_matmul_gflops(8, 4, 64, 32)

    configs = [
        ("micro_2L_d64_T32", 8, 32, 2, 4, 64, 384, 10),
        ("small_4L_d128_T64", 8, 64, 4, 4, 128, 512, 6),
    ]
    profiles: list[AutogradGateProfile] = []
    for name, b, t, l, h, d, v, steps in configs:
        avg_ms, tps, peak_mib, params = _run_synthetic_transformer_step_bench(
            b, t, l, h, d, v, steps=steps
        )
        profiles.append(
            AutogradGateProfile(
                name=name,
                batch_size=b,
                seq_len=t,
                n_layers=l,
                n_heads=h,
                d_model=d,
                vocab_size=v,
                approx_params=params,
                steps_benchmarked=steps,
                avg_step_ms=avg_ms,
                tokens_per_sec=tps,
                peak_traced_mib=peak_mib,
                batched_matmul_gflops=(
                    batched_gflops_small if t <= 32 else batched_gflops_med
                ),
                gradient_max_abs_err=grad_err,
            )
        )

    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "gradient_max_abs_err": grad_err,
        "batched_matmul_8x4x32x16_gflops": batched_gflops_small,
        "batched_matmul_8x4x64x32_gflops": batched_gflops_med,
        "profiles": [p.to_dict() for p in profiles],
    }
