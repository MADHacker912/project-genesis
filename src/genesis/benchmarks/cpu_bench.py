"""Empirical local CPU benchmark replacing unmeasured compute assumptions.

Measures real matrix multiplication GFLOP/s and MicroMLP training steps/sec
on the active machine using NumPy and Project Genesis's autograd engine.
"""

from __future__ import annotations

import os
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from genesis.autograd.tensor import Tensor, binary_cross_entropy_with_logits
from genesis.engine.optimizers import AdamW
from genesis.models.micro_mlp import MicroMLP
from genesis.models.toy_tasks import build_toy_task


@dataclass(frozen=True)
class MatmulTiming:
    size: int
    iterations: int
    avg_ms: float
    gflops: float


@dataclass(frozen=True)
class CpuBenchmarkResult:
    python_version: str
    numpy_version: str
    machine: str
    processor: str
    cpu_count: int | None
    matmul_results: list[MatmulTiming]
    xor_mlp_steps: int
    xor_mlp_total_ms: float
    xor_mlp_steps_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _benchmark_matmul(size: int, iterations: int, rng: np.random.Generator) -> MatmulTiming:
    a = rng.standard_normal((size, size), dtype=np.float32)
    b = rng.standard_normal((size, size), dtype=np.float32)

    # Warmup ensures allocator and cache state stabilize before timing.
    for _ in range(3):
        _ = a @ b

    start = time.perf_counter()
    for _ in range(iterations):
        _ = a @ b
    elapsed = max(time.perf_counter() - start, 1e-9)

    flops_per_iter = 2.0 * float(size**3)
    avg_sec = elapsed / float(iterations)
    gflops = (flops_per_iter / avg_sec) / 1e9
    return MatmulTiming(
        size=size,
        iterations=iterations,
        avg_ms=round(avg_sec * 1000.0, 4),
        gflops=round(gflops, 3),
    )


def run_cpu_benchmark(
    sizes: tuple[int, ...] = (64, 128, 256),
    xor_steps: int = 100,
    seed: int = 42,
) -> CpuBenchmarkResult:
    """Measure real NumPy fp32 matmul GFLOP/s and MicroMLP steps/sec."""
    rng = np.random.Generator(np.random.PCG64(seed))
    matmul_results: list[MatmulTiming] = []
    for sz in sizes:
        iters = 200 if sz <= 64 else (80 if sz <= 128 else 25)
        matmul_results.append(_benchmark_matmul(sz, iters, rng))

    task = build_toy_task("xor")
    model = MicroMLP(task.default_layers, hidden_activation="tanh", seed=seed)
    opt = AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    x = Tensor(task.inputs, requires_grad=False)

    start = time.perf_counter()
    for _ in range(xor_steps):
        opt.zero_grad()
        logits = model.forward(x)
        loss = binary_cross_entropy_with_logits(logits, task.targets)
        loss.backward()
        opt.step()
    total_sec = max(time.perf_counter() - start, 1e-9)

    return CpuBenchmarkResult(
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        machine=platform.machine(),
        processor=platform.processor() or "unknown",
        cpu_count=os.cpu_count(),
        matmul_results=matmul_results,
        xor_mlp_steps=xor_steps,
        xor_mlp_total_ms=round(total_sec * 1000.0, 2),
        xor_mlp_steps_per_sec=round(float(xor_steps) / total_sec, 2),
    )
