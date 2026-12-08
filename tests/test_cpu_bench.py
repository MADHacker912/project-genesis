"""Tests for the Phase 1 local CPU benchmark utility."""

from __future__ import annotations

from genesis.benchmarks.cpu_bench import run_cpu_benchmark


def test_cpu_benchmark_returns_real_timings() -> None:
    res = run_cpu_benchmark(sizes=(32, 64), xor_steps=20, seed=42)
    payload = res.to_dict()

    assert payload["xor_mlp_steps"] == 20
    assert payload["xor_mlp_total_ms"] > 0.0
    assert payload["xor_mlp_steps_per_sec"] > 0.0
    assert len(payload["matmul_results"]) == 2
    for row in payload["matmul_results"]:
        assert row["gflops"] > 0.0
        assert row["avg_ms"] > 0.0
