# `experiments/` — Experiment Logs & Evaluation Reports

**Status:** Phase 1–2 Benchmarks Recorded.

- `phase1_cpu_benchmark.json` — Measured local ThinkPad T420 CPU `float32` `matmul` GFLOP/s and `MicroMLP` training throughput (`steps/sec`) under Python `3.12.16` and `NumPy 2.5.5`.
- `phase2_performance_gate.json` — Measured Phase 2 batched attention GFLOP/s, finite-difference gradient precision, peak traced memory (MiB), and pure-NumPy Transformer `tokens/sec` estimates.
- `runs/` (gitignored) — Stores raw `manifest.json` and step-by-step `events.jsonl` telemetry logs from training runs.
