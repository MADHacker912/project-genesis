# Project Genesis — Python Runtime & Dependency Audit (R7.1)

**Date:** 2026-12-13  
**Base Commit:** `db273c295a0e1a4ea4d0d9140a1084f8c8067245`  
**Scope:** Complete inventory of Python code, dependencies, entry points, tests, and Rust parity status prior to controlled runtime retirement.

---

## 1. Python Manifests & Environment

- **`pyproject.toml`**:
  - Runtime dependency: `numpy>=2.0.0`
  - Dev dependency: `pytest>=8.0.0`
  - Optional unused extra: `torch-cpu` (`torch>=2.5.0`, never installed)
  - Entry point: `genesis = "genesis.cli:main"`
- **`requirements.txt`**: Not present.
- **`.venv/`**: Isolated Python 3.12 environment (`numpy`, `pytest`, `pypdf` if installed for PDF reference). Excluded from Git.
- **`dashboard/`**: Pure static HTML/CSS/JS (`index.html`, `styles.css`, `app.js`). Zero Python dependencies.
- **CI Workflows**: None (`.github/workflows/` not present).

---

## 2. Module-by-Module Audit (`src/genesis/`)

| Python Module | Classification | Responsibility | Rust Equivalent | Parity Verified | Safe to Retire in R7.3? |
|---|---|---|---|---|---|
| `genesis/__init__.py` | Historical Reference | Package root | `genesis-core` | N/A | Keep while reference tests exist |
| `genesis/cli.py` | Production Runtime (Legacy) | Python CLI (`train-micro`, `serve-dashboard`, etc.) | `crates/genesis-cli` | Yes (R3, R5, R6) | Yes (Rust CLI is primary) |
| `genesis/autograd/tensor.py` | Historical Reference | Pure-NumPy reverse-mode autograd | `crates/genesis-autograd` | Yes (R4.1, R5.1) | Keep for numerical parity reference |
| `genesis/tokenizer/bpe.py` | Historical Reference | Byte-level BPE tokenizer | `crates/genesis-tokenizer` | Yes (R4.2) | Keep for token-ID parity reference |
| `genesis/models/transformer.py` | Historical Reference | Decoder-only Transformer (RoPE, SwiGLU, RMSNorm) | `crates/genesis-model` | Yes (R4.3) | Keep for forward/backward parity reference |
| `genesis/models/micro_mlp.py` | Historical Reference | Phase 1 MicroMLP for Microscope Mode | N/A (Phase 1 toy) | N/A | Keep for Phase 1 historical reproducibility |
| `genesis/models/toy_tasks.py` | Historical Reference | Phase 1 toy datasets | N/A (Phase 1 toy) | N/A | Keep for Phase 1 tests |
| `genesis/engine/optimizers.py` | Historical Reference | AdamW optimizer | `crates/genesis-training` | Yes (R5.2) | Keep for parity reference |
| `genesis/engine/schedules.py` | Historical Reference | Warmup + cosine LR schedule | `crates/genesis-training` | Yes (R5.2) | Keep for parity reference |
| `genesis/engine/checkpoints.py` | Production Runtime (Legacy) | NPZ checkpoint save/load | `crates/genesis-model` / `genesis-training` | Yes (R4.3, R5.2) | Keep loader compatibility; retire as primary |
| `genesis/generation/engine.py` | Production Runtime (Legacy) | Autoregressive text generation | `crates/genesis-generation` | Yes (R5.3) | Yes (Rust generation is primary) |
| `genesis/evaluation/datasets.py` | Historical Reference | Evaluation dataset splitting | `crates/genesis-training` | Yes (R5.2) | Keep for Phase 3 reproducibility |
| `genesis/evaluation/evaluator.py` | Historical Reference | Loss, perplexity, accuracy evaluation | `crates/genesis-training` | Yes (R5.2) | Keep for Phase 3 reproducibility |
| `genesis/evaluation/metrics.py` | Historical Reference | Evaluation metric helpers | `crates/genesis-training` | Yes (R5.2) | Keep for Phase 3 reproducibility |
| `genesis/evaluation/experiments.py` | Historical Reference | Phase 3 experiment runner | `crates/genesis-training` | Yes (R5.2) | Keep for Phase 3 reproducibility |
| `genesis/evaluation/registry.py` | Historical Reference | Experiment registry | `crates/genesis-training` | Yes (R5.2) | Keep for Phase 3 reproducibility |
| `genesis/library/reader.py` | Production Runtime (Legacy) | PDF/EPUB/TXT/MD extraction | `crates/genesis-library` | Yes (R1.1) | Yes (Rust reader is primary) |
| `genesis/library/chunker.py` | Production Runtime (Legacy) | Deterministic text chunking | `crates/genesis-library` | Yes (R1.1) | Yes (Rust chunker is primary) |
| `genesis/library/storage.py` | Production Runtime (Legacy) | SQLite + FTS5 knowledge store | `crates/genesis-library` | Yes (R1.2) | Yes (Rust storage is primary) |
| `genesis/telemetry/server.py` | Production Runtime (Legacy) | Python HTTP server & Chat Lab backend | `crates/genesis-server` | Yes (R6.1–R6.4) | Yes (Rust server is primary) |
| `genesis/telemetry/emitter.py` | Production Runtime (Legacy) | Telemetry event emitter | `crates/genesis-server` (`TelemetryHub`) | Yes (R6.2) | Yes |
| `genesis/telemetry/schemas.py` | Historical Reference | Telemetry event schemas | `crates/genesis-server` | Yes (R6.2) | Keep for schema reference |
| `genesis/telemetry/micro_runner.py` | Historical Reference | Phase 1 MicroMLP live runner | N/A (Phase 1) | N/A | Keep for Phase 1 Microscope Mode |
| `genesis/telemetry/transformer_runner.py` | Historical Reference | Phase 2 Transformer live runner | `crates/genesis-training` | Yes (R5.2) | Keep for Phase 2 reference |
| `genesis/benchmarks/cpu_bench.py` | Dev/Benchmark Only | Phase 1 NumPy CPU benchmark | N/A | N/A | Keep as benchmark reference |
| `genesis/benchmarks/transformer_perf_gate.py` | Dev/Benchmark Only | Phase 2 NumPy performance gate | N/A | N/A | Keep as benchmark reference |

---

## 3. Test Suite Audit (`tests/`)

All 14 Python test files (`52 passed` in `.venv/bin/pytest -q`) serve as **historical reference and parity regression tests**. None are required for the Rust runtime to operate, and they will be preserved until equivalent or superseded coverage is confirmed.

---

## 4. Conclusion for R7.1

- Zero hidden Python subprocesses exist in `crates/`.
- All core runtime capabilities (CLI, Library, BM25, Recall, Autograd, Tokenizer, Transformer, Training, Generation, HTTP Server, Telemetry, Chat Lab) have verified Rust equivalents.
- No files were deleted during R7.1.
