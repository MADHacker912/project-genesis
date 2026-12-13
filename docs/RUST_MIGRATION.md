# Project Genesis — Python-to-Rust Migration Map (`R0`)

**Status:** R0 Complete (Cargo Workspace Initialized; Python Runtime Preserved Until R7 Parity)

---

## 1. Existing Python Components → Target Rust Crates

| Python Module (`src/genesis/`) | Target Rust Crate | Migration Milestone |
| --- | --- | --- |
| `autograd/tensor.py` | `crates/genesis-autograd` (`lib.rs`) | **R4.1 Complete** |
| `tokenizer/bpe.py` | `crates/genesis-tokenizer` (`lib.rs`) | **R4.2 Complete** |
| `models/micro_mlp.py`, `models/transformer.py` | `crates/genesis-model` (`lib.rs`) | **R4.3 Complete** |
| `engine/optimizers.py`, `schedules.py`, `checkpoints.py` | `crates/genesis-training` (`lib.rs`) | **R5.2 & R5.4 Complete** |
| `generation/engine.py` | `crates/genesis-generation` (`lib.rs`) | **R5.3 Complete** |
| `evaluation/*`, `benchmarks/*` | `crates/genesis-training` + `genesis-core` | R5 / R7 |
| `library/reader.py`, `chunker.py` | `crates/genesis-library` (`reader.rs`, `chunker.rs`) | **R1.1 Complete** |
| `library/storage.py` | `crates/genesis-library` (`storage.rs`) | **R1.2 Complete** |
| *(M1.3 Sparse BM25)* | `crates/genesis-library` (`bm25.rs`) | **R2 Complete** |
| *(Phase 5 design)* Short/long-term memory | `crates/genesis-memory` | R1 / R3 |
| *(M1.4 Recall & CLI)* | `crates/genesis-cognitive`, `crates/genesis-cli` | **R3 Complete** |
| `telemetry/server.py`, `emitter.py`, `*_runner.py` | `crates/genesis-server` (`lib.rs`) | **R6 Complete** |
| `cli.py` | `crates/genesis-cli` | R3 / R6 |
| `dashboard/` (HTML/CSS/JS) | Reused unchanged | R6 |
