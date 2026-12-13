# Project Genesis — Python Runtime Retirement (R7)

**Date:** 2026-12-13  
**Status:** Rust is now the primary and independently operational runtime.

## 1. What Was Retired as Primary Runtime
- Python CLI (`genesis.cli`) -> Replaced by `crates/genesis-cli` (`target/release/genesis`)
- Python Document Reader & Chunker (`genesis.library.reader`, `chunker`) -> Replaced by `crates/genesis-library`
- Python KnowledgeStore (`genesis.library.storage`) -> Replaced by `crates/genesis-library`
- Python Generation Engine (`genesis.generation.engine`) -> Replaced by `crates/genesis-generation`
- Python HTTP Server & Chat Lab Backend (`genesis.telemetry.server`, `emitter`) -> Replaced by `crates/genesis-server`

## 2. What Remains & Why
- `src/genesis/` and `tests/` (`52 passed` in `.venv/bin/pytest -q`) are **retained as historical reference and numerical/parity regression tests** for Phases 1–4.
- Zero Python subprocesses or `.venv` dependencies are required by the Rust workspace (`crates/`).

## 3. Clean-Environment Verification
- Verified `cargo test --workspace -q` and `./target/release/genesis --help` with `VIRTUAL_ENV` and `PYTHONPATH` unset and `.venv` excluded from `PATH`.
- Release binary (`target/release/genesis`): `3.0M`, `0.00s` startup, `3224KB` max RSS.
