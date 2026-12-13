# Project Genesis — Rust-First Workspace Architecture (`R0`)

**Target Hardware Baseline:** Intel Core i3-2310M (AVX1 only, no AVX2/FMA/CUDA), 11 GiB RAM, CPU-only.  
**Design Principle:** Zero mandatory GPU/AVX2/FMA dependencies; optional GPU acceleration designed as a clean future backend trait.

---

## 1. Cargo Workspace Layout

```text
project-genesis/
├── Cargo.toml
└── crates/
    ├── genesis-core        # Shared errors, Provenance enums, config primitives
    ├── genesis-autograd    # Reverse-mode autograd & CPU tensor operations
    ├── genesis-tokenizer   # Lossless 256-byte BPE tokenizer
    ├── genesis-model       # Scalable Decoder-Only Transformer & MicroMLP
    ├── genesis-training    # AdamW, LR schedules, training loop, checkpoints
    ├── genesis-generation  # Autoregressive decoding & token telemetry
    ├── genesis-library     # Book reader, SQLite KnowledgeStore, BM25 retrieval
    ├── genesis-memory      # Working memory & long-term memory interfaces
    ├── genesis-cognitive   # Input firewall, uncertainty, recall & decision loop
    ├── genesis-server      # Local HTTP telemetry & Genesis Chat Lab backend
    └── genesis-cli         # `genesis` binary CLI
```

---

## 2. Execution Order (`R0–R7`)

- **R0:** Complete repository audit and Cargo workspace (Done).
- **R1:** Rust Document Reader (PDF/EPUB/TXT/MD) and SQLite KnowledgeStore.
- **R2:** M1.3 Rust Knowledge Indexing and Sparse BM25 Retrieval.
- **R3:** M1.4 Knowledge Recall Interface and `genesis library` CLI.
- **R4:** Rust Autograd, Byte-Level BPE Tokenizer, and Transformer.
- **R5:** Training, Generation, and Neural Architecture Evolution.
- **R6:** Rust Telemetry Server and Genesis Chat Lab integration.
- **R7:** Full parity verification and Python runtime retirement.
