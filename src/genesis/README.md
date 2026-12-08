# `src/genesis/` — Source Package

**Status:** Phase 2 Implemented (Pure NumPy).

## Active Modules

- `autograd/` — Pure-Python/NumPy reverse-mode `Tensor` autograd engine (`matmul`, `embedding_lookup`, `reshape`, `swapaxes`, slicing, `concatenate`, `masked_fill`, `sqrt`, `rsqrt`, `softmax`, `silu`, `cross_entropy`)
- `tokenizer/` — From-scratch lossless UTF-8 `ByteLevelBPETokenizer` with 256 byte base tokens, deterministic merges, special tokens, and JSON serialization
- `models/` — `MicroMLP` + deterministic toy tasks (`xor`, `circle`, `bigram`) and `DecoderOnlyTransformer` (`RMSNorm`, `RoPE`, `CausalSelfAttention`, `SwiGLUFFN`, tied embeddings, `.npz` checkpoints, autoregressive `generate()`)
- `engine/` — From-scratch `SGD`, `AdamW`, `clip_grad_norm`, and `cosine_lr` schedules
- `benchmarks/` — Local CPU GFLOP/s benchmark (`cpu_bench.py`) and Phase 2 Transformer Performance Gate (`transformer_perf_gate.py`)
- `telemetry/` — Zero-fake-data telemetry schemas (`microscope` & `architecture`), JSONL emitter, training runners, and pure-stdlib HTTP+SSE server
- `cli.py` — CLI (`bench-cpu`, `bench-transformer-gate`, `train-micro`, `train-transformer`, `sample-transformer`, `serve-dashboard`, `check-torch`)

## Planned Modules (Phase 3+)

- `data/` — Dataset curation, deduplication, and sharded binary token loaders (Phase 3)
- `memory/` — Persistent episodic/semantic retrieval store (Phase 5)
- `continual/` — Candidate validation, replay mixing, regression gates, and rollback manager (Phase 8)
