# `tests/` — Automated Verification Suite

**Status:** Phase 1–2 Tests Active (`pytest`).

## Active Test Suites

- `test_autograd.py` — Central finite-difference (`float64`) gradient checks for elementwise, broadcasting, `matmul`, activations, losses, and vectorized Transformer primitives (`embedding_lookup`, `rsqrt`, `softmax`, `masked_fill`, `concatenate`, slicing)
- `test_micro_mlp.py` — Deterministic seed reproducibility, `xor` and `bigram` convergence, and `AdamW` decoupled weight decay checks
- `test_tokenizer.py` — Lossless pre-tokenization, 256-byte base UTF-8 round-trip (Unicode/emoji/whitespace), deterministic BPE merges, special tokens, and JSON save/reload parity
- `test_transformer.py` — `RMSNorm` and `RoPE` numerical gradient & relative-dot-product tests, full `DecoderOnlyTransformer` parameter gradient checks, causal mask anti-leakage, and `.npz` checkpoint parity
- `test_telemetry_and_server.py` — Microscope telemetry provenance (`weight_deltas == W_t - W_{t-1}`), path traversal safety, and HTTP/SSE API checks
- `test_transformer_training_and_arch_viz.py` — End-to-end BPE + Transformer training convergence, real Architecture Mode telemetry & causal attention checks, checkpoint reload generation parity, and server `/api/train-transformer` flow
- `test_cpu_bench.py` — Sanity verification of local CPU `matmul` and training benchmark outputs
