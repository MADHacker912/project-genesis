# Project Genesis — Rust Decoder-Only Transformer (`R4.3`)

**Status:** Implemented & Verified (`crates/genesis-model/src/lib.rs`)

---

## 1. Architecture & Numerical Parity

- **Pre-Norm Decoder-Only Transformer**: Token embeddings (`tie_embeddings`), `RMSNorm`, rotary position embeddings (`RoPE`), causal multi-head self-attention, and `SwiGLUFFN`.
- **Configuration-Driven Scaling**: No fixed `125,248`-parameter ceiling (`n_layers`, `n_heads`, `d_model`, `max_seq_len`, `vocab_size`, `d_ff` all configurable and validated).
- **Verified Python Parity**: On `checkpoints/phase3_compositional_baseline/best` (`"<|bos|>the young owl"`), Rust `DecoderOnlyTransformer::forward()` matches Python's top-5 token IDs (`[272, 346, 117, 265, 101]`) and logits (`[9.07519, 5.01801, 3.46922, 3.25284, 3.09616]`) within `< 1e-3`.
