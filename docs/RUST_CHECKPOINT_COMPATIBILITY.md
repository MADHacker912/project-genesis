# Project Genesis — Rust Checkpoint Compatibility (`R4.3`)

**Status:** Implemented & Verified (`DecoderOnlyTransformer::load_checkpoint`)

---

## 1. Direct NPZ + JSON Loading

- `DecoderOnlyTransformer::load_checkpoint()` reads `config.json` and `weights.npz` directly in pure Rust (`zip` + `parse_npy_f32`) without requiring Python or external conversion scripts.
- Preserves original `checkpoints/phase3_compositional_baseline/best` (`125,248` `float32` parameters) untouched.
