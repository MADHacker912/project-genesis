# Project Genesis — Rust Chat Lab Backend (`R6.3–R6.4`)

**Status:** Implemented & Verified (`POST /api/generate` in `crates/genesis-server`)

---

## 1. Chat Lab API Compatibility

- Preserves the `POST /api/generate` contract used by `dashboard/app.js` (`checkpoint_id`, `prompt`, `max_new_tokens`, `temperature`, `top_k`, `seed`, `stop_on_eos`, `auto_bos`, `show_token_probs`).
- Reuses `CachedCheckpoint` (`DecoderOnlyTransformer` + `ByteLevelBPETokenizer`) under `gen_exec_lock` to prevent concurrent generation corruption.
- Keeps the existing `dashboard/` frontend notice: the `125,248`-parameter model is an experimental story-continuation model, not a general-purpose conversational assistant.
