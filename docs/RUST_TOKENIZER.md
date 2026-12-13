# Project Genesis — Rust Byte-Level BPE Tokenizer (`R4.2`)

**Status:** Implemented & Verified (`crates/genesis-tokenizer/src/lib.rs`)

---

## 1. Implemented Capabilities

- Loads existing Python `tokenizer.json` checkpoints (`checkpoints/phase3_compositional_baseline/best/tokenizer.json`, `vocab_size=384`, `125` merges, `<|pad|>`, `<|bos|>`, `<|eos|>`).
- Lossless 256-byte UTF-8 base vocabulary + deterministic BPE merge rank encoding.
- `AllowedSpecial::None` (injection-safe for untrusted user text) and `AllowedSpecial::All` (trusted system framing).
- Verified round-trip across ASCII, Unicode/emoji, Hinglish, punctuation, newlines, and empty strings.
