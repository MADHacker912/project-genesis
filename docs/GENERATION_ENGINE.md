# Project Genesis — Autoregressive Generation Engine (Phase 3)

**Package:** `src/genesis/generation/`  
**CLI:** `genesis generate --checkpoint <checkpoint_path>`  
**Model Provenance:** 100% independently trained pure-NumPy `DecoderOnlyTransformer` + `ByteLevelBPETokenizer` checkpoints (zero external APIs, zero pretrained weights).

---

## 1. Architecture & Decoding Modes

[`TextGenerator`](../src/genesis/generation/engine.py) executes uncached causal decoding inside `model.eval()` and `genesis.autograd.tensor.no_grad()`, truncating sliding context windows safely to `model.config.max_seq_len` when prompts + completions exceed the window.

Supported decoding controls (`GenerationConfig`):
- **Greedy decoding (`temperature = 0.0`):** Deterministic `argmax` next-token selection while exposing raw softmax probabilities and top-k candidate distributions for inspection.
- **Temperature sampling (`temperature > 0.0`):** Divides raw `float64` logits by `temperature` prior to numerically stabilized softmax sampling with an isolated `PCG64(seed)` RNG.
- **Top-k filtering (`top_k >= 1`):** Masks all tokens outside the `top_k` highest logits (`-inf`) before softmax renormalization.
- **EOS & Length Bounds:** Stops immediately when `tokenizer.eos_token_id` is emitted (`stop_reason="eos"`) unless `--no-eos` is supplied, or upon reaching `max_new_tokens` (`stop_reason="max_length"`).
- **Per-Token Telemetry:** Records `token_id`, `token_text`, `probability`, `raw_probability`, predictive Shannon entropy (`nats`), and `top_candidates` at each decoding step.

---

## 2. Genuine Examples from Pure-NumPy Checkpoints

From a `125,248`-parameter pure-NumPy Transformer trained for `240` steps on `compositional_stories_n450` (`best_step=240`, `train_loss=0.4458`, `val_loss=0.4028`, `test_loss=0.4468`, `test_acc=87.4%`, `test_ppl=1.56`):

| Strategy | Seed | Prompt | Decoded Output | Stop Reason | Speed (T420 CPU) |
| --- | ---: | --- | --- | --- | ---: |
| Greedy (`T=0.0`) | 42 | `<|bos|>the small cat` | `<|bos|>the small cat stepped softly around the quiet pond behind the stone wall and found fresh water shining beside the ` | `max_length` (36 tok) | `130.5 tok/s` |
| Greedy (`T=0.0`) | 42 | `<|bos|>the young owl` | `<|bos|>the young owl glided silently past the cedar gate beside the silver river and watched the silver moon rise above the pines` | `max_length` (36 tok) | `62.4 tok/s` |
| Sampling (`T=0.7, top_k=5`) | 101 | `<|bos|>the swift fox` | `<|bos|>the swift fox leaped briskly over the mossy log near the clear stream and found fresh water sh` | `max_length` (36 tok) | `100.0 tok/s` |
| Sampling (`T=0.7, top_k=5`) | 202 | `<|bos|>the swift fox` | `<|bos|>the swift fox leaped briskly along the stony path toward the warm cabin before golden daylight warmed the sleepy forest.<|eos|>` | `eos` (36 tok) | `99.6 tok/s` |

*Scope note: Outputs reflect statistical next-token patterns learned strictly from the bounded `315`-sentence compositional story dataset (`compositional_stories_n450`), not open-domain reasoning or human-level intelligence. Interactive browser continuation with model caching and token inspection is documented in [`CHAT_DASHBOARD.md`](CHAT_DASHBOARD.md).*

---

## 3. CLI Examples

```bash
# Deterministic greedy completion
.venv/bin/genesis generate \
  --checkpoint checkpoints/phase3_compositional_baseline/best \
  --prompt "<|bos|>the young owl" \
  --max-tokens 40

# Reproducible temperature + top-k sampling with per-token probability inspection
.venv/bin/genesis generate \
  --checkpoint checkpoints/phase3_compositional_baseline/best \
  --prompt "<|bos|>the swift fox" \
  --max-tokens 40 \
  --temperature 0.7 \
  --top-k 5 \
  --seed 202 \
  --show-probs
```
