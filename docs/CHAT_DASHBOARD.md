# Project Genesis — Experimental Chat Dashboard (`GENESIS CHAT LAB`)

**Interface:** `GENESIS CHAT LAB` tab inside the Project Genesis Neural Observatory  
**Default Local Bind:** `http://127.0.0.1:8420` (pure-stdlib Python server + pure-NumPy inference)  
**Default Model Checkpoint:** `checkpoints/phase3_compositional_baseline/best` (`125,248` parameters, step `240`)

---

## 1. Honest Scope & Expected Behavior

> **Notice:** Experimental model: trained on a small English story corpus. Responses are text continuations, not reliable conversational answers.

- **Zero External APIs & Zero Pretrained Weights:** Every token is decoded strictly from local pure-NumPy checkpoint weights trained from scratch in Project Genesis (`DecoderOnlyTransformer` + `ByteLevelBPETokenizer`).
- **Stateless Prompt Processing:** Each submitted message runs independently on the active checkpoint without fabricated multi-turn memory, hidden system prompts, or injected conversational personas. Visible turns exist purely to organize your experiment session cleanly.
- **Explicit BOS Provenance:** When **Auto-prepend `<|bos|>`** is enabled and the tokenizer defines `<|bos|>`, raw prompts not already beginning with `<|bos|>` automatically receive it before tokenization — and the **Generation Inspector** visibly displays both `raw_input` and `effective_prompt` (`auto_bos_applied: yes/no`).

---

## 2. Launching and Using Chat Lab

1. Start the Neural Observatory locally:
   ```bash
   .venv/bin/genesis serve-dashboard --host 127.0.0.1 --port 8420
   ```
2. Open `http://127.0.0.1:8420` in your browser and select the **`GENESIS CHAT LAB`** tab (existing **Microscope Mode**, **Architecture Mode**, and **Eval & Gen** tabs remain intact).
3. Verify the **Generation Settings** sidebar points to your checkpoint (defaults automatically to `phase3_compositional_baseline/best` when present).
4. Adjust decoding parameters if desired:
   - **Temperature (`0.0 – 2.5`):** `0.0` uses deterministic greedy decoding; `0.7` (default) samples smoothly from learned continuations.
   - **Top-K (`0 – vocab_size`):** `5` (default) restricts sampling to top-5 probable tokens; `0` disables Top-K filtering.
   - **Max New Tokens (`1 – 96`):** Upper bound on generated tokens per prompt.
   - **Random Seed:** Reproducible `PCG64` seed for repeatable sampling runs.
   - **Auto-prepend `<|bos|>` / Stop on `<|eos|>` / Show token probabilities:** Controls prefix BOS insertion, `<|eos|>` termination, and per-token telemetry capture.
5. Type a story prompt cleanly (`Enter` sends, `Shift + Enter` inserts a newline) or click a starter chip (`the small cat`, `the young owl`, `the swift fox`, `a calm bear walked`).
6. Use **Inspect** on any response bubble (or click tokens inside **Generation Inspector**) to inspect parameter count, warm/cold cache status, latency, `tokens/sec`, stop reason, context window usage (`max_seq_len=32`), token softmax probability, Shannon entropy, and Top-5 candidate predictions.
7. Use **New Session** or **Clear Conversation** to reset local UI turns cleanly (`Session #N`). Chat prompts are held strictly in browser memory for display and never logged to disk or transmitted externally.

---

## 3. Architecture & Measured T420 CPU Performance

- **Thread-Safe LRU Checkpoint Cache (`ObservatoryState._get_cached_generator`):** Caches up to `4` `TextGenerator` instances keyed cleanly by `(checkpoint_id, weights_mtime, tokenizer_mtime)` so repeated chat requests avoid reloading `.npz` weights from disk.
- **Overlapping Request Guard:** A non-blocking execution lock prevents simultaneous CPU generation calls (`HTTP 409 Conflict` if a request is already running), paired with UI send-button locking.
- **Measured HTTP Latency (`checkpoints/phase3_compositional_baseline/best`, `36` tokens on ThinkPad T420 CPU):**
  - **Cold Load Request (`cache_hit=False`):** `218.1 ms` HTTP wall time (`184.61 ms` decode / `195.0 tok/s`).
  - **Warm Cached Requests (`cache_hit=True`):** `219.1–221.8 ms` HTTP wall time (`213.76–217.01 ms` decode / `165.9–168.4 tok/s`, `~5 ms` HTTP overhead).
