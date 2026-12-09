# Project Genesis — Evaluation Methodology & Phase 2 Gap Audit

**Phase:** Phase 3 (Milestone A — Pure-NumPy Evaluation Engine)  
**Primary Objective:** Measure generalization honestly without data leakage, random-batch variance, or inflated benchmarks.

---

## 1. Core Principles

1. **Split Before Tokenization or Windowing:** Documents are normalized (`whitespace + lowercase`), deduplicated via `deduplicate_documents`, and partitioned strictly into disjoint `train`, `validation`, and `test` document sets (`split_documents`) *before* training BPE merges (which fit strictly on `train_docs`) or building contiguous windows.
2. **Leakage Verification:** `assert_no_data_leakage` raises `DataLeakageError` if any normalized document overlaps across splits. Dataset manifests record SHA-256 checksums per split (`train_hash`, `val_hash`, `test_hash`, `dataset_hash`).
3. **Document-Boundary Integrity:** `evaluate_documents` evaluates each document independently without allowing context windows to cross `<|eos|>` boundaries from unrelated documents.
4. **Exact Token-Weighted Metrics:** Every target token in a split carries equal weight using numerically stable `float64` log-sum-exp cross-entropy (`cross_entropy_stats`), reporting exact:
   - Token-averaged cross-entropy loss (`nats`)
   - Perplexity ($\exp(\text{loss})$)
   - Top-1 token accuracy & Top-5 token accuracy
   - Mean predictive entropy and target probability
   - Out-of-training-support (OOTS) token frequency and mean loss
5. **Memory-Conscious Inference Context:** Evaluation runs under `genesis.autograd.tensor.no_grad()` (and `model.eval()` when applicable), cutting forward-pass traced peak memory allocation on the ThinkPad T420 (`2,031.9 KiB -> 985.1 KiB` on a `(1, 32)` `2L/d=64` probe forward pass).

---

## 2. Forensic Root-Cause Analysis of the Phase 2 Gap (`5.7843 -> 0.0725` vs `2.8665`)

Using `audit_legacy_nursery_run` against the saved `phase2_nursery_baseline` checkpoint (`121,152` params, `120` steps, `nursery` corpus):

| Split / Audit Slice | Exact Doc-Level Loss | Perplexity | Token Acc | OOTS Tokens | OOTS Mean Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Legacy Train (`70` docs / `5` unique lines)** | `0.1119` | `1.12` | `97.06%` | `0` | — |
| **Legacy Validation (`8` docs / `2` unique lines)** | `2.3837` | `10.84` | `63.27%` | `8` (`" "`, `"er"`) | `13.3576` |
| **Unseen Novel Test (`3` disjoint sentences)** | `5.1493` | `172.31` | `26.83%` | `6` | `10.1793` |

*(Note: Phase 2 `_evaluate_loss` sampled 2 random overlapping windows of `8 × 32` with RNG seed `999`, reporting `2.8665` at step 120 vs the exact full-split document loss of `2.3837`.)*

### Empirically Verified Causes

1. **Extreme Memorization Over-Parameterization Ratio:** Only `5` unique sentences (`1,904` duplicated target tokens = `~136` unique targets) were trained against `121,152` parameters (`~890` parameters per unique target token), repeated `14x` in data and sampled for `30,720` token updates (~`210` exposures per unique sentence).
2. **Validation Validation-Loss U-Curve After Step 60:** Logged telemetry shows validation loss bottomed at step `60` (`2.6811`, when train loss reached `0.2309`), then degraded monotonically across steps `80 -> 100 -> 120` (`2.8035 -> 2.8228 -> 2.8665`) as softmax logits sharpened (`99.87%` probability on memorized continuations, crushing plausible alternatives like `"the bird"` to `p = 0.0013` / `6.61` nats).
3. **Out-of-Training-Support (OOTS) BPE Subwords:** Out of `320` vocabulary entries, only `70` unique token IDs (`21.9%`) ever appeared in training targets. Two tokens appearing in validation (`" "` and `"er"`, from `"under"`) never occurred during training (`0` positive updates while softmax pushed unused logits negative), incurring `13.36` nats average loss (`~23%` of total validation loss from just `4.1%` of tokens).
4. **Partial Prefix Leakage Masking True Test Failure:** The legacy validation sentences reused verbatim prefixes (`"the cat sat on the warm mat."`, `"the dog ran to the"`), explaining `63.27%` accuracy on `legacy_val` while novel recombinations of the same vocabulary yielded `5.1493` loss (`172.31` perplexity — near random log-vocab baseline `ln(320) = 5.7683`).
5. **Zero Train/Eval Architecture Mismatch:** Phase 2 `DecoderOnlyTransformer` contains only `RMSNorm`, `RoPE`, `CausalSelfAttention`, and `SwiGLU` (zero dropout/BatchNorm), confirming no train/eval forward divergence existed.

---

## 3. CLI Usage

```bash
.venv/bin/genesis evaluate \
  --checkpoint-dir checkpoints/phase2_nursery_baseline/latest \
  --corpus compositional \
  --seed 42
```
