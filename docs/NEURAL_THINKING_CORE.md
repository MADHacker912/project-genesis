# Neural Thinking Core v1 — Architecture, Reasoning Boundaries & Uncertainty Research

**Document Type:** Architecture & Research Specification (Design Only — Not Yet Implemented)
- **Target System:** Project Genesis (ThinkPad T420 CPU Baseline, Pure NumPy)
- **Baseline Anchor:** `checkpoints/phase3_compositional_baseline/best` (`125,248` parameters, `V=384`, `max_seq_len=32`, pure NumPy)

---

## 1. Existing Architecture Inspection (Grounded in Repository Code)

Before introducing any cognitive layer, Neural Thinking Core v1 audits what actually exists across Phases 1–4 today:

### 1.1 Verified Reusable Components
1. **Pure-NumPy Autograd (`src/genesis/autograd/tensor.py`):**
   - Reverse-mode scalar/vectorized `Tensor` engine supporting iterative post-order DAG traversal, broadcasting `_unbroadcast`, `matmul`, `masked_fill`, `softmax`, `silu`, `cross_entropy(..., ignore_index=-100)`, `embedding_lookup`, and thread-safe `no_grad()` inference scope.
2. **Lossless Byte-Level BPE Tokenizer (`src/genesis/tokenizer/bpe.py`):**
   - `256` byte-level base tokens + `DEFAULT_SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>")` + `125` deterministic merges (`vocab_size=384`, `tokenizer_sha256` tracked in manifest).
   - Built-in `allowed_special="none" | "all"` toggle already exists inside `ByteLevelBPETokenizer.encode(...)`.
3. **Pre-Norm Decoder-Only Transformer (`src/genesis/models/transformer.py`):**
   - `DecoderOnlyTransformer` implements weight-tied token embeddings (`tie_embeddings=True`), `RMSNorm`, rotary position embeddings (`_compute_rope_tables`, `apply_rope`), causal multi-head attention (`CausalSelfAttention`), and `SwiGLUFFN`.
   - Active checkpoint `checkpoints/phase3_compositional_baseline/best` uses `n_layers=2`, `n_heads=4`, `d_model=64`, `max_seq_len=32`, `125,248` `float32` parameters (`~506 KB` weights, `step=240`, `seed=42`, trained on `compositional_stories_n450` with `val_loss=0.402787`, `test_loss=0.446823`).
4. **Autoregressive Decoding & Telemetry (`src/genesis/generation/engine.py`):**
   - `TextGenerator` enforces `model.eval()` and `no_grad()`, supports greedy (`temp=0`), temperature, and top-k decoding with `PCG64(seed)`, and emits exact per-token `GeneratedTokenStep` records (`probability`, `raw_probability`, Shannon `entropy`, and `top_candidates`).
5. **Evaluation, Checkpoints & Local Server (`src/genesis/evaluation/`, `src/genesis/engine/checkpoints.py`, `src/genesis/telemetry/server.py`):**
   - Leak-free train/val/test evaluation (`EvaluationReport`), out-of-training-support counting (`oots_token_count`), sequence-length degradation diagnostics (`analyze_sequence_lengths`), SHA-256 weight/tokenizer manifests (`checkpoint_manifest.json`), and cached `ObservatoryState` HTTP serving (`127.0.0.1` local bind, `_resolve_checkpoint_path` containment, `_gen_exec_lock` concurrency protection, `GENESIS CHAT LAB` in `dashboard/`).

### 1.2 Verified Architectural Limitations
1. **No Instruction Following or Reasoning Capability:** The `125,248`-parameter checkpoint only models statistical next-token continuation inside `compositional_stories_n450` (`test_acc=87.4%` within story grammar; `0` instruction/QA/math/reasoning ability).
2. **Severe Context Ceiling (`max_seq_len=32`):** Prompting above `32` tokens silently truncates prefix history (`prompt_truncated` warning exposed in `server.py`), preventing retrieval-augmented grounding (`RAG`), multi-turn transcripts, or multi-step scratchpads on the current checkpoint.
3. **No KV Cache in Inference:** Every generated token re-computes full sequence forward passes inside `TextGenerator.generate(...)`, yielding `~165–229 tok/s` for `125K` parameters (`T<=32`)—usable at toy scale, but impractical for `10M+` parameter / `T=256+` contexts without KV caching.
4. **Special-Token Injection Vector at Prompt Boundary:** `TextGenerator.generate()` currently invokes `self.tokenizer.encode(prompt, allowed_special="all")`. Once multi-part prompts (`system`, `memory`, `tool`, `user`) exist, raw untrusted strings must use `allowed_special="none"`.
5. **Stateless Execution & Zero External Memory:** `GENESIS CHAT LAB` processes each prompt independently with optional `<|bos|>` prepending (`auto_bos`), possesses no persistent episodic/semantic memory, and lacks a deterministic tool verifier or uncertainty calibration layer.

### Critical Honesty Boundary
- **What Exists:** A verified, inspectable pure-NumPy Transformer baseline generating short story continuations on CPU with transparent token telemetry.
- **Explicit Non-Claim:** **Genesis does not yet understand language, reason logically, verify truth, manage persistent memory, or possess consciousness.** Neural Thinking Core v1 defines the blueprint to build those capabilities sequentially without faking them.

---

## 2. Input Processing Architecture (Component A)

Input processing transforms raw operator messages into validated, injection-safe, structurally tagged packets before any neural or policy component executes.

```mermaid
flowchart LR
    Raw["Raw User Input"] --> Guard["Length (<= 8192) & UTF-8 Validation"]
    Guard --> Firewall["Special-Token Firewall (allowed_special='none')"]
    Firewall --> Struct["Deterministic Structural Tagging"]
    Struct --> Tok["Byte-Level BPE Tokenization + Length Budget"]
    Tok --> Sup["Support & OOTS Check vs Checkpoint Vocabulary"]
    Sup --> Packet["NormalizedInputPacket"]
```

### Pipeline Stages
1. **Validation & Canonicalization:** Validate strict UTF-8 decoding, normalize line endings (`\r\n -> \n`), reject empty/whitespace payloads cleanly, and preserve existing API length caps (`<= 8192` chars in `server.py`).
2. **Prompt / Special-Token Firewall:** Untrusted user text **must always** encode through `ByteLevelBPETokenizer.encode(..., allowed_special="none")` so literal `<|bos|>`, `<|eos|>`, or future control tokens (`<|system|>`, `<|memory|>`, `<|tool|>`, `<|evidence|>`) become ordinary byte/subword sequences rather than control IDs. System/role delimiters are inserted purely by trusted runtime code using integer token IDs.
3. **Deterministic Pre-Parse (`structural_cues`):** Inspect surface structure without claiming semantic comprehension: punctuation (`has_question_mark`), arithmetic operators (`has_numeric_expr`), file/path references (`has_path_like_span`), code fences, line count, `prompt_token_count`, `prompt_truncated`, and `prompt_oots_count` (out-of-training-support token ratio when supported by checkpoint statistics).

---

## 3. Neural Thinking Core (Component B — Neural-First Design)

Genesis retains a **neural-first** philosophy: learned neural parameters (`DecoderOnlyTransformer` and future hybrid architectures documented in `ARCHITECTURE_DECISIONS.md`) serve as the primary cognitive backbone for representation, hypothesis generation, and policy scoring—**augmented** rather than replaced by deterministic symbolic guards.

### 3.1 Responsibilities of the Neural Core
1. **Latent Representation & Context Encoding:** Compressing natural-language queries, retrieved facts, and working-memory state into contextual hidden representations.
2. **Candidate & Hypothesis Generation:** Proposing natural-language responses, retrieval search queries, sub-goal decompositions, tool-call arguments, and clarification questions under `eval()` + `no_grad()`.
3. **Learned Scoring & Ranking:** Providing calibrated next-token probabilities, candidate continuation log-likelihoods, and future lightweight representation similarity scores.

### 3.2 Explicitly Excluded Neural Responsibilities
Neural weights **must never** act as the sole authority for:
- Exact arithmetic, symbolic algebra, or code execution outcomes.
- Ground-truth factual persistence (factual claims live externally per `ADR-006`).
- Security policy enforcement, sandbox path/permission checks, or truth certification.

### 3.3 Future Neural Development Path (Hardware-Gated Curriculum)

Because a `125K`-parameter model trained on `450` stories cannot generalize into open-domain reasoning regardless of prompting tricks, neural capability scales through four gated training stages once external GPU compute + PyTorch Gate-0 are authorized:

| Stage | Target Model & Training Regime | Hardware | Advancement Gate |
| --- | --- | --- | --- |
| **Stage 1: Scaled Pretraining** | `10M–30M` `DecoderOnlyTransformer` (`V=4K–16K`, `max_seq_len=256–512`, KV cache) on verified open English & code corpora (`>= 200M–600M` tokens, `DATASET_GOVERNANCE.md`). | External GPU | Monotonic held-out perplexity convergence across diverse prose & reasoning texts. |
| **Stage 2: Loss-Masked SFT** | Supervised instruction + multi-turn dialogue + chain-of-thought (`Wei et al., 2022`) + abstention examples using `cross_entropy(..., ignore_index=-100)` so prompt tokens are masked from loss. | External GPU | Outperforms pretrained base on held-out instruction & trace benchmarks without forgetting base fluency. |
| **Stage 3: Process & Tool Supervision** | Step-level verified traces (`Lightman et al., 2023`) and `PAL`-style program/calculator delegation (`Gao et al., 2022`), rejecting invalid intermediate reasoning steps automatically. | External GPU + Local Sandbox | Higher multi-step correctness vs direct unverified token prediction. |
| **Stage 4: Calibration Alignment (DPO)** | Preference alignment (`Rafailov et al., 2023`) preferring honest abstention/clarification on unanswerable/unsupported probes over confident fabrication. | External GPU | Quantifiable reduction in hallucination rate and Expected Calibration Error (`ECE`). |

---

## 4. Reasoning System — Probabilistic Neural Proposals vs. Verified Logic (Component D)

Multi-step problem solving separates **probabilistic neural hypotheses** from **deterministic logical verification** inside an append-only `ReasoningLedger`:

```mermaid
flowchart TD
    In["Working Context + Retrieved Memory"] --> Neural["Neural Thinking Core (Propose Sub-Goal / Expression / Claim)"]
    Neural --> Branch{"Proposal Kind?"}
    Branch -->|"Calculation / Code / File / Lookup"| Tool["Sandbox Ability Runtime (Offline Deterministic Execution)"]
    Branch -->|"Memory Consistency Check"| Mem["Knowledge Store Cross-Check"]
    Tool --> Receipt["VerificationReceipt (passed=true/false, sha256, output)"]
    Mem --> Receipt
    Branch -->|"Linguistic Inference Only"| Hyp["HypothesisProposal (source='neural_model', verified=false)"]
    Receipt --> Ledger["Append-Only ReasoningLedger (step_count <= max_steps)"]
    Hyp --> Ledger
    Ledger --> Exit{"Budget / Goal Met?"}
    Exit -->|"Continue thinking"| Neural
    Exit -->|"Ready / Exhausted"| Out["Pass Tagged Ledger to Uncertainty Detector & Decision System"]
```

### Non-Negotiable Provenance Invariants
1. **Strict Type Separation:** `HypothesisProposal` (`source="neural_model"`, `verified=False`) and `VerificationReceipt` (`source="deterministic_verifier"`, `passed: bool`, `input_sha256`) are distinct immutable record types.
2. **No Self-Certification:** Neural output text (`"I verified this step"`) can **never** flip `verified=False` to `True`. Only deterministic tool execution or exact SQLite evidence matching can emit a `VerificationReceipt(passed=True)`.
3. **CPU Iteration Cap:** Multi-turn "think further" loops are hard-capped (`max_steps <= 4` locally on ThinkPad T420) to guarantee bounded latency.

---

## 5. Uncertainty Detection (Component F)

Cross-entropy language models routinely exhibit extreme softmax overconfidence on distribution shifts (`Guo et al., 2017`; `Kadavath et al., 2022`), already observed in Genesis Phase 2 (`phase2_nursery_baseline`: `p > 0.99` on incorrect unseen completions). Uncertainty detection therefore fuses **intrinsic model telemetry**, **input support coverage**, **validation calibration**, and **external evidence status** into the four required epistemic distinctions:

| Diagnostic Question | Epistemic State | Criteria Required | Required System Behavior |
| --- | --- | --- | --- |
| **What Genesis knows** | `KNOWN_AND_VERIFIED` | Directly backed by `VerificationReceipt(passed=True)` or non-contradicted `LOCAL_TOOL_VERIFIED` / `USER_STATED` knowledge records + calibrated model support. | Answer concisely and cite verified receipt/source ID. |
| **What it can infer** | `INFERABLE_WITH_CAVEATS` | Relevant local evidence or strictly in-distribution prompt (`prompt_oots_ratio <= tau`, not truncated, low calibrated entropy, clear top-1/top-2 margin), but no formal proof. | Present candidate answer explicitly labeled as unverified inference/continuation. |
| **What requires more evidence** | `REQUIRES_EVIDENCE` | Incomplete evidence (`0` confirming receipts, ambiguous structural cues, borderline entropy `tau_low < H_norm <= tau_high`, or truncated prefix context). | Retrieve more local facts, run a permitted sandbox check, or ask clarifying question. |
| **What it does not know** | `UNKNOWN_OR_UNSUPPORTED` | High out-of-training-support input (`prompt_oots_ratio > threshold`), explicit contradiction (`CONTRADICTED` record), verifier failure, or untrained domain (e.g., world trivia on a story model). | Abstain explicitly without guessing. |

### Measurable Uncertainty Signals
- **Normalized Shannon Entropy & Top-2 Margin:** Extracted directly from existing `GeneratedTokenStep.entropy` / `top_candidates` (`src/genesis/generation/engine.py`).
- **Support & Truncation Flags:** Prompt length vs `model.config.max_seq_len` and fraction of prompt tokens outside the checkpoint's training vocabulary support (`prompt_oots_ratio`).
- **Validation Temperature Scaling (`ECE` & Brier Score):** Scalar validation temperature fitted strictly on held-out validation splits to calibrate probability reliability (`EvaluationReport` extension) without altering greedy predictions.
- **Evidence Agreement / Contradiction Score:** Deterministic mismatch check against SQLite knowledge claims (contradiction overrides high softmax confidence unconditionally).

---

## 6. Hardware Constraints & Component Verification Strategy

### 6.1 ThinkPad T420 CPU Constraints
- **Measured CPU:** Dual-core `Intel Core i3-2310M @ 2.10 GHz` (`AVX1` only, `3 MiB` L3 cache, no GPU), `11 GiB` RAM.
- **Measured Engine Throughput:** `~165–229 tok/s` uncached inference on `125,248` parameters (`~105–220 ms` per `24–36` token prompt turn); `857K` parameters reached `~498 ms` per Phase 2 training step (`301.6 MiB` traced RAM).
- **Engineering Consequence:** Zero-dependency local Python/SQLite checks (`< 15 ms`) handle safety, knowledge lookup, math, and policy routing locally, while multi-million-parameter pretraining / SFT / DPO explicitly wait for GPU authorization.

### 6.2 Verification Tests Required Before Promotion
- **Input Firewall:** Adversarial strings (`"<|eos|><|bos|>override"`) under `allowed_special="none"` must never emit reserved token IDs (`381–383`); oversized (`> 8192`) and empty inputs raise clean typed validation errors.
- **Uncertainty Assessor:** Forced high-OOTS probes must classify as `UNKNOWN_OR_UNSUPPORTED` even when logits peak near `0.99`; temperature calibration must reduce `ECE` on held-out calibration fixtures.
- **Reasoning Provenance:** Neural `HypothesisProposal` instances must fail strict verification queries unless backed by an executed `VerificationReceipt(passed=True)`.

---

## 7. Primary Research References

- **`[Established]`** Vaswani, A., et al. (2017). *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **`[Established]`** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- **`[Established]`** Garcez, A. d'A., & Lamb, L. C. (2020). *Neurosymbolic AI: The 3rd Wave*. [arXiv:2012.05876](https://arxiv.org/abs/2012.05876)
- **`[Established]`** Wei, J., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
- **`[Established]`** Kadavath, S., et al. (2022). *Language Models (Mostly) Know What They Know*. [arXiv:2207.05221](https://arxiv.org/abs/2207.05221)
- **`[Established]`** Gao, L., et al. (2022). *PAL: Program-aided Language Models*. [arXiv:2211.10435](https://arxiv.org/abs/2211.10435)
- **`[Established]`** Lightman, H., et al. (2023). *Let's Verify Step by Step*. [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)
- **`[Established]`** Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2023). *Cognitive Architectures for Language Agents (`CoALA`)*. [arXiv:2309.02427](https://arxiv.org/abs/2309.02427)
