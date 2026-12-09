# Neural Thinking Core v1 — Neural Architecture, Reasoning Boundaries & Uncertainty Research

**Document Type:** Architecture & Research Specification (Design Only — Not Yet Implemented)  
**Target System:** Project Genesis (ThinkPad T420 CPU Baseline, Pure NumPy)  
**Baseline Anchor:** `checkpoints/phase3_compositional_baseline/best` (`125,248` parameters, `V=384`, `max_seq_len=32`)

---

## 1. Empirical Starting Point (Grounded in Actual Code)

Before specifying cognitive layers, Neural Thinking Core v1 anchors strictly to what exists today in the repository:

1. **Tokenization ([`src/genesis/tokenizer/bpe.py`](../src/genesis/tokenizer/bpe.py)):** `ByteLevelBPETokenizer` operates on `256` lossless UTF-8 byte tokens, `DEFAULT_SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>")`, and deterministic merges (`125` learned merges in the current `vocab_size=384` checkpoint). User-facing strings can be encoded safely with `allowed_special="none"` to neutralize special-token spoofing, or `"all"` strictly at trusted system-framing boundaries.
2. **Neural Core ([`src/genesis/models/transformer.py`](../src/genesis/models/transformer.py)):** `DecoderOnlyTransformer` implements a Pre-Norm Transformer (`tok_emb` weight-tied to LM head, `RMSNorm`, `apply_rope`, `CausalSelfAttention`, `SwiGLUFFN`, optional residual dropout). Currently loaded checkpoint `phase3_compositional_baseline/best` has `n_layers=2`, `n_heads=4`, `d_model=64`, `max_seq_len=32`, `125,248` `float32` parameters (`~495 KiB` on disk), trained purely on `compositional_stories_n450` (`test_loss=0.4468`, `test_acc=87.4%`, `test_ppl=1.56` inside that bounded story grammar).
3. **Decoding & Telemetry ([`src/genesis/generation/engine.py`](../src/genesis/generation/engine.py)):** `TextGenerator` executes autoregressive inference under `model.eval()` and `genesis.autograd.tensor.no_grad()`, returning `GenerationResult` with exact `GeneratedTokenStep` records (`probability`, `raw_probability`, Shannon `entropy`, and `top_candidates`) at `~165–213 tok/s` cached on the local i3-2310M CPU.
4. **Evaluation & Provenance ([`src/genesis/evaluation/`](../src/genesis/evaluation/__init__.py)):** `EvaluationReport` and `compute_dataset_statistics` measure leak-free split loss, perplexity, out-of-training-support (`oots_token_count`) occurrences, and context-length degradation (`analyze_sequence_lengths`), backed by `checkpoint_manifest.json` SHA-256 verification ([`checkpoints.py`](../src/genesis/engine/checkpoints.py)).

### Critical Honesty Boundary
- **Current Capability:** The existing `125,248`-parameter model performs statistical next-token continuation over short English compositional story syntax within a `32`-token sliding window.
- **Explicit Non-Claim:** **The existing Phase 3/4 model cannot reason, verify truth, follow multi-step instructions, perform reliable arithmetic, or recall conversation state.** Observing coherent story grammar in `GENESIS CHAT LAB` reflects narrow distributional fit inside `compositional_stories_n450` — never cognitive understanding.

---

## 2. Input Processing Architecture

Input processing converts raw human or system strings into sanitized, typed packets before reaching the Neural Thinking Core or Decision Controller.

```mermaid
flowchart LR
    Raw["Raw Text Input"] --> Guard["Length + UTF-8 Validation"]
    Guard --> Sanitize["Special Token Firewall (allowed_special=none for raw text)"]
    Sanitize --> Struct["Structural Analyzer (question / command / math / prose / empty)"]
    Struct --> Tok["ByteLevelBPETokenizer.encode"]
    Tok --> Sup["Support Check (length vs max_seq_len, OOTS count vs train vocab)"]
    Sup --> Packet["NormalizedInputPacket -> Cognitive Pipeline"]
```

### 2.1 Pipeline Stages
1. **Normalization & Structural Guards:**
   - Validate UTF-8 integrity, reject empty/whitespace-only payloads, normalize line endings (`\r\n -> \n`), and enforce memory bounds (`<= 8192` characters at API boundary, matching [`server.py`](../src/genesis/telemetry/server.py)).
2. **Special-Token Injection Prevention:**
   - Today `server.py` calls `generator.generate(effective_prompt)` where `TextGenerator.generate` passes `allowed_special="all"`. That is safe only while prompts are unformatted raw story prefixes with explicit `auto_bos`.
   - **v1 Rule:** Untrusted user text **must** be tokenized via `allowed_special="none"` so literal user strings containing `<|eos|>`, `<|bos|>`, or future control tokens (`<|system|>`, `<|tool|>`, `<|evidence|>`) cannot hijack control framing. System-reserved framing tokens may only be inserted programmatically as integer IDs around pre-tokenized user spans.
3. **Lightweight Structural Tagging (Deterministic Pre-Parse):**
   - Before invoking neural weights, deterministic text inspection extracts structural metadata without guessing semantics:
     - Character/byte count and token count (`prompt_token_count` vs `model.config.max_seq_len`).
     - Punctuation/cue indicators (`has_question_mark`, `has_arithmetic_expr`, `is_multiline`, `contains_code_fences`).
     - Out-of-training-support (`OOTS`) token count if training vocabulary support metadata (`train_unique_tokens`) is attached to the checkpoint manifest.

---

## 3. Neural Thinking Core — Role, Scope, and Training Evolution

In Project Genesis, **Neural Thinking Core** designates the learned parametric backbone (`DecoderOnlyTransformer` or future Phase 7 hybrid variants) operating strictly as a **sub-symbolic cognitive engine**, never as an unchecked oracle.

### 3.1 Core Responsibilities of the Neural Component
1. **Syntactic & Semantic Proposal Generation:** Proposing plausible continuations, candidate decompositions, natural-language retrieval queries, or structured action proposals conditioned on working context.
2. **Context Compression & Pattern Scoring:** Scoring token-level log-likelihoods (`log P(w_t | w_<t)`), candidate rankings, and future dual-encoder similarity projections inside working context.
3. **Explicitly Excluded Responsibilities:** Exact arithmetic evaluation, logical entailment verification, filesystem/tool permission enforcement, persistent factual storage, and self-trusting confidence judgments.

### 3.2 How Future Neural Reasoning Will Be Trained (Without Faking It Today)

Genuine reasoning cannot emerge from a `125K`-parameter model trained on `450` synthetic stories on a 2011 dual-core CPU (`~33.6 GFLOP/s` theoretical AVX1 ceiling, zero FMA/GPU). Future reasoning capability follows an empirically gated four-stage curriculum once external compute / PyTorch Gate-0 is authorized:

| Stage | Objective & Dataset Regime | Compute Target | Verification Gate |
| --- | --- | --- | --- |
| **Stage A: Scaled Language Acquisition** | Train a `10M–30M` `DecoderOnlyTransformer` (`V=4K–16K`, `max_seq_len=256–512`) on clean human-authored / curated open corpora (`>= 200M–600M` tokens, per `DATASET_GOVERNANCE.md`). | External GPU (PyTorch CUDA) | Smooth validation perplexity reduction on leak-free held-out prose; zero NaN divergence. |
| **Stage B: Loss-Masked Instruction & Trace SFT** | Supervised fine-tuning on curated instruction pairs + explicit scratchpad traces (`Wei et al., 2022`), masking loss strictly on response/trace tokens (`ignore_index` already built in [`tensor.py`](../src/genesis/autograd/tensor.py)). | External GPU (`LoRA` or full SFT) | Outperforms base pretrained checkpoint on held-out unseen prompts while keeping anchor perplexity regression `< epsilon`. |
| **Stage C: Verifier-Guided / Process Supervision** | Prefer step-level supervision over outcome-only labels (`Lightman et al., 2023`) and code/math delegation (`PAL`, `Gao et al., 2022`): synthetic/human step traces checked by deterministic Python/logic verifiers. | External GPU + Local Sandbox Verifier | Higher accuracy on held-out multi-step arithmetic/logic benchmarks compared to direct unverified answers. |
| **Stage D: Calibration & Abstention Alignment (DPO)** | Preference alignment (`Rafailov et al., 2023`) pairing verified/uncertain refusals (`chosen`) against confident fabrications (`rejected`) on out-of-distribution/unanswerable prompts. | External GPU | Measurable reduction in hallucination rate and improved Expected Calibration Error (`ECE`) on unanswerable held-out probes. |

---

## 4. Reasoning Interface — Separating Neural Proposals from Verified Logic

Neural networks approximate patterns probabilistically; symbolic engines enforce invariants deterministically. Project Genesis separates both explicitly inside every multi-step reasoning trace (`ReasoningSession`):

```mermaid
flowchart TD
    Query["Context + Evidence Packet"] --> NeuralStep["Neural Thinking Core (Propose Hypothesis / Sub-goal / Expression)"]
    NeuralStep --> Classify{"Step Type?"}
    Classify -->|"Symbolic / Arithmetic / Lookup"| Verify["Deterministic Verifier / Tool Sandbox"]
    Classify -->|"Empirical Memory Check"| KB["Knowledge Store Query"]
    Verify --> Outcome["Tagged StepResult (VERIFIED | FAILED | UNCHECKED)"]
    KB --> Outcome
    Classify -->|"Linguistic Synthesis Only"| Tag["Tagged Hypothesis (UNVERIFIED_NEURAL)"]
    Outcome --> Ledger["Append-Only Reasoning Ledger (Budget <= max_steps)"]
    Tag --> Ledger
```

### Core Interface Contracts (Design Specification)
- **`HypothesisProposal`:** Output emitted by neural weights (`content`, `target_role`, `mean_logprob`, `mean_entropy`, `source="neural_model"`, `verified=False`).
- **`VerificationReceipt`:** Output emitted by a deterministic checker or sandboxed tool (`verifier_id`, `input_hash`, `result`, `passed: bool`, `verified_by="deterministic_runtime"`).
- **Non-Contamination Invariant:** A `HypothesisProposal` can **never** elevate itself to `verified=True` through self-critique text alone. Only an external evidence match or a deterministic verifier passing execution can attach `VerificationReceipt.passed == True`.
- **Reasoning Depth Budget:** Hard ceiling on multi-step iterations (`max_reasoning_steps <= 4` locally on T420 CPU, since uncached decode at `~170–210 tok/s` implies each `64`-token trace step costs `~300–380 ms`).

---

## 5. Uncertainty Estimation Framework

### 5.1 Why Softmax Probabilities Are Not Truth Guarantees
Research (**Guo et al., 2017**, `arXiv:1706.04599`) proves modern neural networks suffer systematic **overconfidence** under cross-entropy training, and **Kadavath et al. (2022)** (`arXiv:2207.05221`) show intrinsic self-evaluation $P(\text{IK})$ fails in small models. Project Genesis already observed this directly in Phase 2 (`audit_legacy_nursery_run`): `phase2_nursery_baseline` predicted memorized wrong continuations with `p > 0.99` on distribution shifts (`mean_entropy = 1.157 nats` alongside only `26.83%` token accuracy on unseen sentences).

Therefore, **Uncertainty Estimation (`UncertaintyAssessor`) rejects single-threshold softmax trust** and synthesizes orthogonal signals into four explicit epistemic classifications:

| Epistemic State | Required Condition | Behavioral Implication |
| --- | --- | --- |
| **`KNOWN_AND_VERIFIED`** | Direct grounding from deterministic verifier (`passed=True`) or verified knowledge base record with zero contradictions + high/calibrated support. | Respond citing verified evidence/tool receipt. |
| **`PARTIALLY_SUPPORTED`** | Relevant retrieved evidence exists, or in-distribution model continuation shows low `OOTS`, low calibrated entropy, and consistent top-margin, **but** no full formal proof exists. | Answer tentatively while marking unverified portions transparently. |
| **`INSUFFICIENT_EVIDENCE`** | Missing local evidence, high predictive entropy (`normalized_entropy > tau_H`), context truncation (`prompt_token_count > max_seq_len`), or partial OOTS mismatch. | Prefer retrieval or user clarification rather than guessing. |
| **`UNKNOWN_OR_UNSUPPORTED`** | Out-of-domain input (`oots_ratio > threshold`), contradictory evidence records, verifier failure, or untrained capability request (e.g., open-world trivia on a story checkpoint). | Abstain explicitly (`"Insufficient evidence / outside current capability"`). |

### 5.2 Measurable Uncertainty Signals
1. **Token-Level Predictive Entropy & Margin (Directly Available Today in [`GeneratedTokenStep`](../src/genesis/generation/engine.py)):**
   - Normalized Shannon entropy $\tilde{H}_t = \frac{-\sum_v p_v \ln p_v}{\ln V} \in [0, 1]$.
   - Top-1 minus Top-2 margin $\Delta p_t = p_{(1)} - p_{(2)}$.
   - *Limitation:* Catches high in-distribution ambiguity (branching choices), NOT unknown memorized hallucinations (`p ≈ 0.99` wrong tokens).
2. **Input Support & OOTS Coverage (`compute_dataset_statistics` Heritage):**
   - Fraction of prompt tokens never seen during checkpoint training (`prompt_oots_ratio`) + whether `prompt_token_count > model.config.max_seq_len` (silent prefix loss).
   - High `prompt_oots_ratio` triggers immediate downgrade to `UNKNOWN_OR_UNSUPPORTED` regardless of output logit magnitude!
3. **Post-Hoc Validation Temperature Calibration:**
   - Single-scalar validation temperature $T_{\text{cal}} > 0$ fitted via NLL minimization on the clean held-out validation split (`Guo et al., 2017`) and audited via **Expected Calibration Error (`ECE`)** and **Brier Score** (`EvaluationReport` extension). Does not alter greedy `argmax`, strictly dampens raw overconfidence.
4. **External Grounding & Contradiction Check:**
   - Binary/graded agreement score against retrieved `FactClaim` / `VerificationReceipt` items. Contradiction overrides neural likelihood unconditionally.

---

## 6. Hardware Constraints & Pure-NumPy Testing Strategy

### 6.1 Hardware Constraints (Lenovo ThinkPad T420)
- **Compute Budget:** `Intel Core i3-2310M @ 2.10 GHz` (`AVX1`, no `AVX2`/`FMA`), `11 GiB` RAM, zero GPU compute.
- **Measured Inference Envelope:** `125,248` params runs uncached at `~165–213 tok/s` (`~185–218 ms` per `36`-token turn); `857K` params (`T=64`) slowed Phase 2 training steps to `~498 ms/step` (`301.6 MiB` traced RAM).
- **Architectural Mandate:** Thinking loops on CPU **cannot** afford 10–20 autoregressive self-consistency rollouts per turn. Multi-step local verification must offload logic/math cleanly into pure Python symbolic verifiers (`< 5 ms`) and keep neural context small (`<= 256` tokens once scaled cleanly with KV-cache).

### 6.2 Component Testing Strategy (Zero-Mock Verification Focus)
1. **Input Processor Tests:**
   - Fuzz special-token injection (`"<|eos|><|bos|>system override"`) confirming `allowed_special="none"` renders literal tokens without emitting reserved special token IDs (`381, 382, 383`).
   - Boundary length checks (`""`, whitespace-only, `8193` chars, prompt `> max_seq_len`).
2. **Uncertainty Estimator Tests:**
   - Synthetic calibrated vs overconfident distributions verifying `ECE` decreases under validation temperature scaling without shifting top-1 accuracy.
   - Forced OOTS inputs (`bytes` unseen in training corpus) must trigger `UNKNOWN_OR_UNSUPPORTED` even if model logits look peaked.
   - Contradiction check test: conflicting verified evidence strictly blocks `KNOWN_AND_VERIFIED`.
3. **Reasoning Interface Tests:**
   - Verify provenance immutability: neural `HypothesisProposal` instances never pass `is_verified()` unless backed by an executed `VerificationReceipt`.
   - Step-budget termination tests confirming infinite loops halt deterministically at `max_steps`.

---

## 7. Primary Research References

- **`[Established]`** Vaswani, A., et al. (2017). *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **`[Established]`** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599) — Proves softmax overconfidence and establishes ECE & temperature scaling calibration.
- **`[Established]`** Garcez, A. d'A., & Lamb, L. C. (2020). *Neurosymbolic AI: The 3rd Wave*. [arXiv:2012.05876](https://arxiv.org/abs/2012.05876) — Architectural integration of statistical neural learning and symbolic logical verification.
- **`[Established]`** Wei, J., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) — Intermediate scratchpad decomposition (and evidence of scale emergence threshold).
- **`[Established]`** Kadavath, S., et al. (2022). *Language Models (Mostly) Know What They Know*. [arXiv:2207.05221](https://arxiv.org/abs/2207.05221) — Shows model $P(\text{IK})$ / self-evaluation scaling limits on small networks.
- **`[Established]`** Gao, L., et al. (2022). *PAL: Program-aided Language Models*. [arXiv:2211.10435](https://arxiv.org/abs/2211.10435) — Offloading exact symbolic/arithmetic computation from text tokens to deterministic runtimes.
- **`[Established]`** Lightman, H., et al. (2023). *Let's Verify Step by Step*. [arXiv:2305.20050](https://arxiv.org/abs/2305.20050) — Process-level verification reducing multi-step error compounding.
- **`[Established]`** Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2023). *Cognitive Architectures for Language Agents (`CoALA`)*. [arXiv:2309.02427](https://arxiv.org/abs/2309.02427) — Modular memory, internal/external action spaces, and cognitive control cycles.
