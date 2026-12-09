# Project Genesis — Ability & Cognitive Development Roadmap

**Document Type:** Engineering Progression Roadmap (Planning Only — Implementation Not Started)  
**Baseline State:** Phases 1–4 Core Complete (`phase3_compositional_baseline/best`, `125,248` params, pure NumPy, offline ThinkPad T420)  
**Rule:** Each milestone requires passing its own unit, security, hardware, and honesty exit gates before advancing.

---

## 1. Developmental Dependency Graph

Notice how **non-parametric infrastructure** (Input Firewall, Uncertainty Signals, External SQLite Knowledge, Deterministic Sandbox Abilities) can be built and tested cleanly **locally on the ThinkPad T420 in pure Python/NumPy**, while **scaled linguistic reasoning** explicitly waits for PyTorch + external GPU compute and larger `max_seq_len` models:

```mermaid
flowchart LR
    Base["Baseline: Phases 1-4 Core (Pure NumPy, 125K Story Ckpt, Chat Lab)"] --> M1["M1: Input Firewall + Uncertainty Assessor + SQLite Knowledge Store (Phase 5a)"]
    M1 --> M2["M2: Reasoning Ledger + Sandbox Ability Runtime + Decision Controller (Phase 5b)"]
    Base --> M3["M3: KV-Cache + External GPU Pretraining 10M-30M & max_seq_len >= 256"]
    M2 --> M4["M4: SFT Reasoning Traces + PAL/Verifier Training + Calibration DPO (Phase 6-7)"]
    M3 --> M4
    M4 --> M5["M5: Controlled Continual Learning Consolidation & Rollback (Phase 8)"]
```

---

## 2. Detailed Milestone Progression

### Baseline (Verified Today)
- **Available Capabilities:** Pure-NumPy autograd (`no_grad()`), `ByteLevelBPETokenizer` (`V=384`), `DecoderOnlyTransformer` (`max_seq_len=32`), leak-free evaluator, `TextGenerator` (`greedy / temp / top-k`), SHA-256 atomic checkpoints, Experiment Registry, Microscope Mode, Architecture Mode, Evaluation Inspector, and `GENESIS CHAT LAB`.
- **Known Gap:** `125,248`-param checkpoint generates story continuations inside `compositional_stories_n450` only (`~165–213 tok/s`), has `32`-token context ceiling, and possesses zero persistent memory, uncertainty calibration, or tool abilities.

---

### Milestone M1: Input Safety, Uncertainty Foundation & External Knowledge Store *(ThinkPad T420 Local — Next Authorized Candidate)*
- **Target Packages (Proposed):** `src/genesis/cognitive/input_processor.py`, `src/genesis/cognitive/uncertainty.py`, `src/genesis/memory/store.py` (SQLite + pure-Python BM25/FTS5)
- **Hardware Fit:** **100% feasible on i3-2310M** (`< 10 ms` per query, `< 20 MiB` RAM, pure Python stdlib + NumPy).
- **Deliverables:**
  1. Strict `allowed_special="none"` tokenization wrapper for user strings + structural input analyzer + prompt OOTS detector.
  2. Structured SQLite schema (`ConceptNode`, `FactClaim`, `RelationEdge`, `EvidenceRecord`) with provenance status tags (`USER_STATED`, `LOCAL_TOOL_VERIFIED`, `CONTRADICTED`, `UNVERIFIED_HYPOTHESIS`).
  3. Baseline `UncertaintyAssessor` computing normalized entropy, top-2 margin, prompt truncation, `prompt_oots_ratio`, and validation-set Temperature Scaling calibration (`ECE`).
- **Exit Gate:**
  - Special-token injection tests pass `100%`.
  - Knowledge store CRUD + BM25/FTS5 retrieval + contradiction tests pass with zero weight modifications.
  - Known out-of-domain queries deterministically classify as `UNKNOWN_OR_UNSUPPORTED`.

---

### Milestone M2: Sandboxed Local Abilities, Verifiers & Decision Controller *(ThinkPad T420 Local)*
- **Target Packages (Proposed):** `src/genesis/reasoning/ledger.py`, `src/genesis/abilities/sandbox.py`, `src/genesis/cognitive/controller.py`
- **Hardware Fit:** **100% feasible on i3-2310M** (offline deterministic runtime).
- **Deliverables:**
  1. `ReasoningLedger` enforcing strict separation between unverified neural hypotheses and verified deterministic `VerificationReceipt` entries (`max_steps <= 4`).
  2. Capability-gated `SandboxBroker` enforcing `NO_NETWORK`, `shell=False`, path allowlists (`relative_to`), strict resource limits (`<= 2s` timeout, bounded RAM), and initial offline local abilities:
     - Safe AST arithmetic & unit evaluator (offloading math errors away from token prediction).
     - Verified local repository / documentation / experiment-registry read-only inspector.
  3. Deterministic `DecisionController` routing across `RETRIEVE_KNOWLEDGE`, `INVOKE_SANDBOX_ABILITY`, `REQUEST_CLARIFICATION`, `ABSTAIN_WITH_UNCERTAINTY`, or explicit `CONTINUATION_MODE`.
  4. Optional Cognitive Trace drawer in Observatory UI (real receipts only — zero simulated thoughts).
- **Exit Gate:**
  - Automated security test suite confirms zero sandbox escapes (`../`, symlink traversal, `.env` access, network socket calls, infinite loops, `9**9**9` CPU bombs all blocked cleanly).
  - Unverified neural claims never auto-promote into verified answers or `FactClaim` persistence.

---

### Milestone M3: Scaled Context Window, KV-Cache & External Pretraining *(Requires External GPU + PyTorch Authorization)*
- **Target Goal:** Break the `max_seq_len=32` / `125K`-parameter bottleneck blocking real RAG context injection and open-English fluency.
- **Why Deferred Beyond T420:** On the `2`-core i3-2310M, training `10M–30M` parameters across `>= 200M` tokens would take weeks–months and exceed CPU cache bandwidth (`3 MiB` L3), whereas an external GPU completes coherent small-model pretraining in minutes–hours (`COMPUTE_REQUIREMENTS.md`).
- **Deliverables:**
  1. KV-cached autoregressive prefill + step decoding matching uncached forward logits within `1e-5` tolerance (fast local T420 CPU inference even on `10M–30M` checkpoints).
  2. Clean sharded binary pretraining (`max_seq_len = 256–512`, `V = 4,096–16,384`) on curated open-licensed English corpora with verified dataset cards (`DATASET_GOVERNANCE.md`).
- **Exit Gate:**
  - Held-out English validation perplexity converges cleanly; KV-cached CPU inference runs interactively on T420 (`>= 15–30 tok/s`).

---

### Milestone M4: Neural Reasoning SFT, Process Verification & Abstention Alignment *(Phase 6–7)*
- **Target Goal:** Give the Neural Thinking Core genuine multi-step decomposition, tool-syntax generation, and calibrated abstention rather than pure story continuation.
- **Deliverables:**
  1. Loss-masked SFT (`LoRA` / full SFT) over curated instruction + trace + tool-call + clarification datasets.
  2. Verifier-filtered reasoning training (`PAL`-style deterministic code/math checking + process verification traces, `Lightman et al., 2023`).
  3. Direct Preference Optimization (`DPO`) penalizing confident hallucinations on unknown held-out prompts.
  4. Controlled multi-seed ablation studies comparing vanilla Transformer baseline vs Titans-inspired hybrid memory (`ADR-004` / `ADR-009` Part 2).
- **Exit Gate:**
  - Outperforms base Phase M3 checkpoint on held-out unseen reasoning benchmarks and improves ECE calibration / abstention accuracy without forgetting base language fluency.

---

### Milestone M5: Continual Learning Cycle & Rollback Safety *(Phase 8)*
- **Target Goal:** Allow verified user-approved skills and corrections to consolidate offline into model weights without catastrophic forgetting or self-poisoning (`CONTINUAL_LEARNING_RESEARCH.md`).
- **Deliverables:**
  1. Quarantine collector rejecting `UNVERIFIED_HYPOTHESIS` / self-generated model outputs from training pools.
  2. Replay-balanced trainer (`70–90%` anchor replay + `10–30%` verified new data, optional EWC/LoRA) with pre-update atomic snapshot (`save_full_checkpoint`) and automatic rollback on anchor regression.
- **Exit Gate:**
  - Deliberately poisoned/false candidate claims are blocked or automatically rolled back by regression gates (`test_continual_rollback`).

---

## 3. ThinkPad T420 Local vs. External Compute Boundary Summary

| Proposed Capability | Local ThinkPad T420 (`Pure NumPy`) | Requires External GPU (`PyTorch`) |
| --- | --- | --- |
| Input sanitation, OOTS detection, Uncertainty metrics | **Yes (`< 2 ms`)** | No |
| External SQLite knowledge store + BM25 retrieval | **Yes (`< 10 ms`)** | No |
| Sandbox abilities (AST calculator, local read-only search) | **Yes (`< 20 ms`)** | No |
| Deterministic Decision Controller + Reasoning Ledger | **Yes (`< 5 ms`)** | No |
| Tiny micro-Transformer experiments (`<= 500K` params, `T <= 64`) | **Yes (`10s–60s` train, `~170 tok/s` infer)** | Optional |
| `10M–30M` coherent English pretraining (`T >= 256`) | **No (weeks/RAM-tight to train; YES for KV-cached inference)** | **Yes (Required for Training)** |
| SFT reasoning traces, Process Supervision & DPO Alignment | **No (except tiny `LoRA` smoke checks)** | **Yes (Required for Convergence)** |

---

## 4. Recommended Immediate Next Step (Awaiting Owner Approval)

When authorized to begin Phase 5 implementation, the recommended smallest verifiable first step is **Milestone M1 (Part A: Input Firewall, Prompt OOTS Diagnostics & SQLite Knowledge Representation)**:
1. Zero modification to existing Phase 3 weights (`phase3_compositional_baseline/best`) or existing Chat Lab continuation behavior.
2. Implements `src/genesis/memory/` (SQLite `ConceptNode`, `FactClaim`, `RelationEdge`, `EvidenceRecord`, local offline search) + `allowed_special="none"` input sanitizer + pure-NumPy temperature calibration (`ECE`), verified with an automated unit test suite before touching any dashboard UI or controller logic.
