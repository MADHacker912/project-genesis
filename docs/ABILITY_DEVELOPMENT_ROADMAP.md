# Project Genesis — Ability & Cognitive Development Roadmap

**Document Type:** Progressive Engineering Roadmap (Planning Only — Implementation Not Started)
- **Baseline State:** Phases 1–4 Complete (`phase3_compositional_baseline/best`, `125,248` params, pure NumPy, ThinkPad T420 CPU)
- **Guiding Principle:** Adding a deterministic script or tool is **sandbox plumbing**, not neural intelligence. Every capability advances only after passing measurable neural/system evaluation and safety gates.

---

## 1. Developmental Dependency Graph (`Baseline -> M1–M5`)

Notice how **deterministic & external cognitive infrastructure** (`Input Firewall`, `Uncertainty Detection`, `SQLite Memory`, `Reasoning Ledger`, `Offline Sandbox`) can be engineered and tested locally on the ThinkPad T420 today, whereas **broad linguistic reasoning, SFT traces, and calibration** wait cleanly for KV-cached inference and authorized external GPU pretraining:

```mermaid
flowchart LR
    Base["Baseline: Phases 1-4 Core\n(Pure NumPy, 125K Story Ckpt, Chat Lab)"] --> M1["M1: Input Firewall + Memory Stores + Uncertainty Assessor\n(ThinkPad T420 CPU · Pure Python/SQLite/NumPy)"]
    M1 --> M2["M2: Reasoning Ledger + Sandbox Ability Runtime + Decision System\n(ThinkPad T420 CPU · Offline Sandboxed Tools)"]
    Base --> M3["M3: KV-Cache + External GPU Pretraining\n(10M-30M Params, max_seq_len >= 256)"]
    M2 --> M4["M4: Process SFT, Tool Boundary Training & DPO Calibration\n(Phases 6-7 · Neural Reasoning Alignment)"]
    M3 --> M4
    M4 --> M5["M5: Continual Learning Consolidation & Rollback Gate\n(Phase 8 · Replay + Snapshot Guard)"]
```

---

## 2. Roadmap Across the 9 Progressive Capabilities (Task 4 Specification)

Each of Genesis's nine progressive capabilities specifies its **Objective**, **Required Architecture**, **Implementation Requirements**, **Evaluation Metrics**, **Test Cases**, and **Hardware Feasibility Assessment**.

### Capability 1: Understanding (Input Parsing & Contextual Representation)
- **Objective:** Accurately sanitize, segment, encode, and detect structural scope/support of arbitrary local prompts without prompt injection or silent data loss.
- **Required Architecture:** **Component A (`InputProcessor`)** wrapping [`ByteLevelBPETokenizer`](../src/genesis/tokenizer/bpe.py) (`allowed_special="none"`) + **Component B (`DecoderOnlyTransformer`)** scaled in `M3` (`max_seq_len >= 256`).
- **Implementation Requirements:** Strict UTF-8 check, special-token firewall, prompt length & OOTS support ratio calculation against checkpoint training vocabulary, plus multi-genre open-corpus pretraining (`M3`).
- **Evaluation Metrics:** Injection escape rate (`0%`), prompt truncation reporting accuracy (`100%`), held-out split perplexity (`PPL`) and OOTS rate across multi-genre validation sets.
- **Test Cases:** `test_special_token_injection_blocked`, `test_oversized_prompt_rejected`, `test_oots_ratio_matches_reference`.
- **Hardware Feasibility:** Firewall & structural parsing run **100% locally on i3-2310M (`< 2 ms`)**; semantic language understanding over broad English requires **external GPU pretraining (`M3`)**.

### Capability 2: Thinking (Controlled Internal Deliberation & Search)
- **Objective:** Enable bounded multi-step internal decomposition (`Think further`) rather than blindly emitting first-pass single-step continuations.
- **Required Architecture:** **Component B (`Neural Thinking Core`)** + **Component D (`ReasoningLedger`)** + **Component G (`DecisionSystem`)** with an explicit `THINK_FURTHER` state loop (`max_steps <= 4`).
- **Implementation Requirements:** Append-only scratchpad ledger tracking step hypotheses, token entropy deltas, remaining CPU/latency budget, and deterministic step limiters; KV cache (`M3`) so re-reading context does not scale $O(T^2)$ every token.
- **Evaluation Metrics:** Accuracy delta between `1`-step direct answers vs `<= 4`-step deliberate traces on held-out decomposition tasks; latency per turn (`ms/turn`).
- **Test Cases:** `test_think_further_respects_max_steps`, `test_latency_budget_halts_cleanly`, `test_kv_cache_parity_within_1e5`.
- **Hardware Feasibility:** Local control loop & KV-cache mechanics feasible on **i3-2310M (`<= 4` shallow steps)**; learning helpful internal thought trajectories requires **external GPU SFT (`M4`)**.

### Capability 3: Reasoning (Multi-Step Logical Inference & Verification)
- **Objective:** Solve multi-step arithmetic, comparison, and symbolic problems by pairing neural hypotheses with deterministic logical verification—never guessing math in softmax logits.
- **Required Architecture:** **Component D (`ReasoningSystem`)** separating `HypothesisProposal(verified=False)` from deterministic `VerificationReceipt(verified=True)`, backed by **Component H (`Sandbox`)** AST/code verifiers.
- **Implementation Requirements:** Verifier registry for arithmetic, constraint checking, and evidence consistency; invariant blocking self-certification of neural text; `M4` step-level process verification training (`Lightman et al., 2023`; `PAL`, `Gao et al., 2022`).
- **Evaluation Metrics:** Exact-match accuracy on unseen multi-step arithmetic/logic benchmarks, verified vs unverified claim separation rate (`100%`), false-proof rate (`0%`).
- **Test Cases:** `test_neural_hypothesis_cannot_self_verify`, `test_symbolic_verifier_catches_wrong_math`, `test_multistep_reasoning_trace_audit`.
- **Hardware Feasibility:** Deterministic verifiers run in **`< 5 ms` locally on T420**; training neural step decomposition requires **external GPU (`M4`)**.

### Capability 4: Memory (Short-Term Working & Long-Term Persistent Storage)
- **Objective:** Retain relevant turn context transiently during active work and recall verified facts/episodes across sessions without contaminating weights or leaking between sessions.
- **Required Architecture:** **Component E (`MemorySystem`)** defining `WorkingMemoryBuffer` (RAM), `EpisodicStore` (SQLite sessions), `SemanticKnowledgeStore` (SQLite), and immutable `ProceduralMemory` (`AbilityRegistry`).
- **Implementation Requirements:** Bounded session slot allocator (`<= max_seq_len`), explicit `New Session` / `Clear` isolation, SQLite FTS5 + NumPy BM25 indexing, provenance gate rejecting `UNVERIFIED_HYPOTHESIS` promotion into long-term facts.
- **Evaluation Metrics:** Precision@k / MRR@5 on episodic & semantic recall benchmarks, cross-session leak rate (`0%`), memory footprint (`< 50 MiB`).
- **Test Cases:** `test_working_memory_eviction_and_session_reset`, `test_unverified_output_blocked_from_long_term_store`, `test_episodic_crud_isolation`.
- **Hardware Feasibility:** **100% feasible locally on ThinkPad T420 (`< 10 ms` queries, `< 50 MiB` RAM)**; context-injected generation beyond `32` tokens awaits `M3` (`max_seq_len >= 256`).

### Capability 5: Learning (Evaluated Training & Safe Continual Improvement)
- **Objective:** Progressively learn from curated datasets and validated user corrections without catastrophic forgetting or self-poisoning feedback loops.
- **Required Architecture:** Existing `evaluation/` + `engine/checkpoints.py` + `Phase 8 CCLC` quarantine queue (`CONTINUAL_LEARNING_RESEARCH.md`): anchor replay (`70–90%` anchor + `10–30%` new verified data) + snapshot rollback.
- **Implementation Requirements:** Never train automatically on live chat text or unverified model outputs; pre-update atomic SHA-256 checkpoint backup; mandatory regression check on held-out anchor splits before promoting updated weights.
- **Evaluation Metrics:** Validation loss & anchor retention delta (`anchor_acc_after >= anchor_acc_before - eps`), recovery time on forced rollback, poisoned-example rejection rate (`100%`).
- **Test Cases:** `test_quarantine_rejects_unverified_self_outputs`, `test_regression_gate_triggers_checkpoint_rollback`, `test_reproducible_seed_resumption`.
- **Hardware Feasibility:** Micro-models (`<= 500K` params) trainable **locally on T420 (`10s–60s`)**; real `10M–30M` continual/LoRA fine-tuning requires **external GPU (`M3–M5`)**.

### Capability 6: Knowledge Representation (Structured Concepts, Relations & Evidence)
- **Objective:** Maintain inspectable, updatable, contradiction-aware structured knowledge outside neural weights (`ADR-006`).
- **Required Architecture:** **Component C (`KnowledgeRepresentation`)** SQLite relational graph: `CONCEPT_NODE`, `FACT_CLAIM`, `RELATION_EDGE`, and `EVIDENCE_RECORD` with explicit `verification_status` and `superseded_by` audit chain.
- **Implementation Requirements:** Content-addressed `content_sha256` evidence excerpts, timestamped conflict detection (`CONTRADICTED`), deterministic ranking via SQLite FTS5 + sparse BM25 (`< 10 ms`).
- **Evaluation Metrics:** Conflict detection precision/recall (`100%` on explicit predicate collisions), retrieval latency (`ms`), zero neural `.npz` checksum drift during KB updates.
- **Test Cases:** `test_contradicted_fact_supersedes_old_claim`, `test_evidence_sha256_integrity`, `test_kb_updates_leave_model_weights_unchanged`.
- **Hardware Feasibility:** **100% feasible locally on ThinkPad T420 (`< 10 ms`, pure stdlib SQLite + NumPy)**.

### Capability 7: Decision-Making (Epistemic Routing & Policy Selection)
- **Objective:** Choose appropriately among responding, thinking further, retrieving information, asking for clarification, invoking an approved tool, or abstaining honestly based on uncertainty & permissions.
- **Required Architecture:** **Component F (`UncertaintyDetector`)** + **Component G (`DecisionSystem`)** deterministic policy state machine with latency (`<= 3000 ms`) and step (`<= 4`) budgets.
- **Implementation Requirements:** Temperature-scaled calibration (`ECE`), OOTS threshold checks, explicit decision routing rules separating `CONTINUATION_MODE` (current Phase 4 Chat Lab) from `GROUNDED_COGNITIVE_MODE` (Phase 5+).
- **Evaluation Metrics:** Expected Calibration Error (`ECE`), AUROC of abstention on unanswerable/OOTS prompts, routing accuracy across synthetic decision matrices (`Respond` vs `Clarify` vs `Retrieve` vs `Tool` vs `Abstain`).
- **Test Cases:** `test_oots_input_triggers_abstain_not_hallucination`, `test_ambiguous_input_routes_to_clarify`, `test_math_query_routes_to_calculator_before_answer`.
- **Hardware Feasibility:** Policy routing & calibration math run **100% locally on i3-2310M (`< 5 ms`)**; neural calibration/abstention preferences (`DPO`) require **external GPU (`M4`)**.

### Capability 8: Communication (Honest, Grounded & Transparent Interaction)
- **Objective:** Present clear, concise, non-deceptive responses distinguishing verified results, uncertain inferences, clarification needs, and continuation outputs.
- **Required Architecture:** Chat Lab / Observatory response formatter surfacing `EpistemicAssessment`, `VerificationReceipt` provenance, optional `GeneratedTokenStep` probabilities, and explicit scope notices.
- **Implementation Requirements:** Preserve existing honest continuation notice in `GENESIS CHAT LAB`, format receipts clearly without fabricating human-like persona claims or claiming consciousness.
- **Evaluation Metrics:** Provenance attribution rate (`100%` of tool-backed facts cite receipt ID), misattributed-certainty rate (`0%`), UI/API latency and readability checks.
- **Test Cases:** `test_response_payload_exposes_epistemic_state`, `test_chat_lab_preserves_continuation_mode_notice`, `test_abstain_message_never_fabricates_answer`.
- **Hardware Feasibility:** **100% feasible locally on ThinkPad T420**; natural multi-turn fluency depends on scaled pretraining & SFT (`M3–M4`).

### Capability 9: Tool Usage (Controlled Offline Sandbox Abilities)
- **Objective:** Safely extend Genesis with deterministic offline abilities—calculator, local file reading, local knowledge retrieval, restricted code execution, and gated memory operations—without host compromise.
- **Required Architecture:** **Component H (`AbilityController` + `OfflineSandbox`)** enforcing `NO_NETWORK`, `shell=False`, allowlisted paths, AST import/expression guards, `RLIMIT_CPU`/`RLIMIT_AS`, and SHA-256 audit receipts.
- **Implementation Requirements:** Explicit capability registry, strict JSON schema validation, `Path.resolve().relative_to(allowed_root)` enforcement blocking `.git`/`.env`/`secrets/`/`checkpoints/*.npz`, isolated Python subprocess for restricted code execution, and neural tool-use fine-tuning in `M4` (`Toolformer` boundary verification).
- **Evaluation Metrics:** Sandbox escape block rate (`100%` across adversarial tests), tool schema validity rate, CPU/memory cap adherence (`<= 2.0s`, `<= 256 MiB`), tool selection accuracy (`M4`).
- **Test Cases:** `test_calculator_blocks_exponent_bomb`, `test_file_reader_blocks_traversal_and_secrets`, `test_code_sandbox_blocks_network_and_src_writes`, `test_memory_op_blocks_weight_mutation`.
- **Hardware Feasibility:** Sandbox execution & security isolation run **100% locally on ThinkPad T420**; neural autonomous tool invocation requires **M3/M4 scaled training**.

---

## 3. Milestone Execution Schedule & Local/GPU Split

| Milestone | Scope Summary | ThinkPad T420 (`Pure NumPy`) | Requires External GPU (`PyTorch`) |
| --- | --- | --- | --- |
| **M1 (Next Candidate)** | `InputProcessor` (`allowed_special="none"`), SQLite `Semantic` + `Episodic` Memory, sparse BM25, `UncertaintyDetector` calibration | **Yes (`100%` local, `< 15 ms`)** | No |
| **M2** | `ReasoningLedger`, `DecisionSystem` (`Respond`/`ThinkFurther`/`Retrieve`/`Clarify`/`Tool`/`Abstain`), offline `Sandbox` (5 abilities) | **Yes (`100%` local, `< 20 ms` + tool cap)** | No |
| **M3** | KV-cached inference + `10M–30M` English pretraining (`max_seq_len >= 256–512`, `V = 4K–16K`) | **Inference Yes (`KV-cached`)** | **Yes (Required for Training)** |
| **M4** | Process-verified reasoning traces, AST/code `PAL` supervision, `Toolformer` boundaries & abstention `DPO` | **Evaluation Yes** | **Yes (Required for Training)** |
| **M5** | Quarantine-filtered continual learning replay (`70–90%` anchor) + atomic rollback gates | **Micro-smoke Yes** | **Yes (Full-scale Replay)** |

---

## 4. Recommended Immediate Next Task (Awaiting Explicit Approval)

Per the strict instruction rule (*do not implement before explicit approval*), the recommended smallest verifiable first implementation step for **Phase 5 Milestone M1** is:
1. Leave existing model weights (`checkpoints/phase3_compositional_baseline/best`), `DecoderOnlyTransformer`, and `GENESIS CHAT LAB` behavior untouched.
2. Implement `src/genesis/cognitive/input_processor.py` (`allowed_special="none"`, OOTS support check), `src/genesis/memory/store.py` (SQLite `ConceptNode` / `FactClaim` / `RelationEdge` / `EvidenceRecord` / `Episodic` tables + sparse BM25), and `src/genesis/cognitive/uncertainty.py` (temperature-scaled calibration + 4-state `EpistemicAssessment`), validated end-to-end by an independent pytest suite before introducing sandbox tools or controller loops.
