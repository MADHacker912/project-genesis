# Project Genesis — Cognitive Architecture v1 (Systems & Decision Design)

**Document Type:** Architecture Specification (Design Only — Not Yet Implemented)  
**Scope:** End-to-End 7-Component Cognitive Pipeline Integrating Existing Phases 1–4 Infrastructure  
**Non-Negotiable Rules:** Zero external LLM APIs, zero internet access from Genesis, frozen model weights during live turns (`ADR-006`).

---

## 1. End-to-End System Architecture

Cognitive Architecture v1 wraps Genesis's pure-NumPy Transformer inside an explicit, inspectable cognitive loop modeled on `CoALA` (`arXiv:2309.02427`) and `Neurosymbolic AI` (`arXiv:2012.05876`), strictly separating **learned neural proposals** from **external factual memory**, **epistemic uncertainty**, **policy arbitration**, and **sandboxed tool execution**.

```mermaid
flowchart TD
    User["User Input Text"] --> C1["1. Input Processor (Sanitize, Tokenize, Structure + OOTS Check)"]
    C1 --> Packet["NormalizedInputPacket"]

    Packet --> C6["6. Decision Controller (Policy + Budget State Machine)"]
    C3["3. Knowledge Representation (Local SQLite: Concepts, Facts, Relations, Evidence)"] <--> C6
    C2["2. Neural Thinking Core (DecoderOnlyTransformer + TextGenerator under no_grad)"] <--> C6
    C4["4. Reasoning Interface (Proposal vs Deterministic Verifier Ledger)"] <--> C6
    C5["5. Uncertainty Estimator (Entropy, OOTS, Calibration, Evidence Match)"] <--> C6
    C6 -->|"Explicit Permission + Allowlist"| C7["7. Sandbox Ability Interface (Offline Local Tools Only)"]
    C7 -->|"VerificationReceipt / Tool Output"| C4
    C6 --> Action["Final Typed Output (Continuation | Grounded Answer | Clarification | Abstention)"]
    Action -.->|"Zero Auto-Training (Quarantine Queue Only per ADR-006/007)"| CL["Future Phase 8 CCLC Gate"]
```

### Alignment with Existing Codebase
- **Unchanged Core Engine:** `C2` calls the existing [`TextGenerator`](../src/genesis/generation/engine.py) + cached [`ObservatoryState`](../src/genesis/telemetry/server.py) loaded from verified [`load_full_checkpoint`](../src/genesis/engine/checkpoints.py) directories (currently `checkpoints/phase3_compositional_baseline/best`).
- **Observatory Transparency:** Every `DecisionController` transition, `KnowledgeQuery`, `EpistemicAssessment`, and `ToolReceipt` is designed to emit real JSON telemetry compatible with `events.jsonl` and future Observatory inspection panels (`NEURAL_VISUALIZATION_SPEC.md`)—never fabricated thoughts.

---

## 2. Decision-Cycle Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User / Chat Lab
    participant IP as Input Processor
    participant UQ as Uncertainty Estimator
    participant DC as Decision Controller
    participant KR as Knowledge Store (SQLite)
    participant NTC as Neural Thinking Core
    participant SB as Sandbox Ability Runtime

    U->>IP: Submit raw prompt
    IP->>IP: UTF-8 check, special-token firewall (allowed_special="none"), OOTS count
    IP->>DC: NormalizedInputPacket

    DC->>KR: Lookup matching ConceptNodes / FactClaims / Evidence
    KR-->>DC: RetrievedFacts + Provenance (0 weights mutated)

    DC->>NTC: Encode / propose candidates (no_grad, bounded max_tokens)
    NTC-->>DC: HypothesisProposal + GeneratedTokenStep probs & entropy

    DC->>UQ: Assess support (OOTS, entropy, evidence agreement, verifier status)
    UQ-->>DC: EpistemicAssessment (KNOWN | PARTIAL | INSUFFICIENT | UNKNOWN)

    alt Requires approved deterministic tool and permitted
        DC->>SB: Invoke sandboxed local ability (no network, strict RLIMIT)
        SB-->>DC: VerificationReceipt (passed/failed + output)
        DC->>UQ: Re-score with verified receipt
    else Insufficient support or out-of-distribution
        DC-->>U: Request clarification OR abstain honestly with diagnostic reason
    else Supported or continuation mode selected
        DC-->>U: Typed response + provenance & uncertainty telemetry
    end
```

---

## 3. Component Specifications (Components 1–7)

### 3.1 Input Processor (Component 1)
- **Responsibilities:** Clean raw input, neutralize literal special-token injection using `allowed_special="none"`, preserve explicit system framing (`<|bos|>` prepending transparently recorded), detect prompt truncation (`len(ids) > max_seq_len`), and flag prompt structural cues.
- **Output Type (`NormalizedInputPacket`):** `raw_text`, `sanitized_text`, `token_ids`, `structural_cues`, `prompt_oots_count`, `prompt_truncated`, `created_at_unix`.

### 3.2 Neural Thinking Core (Component 2)
- **Responsibilities:** Primary learned statistical engine (`DecoderOnlyTransformer` + `TextGenerator`). Generates candidate continuations, latent representations, and next-token probability distributions strictly inside `eval()` + `no_grad()`.
- **Constraint:** Does **not** bypass Component 4 (`Reasoning Interface`) or Component 5 (`Uncertainty Estimator`) when factual verification, arithmetic, or tool execution is requested. See [`NEURAL_THINKING_CORE.md`](NEURAL_THINKING_CORE.md) for training stages.

### 3.3 Knowledge Representation (Component 3 — External to Neural Weights)
Consistent with **ADR-006** and **MemGPT/RAG**, factual and episodic knowledge lives outside `.npz` neural weights in a structured local store (`memory_store/*.sqlite`, strictly `.gitignore`d):

```mermaid
erDiagram
    CONCEPT_NODE ||--o{ RELATION_EDGE : "src / dst"
    CONCEPT_NODE ||--o{ FACT_CLAIM : "subject_id"
    FACT_CLAIM ||--o{ EVIDENCE_RECORD : "backed_by"

    CONCEPT_NODE {
        string concept_id PK
        string canonical_name
        string kind
        string aliases_json
        float created_at_unix
    }
    FACT_CLAIM {
        string claim_id PK
        string subject_id FK
        string predicate
        string object_value
        string verification_status
        string superseded_by
        float updated_at_unix
    }
    RELATION_EDGE {
        string edge_id PK
        string src_concept_id FK
        string relation_type
        string dst_concept_id FK
        float weight
    }
    EVIDENCE_RECORD {
        string evidence_id PK
        string claim_id FK
        string source_origin
        string content_excerpt
        string content_sha256
        float recorded_at_unix
    }
```

- **Four Provenance Statuses (`verification_status`):**
  1. `UNVERIFIED_HYPOTHESIS` — Generated by a neural model; **never** eligible to override ground truth or enter continual-learning training.
  2. `USER_STATED` — Explicitly supplied by the local operator in session; editable and deletable on demand.
  3. `LOCAL_TOOL_VERIFIED` — Confirmed by a deterministic local runtime/sandbox verifier or repository artifact hash.
  4. `CONTRADICTED` — Disproven by newer verified evidence; retained only as negative audit trace or marked superseded (`superseded_by`).
- **Retrieval Architecture on T420 CPU:** Starts with zero-dependency local **SQLite FTS5 + pure-NumPy sparse TF-IDF / BM25 scoring** (`< 10 ms` latency for `10K` facts, `< 5 MiB` RAM) rather than heavy neural embedding models that would stall an i3-2310M.

### 3.4 Reasoning Interface (Component 4)
- Maintains an explicit `ReasoningTrace` separating **neural proposals** (`source="neural_core"`, `verified=False`) from **verified deductions** (`source="symbolic_verifier"`, `verified=True`).
- Supports pluggable local deterministic evaluators (e.g., safe AST arithmetic checker, unit consistency checker, JSON schema checker, SQLite relation consistency check).
- Strict iteration limit (`max_steps <= 4`) prevents runaway decoding loops on CPU.

### 3.5 Uncertainty Estimator (Component 5)
- Evaluates every candidate response using `EpistemicAssessment`:
  - Inputs: `prompt_oots_ratio`, `prompt_truncated`, mean/max normalized token `entropy`, top-2 probability margin, retrieved `EvidenceRecord` count & `verification_status`, and contradiction matches.
  - Emits one explicit epistemic state (`KNOWN_AND_VERIFIED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `UNKNOWN_OR_UNSUPPORTED`) plus human-readable `uncertainty_reasons`.
  - **Honesty Default:** Whenever `oots_ratio` is high or a deterministic tool fails, `EpistemicAssessment` refuses to report high certainty even if raw logits look sharp.

### 3.6 Decision Controller (Component 6)
A deterministic state-machine policy layer selecting **exactly one bounded action** per step:

```mermaid
stateDiagram-v2
    [*] --> AssessInput
    AssessInput --> RetrieveKnowledge : needs_context_or_fact
    AssessInput --> ProposeContinuation : creative_or_continuation_mode
    RetrieveKnowledge --> AssessUncertainty
    ProposeContinuation --> AssessUncertainty
    AssessUncertainty --> InvokeSandboxAbility : verified_tool_required_and_permitted
    InvokeSandboxAbility --> AssessUncertainty : record_VerificationReceipt
    AssessUncertainty --> RequestClarification : ambiguous_or_underspecified
    AssessUncertainty --> AbstainHonestly : unsupported_or_out_of_domain
    AssessUncertainty --> EmitGroundedResponse : verified_or_continuation_ready
    RequestClarification --> [*]
    AbstainHonestly --> [*]
    EmitGroundedResponse --> [*]
```

- **Explicit Operating Modes:**
  - `CONTINUATION_MODE` (Matches current Phase 4 Chat Lab behavior transparently: runs `TextGenerator`, shows notice).
  - `GROUNDED_COGNITIVE_MODE` (Future Phase 5+ default when Knowledge Store + Verifiers exist: prefers retrieval/verification/clarification/abstention over ungrounded fabrication).
- **Hard Guardrails:** Never executes a tool without matching an explicit `AbilityPolicy` entry; never mutates `.npz` neural weights automatically; halts cleanly if `step_budget` (`<= 4`) or `latency_budget_ms` (`<= 3000 ms`) is exceeded.

### 3.7 Sandbox Ability Interface (Component 7)
Strict capability-based execution boundary protecting the local host from faulty model proposals or prompt injection:

```mermaid
flowchart LR
    Call["Proposed ToolCall (name, args)"] --> Allow{"Registered in AbilityRegistry?"}
    Allow -->|"No"| Deny["Deny: UnknownAbilityError"]
    Allow -->|"Yes"| Schema["Strict JSON Schema + Type Validation"]
    Schema -->|"Invalid"| Deny2["Deny: ValidationError"]
    Schema -->|"Valid"| Perm{"PermissionScope Check (READ_ONLY vs WORKSPACE_SCOPED, NO_NETWORK)"}
    Perm -->|"Denied"| Deny3["Deny: PermissionError"]
    Perm -->|"Approved"| Exec["Subprocess / Restricted Python Runtime (NO network, CPU/RAM RLIMIT, timeout <= 2s, shell=False)"]
    Exec --> Audit["Return Sanitized ToolResult + SHA-256 Receipt (Log call metadata, never secrets)"]
```

#### Mandatory Sandbox Rules
1. **Internet Access Completely Disabled:** No `urllib`, `requests`, `socket` outbound network connections, DNS lookups, or subprocess tools with network capability. All execution runs `100%` offline.
2. **Zero Arbitrary Shell Execution:** `subprocess(..., shell=True)` is forbidden. No `eval()` / unconstrained `exec()` on raw strings; math/logic tools parse strict AST whitelists (`ast.parse` allowing only literals and arithmetic operators, capping exponent size to prevent CPU exhaustion).
3. **Filesystem Allowlist:** File-inspection abilities normalize paths via `Path.resolve().relative_to(allowed_root)` (matching existing `_resolve_checkpoint_path` in [`server.py`](../src/genesis/telemetry/server.py)) and explicitly block `.git/`, `.env`, `secrets/`, `checkpoints/`, and parent directories outside declared scope.
4. **Resource Quotas:** Per-call timeout (`<= 2.0s`), bounded stdout/result bytes (`<= 16 KiB`), and `RLIMIT_AS` memory bounds tailored for an `11 GiB` ThinkPad T420.

---

## 4. Hardware Constraints & Risk Analysis (ThinkPad T420)

| Resource Limit | Target Bound | Architectural Consequence |
| --- | --- | --- |
| **CPU Speed** | Dual-core i3-2310M @ `2.10 GHz` (`AVX1` only, `~165–213 tok/s` uncached on `125K` model) | Cannot run large neural rerankers or 20-sample CoT voting per user message. Keep reasoning loops shallow (`<= 4` steps) and offload retrieval/math to fast local C/SQLite/Python primitives. |
| **System RAM** | `11 GiB` total (`~6.4 GiB` free headroom) | Keep `ObservatoryState` model LRU cache small (`<= 4` tiny checkpoints or `1` `10M–30M` quantized checkpoint); SQLite + sparse index `< 50 MiB`. |
| **Context Window** | Currently `max_seq_len = 32` tokens (`phase3_compositional_baseline/best`) | **Major constraint:** Retrieved `FactClaim` snippets cannot fit alongside prompts inside `32` tokens! Context-injected RAG requires scaling `max_seq_len >= 256–512` (with KV-cache) first. |
| **Network Isolation** | `0` outbound network paths | All knowledge, evaluation, and abilities operate offline with verifiable deterministic checksums. |

---

## 5. Comprehensive Testing Strategy

Every proposed module requires independent unit, security, and integration suites before promotion:

| Component | Automated Test Categories | Failure Criteria |
| --- | --- | --- |
| **1. Input Processor** | Special-token injection tests (`allowed_special="none"`), empty/oversized rejection, OOTS counter exactness. | Any literal user `<|eos|>` decoded as control ID, or uncaught crash on Unicode/length spikes. |
| **2. Neural Thinking Core** | Deterministic seeded forward/generate checks, `no_grad()` invariance, latency benchmark (`ms/tok`). | Non-deterministic greedy output or gradient graph leaks during inference. |
| **3. Knowledge Representation** | SQLite schema round-trip, deduplication, `CONTRADICTED` precedence, BM25 ranking exactness, zero `.npz` weight mutation check. | Any neural weight checksum change during knowledge read/write, or leakage across isolated test stores. |
| **4. Reasoning Interface** | Provenance boundary checks (`HypothesisProposal.verified` cannot self-promote), AST evaluator bounds (`9**9**9` rejected), `max_steps` stop guarantee. | Unverified hypothesis tagged verified, or timeout/hang on adversarial expressions. |
| **5. Uncertainty Estimator** | Temperature-scaled `ECE` check, OOTS fallback test, contradiction downgrade test. | Reporting `KNOWN_AND_VERIFIED` on conflicting evidence or unseen vocab tokens. |
| **6. Decision Controller** | Deterministic policy routing matrix (clarify vs retrieve vs tool vs abstain vs continue), trace completeness, budget cap halt. | Infinite controller loop or unapproved side effects. |
| **7. Sandbox Ability Interface** | Path-traversal escape tests (`../`, symlink escape, `.env` read), socket/network creation blocked, timeout enforcement (`while True` killed `<= 2s`). | Any access outside allowed root, network call success, or leaked OS paths/secrets. |

---

## 6. Research Foundations Mapping

- **`CoALA` — Sumers et al. (2023), [`arXiv:2309.02427`](https://arxiv.org/abs/2309.02427):** Working/episodic/semantic/procedural memory taxonomy and internal vs. external action space separation.
- **`Neurosymbolic AI` — Garcez & Lamb (2020), [`arXiv:2012.05876`](https://arxiv.org/abs/2012.05876):** Separating statistical neural pattern extraction from verified logical inference.
- **`ReAct` — Yao et al. (2022), [`arXiv:2210.03629`](https://arxiv.org/abs/2210.03629):** Explicit `Thought -> Action -> Observation` interleaving and observation-grounded control loops.
- **`Toolformer` — Schick et al. (2023), [`arXiv:2302.04761`](https://arxiv.org/abs/2302.04761):** Learned tool-invocation boundaries validated via downstream perplexity reduction.
- **`RAG` & `MemGPT` — Lewis et al. (2020), [`arXiv:2005.11401`](https://arxiv.org/abs/2005.11401); Packer et al. (2023), [`arXiv:2310.08560`](https://arxiv.org/abs/2310.08560):** Non-parametric external storage decoupling factual recall from neural weights.
