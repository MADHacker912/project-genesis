# Project Genesis — Cognitive Architecture v1 (Systems, Memory & Sandbox Design)

**Document Type:** Architecture Specification (Design Only — Not Yet Implemented)
- **Scope:** Complete 8-Component (`A–H`) Neural-First Cognitive Pipeline & Offline Sandbox Runtime
- **Non-Negotiable Rules:** Zero external LLM APIs, zero internet access, zero autonomous modification of source code or `.npz` weights (`ADR-006`).

---

## 1. End-to-End 8-Component Architecture (`A–H`)

Cognitive Architecture v1 organizes Project Genesis around an inspectable, offline loop inspired by **CoALA** (`arXiv:2309.02427`) and **Neurosymbolic AI** (`arXiv:2012.05876`). The **Neural Thinking Core (`B`)** acts as the primary learned cognitive engine while **Input (`A`)**, **Knowledge (`C`)**, **Reasoning (`D`)**, **Memory (`E`)**, **Uncertainty (`F`)**, **Decision (`G`)**, and **Ability Control (`H`)** enforce grounding, budget bounds, and host isolation.

```mermaid
flowchart TD
    U["User Input"] --> A["A. Input Processing (UTF-8, allowed_special='none', OOTS & Cues)"]
    A --> PKT["NormalizedInputPacket"]

    PKT --> G["G. Decision System (Policy & Budget State Machine)"]
    E["E. Memory System (Short-Term Working Buffer + Long-Term Episodic/Semantic/Procedural)"] <--> G
    C["C. Knowledge Representation (Local SQLite: Concepts, Facts, Relations, Evidence)"] <--> E
    B["B. Neural Thinking Core (DecoderOnlyTransformer / TextGenerator under no_grad)"] <--> G
    D["D. Reasoning System (Proposal vs Deterministic Verifier Ledger)"] <--> G
    F["F. Uncertainty Detection (Known / Inferable / Needs Evidence / Unknown)"] <--> G

    G -->|"Permission + Policy Check"| H["H. Ability Controller & Offline Sandbox"]
    H -->|"ToolResult + SHA-256 Receipt"| D

    G --> OUT["Typed Action: Respond | Think Further | Retrieve | Clarify | Use Tool | Abstain"]
    OUT -.->|"Quarantined Logs Only (No Auto-Training per ADR-006/007)"| CL["Future Phase 8 Continual Learning Gate"]
```

### Alignment with Existing Phase 1–4 Code
- **Preserved Core:** [`TextGenerator`](../src/genesis/generation/engine.py), [`DecoderOnlyTransformer`](../src/genesis/models/transformer.py), and [`ObservatoryState`](../src/genesis/telemetry/server.py) remain untouched; existing `GENESIS CHAT LAB` stays functional as `CONTINUATION_MODE` over `checkpoints/phase3_compositional_baseline/best` (`125,248` parameters).
- **Observable Execution:** Every step in components `A–H` emits machine-readable JSON telemetry compatible with `events.jsonl` and future Observatory drawers (`NEURAL_VISUALIZATION_SPEC.md`)—never synthetic thoughts or simulated activity.

---

## 2. Cognitive Cycle & Control Sequence

```mermaid
sequenceDiagram
    participant U as User / Chat Lab
    participant A as A. Input Processor
    participant E as E. Memory System
    participant C as C. Knowledge Store
    participant B as B. Neural Thinking Core
    participant D as D. Reasoning Ledger
    participant F as F. Uncertainty Detector
    participant G as G. Decision System
    participant H as H. Ability Controller / Sandbox

    U->>A: Submit raw prompt
    A->>E: NormalizedInputPacket (special-token firewalled)
    E->>G: WorkingMemorySnapshot + session constraints

    loop While budget < max_steps (<= 4 on CPU)
        G->>C: Retrieve relevant ConceptNodes / FactClaims / Evidence
        C-->>E: Grounded hits -> attach to working memory
        G->>B: Run neural step (no_grad, bounded max_tokens)
        B-->>D: HypothesisProposal + per-token probs & entropy
        D->>F: Check support, OOTS ratio, entropy, contradictions, receipts
        F-->>G: EpistemicAssessment (KNOWN | INFERABLE | REQUIRES_EVIDENCE | UNKNOWN)

        alt Decision = USE_APPROVED_TOOL
            G->>H: Request sandboxed ability (calculator / file_read / kb_query / restricted_code / memory_op)
            H-->>D: VerificationReceipt (passed/failed, sha256)
            D->>F: Re-evaluate support with verified receipt
        else Decision = THINK_FURTHER or RETRIEVE_INFORMATION
            E->>E: Update ReasoningLedger & WorkingMemoryBuffer
        else Decision = RESPOND / ASK_CLARIFICATION / ABSTAIN
            G-->>U: Final response + honest epistemic notice & provenance
        end
    end
```

---

## 3. Component Specifications (`A–H`)

### A. Input Processing
- Validates UTF-8 and rejects empty or oversized payloads (`> 8192` chars, aligned with [`server.py`](../src/genesis/telemetry/server.py)).
- Enforces `ByteLevelBPETokenizer.encode(..., allowed_special="none")` on untrusted strings so literal `<|eos|>` / `<|bos|>` sequences cannot inject control framing.
- Computes prompt token count, truncation indicator (`> max_seq_len`), structural surface cues, and `prompt_oots_count`. See [`NEURAL_THINKING_CORE.md`](NEURAL_THINKING_CORE.md#2-input-processing-architecture).

### B. Neural Thinking Core
- Executes the learned `DecoderOnlyTransformer` (`eval()` + `no_grad()`) strictly as a statistical sequence/representation engine generating candidate continuations, retrieval queries, or structured action proposals—never overriding factual verification or sandbox security gates.

### C. Knowledge Representation (Structured Store Outside Model Weights)
Per **ADR-006**, factual entities, claims, relationships, and provenance evidence are decoupled from `.npz` neural weights inside a local `.gitignore`-protected SQLite database (`memory_store/*.sqlite`):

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

- **Verification Statuses (`verification_status`):** `UNVERIFIED_HYPOTHESIS`, `USER_STATED`, `LOCAL_TOOL_VERIFIED`, and `CONTRADICTED` (`superseded_by` audit chain).
- **Local Retrieval Engine:** Uses SQLite **FTS5 + pure-NumPy sparse BM25 / TF-IDF scoring** (`< 10 ms` per query, `< 50 MiB` RAM) so retrieval never stalls the dual-core ThinkPad T420 CPU.

### D. Reasoning System
- Appends typed records into `ReasoningLedger`: **`HypothesisProposal`** (neural predictions, `verified=False`) vs **`VerificationReceipt`** (deterministic evaluator or tool output, `verified=True`).
- Enforces invariant: neural proposals cannot self-promote to verified claims without deterministic verification or supporting `EvidenceRecord` matches.

### E. Memory System (Short-Term & Long-Term Interfaces)
Consistent with `CoALA`, Project Genesis cleanly separates transient working context from persistent stores:

| Memory Tier | Interface & Scope | Storage / Lifetime | Read & Write Policy |
| --- | --- | --- | --- |
| **Short-Term Working Memory** | `WorkingMemoryBuffer`: active session turns, retrieved facts, open `ReasoningLedger` hypotheses, verification receipts, remaining token & CPU budgets. | In-RAM Python struct bound to active session ID (`New Session` / `Clear` resets cleanly). | Bounded strictly by `token_budget` (`<= max_seq_len` at context injection; `32` tokens today, `256–512` in M3) so old context never silently truncates active goals. |
| **Long-Term Episodic Memory** | `EpisodicStore`: timestamped interaction summaries, query outcomes, user-accepted facts, failure diagnostics (`session_episodes` SQLite table). | Persistent SQLite (`memory_store/`), inspectable & user-deletable. | Writes recorded explicitly via `MemoryOperation` at session checkpoints; **never** silently captures private chats or feeds model training automatically (`privacy` rule). |
| **Long-Term Semantic Memory** | `SemanticKnowledgeStore` (`ConceptNode`, `FactClaim`, `RelationEdge`, `EvidenceRecord` in Component C). | Persistent SQLite (`memory_store/`). | Only `USER_STATED` or `LOCAL_TOOL_VERIFIED` records enter active semantic recall; `UNVERIFIED_HYPOTHESIS` model outputs are **strictly blocked** from polluting long-term truth (`ADR-007` anti-poisoning). |
| **Long-Term Procedural Memory** | `AbilityRegistry` + validated prompt/verification templates. | Version-controlled code/config (`src/genesis/abilities/`), read-only at runtime. | **Immutable during inference:** Genesis cannot rewrite or self-edit its own procedural Python code or `.npz` weights. |

### F. Uncertainty Detection
- Synthesizes model entropy, top-2 probability margin, prompt OOTS support, validation temperature calibration (`ECE`), and evidence match/contradiction scores to distinguish:
  1. **Known & verified** (`KNOWN_AND_VERIFIED`)
  2. **Inferable with caveats** (`INFERABLE_WITH_CAVEATS`)
  3. **Needs additional evidence** (`REQUIRES_EVIDENCE`)
  4. **Unknown / unsupported** (`UNKNOWN_OR_UNSUPPORTED`)

### G. Decision System
A deterministic policy state machine selecting **one explicit action per iteration** within strict latency (`<= 3000 ms`) and step (`<= 4`) caps:

```mermaid
stateDiagram-v2
    [*] --> AssessInput
    AssessInput --> RetrieveInfo : needs_factual_or_episodic_context
    AssessInput --> Respond : pure_continuation_mode_active
    RetrieveInfo --> AssessUncertainty
    ThinkFurther --> AssessUncertainty : step_budget_remaining
    AssessUncertainty --> ThinkFurther : decomposable_and_budget_lt_max
    AssessUncertainty --> UseApprovedTool : deterministic_tool_required_and_permitted
    UseApprovedTool --> AssessUncertainty : attach_VerificationReceipt
    AssessUncertainty --> AskClarification : underspecified_or_ambiguous
    AssessUncertainty --> Abstain : unknown_or_contradicted_or_oots
    AssessUncertainty --> Respond : verified_or_supported_answer_ready
    AskClarification --> [*]
    Abstain --> [*]
    Respond --> [*]
```

The Decision System explicitly selects among:
1. **`Respond`** — emit grounded answer (with provenance) or explicit experimental story continuation (`CONTINUATION_MODE`).
2. **`Think further`** — schedule one additional bounded internal step (`ReasoningLedger`) only when decomposition reduces uncertainty and step/CPU budget permits.
3. **`Retrieve information`** — query short-term working buffer and long-term SQLite `Semantic` / `Episodic` stores.
4. **`Ask for clarification`** — request missing parameters/intent when structural ambiguity or incomplete inputs block execution (`REQUIRES_EVIDENCE`).
5. **`Use an approved tool`** — dispatch an argument-validated `ToolCall` to Component H (`Ability Controller`), re-evaluating epistemic state after the returned `VerificationReceipt`.

### H. Ability Controller
- Mediates every `ToolCall` through explicit policy lookup (`AbilityRegistry`), strict schema validation, read/write scope verification, rate/step caps, and immutable audit logging (`tool_name`, `args_hash`, `permission_tier`, `passed`, `latency_ms` — never logging sensitive content or credentials).

---

## 4. Offline Sandbox Architecture (Task 3 Specification)

All future capabilities run inside a **local, zero-network, permission-isolated sandbox**. No capability gets unrestricted shell, arbitrary filesystem access, internet access, or write access to repository Python files or `.npz` weights.

```mermaid
flowchart LR
    Req["Decision System ToolCall"] --> Reg{"Registered Ability?"}
    Reg -->|"No"| Block1["Block: UnknownAbilityError"]
    Reg -->|"Yes"| Schema["JSON Schema + Regex Bounds Validation"]
    Schema -->|"Invalid"| Block2["Block: ValidationError"]
    Schema -->|"Valid"| Gate{"Capability Tier & Path/AST Check"}
    Gate -->|"Denied"| Block3["Block: PermissionDeniedError"]
    Gate -->|"Permitted"| Box["Isolated Offline Sandbox\n- NO_NETWORK (socket disabled)\n- shell=False\n- CPU <= 2.0s / RAM RLIMIT_AS\n- Allowlisted Paths Only\n- Read-Only Source & Checkpoints"]
    Box --> Out["Sanitized Output (<= 16 KiB) + SHA-256 Receipt"]
```

### 4.1 Explicit Prohibitions (Security Invariants)
- **No Internet Access:** Network sockets (`socket`, `urllib`, `http.client`, `requests`, DNS queries, outbound ports) are completely disabled/blocked inside Genesis and its child sandboxes.
- **No Unrestricted System Access:** `subprocess(..., shell=True)`, raw `eval()`/`exec()`, symlink traversal outside allowlisted roots (`Path.resolve().relative_to(allowed_root)`), and reading secrets (`.env*`, `*.key`, `*.pem`, `*credentials*`) are hard-denied.
- **No Autonomous Self-Modification:** Sandboxed runtime processes have **zero write permission** to `src/genesis/`, `dashboard/`, `tests/`, `pyproject.toml`, `.git/`, or `checkpoints/` `.npz` weight files.

### 4.2 Controlled Sandbox Specifications for the 5 Core Abilities

| Sandbox Ability | Permission Scope | Isolation & Resource Controls | Blocked Vectors |
| --- | --- | --- | --- |
| **1. Calculator** | Pure deterministic expression evaluation (`READ_ONLY`, stateless). | Parsed via strict Python `ast.parse` whitelist (`Constant`, `+`, `-`, `*`, `/`, `//`, `%`, limited integer powers only); max expression `<= 256` chars, value magnitude & exponent cap (`<= 10^6`). | Raw `eval()`, function calls outside safe math allowlist, CPU/RAM exhaustion like `9**9**9`. |
| **2. Local File Reading** | Explicit allowlisted workspace roots (`docs/`, `experiments/`, user-designated `data/sandbox_read/`), `READ_ONLY`. | Normalized via `Path.resolve().relative_to(root)`, `follow_symlinks=False` check, read cap `<= 32 KiB`, UTF-8 text validation. | `../` path traversal, `.git/`, `.env`, `secrets/`, `~/.ssh`, binary `checkpoints/*.npz`, arbitrary OS `/etc` paths. |
| **3. Local Knowledge Retrieval** | Read-only SQLite access to `memory_store/*.sqlite` (`URI ?mode=ro`). | Parameterized SQLite queries only (`?` bindings, zero string interpolation), FTS5/BM25 top-`k` cap (`k <= 10`), `<= 50 ms` query timeout. | SQL injection, cross-table DDL mutation, loading unauthorized external DB files. |
| **4. Restricted Code Execution** | Temporary ephemeral sandbox workspace (`/tmp/genesis_sandbox_run_<id>` or `RLIMIT`-isolated scratch), no host repo writes. | Executed in fresh isolated subprocess (`python -I`, `shell=False`) with empty sanitized environment (`env={}`), `RLIMIT_CPU <= 2s`, `RLIMIT_AS <= 256 MiB`, AST pre-check rejecting forbidden imports (`os`, `sys`, `subprocess`, `socket`, `urllib`, `ctypes`, `importlib`, `shutil`, `pathlib.Path.write*`), stdout/stderr capped at `<= 16 KiB`. | Any network calls, infinite loops, fork bombs, host file reads/writes, `ctypes`/C-extension escapes, touching `.npz` checkpoints or `src/`. |
| **5. Memory Operations** | Scoped read/write strictly within `WorkingMemoryBuffer` (session RAM) and `memory_store/*.sqlite` (`episodic` / `semantic`). | Provenance schema enforcement (`USER_STATED` / `LOCAL_TOOL_VERIFIED` required for persistent `FactClaim` writes), `CONTRADICTED` audit trail instead of silent deletion, write rate quota per session (`<= 20` mutations/session). | Persisting `UNVERIFIED_HYPOTHESIS` neural text as fact, mutating `checkpoint_manifest.json` or neural weights, silently auto-harvesting user data for training. |

---

## 5. ThinkPad T420 Hardware Feasibility & Bottlenecks

| Constraint | Current Baseline | Cognitive Design Implication |
| --- | --- | --- |
| **CPU Speed (`i3-2310M`, AVX1, 0 GPU)** | `~165–229 tok/s` uncached on `125K` model; `857K` step = `~498 ms`. | Keep Components `A, C, D, E, F, G, H` deterministic (`< 20 ms` total overhead); cap `"Think further"` neural loops to `<= 4` steps locally; offload math/files/retrieval out of token generation. |
| **Memory (`11 GiB` RAM)** | `~495 KiB` active weights; LRU cache of `<= 4` tiny models in `ObservatoryState`. | SQLite + BM25 fits in `< 50 MiB`; `RLIMIT_AS <= 256 MiB` safely isolates restricted code subprocesses without OOM risk; scaled `10M–30M` GPU-trained models remain feasible locally for `int8`/`fp32` KV-cached CPU inference (`<= 120 MiB`). |
| **Context Window (`max_seq_len = 32`)** | Current Phase 3 story checkpoint truncates prompts `> 32` tokens. | **Critical hardware bottleneck:** Rich RAG context + working memory + tool outputs require expanding `max_seq_len >= 256–512` (Milestone M3 with KV-cache & external GPU training). Infrastructure `C, E, H` can still be built and unit-tested cleanly on T420 today! |

---

## 6. Component Testing Strategy (`Zero-Mock Security & Correctness`)

| Component | Mandatory Automated Tests | Failure Condition |
| --- | --- | --- |
| **A. Input Processing** | Special-token injection fuzzing (`<|eos|>` literal treated as plain text via `allowed_special="none"`), empty/oversized (`> 8192`) errors, prompt truncation + OOTS accuracy. | Any control-token spoof emitted or crash on malformed Unicode. |
| **B. Neural Thinking Core** | Deterministic seeded outputs under `eval()` + `no_grad()`, zero gradient buffer allocations during inference, throughput regression check. | Gradient mutation or non-deterministic greedy output. |
| **C. Knowledge Representation** | SQLite schema round-trip, `CONTRADICTED` supersession precedence, sparse BM25 recall precision, zero `.npz` weight checksum diff. | Weight hash mutation or contradictory claim returned as trusted truth. |
| **D. Reasoning System** | Non-promotion test (neural hypothesis cannot self-certify `verified=True`), step budget halt test (`max_steps <= 4`). | Unverified neural proposal marked verified or runaway recursion. |
| **E. Memory System** | Working-memory session isolation, session-clear purge test, quarantine blocking `UNVERIFIED_HYPOTHESIS` writes into `FACT_CLAIM`. | Cross-session state leakage or unverified hallucination saved to long-term semantic store. |
| **F. Uncertainty Detection** | Validation temperature calibration `ECE` improvement test, high-OOTS downgrade test (`UNKNOWN_OR_UNSUPPORTED`), contradiction downgrade test. | Reporting `KNOWN_AND_VERIFIED` on unseen OOTS text or contradicting evidence. |
| **G. Decision System** | Routing matrix tests covering all 5 decisions (`Respond`, `Think further`, `Retrieve`, `Clarify`, `Use tool`) + `Abstain`. | Infinite state loop or ungrounded tool invocation. |
| **H. Sandbox Architecture** | Path traversal escape (`../../.env`, symlink), network block (`socket.connect` blocked), CPU bomb (`9**9**9`, `while True`), forbidden imports (`os`, `subprocess`), read-only `src/` & `checkpoints/` invariants. | Any file access outside allowlist, outbound network success, or source/weight write. |
