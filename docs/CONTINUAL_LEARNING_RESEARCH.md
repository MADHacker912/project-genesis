# Continual Learning & Catastrophic Forgetting Research

**Status:** Phase 0 Research & System Design  
**Goal:** Enable Project Genesis to learn safely from verified ongoing experiences without erasing prior capabilities or reinforcing its own hallucinations.

---

## 1. The Core Problem (Explained for Beginners)

Imagine learning to play chess on Monday, then studying Spanish vocabulary on Tuesday—and discovering by Wednesday that learning Spanish wiped out how knights move in chess.

In neural networks, this actually happens and is called **catastrophic forgetting**.

Why? Because knowledge in a neural network isn't stored in neat separate folders; it is distributed across shared numerical weights. When backpropagation updates weights to minimize error on **New Data (Task B)** without seeing **Old Data (Task A)**, gradient descent moves weights in whatever direction fits Task B—often destroying the fragile weight patterns that solved Task A.

This tension is known as the **Stability-Plasticity Dilemma**:
- Too much **stability** (frozen weights): the model cannot learn new concepts or adapt.
- Too much **plasticity** (unrestricted updates): the model rapidly forgets older skills and grammar.

### An Even Bigger Danger: Self-Poisoning ("Model Collapse")
If an AI generates an incorrect answer during chat, logs that conversation, and blindly trains itself on its own generated output, it turns guesses into confident falsehoods and steadily degrades language coherence. Project Genesis explicitly forbids unverified self-training.

---

## 2. Survey of Established & Experimental Approaches

| Approach | Key Reference | Core Mechanism | Strengths | Weaknesses | Status |
| --- | --- | --- | --- | --- | --- |
| **Elastic Weight Consolidation (EWC)** | Kirkpatrick et al. (2017), `arXiv:1612.00796` | Computes parameter importance via the diagonal Fisher Information Matrix on old tasks and adds a quadratic penalty resisting changes to high-importance weights. | Needs no raw old training examples at update time. | Fisher approximation degrades across many sequential tasks; limits capacity if too many weights freeze. | **[Established]** |
| **Experience Replay (ER)** | Rolnick et al. (2019), `arXiv:1811.11682` | Retains a curated memory buffer of representative historical examples and mixes them into training batches alongside new examples. | Empirically one of the strongest, simplest defenses against forgetting. | Requires curated storage budget and careful buffer balancing. | **[Established]** |
| **Deep Generative Replay** | Shin et al. (2017), `arXiv:1705.08690` | Uses a separate generative model to synthesize pseudo-examples of past distributions instead of storing raw samples. | Avoids keeping sensitive raw past datasets. | For LLMs, training on synthetic model outputs risks quality drift and mode collapse if unverified. | **[Established / Risky for LLM text]** |
| **Low-Rank Adaptation (LoRA)** | Hu et al. (2021), `arXiv:2106.09685` | Freezes base weights `W` and trains small low-rank delta matrices `A·B` (`ΔW = AB`). | Tiny memory footprint; easy to enable, merge, or roll back per domain/skill. | Cross-adapter interference when composing multiple unaligned updates. | **[Established]** |
| **External Retrieval (RAG & MemGPT)** | Lewis et al. (2020), `arXiv:2005.11401`; Packer et al. (2023), `arXiv:2310.08560` | Stores facts and episodic history in external databases/indexes retrieved into context at inference time. | Zero weight modification; instant updates and exact deletion/editing. | Bounded by context window and retrieval quality; does not build deep procedural habits. | **[Established]** |
| **Test-Time Neural Memory (Titans)** | Behrouz et al. (2024), `arXiv:2501.00663` | Adds a learnable neural long-term memory module updated dynamically at test time by gradient "surprise" metrics alongside short-term attention. | Bridges fast episodic context and parametric memory at huge horizons. | New research frontier; requires careful optimization to avoid instability in small models. | **[Experimental / Frontier]** |

---

## 3. Project Genesis's Controlled Continual Learning Cycle (CCLC)

Based on our research, Project Genesis rejects "online gradient steps after every user chat turn." Instead, we separate **instant non-parametric memory** (Phase 5) from **gated parametric consolidation** (Phase 8):

```mermaid
flowchart TD
    Chat["1. Human Interaction"] --> Log["2. Candidate Quarantine Queue (Unverified)"]
    Log --> Verify{"3. Verification Gate (Human Approval / Ground Truth / Contradiction Check)"}
    Verify -->|"Rejected / Uncertain / Hallucination"| Discard["Discard from Training Pool"]
    Verify -->|"Verified Factual Detail"| Mem["4a. Persistent Memory Store (Zero Weight Change)"]
    Verify -->|"Verified Skill / Behavior Example"| Queue["4b. Approved Consolidation Buffer"]
    Queue --> Snapshot["5. Save Atomic Pre-Update Checkpoint + Eval Baseline"]
    Snapshot --> Train["6. Controlled Update: Balanced Anchor Replay (70-90%) + New Data (10-30%) + Optional EWC/LoRA"]
    Train --> Gate{"7. Dual Evaluation Gate: Anchor Regression <= eps AND New Skill >= threshold"}
    Gate -->|"PASS"| Promote["8a. Atomic Promote New Checkpoint"]
    Gate -->|"FAIL"| Rollback["8b. Automatic Rollback + Log Failure Telemetry"]
```

---

## 4. Detailed Design of Each Safety Mechanism

### 4.1 Provenance Tagging & Quarantine
Every candidate training item collected from interaction must carry metadata:
- `origin`: `"human_correction"`, `"verified_tool_fact"`, `"curated_curriculum"`, or `"model_self_output"`.
- **Hard Rule:** Items tagged `"model_self_output"` are **never eligible** for direct fine-tuning unless independently verified by an explicit human label or deterministic external verifier (e.g., passing unit/math checker).

### 4.2 Two-Tier Memory Split
- **Episodic/Factual Updates -> External Memory Store:** Remembering *"the user prefers concise Python examples"* or *"project deadline is Friday"* belongs in persistent memory (Phase 5), where it is immediately editable, erasable, and carries zero forgetting risk.
- **Systemic/Skill Updates -> Consolidation Buffer:** Only durable linguistic skills, verified reasoning improvements, or approved behavioral adjustments enter weight training.

### 4.3 Balanced Anchor Replay + Regularization
During a consolidation cycle:
- Every minibatch mixes **70–90% Anchor Replay Data** (representative samples from core pretraining + SFT distributions) with **10–30% Newly Verified Examples**.
- Optionally pair replay with **EWC Fisher regularization** or **LoRA adapter isolation** (allowing clean ablation tests in Phase 8 to measure which combination best protects base fluency per unit of compute).

### 4.4 Dual Regression Gate & Automatic Rollback
Before any updated weights replace the active model:
1. Measure **Anchor Benchmark Suite** (validation perplexity on held-out core text, basic grammar, reasoning accuracy, honesty/uncertainty calibration).
2. Measure **Target Acquisition Suite** (held-out validation accuracy on the newly learned capability).
3. **Acceptance Policy:**
   - `anchor_perplexity_delta <= +epsilon` (no catastrophic degradation allowed)
   - `anchor_reasoning_score >= baseline_reasoning_score - delta`
   - `new_capability_score >= target_threshold`
4. If **any** check fails, the system automatically discards the candidate weights, restores the pre-update atomic snapshot, marks the run **`ROLLED_BACK`** in the Architecture Mode Checkpoint Timeline, and logs which benchmark regressed.
