# Project Genesis — Phased Engineering Roadmap

Project Genesis advances in small, independently verifiable milestones. **Do not jump to later phases until the exit gate of the current phase passes with recorded test evidence.**

---

## Overview Across Phases & Hardware

| Phase | Name | Developmental Stage | Primary Compute Target | Status |
| --- | --- | --- | --- | --- |
| **0** | Research, Audit & Blueprint | Foundation | ThinkPad T420 CPU | **Complete** |
| **1** | Gate-0 Check & Microscope Foundations | 1. Initialization | ThinkPad T420 CPU | **Core Complete (Gate 0 PyTorch Deferred)** |
| **2** | Custom Tokenizer & Micro-Transformer | 2. Observation / 3. Language | ThinkPad T420 CPU (Pure NumPy) | **Complete** |
| **3** | Evaluation, Generalization & Training Reliability | 3. Measurement & Reliability | ThinkPad T420 CPU (Pure NumPy) | **Complete** |
| **4** | Experimental Local Chat Dashboard & Cached Inference | 4. Interaction | ThinkPad T420 CPU (Pure NumPy) | **Core UI & Cached Runtime Complete** |
| **5** | Persistent Memory & Hybrid Retrieval | 5. Memory | ThinkPad T420 CPU | Next Up |
| **6** | Supervised Fine-Tuning & Reasoning | 6. Reasoning | External GPU / LoRA on CPU (tiny) | Planned |
| **7** | Personality Alignment & Novel Arch Tests | 7. Personality / Research | External GPU | Planned |
| **8** | Controlled Continual Learning & Rollback | 8. Continual Learning | T420 (micro) / External GPU | Planned |

---

## Phase 0: Research, Environment Audit & Blueprint *(Completed)*
- **Objective:** Inspect hardware, research 15 foundational ML/LLM domains, design visualization and continual learning architectures, and establish open-source repository hygiene.
- **Deliverables:** All 10 documents in `docs/`, `README.md`, `LICENSE` (Apache 2.0), `CONTRIBUTING.md`, `.gitignore`, clean folder structure.
- **Exit Gate:** All documentation cross-checked against observed hardware specs and verified citations; zero fake modules.

---

## Phase 1: Gate-0 Compatibility & Microscope Foundations *(Next Milestone)*
- **Objective:** Validate local Python/ML stack on Sandy Bridge hardware and build the first real neural network + Microscope Mode telemetry end-to-end.
- **Tasks:**
  1. Create a `uv` virtual environment pinned to Python `3.12` (already cached locally).
  2. *(Gate 0)* With user authorization, install CPU-only `torch` in the isolated `.venv` and run an AVX1/Sandy Bridge `SIGILL` smoke test (`tensor matmul`, `nn.Linear`, `.backward()`, `AdamW`). Record measured CPU FLOPs/sec and document fallback path if `SIGILL` occurs.
  3. Build `src/genesis/autograd/` — pure Python/NumPy reverse-mode autograd engine with finite-difference gradient tests.
  4. Build a tiny inspectable MLP (`e.g., 2–16 neurons/layer`) learning deterministic toy tasks (XOR, sine approximation, or simple character bigram probabilities) from random initialization.
  5. Build `src/genesis/telemetry/` — real telemetry JSONL/WebSocket emitter capturing weights, weight deltas, activations, gradients, and loss at each step.
  6. Build **Microscope Mode v1** in `dashboard/` showing live neurons, weighted connections, activations, gradients, and real loss curve.
- **Exit Gate:**
  - `pytest` numerical gradient tests pass (`max_err < 1e-5`).
  - Telemetry verifier confirms every rendered value in Microscope Mode matches logged tensor snapshots (`100%` provenance).
  - Hardware benchmark script measures and logs T420 execution speed.

---

## Phase 2: From-Scratch Tokenizer & Tiny Transformer Baseline
- **Objective:** Build the custom Byte-Level BPE tokenizer and the Decoder-Only Transformer from scratch; validate on toy text corpora locally on CPU.
- **Tasks:**
  1. Implement `src/genesis/tokenizer/` (Byte-Level BPE trainer, encoder, decoder, special token registry, deterministic serialization).
  2. Implement `src/genesis/model/transformer.py` (`RMSNorm`, `RoPE`, `CausalSelfAttention` with explicit causal mask, `SwiGLU`, tied embeddings).
  3. Implement `src/genesis/engine/trainer.py` (deterministic seeded dataloader, `AdamW`, cosine schedule, gradient clipping, atomic checkpoints).
  4. Train a tiny CPU model (`~0.5M–2M` params, `V=1,024–2,048`) on a curated small corpus (e.g., public-domain Shakespeare/stories or synthetic grammar) purely to verify loss reduction, overfitting sanity checks, and reproducibility.
  5. Build **Architecture Mode v1** in `dashboard/` showing Transformer block graph, causal attention head heatmaps, gradient norms, and training curves.
- **Exit Gate:**
  - Tokenizer round-trip invariant `decode(encode(s)) == s` passes across ASCII, Unicode, emoji, whitespace, and edge strings.
  - Causal mask test confirms modifying token `t+1` changes zero activations/logits at positions `<= t`.
  - Single-batch overfit test reaches near-zero loss; deterministic two-run seed test matches loss curves within floating-point tolerance.

---

## Phase 3: Model Evaluation, Generalization & Training Reliability *(Completed — Pure NumPy)*
- **Objective:** Diagnose the Phase 2 `train` vs `validation` gap (`0.0725` vs `2.8665`), build deterministic leak-free evaluation and generation engines, verify atomic checkpoints + experiment registry, and extend the Observatory UI.
- **Tasks Completed:**
  1. Built [`src/genesis/evaluation/`](../src/genesis/evaluation/__init__.py) (`datasets.py`, `metrics.py`, `evaluator.py`) enforcing document-level splits *before* tokenization/windowing, leakage assertions, exact token accuracy/perplexity, `no_grad()` evaluation, and sequence-length analysis (see [`EVALUATION_METHODOLOGY.md`](EVALUATION_METHODOLOGY.md)).
  2. Audited `phase2_nursery_baseline` and ran 18 controlled ablations + 4 scarce-data stress runs across duration, early stopping, learning rate, weight decay, batch size, depth, sequence length, dropout, and training size (see [`GENERALIZATION_EXPERIMENTS.md`](GENERALIZATION_EXPERIMENTS.md)).
  3. Built [`src/genesis/generation/`](../src/genesis/generation/__init__.py) (`TextGenerator`, greedy/temperature/top-k decoding, EOS termination, token-level probability telemetry, CLI `genesis generate`, documented in [`GENERATION_ENGINE.md`](GENERATION_ENGINE.md)).
  4. Upgraded atomic checkpoints (`src/genesis/engine/checkpoints.py`, `AdamW` moment persistence, SHA-256 verification) and reproducible [`ExperimentRegistry`](../src/genesis/evaluation/registry.py).
  5. Extended `dashboard/` + `server.py` with **Evaluation & Generation Inspector** tabs preserving Microscope and Architecture modes.
- **Exit Gate *(Passed)*:**
  - All 40 automated pytest tests pass (`0` failures), including numerical masked-CE gradient checks, data-leakage detection, checkpoint resume bit-parity, and live HTTP API vs Python evaluator/generator parity.
  - Note: Scaling beyond pure-NumPy T420 CPU bounds (`10M–50M` parameter pretraining on sharded memmap datasets / PyTorch Gate-0) remains queued when external compute or PyTorch authorization is approved.

---

## Phase 4: Experimental Local Chat Dashboard & Cached Inference *(Core Complete — Pure NumPy)*
- **Objective:** Build an honest, locally hosted interactive chat interface (**`GENESIS CHAT LAB`**) backed directly by trained Phase 3 weights (`checkpoints/phase3_compositional_baseline/best`), cached model reuse, backend validation, and token-level telemetry inspection.
- **Completed:**
  1. Added bounded thread-safe checkpoint caching (`ObservatoryState._get_cached_generator`), non-blocking overlapping-request guard (`HTTP 409`), strict input/range validation, transparent `auto_bos` (`effective_prompt`), long-prompt context tracking, and OS-path sanitization in [`src/genesis/telemetry/server.py`](../src/genesis/telemetry/server.py).
  2. Integrated **GENESIS CHAT LAB** into [`dashboard/`](../dashboard/index.html) preserving Microscope, Architecture, and Eval & Gen views, featuring conversation bubbles, multiline composer (`Enter`/`Shift+Enter`), expandable generation settings, session management, honest experimental continuation notice, and live **Generation Inspector**.
  3. Verified end-to-end with live headless Chromium E2E tests and automated suite ([`CHAT_DASHBOARD.md`](CHAT_DASHBOARD.md)).
- **Deferred Enhancements *(Future Optimization)*:** KV-cached incremental decoding, Top-P nucleus sampling, and multi-turn conversational fine-tuning (which belongs cleanly after SFT in Phase 6).

---

## Phase 5: Persistent Memory & Retrieval System
- **Objective:** Give Project Genesis structured long-term episodic and semantic memory external to neural weights.
- **Tasks:**
  1. Design SQLite schema for episodic interaction turns, provenance tags, timestamps, confidence, and verification status.
  2. Implement local vector/hybrid retrieval (BM25 + dense embeddings) with top-k context injection and explicit source attribution.
  3. Visualize memory retrieval hits inside the dashboard alongside model attention over retrieved context.
- **Exit Gate:**
  - Retrieval tests confirm stored facts are recalled accurately across fresh sessions without touching model weights; unverified memory items carry distinct status flags.

---

## Phase 6: Supervised Fine-Tuning & Reasoning Development
- **Objective:** Teach Project Genesis instruction-following and structured multi-step problem solving.
- **Tasks:**
  1. Build loss-masked SFT pipeline and LoRA adapter modules (`Hu et al., 2021`).
  2. Curate clean, open-licensed instruction & step-by-step reasoning tasks (arithmetic, sequence logic, reading comprehension).
  3. Evaluate reasoning accuracy on strict held-out test splits (zero prompt leakage).
- **Exit Gate:**
  - Fine-tuned model outperforms base pretrained checkpoint on held-out instruction-following and multi-step reasoning tasks while preserving general language perplexity.

---

## Phase 7: Personality Calibration & Custom Architecture Research
- **Objective:** Establish consistent conversational behavior and conduct rigorous experiments toward an original Project Genesis architecture.
- **Tasks:**
  1. Implement DPO preference alignment (`Rafailov et al., 2023`) for clear, honest, uncertainty-aware conversational personality.
  2. Build behavioral regression tests (consistency, "I don't know" calibration on unknown facts).
  3. Run controlled scientific ablations comparing the vanilla Transformer baseline against candidate Project Genesis hypotheses (e.g., dual-store surprise-gated test-time memory or hybrid attention/SSM blocks).
- **Exit Gate:**
  - Every claimed architectural gain is backed by multi-seed ablation tables comparing perplexity, memory usage, speed, and forgetting under identical token/compute budgets.

---

## Phase 8: Controlled Continual Learning & Rollback System
- **Objective:** Implement safe, gated post-deployment model improvement without catastrophic forgetting or self-poisoning.
- **Tasks:**
  1. Implement interaction candidate collector + provenance tracker (distinguishing verified ground truth from unverified model outputs).
  2. Implement balanced Experience Replay + EWC / LoRA consolidation trainers.
  3. Build automated **Pre-Update Snapshot -> Regression Benchmark Gate -> Atomic Promote / Rollback** pipeline.
- **Exit Gate:**
  - Controlled experiments demonstrate successful acquisition of new target facts/skills with minimal anchor regression (`< ε`), AND automated tests prove deliberately injected false/contradictory training examples are caught and rolled back automatically.
