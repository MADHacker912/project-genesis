# Project Genesis — Phased Engineering Roadmap

Project Genesis advances in small, independently verifiable milestones. **Do not jump to later phases until the exit gate of the current phase passes with recorded test evidence.**

---

## Overview Across Phases & Hardware

| Phase | Name | Developmental Stage | Primary Compute Target | Status |
| --- | --- | --- | --- | --- |
| **0** | Research, Audit & Blueprint | Foundation | ThinkPad T420 CPU | **Complete** |
| **1** | Gate-0 Check & Microscope Foundations | 1. Initialization | ThinkPad T420 CPU | **Core Complete (Gate 0 PyTorch Deferred)** |
| **2** | Custom Tokenizer & Micro-Transformer | 2. Observation / 3. Language | ThinkPad T420 CPU (Pure NumPy) | **Complete** |
| **3** | Pretraining Engine & Scaled Baseline | 3. Language Acquisition | External GPU (with T420 code/eval) | Next Up |
| **4** | Local Inference Engine & Chat Loop | 4. Interaction | ThinkPad T420 CPU (small ckpt) | Planned |
| **5** | Persistent Memory & Hybrid Retrieval | 5. Memory | ThinkPad T420 CPU | Planned |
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

## Phase 3: Pretraining Pipeline & Coherent Base Model *(External GPU Milestone)*
- **Objective:** Scale training data pipeline and train a coherent small language model (`10M–50M` parameters) from random initialization.
- **Tasks:**
  1. Implement dataset curation, license verification, deduplication, and sharded binary token storage (`uint16`/`uint32` memmap shards) per [`DATASET_GOVERNANCE.md`](DATASET_GOVERNANCE.md).
  2. Add mixed-precision (`bf16`/`fp16`) support and throughput profiling in the training engine for external GPUs.
  3. Train a baseline `10M–30M` model on curated children's/simple English stories (e.g., TinyStories-style clean open corpus) + foundational language data, logging complete Architecture Mode telemetry.
  4. Build `src/genesis/eval/` computing held-out validation loss, perplexity, and deterministic completion quality tests.
- **Exit Gate:**
  - Validation perplexity drops smoothly without NaN divergence.
  - Model generates grammatically coherent short paragraphs from random initialization (verified via held-out prompts and deterministic checkpoints).

---

## Phase 4: Local Inference Engine & Interactive Shell
- **Objective:** Build a fast, clean inference runtime capable of running trained small checkpoints locally on the ThinkPad T420 CPU.
- **Tasks:**
  1. Implement KV-cached autoregressive decoding, temperature, Top-K, Top-P, and stop-token logic.
  2. Implement CLI and web interactive chat loop strictly using Genesis's own weights and tokenizer (zero external APIs).
  3. Wire live inference telemetry (token probabilities, top-k candidates, active attention maps) into the dashboard.
- **Exit Gate:**
  - Cached decoding produces mathematically identical logits to uncached full-sequence forward passes (within tolerance).
  - Interactive loop runs cleanly on ThinkPad T420 CPU for `10M–30M` checkpoints.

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
