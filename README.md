# Project Genesis

**An open-source, from-scratch language intelligence system, continual learning research platform, and real-time neural network observatory.**

> **Current Status — Phase 3 Complete (Pure-NumPy Evaluation, Generalization Analysis, Autoregressive Generation, Atomic Checkpoints & Experiment Registry; PyTorch Deferred)**
>
> Project Genesis includes a pure-Python/NumPy autograd engine (with `no_grad()` inference memory optimization and masked cross-entropy), `MicroMLP` + **Microscope Mode v1**, a lossless **Byte-Level BPE tokenizer**, a **Pre-Norm Decoder-Only Transformer** (`RMSNorm`, `RoPE`, Causal Multi-Head Attention, `SwiGLU`, optional residual dropout, `.npz` atomic checkpoints with `AdamW` state & SHA-256 verification), a leak-free **Evaluation & Generalization Engine** (`src/genesis/evaluation/`), an autoregressive **Generation Engine** (`src/genesis/generation/` + `genesis generate`), and an **Evaluation & Generation Inspector** inside the live observatory. **Phase 4 (KV-cached local chat loop and scaled inference optimization) has not started.** PyTorch remains intentionally uninstalled.

---

## What Is Project Genesis?

Project Genesis is a long-term educational and research engineering project built completely from first principles. It is **not** a chatbot wrapper around existing APIs or pretrained weights.

Inspired by how humans progress through developmental learning stages—from uninitialized perception to language acquisition, interaction, memory, reasoning, personality, and continual improvement—Project Genesis aims to build and understand every major layer of a language intelligence system:

1. **Custom Tokenizer** (built from scratch, starting with byte-level BPE)
2. **Custom Neural Architectures** (starting from a transparent micro-MLP and Decoder-Only Transformer baseline, then testing memory-augmented and continual-learning hypotheses)
3. **From-Scratch Training & Inference Engines** (random weight initialization, reproducible runs, exact telemetry)
4. **Persistent Memory & Controlled Continual Learning** (evaluating candidate examples, mitigating catastrophic forgetting, verifying non-regression, and rolling back unsafe updates)
5. **Real-Time Neural Network Visualization Observatory** (**Microscope Mode** for individual neurons/connections and **Architecture Mode** for Transformer blocks, attention maps, and training curves — powered 100% by real telemetry)

*Note: Human development is an engineering and scientific inspiration for staged curriculum design, not a claim of biological equivalence or machine consciousness.*

---

## Non-Negotiable Principles

- **100% Random Initialization**: Every model parameter starts from documented random initialization. No pretrained model weights.
- **Zero External LLM Dependencies**: No OpenAI, Gemini, Claude, or third-party LLM APIs or borrowed models in the runtime intelligence engine.
- **100% Real Telemetry**: Visualizations must reflect real tensors, weights, activations, gradients, and loss emitted by the engine—never simulated animations or fake metrics.
- **Hardware Honesty**: Early phases target local CPU execution on the verified development machine (Lenovo ThinkPad T420, Intel Core i3-2310M, 11 GiB RAM, no discrete GPU); larger models explicitly document when external GPU compute is required.
- **Apache 2.0 Open Source**: All original code and documentation are open source under [`LICENSE`](LICENSE).

---

## Repository Layout

```text
project-genesis/
├── LICENSE                         # Apache License 2.0
├── README.md                       # Project overview and current phase status
├── CONTRIBUTING.md                 # Contribution rules and engineering workflow
├── .gitignore                      # Excludes secrets, raw datasets, weights, and logs
├── docs/                           # Phase 0 research, specifications, and audit
│   ├── PROJECT_CHARTER.md          # Mission, scope, principles, and developmental vision
│   ├── TECHNICAL_BLUEPRINT.md      # Beginner-friendly end-to-end systems architecture
│   ├── PHASE_ROADMAP.md            # Phased milestones, deliverables, and verification gates
│   ├── ARCHITECTURE_DECISIONS.md   # Architectural Decision Records (ADRs) & custom model strategy
│   ├── NEURAL_VISUALIZATION_SPEC.md# Microscope Mode & Architecture Mode telemetry spec
│   ├── CONTINUAL_LEARNING_RESEARCH.md # Forgetting research & gated continual learning design
│   ├── COMPUTE_REQUIREMENTS.md     # FLOPs/VRAM math, hardware tiers, and GPU transition plan
│   ├── DATASET_GOVERNANCE.md       # Provenance, licensing, privacy, and contamination rules
│   ├── ENVIRONMENT_AUDIT.md        # Verified audit of the local ThinkPad T420 environment
│   └── RESEARCH_REFERENCES.md      # Authoritative citations across all 15 research domains
├── configs/                        # Experiment & model configuration schemas (planned)
├── src/genesis/                    # Modular Python package (autograd, BPE, Transformer, eval, generation, telemetry)
├── tests/                          # Automated pytest unit & integration test suite (40 tests)
├── dashboard/                      # Live neural observatory UI (Microscope, Architecture & Eval/Gen modes)
├── data/                           # Local datasets (gitignored; see data/README.md)
├── checkpoints/                    # Saved weights & rollback snapshots (gitignored)
└── experiments/                    # Reproducible run logs and evaluation artifacts
```

---

## Documentation Guide (Start Here)

| Document | Purpose |
| --- | --- |
| [`docs/PROJECT_CHARTER.md`](docs/PROJECT_CHARTER.md) | Vision, non-negotiable rules, developmental stages, and project scope |
| [`docs/ENVIRONMENT_AUDIT.md`](docs/ENVIRONMENT_AUDIT.md) | Measured specs of the local ThinkPad T420 and critical PyTorch AVX1/AVX2 risk |
| [`docs/TECHNICAL_BLUEPRINT.md`](docs/TECHNICAL_BLUEPRINT.md) | Clear technical explanation of every subsystem from tokenization to continual learning |
| [`docs/PHASE_ROADMAP.md`](docs/PHASE_ROADMAP.md) | Step-by-step milestones from Phase 0 through Phase 8 with strict pass gates |
| [`docs/ARCHITECTURE_DECISIONS.md`](docs/ARCHITECTURE_DECISIONS.md) | Key technical decisions (ADRs) and strategy for original architecture research |
| [`docs/NEURAL_VISUALIZATION_SPEC.md`](docs/NEURAL_VISUALIZATION_SPEC.md) | Telemetry schema and design for Microscope Mode & Architecture Mode |
| [`docs/CONTINUAL_LEARNING_RESEARCH.md`](docs/CONTINUAL_LEARNING_RESEARCH.md) | Catastrophic forgetting analysis and Project Genesis's gated learning cycle |
| [`docs/COMPUTE_REQUIREMENTS.md`](docs/COMPUTE_REQUIREMENTS.md) | Explicit FLOPs, RAM, and runtime estimates across model tiers |
| [`docs/DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md) | Dataset provenance, license checks, PII removal, and anti-poisoning rules |
| [`docs/RESEARCH_REFERENCES.md`](docs/RESEARCH_REFERENCES.md) | Verified papers, DOIs, and official references across 15 core ML topics |
| [`docs/EVALUATION_METHODOLOGY.md`](docs/EVALUATION_METHODOLOGY.md) | Leak-free dataset splitting, exact metrics, and forensic audit of the Phase 2 gap |
| [`docs/GENERALIZATION_EXPERIMENTS.md`](docs/GENERALIZATION_EXPERIMENTS.md) | 18 controlled ablations + 4 scarce-data stress runs analyzing memorization vs generalization |
| [`docs/GENERATION_ENGINE.md`](docs/GENERATION_ENGINE.md) | Pure-NumPy autoregressive decoding, greedy/temperature/top-k sampling, and `genesis generate` |

---

## Phase 1–3 Quickstart (Local ThinkPad T420 CPU, Pure NumPy)

```bash
# Run full automated test suite (autograd, BPE tokenizer, Transformer, eval, generation, checkpoints, observatory)
.venv/bin/pytest

# Measure local CPU baseline & Phase 2 pure-NumPy Transformer Performance Gate
.venv/bin/genesis bench-cpu --output experiments/phase1_cpu_benchmark.json
.venv/bin/genesis bench-transformer-gate --output experiments/phase2_performance_gate.json

# Train an inspectable MicroMLP (Microscope Mode) or tiny DecoderOnlyTransformer (Architecture Mode)
.venv/bin/genesis train-micro --task xor --steps 120 --seed 42
.venv/bin/genesis train-transformer --corpus nursery --steps 120 --seed 42 --run-id phase2_nursery_baseline

# Evaluate a saved checkpoint deterministically on leak-free train/val/test splits
.venv/bin/genesis evaluate --checkpoint-dir checkpoints/phase3_compositional_baseline/best --corpus compositional --seed 42

# Autoregressively generate text from a local checkpoint with real token probabilities
.venv/bin/genesis generate --checkpoint checkpoints/phase3_compositional_baseline/best --prompt "<|bos|>the young owl" --temperature 0.7 --top-k 5 --show-probs

# Launch the Neural Observatory (Microscope, Architecture, and Eval & Gen modes) at http://127.0.0.1:8420
.venv/bin/genesis serve-dashboard
```

---

## Next Implementation Milestone

**Phase 4 — Local Inference Engine & Interactive Shell** (see [`docs/PHASE_ROADMAP.md`](docs/PHASE_ROADMAP.md)):
1. Add KV-cached autoregressive prefill + step decoding matching uncached logits cleanly within floating-point tolerance.
2. Expand decoding controls (Top-P nucleus sampling, repetition penalty, interactive terminal chat loop).
3. Wire live cached inference attention/candidate telemetry directly into the observatory without touching external LLM APIs.
