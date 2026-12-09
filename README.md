# Project Genesis

**An open-source, from-scratch language intelligence system, continual learning research platform, and real-time neural network observatory.**

> **Current Status — Phase 4 Core Chat Lab Complete (Experimental Continuation Interface Live; Persistent Memory / Phase 5 Pending)**
>
> Project Genesis runs completely locally in pure NumPy on ThinkPad T420 CPU (PyTorch remains deferred): autograd + `no_grad()`, `MicroMLP` + **Microscope Mode v1**, **Byte-Level BPE tokenizer**, **Pre-Norm Decoder-Only Transformer**, **Architecture Mode v1**, leak-free **Evaluation & Generalization Engine**, atomic checkpoints + **Experiment Registry**, and **Phase 4 `GENESIS CHAT LAB`** — a minimal dark browser interface allowing users to interactively prompt trained local checkpoints with model caching, generation settings, and real per-token probability inspection. **Phase 5 (Persistent Memory & Retrieval) has not started.**

---

## Project Genesis — Introduction

Project Genesis explores how far a language intelligence system can be engineered strictly from first principles — starting with zero borrowed model weights, zero external LLM APIs, and a 2011 CPU-only laptop — while keeping every computation, failure mode, and training tradeoff inspectable in the open.

<!-- Video link target: replace #video-hosting-status with the hosted MP4 / GitHub Release / YouTube URL (or paste a GitHub user-attachments .mp4 URL for native inline playback) once publicly uploaded. -->
<p align="center">
  <a href="#video-hosting-status" title="Project Genesis — Official Introduction Film (01:58 · 1920x1080 · 30 FPS)">
    <img src="docs/assets/project-genesis-intro-thumbnail.png" alt="Project Genesis — Official Introduction Film Preview (01:58 · 1920x1080 · 30 FPS)" width="840" />
  </a>
  <br />
  <img src="docs/assets/project-genesis-intro-preview.jpg" alt="Scenes from the introduction film: ThinkPad T420 hardware audit, authentic source code, 120-step baseline curves, and live Neural Observatory" width="840" />
</p>

### What the Introduction Film Demonstrates

Rendered at **1920×1080, 30 FPS (`01:58` / `118.6s`, H.264 MP4)** from the standalone Remotion project, the film documents the Phase 0–2 milestone across genuine system captures:

- **Genuine Hardware Constraints:** Live OS inspection confirming execution on a 2011 **Lenovo ThinkPad T420** (`Intel Core i3-2310M`, `11 GiB RAM`, integrated graphics only, no dedicated GPU) in `Python 3.12` and pure NumPy.
- **From-Scratch Code to Architecture:** Real repository code across [`tensor.py`](src/genesis/autograd/tensor.py), [`bpe.py`](src/genesis/tokenizer/bpe.py), [`transformer.py`](src/genesis/models/transformer.py), and [`transformer_runner.py`](src/genesis/telemetry/transformer_runner.py), tracing reverse-mode autograd, byte-level BPE (`vocab=320`), causal attention, and Pre-Norm Transformer blocks.
- **Recorded Experiments & Honest Baselines:** Real Phase 1 MicroMLP XOR convergence (`17` parameters), automated tests from that milestone (`24 passed` at initial release; expanded to `42` tests in Phases 3–4), and the `121,152`-parameter Transformer baseline across `120` steps (`train loss 5.7843 → 0.0725`, `val loss 5.7766 → 2.8665`) openly illustrating memorization vs. generalization.
- **Live Observatory & Open Research Boundary:** Direct screen captures from `http://127.0.0.1:8420` (**Microscope Mode** and **Architecture Mode** weight, gradient, and causal attention maps), separated cleanly from future research directions (memory, continual learning, and reasoning).

<a id="video-hosting-status"></a>
> **Full Video Hosting Status (Pending Public Upload):** The master render (`project-genesis-launch-1080p.mp4`, `24.68 MiB` / `25.87 MB`) is omitted from Git source history to keep the repository lightweight. No public release asset or streaming URL has been published yet — once hosted (via GitHub README video attachment or GitHub Releases), link the clickable preview above directly to the published video URL.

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
├── tests/                          # Automated pytest unit & integration test suite (42 tests)
├── dashboard/                      # Live neural observatory (Microscope, Architecture, Eval/Gen & Chat Lab)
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
| [`docs/CHAT_DASHBOARD.md`](docs/CHAT_DASHBOARD.md) | Launch guide and architecture for the experimental local `GENESIS CHAT LAB` interface |
| [`docs/NEURAL_THINKING_CORE.md`](docs/NEURAL_THINKING_CORE.md) | Neural Thinking Core v1 spec: input firewall, sub-symbolic role, reasoning interface, and uncertainty |
| [`docs/COGNITIVE_ARCHITECTURE.md`](docs/COGNITIVE_ARCHITECTURE.md) | Cognitive Architecture v1: 7-component loop, SQLite knowledge schema, policy controller, and offline sandbox |
| [`docs/ABILITY_DEVELOPMENT_ROADMAP.md`](docs/ABILITY_DEVELOPMENT_ROADMAP.md) | Sequenced milestones bridging current `125K` checkpoint to retrieval, verified abilities, and scaled reasoning |

---

## Phase 1–4 Quickstart (Local ThinkPad T420 CPU, Pure NumPy)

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

# Launch the Neural Observatory (Microscope, Architecture, Eval & Gen, and GENESIS CHAT LAB) at http://127.0.0.1:8420
.venv/bin/genesis serve-dashboard
```

---

## Next Implementation Milestone

**Neural Thinking Core v1 Architecture & Research Foundation — Complete (Design Docs Published; Awaiting Implementation Approval)**

- Specification docs: [`docs/NEURAL_THINKING_CORE.md`](docs/NEURAL_THINKING_CORE.md), [`docs/COGNITIVE_ARCHITECTURE.md`](docs/COGNITIVE_ARCHITECTURE.md), and [`docs/ABILITY_DEVELOPMENT_ROADMAP.md`](docs/ABILITY_DEVELOPMENT_ROADMAP.md).
- **Recommended Next Task (Phase 5 Milestone M1, pending explicit approval):** External SQLite + sparse BM25 knowledge store, `allowed_special="none"` input sanitizer, and OOTS uncertainty estimator (leaving existing model weights untouched).
