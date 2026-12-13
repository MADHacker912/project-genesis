# Project Genesis

**An open-source, from-scratch language intelligence system, continual learning research platform, and real-time neural network observatory.**

> **Current Status — Phase 4 Core Chat Lab Complete (Experimental Continuation Interface Live; Persistent Memory / Phase 5 Pending)**
>
> Project Genesis runs completely locally in pure NumPy on ThinkPad T420 CPU (PyTorch remains deferred): autograd + `no_grad()`, `MicroMLP` + **Microscope Mode v1**, **Byte-Level BPE tokenizer**, **Pre-Norm Decoder-Only Transformer**, **Architecture Mode v1**, leak-free **Evaluation & Generalization Engine**, atomic checkpoints + **Experiment Registry**, and **Phase 4 `GENESIS CHAT LAB`** — a minimal dark browser interface allowing users to interactively prompt trained local checkpoints with model caching, generation settings, and real per-token probability inspection. **Phase 5 (Persistent Memory & Retrieval) has not started.**

---

## Project Genesis — Introduction

Project Genesis explores how far a language intelligence system can be engineered strictly from first principles — starting with zero borrowed model weights, zero external LLM APIs, and a 2011 CPU-only laptop — while keeping every computation, failure mode, and training tradeoff inspectable in the open.

<!-- Clickable poster opens the repository MP4 film; preview strip shows genuine frames from the 1080p export. -->
<p align="center">
  <a href="https://github.com/MADHacker912/project-genesis/raw/main/docs/assets/media/project-genesis-launch-1080p.mp4" title="Play Full Project Genesis Introduction Film (01:58 · 1920x1080 · 30 FPS · MP4)">
    <img src="docs/assets/project-genesis-intro-thumbnail.png" alt="Project Genesis — Official Introduction Film Preview (01:58 · 1920x1080 · 30 FPS)" width="840" />
  </a>
  <br />
  <img src="docs/assets/project-genesis-intro-preview.jpg" alt="Scenes from the introduction film: ThinkPad T420 hardware audit, authentic source code, 120-step baseline curves, and live Neural Observatory" width="840" />
  <br />
  <sub>
    <strong>Full 1080p MP4:</strong>
    <a href="docs/assets/media/project-genesis-launch-1080p.mp4"><code>docs/assets/media/project-genesis-launch-1080p.mp4</code></a>
    (<a href="https://github.com/MADHacker912/project-genesis/raw/main/docs/assets/media/project-genesis-launch-1080p.mp4">direct stream / download</a>, <code>24.68 MiB</code>)
    &nbsp;·&nbsp;
    <strong>Background Audio Track (MP3):</strong>
    <a href="docs/assets/media/AC_DC_BLACK_IN_BLACK.mp3"><code>docs/assets/media/AC_DC_BLACK_IN_BLACK.mp3</code></a>
    (<code>9.77 MiB</code>)
  </sub>
</p>

### What the Introduction Film Demonstrates

Rendered at **1920×1080, 30 FPS (`01:58` / `118.6s`, H.264 MP4)** from the standalone Remotion project, the film documents the Phase 0–2 milestone across genuine system captures:

- **Genuine Hardware Constraints:** Live OS inspection confirming execution on a 2011 **Lenovo ThinkPad T420** (`Intel Core i3-2310M`, `11 GiB RAM`, integrated graphics only, no dedicated GPU) in `Python 3.12` and pure NumPy.
- **From-Scratch Code to Architecture:** Real repository code across [`tensor.py`](src/genesis/autograd/tensor.py), [`bpe.py`](src/genesis/tokenizer/bpe.py), [`transformer.py`](src/genesis/models/transformer.py), and [`transformer_runner.py`](src/genesis/telemetry/transformer_runner.py), tracing reverse-mode autograd, byte-level BPE (`vocab=320`), causal attention, and Pre-Norm Transformer blocks.
- **Recorded Experiments & Honest Baselines:** Real Phase 1 MicroMLP XOR convergence (`17` parameters), automated tests from that milestone (`24 passed` at initial release; expanded to `42` tests in Phases 3–4), and the `121,152`-parameter Transformer baseline across `120` steps (`train loss 5.7843 → 0.0725`, `val loss 5.7766 → 2.8665`) openly illustrating memorization vs. generalization.
- **Live Observatory & Open Research Boundary:** Direct screen captures from `http://127.0.0.1:8420` (**Microscope Mode** and **Architecture Mode** weight, gradient, and causal attention maps), separated cleanly from future research directions (memory, continual learning, and reasoning).

> *Media provenance note: All Project Genesis source code, neural architectures, dashboard code, and documentation are licensed under [`LICENSE`](LICENSE) (Apache 2.0). The standalone MP3 track ([`AC_DC_BLACK_IN_BLACK.mp3`](docs/assets/media/AC_DC_BLACK_IN_BLACK.mp3)) and its mix inside [`project-genesis-launch-1080p.mp4`](docs/assets/media/project-genesis-launch-1080p.mp4) contain third-party commercial audio included for showcase playback at the repository owner's direction and remain subject to their original rights.*

---

## Visual Tour: Live Observatory, VS Code Source & Verified Tests

### 1. Live Neural Observatory & Chat Lab (`genesis serve-dashboard`)

<table>
  <tr>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/dashboard_microscope_weights.png"><img src="docs/assets/screenshots/dashboard_microscope_weights.png" alt="Microscope Mode — Activations & Weights" /></a>
      <br /><sub><strong>Microscope Mode (Weights &amp; Activations):</strong> <code>phase1_xor_baseline</code> (17 params, live Neuron Inspector)</sub>
    </td>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/dashboard_microscope_gradients.png"><img src="docs/assets/screenshots/dashboard_microscope_gradients.png" alt="Microscope Mode — Backprop Gradients" /></a>
      <br /><sub><strong>Microscope Mode (Backprop Gradients):</strong> <code>∂L/∂w</code> &amp; <code>∂L/∂a</code> overlay at step 25/120</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/dashboard_microscope_deltas.png"><img src="docs/assets/screenshots/dashboard_microscope_deltas.png" alt="Microscope Mode — Step Weight Deltas" /></a>
      <br /><sub><strong>Microscope Mode (Weight Deltas):</strong> Optimizer step parameter delta trajectories (<code>Δw</code>)</sub>
    </td>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/dashboard_architecture_overview.png"><img src="docs/assets/screenshots/dashboard_architecture_overview.png" alt="Architecture Mode — Transformer Block Topology" /></a>
      <br /><sub><strong>Architecture Mode (Overview):</strong> Pre-Norm Transformer topology, Block 0 attention map &amp; greedy decode</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/dashboard_architecture_block1_head2.png"><img src="docs/assets/screenshots/dashboard_architecture_block1_head2.png" alt="Architecture Mode — Block 1 Head 2 Attention" /></a>
      <br /><sub><strong>Architecture Mode (Block 1 · Head 2):</strong> Hovered causal attention readout (<code>Q → K</code>) &amp; weight histogram</sub>
    </td>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/dashboard_evaluation_generalization.png"><img src="docs/assets/screenshots/dashboard_evaluation_generalization.png" alt="Evaluation &amp; Generalization Dashboard" /></a>
      <br /><sub><strong>Phase 3 Evaluation &amp; Generalization:</strong> Disjoint split metrics (<code>PPL 1.56</code>, <code>87.4%</code> acc), length scaling &amp; token probs</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <a href="docs/assets/screenshots/dashboard_chat_lab.png"><img src="docs/assets/screenshots/dashboard_chat_lab.png" alt="Phase 4 GENESIS CHAT LAB — Local Pure-NumPy Continuation" width="840" /></a>
      <br /><sub><strong>Phase 4 GENESIS CHAT LAB:</strong> Live local generation from <code>phase3_compositional_baseline/best</code> (<code>125,248</code> params, <code>162.8 tok/s</code>) with per-token probability &amp; entropy inspector</sub>
    </td>
  </tr>
</table>

### 2. VS Code Source View — Core Pure-NumPy Implementation

<table>
  <tr>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/vscode_autograd_tensor.png"><img src="docs/assets/screenshots/vscode_autograd_tensor.png" alt="VS Code — src/genesis/autograd/tensor.py" /></a>
      <br /><sub><strong>Reverse-Mode Autograd Engine:</strong> <a href="src/genesis/autograd/tensor.py"><code>src/genesis/autograd/tensor.py</code></a> (iterative DAG <code>backward()</code>)</sub>
    </td>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/vscode_bpe_tokenizer.png"><img src="docs/assets/screenshots/vscode_bpe_tokenizer.png" alt="VS Code — src/genesis/tokenizer/bpe.py" /></a>
      <br /><sub><strong>Byte-Level BPE Tokenizer:</strong> <a href="src/genesis/tokenizer/bpe.py"><code>src/genesis/tokenizer/bpe.py</code></a> (deterministic merge tie-breaking)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/vscode_transformer_model.png"><img src="docs/assets/screenshots/vscode_transformer_model.png" alt="VS Code — src/genesis/models/transformer.py" /></a>
      <br /><sub><strong>Decoder-Only Transformer:</strong> <a href="src/genesis/models/transformer.py"><code>src/genesis/models/transformer.py</code></a> (RoPE + Causal MHA + SwiGLU)</sub>
    </td>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/vscode_generation_engine.png"><img src="docs/assets/screenshots/vscode_generation_engine.png" alt="VS Code — src/genesis/generation/engine.py" /></a>
      <br /><sub><strong>Autoregressive Generation Engine:</strong> <a href="src/genesis/generation/engine.py"><code>src/genesis/generation/engine.py</code></a> (top-k, temperature &amp; seed replay)</sub>
    </td>
  </tr>
</table>

### 3. Automated Test Suite & Verified CLI Execution

<table>
  <tr>
    <td colspan="2" align="center">
      <a href="docs/assets/screenshots/test_pytest_42_passed.png"><img src="docs/assets/screenshots/test_pytest_42_passed.png" alt="pytest -v — All 42 Tests Passed" width="840" /></a>
      <br /><sub><strong>Automated Verification Suite:</strong> Complete <code>.venv/bin/pytest -v</code> execution across all 12 test files (<code>42 passed in 17.44s</code>)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/test_cli_evaluate.png"><img src="docs/assets/screenshots/test_cli_evaluate.png" alt="genesis evaluate CLI Output" /></a>
      <br /><sub><strong>Deterministic Split Evaluation:</strong> <code>genesis evaluate</code> train/validation/test metrics on <code>phase3_compositional_baseline/best</code></sub>
    </td>
    <td width="50%" align="center">
      <a href="docs/assets/screenshots/test_cli_generate.png"><img src="docs/assets/screenshots/test_cli_generate.png" alt="genesis generate CLI Output" /></a>
      <br /><sub><strong>Local Autoregressive Generation:</strong> <code>genesis generate --show-probs</code> with logits, top-k candidates &amp; throughput</sub>
    </td>
  </tr>
</table>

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
| [`docs/NEURAL_THINKING_CORE.md`](docs/NEURAL_THINKING_CORE.md) | Neural Thinking Core v1: audit of current code, input firewall, neural-first role, reasoning & uncertainty |
| [`docs/COGNITIVE_ARCHITECTURE.md`](docs/COGNITIVE_ARCHITECTURE.md) | Cognitive Architecture v1: 8-component (`A–H`) loop, memory & SQLite knowledge schemas, and offline sandbox |
| [`docs/ABILITY_DEVELOPMENT_ROADMAP.md`](docs/ABILITY_DEVELOPMENT_ROADMAP.md) | Roadmap across all 9 progressive capabilities (`M1–M5`) with metrics, tests, and T420/GPU bounds |
| [`docs/BOOK_READING_ENGINE.md`](docs/BOOK_READING_ENGINE.md) | Phase 5 M1.1–M1.2 Book Reading & Knowledge Acquisition Engine (PDF/EPUB/TXT/MD + SQLite) |
| [`docs/KNOWLEDGE_STORAGE.md`](docs/KNOWLEDGE_STORAGE.md) | Phase 5 M1.2 SQLite + FTS5 schema, deterministic chunking, provenance, and safe removal |
| [`docs/RUST_KNOWLEDGE_STORAGE.md`](docs/RUST_KNOWLEDGE_STORAGE.md) | Rust R1.2 SQLite + FTS5 KnowledgeStore implementation |
| [`docs/RUST_BM25_RETRIEVAL.md`](docs/RUST_BM25_RETRIEVAL.md) | Rust R2 (M1.3) sparse BM25 inverted index and FTS5 comparison |
| [`docs/RUST_KNOWLEDGE_RECALL.md`](docs/RUST_KNOWLEDGE_RECALL.md) | Rust R3 (M1.4) KnowledgeRecall API and `genesis library` CLI |
| [`docs/RUST_AUTOGRAD.md`](docs/RUST_AUTOGRAD.md) | Rust R4.1 reverse-mode autograd engine |
| [`docs/RUST_TOKENIZER.md`](docs/RUST_TOKENIZER.md) | Rust R4.2 byte-level BPE tokenizer |
| [`docs/RUST_TRANSFORMER.md`](docs/RUST_TRANSFORMER.md) | Rust R4.3 Decoder-Only Transformer and Python logit parity |
| [`docs/RUST_CHECKPOINT_COMPATIBILITY.md`](docs/RUST_CHECKPOINT_COMPATIBILITY.md) | Direct NPZ + JSON checkpoint loading in Rust |
| [`docs/RUST_TRAINING_ENGINE.md`](docs/RUST_TRAINING_ENGINE.md) | Rust R5.2 AdamW, TrainableTransformer, and atomic checkpoints |
| [`docs/RUST_GENERATION_ENGINE.md`](docs/RUST_GENERATION_ENGINE.md) | Rust R5.3 autoregressive generation and token telemetry |
| [`docs/RUST_MODEL_EVALUATION.md`](docs/RUST_MODEL_EVALUATION.md) | Rust R5.4 evaluation, SHA-256 checkpoint resume, and model evolution |
| [`docs/RUST_SERVER.md`](docs/RUST_SERVER.md) | Rust R6 HTTP server, `tiny_http` endpoints, and path-traversal security |
| [`docs/RUST_TELEMETRY.md`](docs/RUST_TELEMETRY.md) | Rust R6 bounded `TelemetryHub` and event streaming |
| [`docs/RUST_CHAT_LAB.md`](docs/RUST_CHAT_LAB.md) | Rust R6 `POST /api/generate` Chat Lab backend |
| [`docs/RUST_MIGRATION.md`](docs/RUST_MIGRATION.md) | Python-to-Rust component migration map and crate dependencies |
| [`docs/NEURAL_MODEL_EVOLUTION.md`](docs/NEURAL_MODEL_EVOLUTION.md) | Scalable neural architecture policy (no `125K` ceiling) and training roadmap |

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

## Next Architectural Direction (Neural Thinking Core v1)

**Neural Thinking Core v1 Architecture & Roadmap — Complete (Design Docs Published; Implementation Pending Explicit Approval)**

- **Neural-First 8-Component Pipeline (`A–H`):** Input Processing (`allowed_special="none"`, OOTS detection) → Neural Thinking Core (`DecoderOnlyTransformer`) → Knowledge Representation (SQLite concepts/claims/evidence) → Reasoning Ledger (neural proposals vs deterministic verification) → Short-Term/Long-Term Memory System → Epistemic Uncertainty Detection → Decision System (`Respond` / `Think further` / `Retrieve` / `Ask clarification` / `Use tool` / `Abstain`) → Permission-Gated Ability Controller.
- **Controlled Offline Sandbox:** Future local abilities (calculator, allowlisted file reading, SQLite retrieval, `RLIMIT`-isolated Python execution, gated memory ops) operate `100%` offline with zero internet access and zero autonomous modification of repository code or `.npz` model weights.
- **Specification Docs:** [`docs/NEURAL_THINKING_CORE.md`](docs/NEURAL_THINKING_CORE.md), [`docs/COGNITIVE_ARCHITECTURE.md`](docs/COGNITIVE_ARCHITECTURE.md), and [`docs/ABILITY_DEVELOPMENT_ROADMAP.md`](docs/ABILITY_DEVELOPMENT_ROADMAP.md).
- **Recommended Next Implementation Task (Rust Migration R7):** Full parity verification, CLI integration for `serve`/`train`/`generate`, and Python runtime retirement.
