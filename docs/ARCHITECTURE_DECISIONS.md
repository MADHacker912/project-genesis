# Architecture Decision Records (ADRs) & Custom Architecture Strategy

This document records significant technical choices, their rationale, alternatives rejected, and our scientific roadmap for researching an original Project Genesis architecture.

---

## Part 1: Architectural Decision Records

### ADR-001: Pin Isolated `uv` Environment to Python 3.12
- **Status:** Accepted
- **Context:** Ubuntu 26.04 ships `/usr/bin/python3` as `Python 3.14.4`. Official PyTorch only added Python 3.14 support in version 2.10, and many auxiliary ML/data/evaluation packages lag behind bleeding-edge Python releases. Meanwhile, `uv 0.13.12` is installed on this host with `cpython-3.12.16` already cached locally.
- **Decision:** Run Project Genesis inside a `uv`-managed virtual environment pinned to Python `3.12` while ensuring code remains clean and Python 3.14-compatible where feasible.
- **Consequences:** Reliable dependency resolution without polluting system Python packages.

---

### ADR-002: Two-Stage Compute Stack (Pure NumPy Micro-Engine First -> Gate-Tested PyTorch)
- **Status:** Accepted
- **Context:** Our verified development machine uses an Intel Core i3-2310M (Sandy Bridge, 2011), which supports **AVX1** but **lacks AVX2 and FMA**. Prebuilt Linux PyTorch CPU wheels frequently assume or dispatch AVX2 instructions that can crash with `Illegal instruction (SIGILL)` on Sandy Bridge. In contrast, `numpy 2.3.5` is already installed and verified running cleanly on this CPU.
- **Decision:**
  1. Build **Phase 1** (scalar/tensor autograd, tiny Microscope MLP, and live telemetry) in pure Python + NumPy—maximizing beginner understanding and guaranteeing zero `SIGILL` crashes.
  2. Make **Phase 1 Gate 0** an explicit isolated test of CPU-only PyTorch wheels on this CPU before committing Phase 2 to PyTorch. If `SIGILL` occurs, fallback options are documented (source build with `-mno-avx2 -mno-avx512f -mno-fma`, custom NumPy/C++ micro-kernels for local CPU, or external cloud execution for PyTorch runs).
- **Consequences:** Zero wasted setup time on Phase 1; hardware risk confronted early with evidence rather than assumptions.

---

### ADR-003: Custom Byte-Level BPE Tokenizer Built From Scratch
- **Status:** Accepted
- **Context:** Tokenizers strongly shape sequence length, embedding memory, and out-of-vocabulary behavior.
- **Decision:** Implement a Byte-Level Byte-Pair Encoding (BPE) tokenizer from scratch in Python (informed by Sennrich et al. 2016 and `minbpe`), supporting `256` base byte tokens, configurable merges, regex pre-tokenization, and reserved special tokens.
- **Alternatives Considered:**
  - *Character-level only:* Too simple to miss; makes sequences 3–4x longer, blowing up quadratic attention cost on CPU.
  - *SentencePiece Unigram:* Strong algorithm, good future comparison target, but Byte-Level BPE is cleaner to implement transparently from scratch without C++ binary dependencies.
- **Consequences:** Full ownership, lossless encoding of arbitrary UTF-8/code, and deterministic serialization.

---

### ADR-004: Pre-Norm Decoder-Only Transformer as the Baseline Architecture
- **Status:** Accepted
- **Context:** Before attempting novel neural architectures, Project Genesis needs a well-understood, benchmarked baseline.
- **Decision:** Implement a Pre-Norm Decoder-Only Transformer from scratch using `RMSNorm`, Rotary Position Embeddings (`RoPE`), Causal Multi-Head / Grouped-Query Attention, `SwiGLU` feed-forward layers, and tied input/output embeddings.
- **Important Honesty Note:** Implementing this architecture independently is **reproducing established literature** (Vaswani et al., 2017; Zhang & Sennrich, 2019; Shazeer, 2020; Su et al., 2021)—it is **not** an original Project Genesis invention.
- **Consequences:** Provides a rock-solid baseline for Phase 2–6 and a fair control group for Phase 7 architecture ablations.

---

### ADR-005: Asynchronous Event-Stream Telemetry Bus for Live Visualization
- **Status:** Accepted
- **Context:** Visualization is a core requirement, yet running heavy UI serialization synchronously inside tight training loops stalls CPU/GPU execution and tempts shortcuts.
- **Decision:** Emit structured, versioned telemetry snapshots (`run_id`, `step`, tensor statistics/slices) asynchronously over an append-only log (`events.jsonl`) and lightweight local WebSocket server. Configure sampling frequency cleanly (`every step` in Microscope Mode; `every K steps` in Architecture Mode).
- **Consequences:** Real data provenance is verifiable by inspecting the exact event stream on disk; training runs remain reproducible even if the browser dashboard disconnects.

---

### ADR-006: Decoupled Persistent Memory Before Parametric Weight Updates
- **Status:** Accepted
- **Context:** Updating neural weights after every conversation risks severe catastrophic forgetting and hallucination reinforcement.
- **Decision:** Store user-session facts and episodic experiences in a persistent SQLite + local retrieval store first (Phase 5), leaving model weights frozen during live interaction. Parametric updates occur only in controlled offline/gated continual learning cycles (Phase 8).
- **Consequences:** Instant memory recall with zero forgetting risk; auditable separation between retrieved facts and learned parameters.

---

### ADR-007: Verification-Gated Continual Learning with Atomic Snapshots
- **Status:** Accepted
- **Context:** Unfiltered self-training on model outputs degrades models rapidly ("model collapse" / self-poisoning).
- **Decision:** Require strict candidate provenance, verification gates, mixed anchor replay (`Experience Replay`), pre-update checkpoint snapshots, automated regression benchmarks, and deterministic rollback on failure.
- **Consequences:** Slower adaptation cadence, but strong protection against forgetting and corruption.

---

### ADR-008: Apache License 2.0 & Strict Data/Secret Boundaries
- **Status:** Accepted
- **Context:** Project Genesis is an open-source research codebase that must never leak private chats, credentials, or unlicensed copyrighted corpora.
- **Decision:** License original code and docs under Apache License 2.0; exclude raw datasets, checkpoints, `.env` secrets, and runtime memory databases via `.gitignore`; require dataset provenance documentation before training.

---

### ADR-009: Defer PyTorch Gate 0 — Complete Phase 2 in Pure Vectorized NumPy
- **Status:** Accepted (Phase 2 Option 2)
- **Context:** Installing prebuilt PyTorch CPU wheels carries a ~180–250 MB download and an unverified `SIGILL` risk on Sandy Bridge (`AVX1` only). Meanwhile, Phase 2 goals focus on algorithmic mastery of Byte-Level BPE, RoPE, RMSNorm, Causal MHA, SwiGLU, and Architecture Mode telemetry.
- **Decision:** Defer PyTorch installation and Gate 0; extend our pure-NumPy reverse-mode `Tensor` autograd engine with vectorized batched matmul, `embedding_lookup`, `reshape`, `swapaxes`, slicing, `concatenate`, `masked_fill`, `rsqrt`, and `softmax`, and run a mandatory empirical **Performance Gate** (`genesis bench-transformer-gate`) before building the full Phase 2 training loop.
- **Measured Outcome:** On the ThinkPad T420, a `125,184`-parameter 2L/4H/`d=64`/`T=32` config achieved `4,062.8 tokens/sec` (`63.01 ms/step`, `47.55 MiB` peak traced memory, `7.67e-11` finite-difference grad error), and a full `120`-step `nursery` corpus run achieved `2,210.4 tokens/sec` end-to-end with telemetry and eval. Larger models (`857K` params, `T=64`) slowed to `~498.6 ms/step` and `301.6 MiB` peak traced memory, confirming that **Phase 3+ multi-million-parameter pretraining requires PyTorch/GPU execution**.

---

## Part 2: Custom Architecture Research & Scientific Strategy

Project Genesis intends to eventually investigate an **original Project Genesis neural architecture**—not merely rename a standard Transformer. Below is our structured literature comparison and scientifically testable research plan.

### 1. Comparative Landscape of Sequence & Memory Architectures

| Architecture Family | Representative Works | Core Mechanism | Training Complexity | Inference Cost / Step | Strengths | Limitations |
| --- | --- | --- | --- | --- | --- | --- |
| **Decoder-Only Transformer** | Vaswani et al. (2017), GPT-2, Llama-style (`RoPE`, `SwiGLU`, `GQA`) | All-to-all causal dot-product attention over context window | $O(T^2 d)$ | $O(T d)$ + growing KV-cache | Exact token recall over context; parallelizable training; rich mechanistic understanding | Quadratic compute/memory with length $T$; static parametric knowledge post-training |
| **Alternative Attention** | FlashAttention (Dao 2022), GQA (Ainslie 2023), RetNet (Sun et al. 2023) | IO-aware exact tiling, shared KV heads, or exponential decay retention | $O(T^2 d)$ or $O(T d^2)$ chunked | Reduced KV memory or $O(1)$ recurrent mode (RetNet) | Retains Transformer expressivity while slashing memory bottlenecks | Exact long-horizon recall can degrade under fixed-size decay compression |
| **Recurrent & State-Space (SSM)** | RWKV (Peng et al. 2023), Mamba (Gu & Dao 2023), xLSTM (Beck et al. 2024) | Input-selective SSMs or linear/exponentially gated recurrences | $O(T d)$ scan / parallel chunk | **$O(1)$ memory & compute per step** | Fast linear scaling on long sequences; natural fit for resource-constrained hardware | Fixed hidden state capacity struggles with arbitrary exact copying ("needle in a haystack") |
| **Memory-Augmented Neural Networks** | NTM (Graves 2014), RAG (Lewis 2020), MemGPT (Packer 2023), **Titans** (Behrouz et al. 2024) | External differentiable tapes, vector DB paging, or test-time updated neural long-term memory module | Varies (hybrid attention + memory updates) | Fast attention window + persistent/test-time memory lookup | Separates working reasoning capacity from long-term storage; Titans adapts to surprise at test time | Higher architectural complexity; harder optimization and credit assignment |
| **Continual-Learning Mechanisms** | EWC (Kirkpatrick 2017), Experience Replay (Rolnick 2019), Generative Replay (Shin 2017), LoRA (Hu 2021) | Fisher importance penalty, episodic replay buffers, or low-rank task adapters | Overhead for Fisher/replay batches | Zero inference overhead (or tiny LoRA overhead) | Reduces forgetting without freezing the entire model | Replay needs storage; regularization alone struggles across diverse distributions |

---

### 2. Candidate Original Research Directions for Project Genesis

Rather than inventing random layer tweaks, we prioritize **two coherent, testable hypotheses** grounded directly in Project Genesis's dual goals (developmental learning + continual memory):

#### Hypothesis H1: Dual-Speed Surprise-Gated Memory Architecture (Inspired by CLS & Titans)
- **Core Idea:** Human memory splits fast episodic capture (hippocampus) from slow structural consolidation (neocortex). Standard Transformers pack both into static weights. Titans (`arXiv:2501.00663`) updates a neural long-term memory module at test time using gradient "surprise."
- **Genesis Research Question:** Can a tiny hybrid block pairing **(a) a short-window Causal Attention core** with **(b) a gated fast-weight / neural memory module whose test-time updates are filtered by prediction surprise and later consolidated offline via replay** outperform a parameter-matched standard Transformer on multi-session continual recall *without* catastrophic forgetting of base language perplexity?

#### Hypothesis H2: Telemetry-Guided Developmental Curriculum & Circuit Modularity
- **Core Idea:** Inspired by mechanistic interpretability (Elhage et al., 2021), inspect whether training tiny models (`1M–10M`) through explicit developmental curricula (structured grammar -> simple stories -> dialogue -> reasoning) produces cleaner, more disentangled attention heads and fewer "dead" FFN neurons than training on mixed uncurated text—and whether locking or regularizing early foundational circuits improves subsequent continual learning.

---

### 3. Scientific Validation Protocol (Preventing Self-Deception)

Every proposed Project Genesis architectural variant **must** satisfy this experimental checklist before being accepted as an improvement:
1. **Fair Baseline Match:** Compare against our vanilla Pre-Norm Transformer baseline with **equal parameter count**, **equal tokenizer**, **equal dataset splits**, and **equal training FLOPs/tokens**.
2. **Multi-Seed Runs:** Run at least 3 distinct random seeds so random initialization luck is never mistaken for architectural superiority.
3. **Ablation Study:** Toggle each new component off one at a time to prove which piece actually causes any observed gain.
4. **Honest Reporting:** Publish negative results (experiments that *failed* to beat the baseline) in `experiments/` alongside successes. Science advances through falsification as much as breakthroughs.
