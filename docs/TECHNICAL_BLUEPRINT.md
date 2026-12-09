# Project Genesis — Technical Blueprint

**Audience:** Written so a beginner can understand *how* every piece works from first principles, while giving engineering teams exact specifications for interfaces, math, and modularity.

---

## 1. End-to-End Architecture Overview

Project Genesis separates intelligence into clean, inspectable layers rather than one giant opaque script:

```mermaid
flowchart LR
    Data["Curated Text Corpora"] --> Tok["1. Custom BPE Tokenizer"]
    Tok --> Model["2. Neural Model (MLP / Transformer / Experimental)"]
    Model --> Train["3. Training Engine (Random Init + AdamW)"]
    Model --> Infer["4. Inference Engine (KV-Cache + Sampler)"]
    Train --> Ckpt["Checkpoints & Snapshots"]
    Ckpt --> Infer
    Train --> Telemetry["5. Live Telemetry Emitter (Real Data Only)"]
    Infer --> Telemetry
    Telemetry --> Viz["6. Neural Observatory (Microscope & Architecture UI)"]
    Infer --> Mem["7. Persistent Memory (Episodic + Semantic)"]
    Mem --> Infer
    Mem --> CL["8. Controlled Continual Learning Gate"]
    CL -->|"Verified Replay + Anchor Check"| Train
    CL -->|"Regression Detected"| Rollback["Atomic Rollback"]
```

---

## 2. Subsystem Deep Dive (Beginner-Friendly + Engineering Specs)

### 2.1 Neural Network Fundamentals & Autograd (Phase 1)
**How it works (for beginners):**  
A neural network is a giant mathematical function made of simple building blocks: multiplying inputs by adjustable numbers called **weights**, adding **biases**, and passing the result through a curve called an **activation function** (like ReLU or SiLU) so it can learn non-linear patterns.  
To learn, the network makes a prediction, measures how wrong it is using a **loss function** (Cross-Entropy Loss for predicting the next token), and then uses **backpropagation** (the calculus chain rule) to compute **gradients**—numbers telling every single weight whether going slightly up or slightly down reduces the error. An **optimizer** (like **AdamW**) nudges every weight slightly in the helpful direction.

**Engineering Plan:**
- **Phase 1 Micro-Autograd Engine (`src/genesis/autograd/`):** Build a tiny scalar/NumPy reverse-mode automatic differentiation engine first so we can verify gradients mathematically using finite-difference numerical checks (`(f(x + eps) - f(x - eps)) / (2 * eps)`) and observe every single node in **Microscope Mode**.
- **Phase 2+ Compute Strategy:** Phases 2 and 3 continue in pure NumPy on the local ThinkPad T420 (`RMSNorm`, `apply_rope`, `CausalSelfAttention`, `SwiGLU`, `no_grad()`, optional residual dropout, masked `cross_entropy`) while keeping PyTorch Gate 0 deferred until scaled multi-million-parameter pretraining is authorized.

---

### 2.2 Custom Tokenizer Engine (Phase 2)
**Why we need one:** Neural networks only process numbers, not raw text strings. A **tokenizer** converts text like `"Hello world"` into integer IDs `[15496, 995]` and cleanly decodes IDs back to exact text.

**Chosen Algorithm — Byte-Level Byte-Pair Encoding (BPE):**
- **Why Byte-Level BPE?** Character tokenization produces very long sequences (slow for attention); word tokenization fails on unseen words (`<unk>`). Byte-level BPE (introduced for NLP in Sennrich et al., 2016 and adapted to raw UTF-8 bytes in GPT-2 / Karpathy's `minbpe`) starts with a base vocabulary of all `256` possible byte values (`0x00`–`0xFF`), then iteratively merges the most frequent adjacent pair of tokens into new subword tokens until reaching target vocabulary size `V`.
- **Guarantee:** Zero `<unk>` tokens! Any UTF-8 text in any language, code, or emoji can be encoded and decoded losslessly.
- **Planned Special Tokens:** `<|bos|>` (begin sequence), `<|eos|>` (end sequence), `<|pad|>` (batch padding), `<|user|>`, `<|assistant|>`, `<|system|>`, `<|memory|>`.
- **Pre-tokenization:** Regex chunking (preventing merges across punctuation/whitespace boundaries inappropriately) while keeping exact byte reversibility.
- **Target Vocabulary Sizes:**
  - Tiny CPU experiments: `V = 256` (raw byte-level) or `V = 1,024 – 4,096` (keeps embedding matrix small in RAM!).
  - Scaled GPU models: `V = 8,192 – 32,768`.

---

### 2.3 Embeddings & Positional Representation
1. **Token Embedding Table (`E ∈ ℝ^(V × d_model)`):** Maps each integer token ID to a dense vector of `d_model` numbers representing its learned semantic coordinates.
2. **Tied Embeddings:** Following Press & Wolf (2017), share weights between the input token embedding layer and the final output projection (`LM Head`) for tiny/small models. This cuts parameter count dramatically (critical when `V * d_model` dominates tiny model sizes) and improves generalization.
3. **Rotary Position Embeddings (RoPE, Su et al., 2021):** Attention natively ignores token order. Rather than adding static position vectors to token embeddings, RoPE rotates pairs of dimensions in the Query (`Q`) and Key (`K`) vectors by an angle proportional to token position `m`. Consequently, the dot product `Q_m · K_n` depends strictly on relative distance `(m - n)`, generalizing cleanly across sequence lengths.

---

### 2.4 Core Neural Architecture Baseline (Decoder-Only Pre-Norm Transformer)
We begin with a clean, modern decoder-only Transformer baseline (the architectural family popularized by GPT-2 and Llama) built line-by-line by hand:

For each block `l ∈ [0, L-1]` operating on hidden state `x ∈ ℝ^(B × T × d_model)`:
1. **Pre-Normalization (`RMSNorm`, Zhang & Sennrich 2019):** Rescales activations by their root-mean-square without subtracting the mean—simpler and faster than LayerNorm.
2. **Masked Multi-Head / Grouped-Query Causal Self-Attention:**
   - Projects `RMSNorm(x)` to Queries `Q`, Keys `K`, Values `V`.
   - Applies RoPE to `Q` and `K`.
   - Computes scaled dot-product attention `softmax((Q K^T) / sqrt(d_k) + M) V`, where `M` is a strict causal mask (`-∞` for future positions `j > i`) ensuring token `t` never cheats by peeking at token `t+1`.
   - Optional **Grouped-Query Attention (GQA, Ainslie et al. 2023)** in Phase 3+ to shrink KV-cache memory during inference.
3. **Residual Addition (`He et al., 2015`):** `x = x + Attention(RMSNorm(x))`. Keeps gradients flowing cleanly through deep layers.
4. **SwiGLU Feed-Forward Network (`Shazeer, 2020`):** `FFN(h) = (SiLU(h W_gate) ⊙ (h W_up)) W_down`. Two-branch gated projection that acts as key-value factual/pattern storage inside each block.
5. **Final Residual + RMSNorm + Output Logits:** Predicts probability distribution over vocabulary `V` for the next token.

*Note on Original Architecture Research:* Once this baseline runs reliably and emits complete telemetry, Phase 7 explores custom Project Genesis extensions (e.g., dual-store episodic/parametric memory, selective state-space or linear attention hybrids) evaluated scientifically against this exact baseline.

---

### 2.5 Training Engine, Checkpoints & Reproducibility
- **Optimization:** `AdamW` (Loshchilov & Hutter, 2017) with decoupled weight decay (never decaying 1D bias/norm parameters), global gradient norm clipping (`max_norm = 1.0`) to prevent exploding gradients, linear warmup followed by cosine decay learning rate schedule, masked cross-entropy (`ignore_index`), and optional early-stopping validation tracking.
- **Reproducibility Contract:** Every registered run persists via [`ExperimentRegistry`](../src/genesis/evaluation/registry.py) and `manifest.json` storing seed values, git SHA, model/tokenizer/training configs, dataset ID + SHA-256 checksums, elapsed duration, and train/val/test evaluation metrics.
- **Atomic Checkpoint Format ([`src/genesis/engine/checkpoints.py`](../src/genesis/engine/checkpoints.py)):** Atomically writes `weights.npz` (with SHA-256 verification digest), `config.json`, `tokenizer.json`, `optimizer_state.npz` + `optimizer_meta.json` (`AdamW` step `t` and moment buffers `m`, `v`), and `checkpoint_manifest.json` without `pickle`.

---

### 2.6 Evaluation & Autoregressive Generation (Phase 3 -> Phase 4 KV-Cache)
- **Phase 3 Leak-Free Evaluation (`src/genesis/evaluation/`):** Splits documents before tokenization (`DatasetSplit`, `assert_no_data_leakage`), executes deterministically under `no_grad()` + `model.eval()`, and measures exact cross-entropy, perplexity, top-1/top-5 accuracy, entropy, out-of-training-support (OOTS) tokens, and sequence-length context curves.
- **Phase 3 Autoregressive Generation (`src/genesis/generation/`):** `TextGenerator` decodes locally via `genesis generate --checkpoint <path>` supporting greedy (`T=0`), temperature scaling, Top-K filtering, EOS termination, seeded `PCG64` sampling, and per-token softmax probability / candidate inspection.
- **Phase 4 Planned Extensions (KV-Cache):** Two-stage prefill + cached step decoding, Top-P (nucleus) sampling, and interactive terminal chat loop for local T420 CPU inference on trained small checkpoints.

---

### 2.7 Post-Training: Instruction Tuning, Reasoning & Personality (Phases 6–7)
Raw pretrained models only predict "what text comes next on the internet." Turning a base language model into a helpful conversational system requires:
1. **Supervised Fine-Tuning (SFT):** Training with cross-entropy loss masked **only on assistant response tokens** (ignoring prompt tokens) over clean curated instruction-response and multi-turn dialogue pairs. Supports full fine-tuning for tiny models or **LoRA** (Hu et al., 2021) adapters for parameter efficiency.
2. **Reasoning Development:** Curating step-by-step intermediate scratchpad/chain-of-thought examples for arithmetic, logic puzzles, and code tracing, evaluated on held-out problems (not memorized training prompts!).
3. **Personality & Preference Alignment:** Defining an explicit behavioral specification (tone, honesty when uncertain, refusal to fabricate) reinforced via **Direct Preference Optimization (DPO, Rafailov et al., 2023)**—which aligns model behavior using `(prompt, chosen_response, rejected_response)` pairs directly without unstable RL reward-model training.

---

### 2.8 Persistent Memory & Continual Learning Engine (Phases 5 & 8)
- **Why Separate Memory from Weights?** Changing neural weights for every single fact causes **catastrophic forgetting**—overwriting old language skills. Instead:
  - **Fast Memory (Non-Parametric):** A persistent local SQLite + vector store holds verified facts, user preferences, and episodic conversation summaries (`MemGPT`-inspired paging + `RAG` retrieval). Retrieving from memory updates answers *immediately without mutating weights*.
  - **Slow Learning (Parametric Consolidation):** Periodically, quarantined interaction candidates pass strict verification gates, get mixed with an **Experience Replay** buffer of core foundational data, and train controlled weight updates tested against regression benchmarks before replacing the active checkpoint. (See [`CONTINUAL_LEARNING_RESEARCH.md`](CONTINUAL_LEARNING_RESEARCH.md).)

---

### 2.9 Neural Visualization Observatory (Phases 1–8)
- Decoupled event-driven design: Training/Inference emits real tensor summaries/snapshots to a ring buffer / disk trace (`events.jsonl`) and streams over WebSockets to a lightweight browser UI.
- Supports **Microscope Mode** (every neuron, edge, weight delta, activation, gradient in tiny models), **Architecture Mode** (Transformer blocks, causal attention maps, layer norms, loss curves, checkpoint timeline), and **Phase 3 Evaluation & Generation Inspector** (train/val/test KPIs, sequence-length charts, experiment registry table, and live token-probability decoding).
- Enforces strict **Zero-Fake-Data Provenance** (see [`NEURAL_VISUALIZATION_SPEC.md`](NEURAL_VISUALIZATION_SPEC.md)).
