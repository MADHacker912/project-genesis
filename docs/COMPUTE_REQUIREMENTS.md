# Compute Requirements, Scaling Math & Hardware Transition Plan

This document combines **observed facts** from [`ENVIRONMENT_AUDIT.md`](ENVIRONMENT_AUDIT.md) with **analytical training estimates** under explicitly stated assumptions.

---

## 1. Observed Local Baseline (ThinkPad T420)

- **CPU:** `Intel Core i3-2310M @ 2.10 GHz` (Sandy Bridge, 2 cores / 4 threads, 3 MiB L3 cache).
- **SIMD Support:** Supports `AVX` (AVX1); **lacks `AVX2`, `FMA`, and `AVX-512`**.
- **RAM:** `11 GiB` total (`~6.4 GiB` available for workloads at idle, `4.0 GiB` swap).
- **GPU:** Intel HD Graphics 3000 (display only; **0 GiB CUDA/compute VRAM**).
- **Disk:** `95 GiB` available.

### Measured Phase 1 Local CPU Baseline (Observed)
Measured via `.venv/bin/genesis bench-cpu` (`Python 3.12.16`, `NumPy 2.5.5`) and saved in [`../experiments/phase1_cpu_benchmark.json`](../experiments/phase1_cpu_benchmark.json):
- **`64 × 64` fp32 matmul:** `0.0435 ms` avg (`12.062 GFLOP/s`)
- **`128 × 128` fp32 matmul:** `0.293 ms` avg (`14.316 GFLOP/s`)
- **`256 × 256` fp32 matmul:** `1.4378 ms` avg (`23.337 GFLOP/s`)
- **MicroMLP `[2, 4, 1]` end-to-end training (`autograd + AdamW`):** `100` steps in `120.02 ms` (`833.17 steps/sec`)

### Measured Phase 2 Pure-NumPy Transformer Performance Gate (Observed)
Measured via `.venv/bin/genesis bench-transformer-gate` ([`../experiments/phase2_performance_gate.json`](../experiments/phase2_performance_gate.json)):
- **Batched `fp32` attention matmul `(8, 4, 32, 16)` / `(8, 4, 64, 32)`:** `9.493 GFLOP/s` / `12.886 GFLOP/s`
- **Batched attention finite-difference max gradient error (`float64`):** `7.67e-11`
- **Micro Transformer (`2L, 4H, d=64, T=32, B=8, V=384, ~125K params`):** `63.01 ms/step`, **`4,062.8 tokens/sec`**, `47.55 MiB` peak traced memory
- **Small Transformer (`4L, 4H, d=128, T=64, B=8, V=512, ~857K params`):** `498.64 ms/step`, **`1,026.8 tokens/sec`**, `301.59 MiB` peak traced memory
- **Full `120`-step `nursery` training (`121,152` params, incl. eval + telemetry + generation):** `2,210.4 tokens/sec` avg, loss `5.784 -> 0.072`

### Measured Phase 3 Pure-NumPy Optimizations & Generalization Cost (Observed)
Measured directly on the ThinkPad T420 (`Python 3.12.16`, `NumPy 2.5.5`, [`../experiments/phase3_generalization_benchmark.json`](../experiments/phase3_generalization_benchmark.json)):
- **`no_grad()` Cyclic-GC Elimination + Length-Sorted Batched Eval (`36` val docs, `1,739` tokens, `2L, d=64, T=32`):**
  - Before (`_backward` closure retention + fragmented length bucketing): `1.78s` (`976.2 tokens/sec`), `36.27 MiB` traced peak.
  - After (`_set_backward` guard in `no_grad()` + sorted tight right-padded evaluation batches): **`0.42s` (`4,104.5 tokens/sec`, `4.2x` speedup), `7.47 MiB` traced peak (`4.86x` peak RAM reduction)**.
- **Peak Traced Memory & Throughput Across Training Scales (`compositional_stories_n450`, `V=384`, incl. `tracemalloc` overhead):**
  - `1L, d=48, B=8, T=32` (`46,224` params, 120 steps): `8.80s` (`3,490.7 tok/s`), `154.76 MiB` traced peak.
  - `2L, d=64, B=4, T=32` (`125,248` params, 120 steps): `21.85s` (`703.1 tok/s`), `185.31 MiB` traced peak.
  - `2L, d=64, B=8, T=32` (`125,248` params, 120 steps): `20.36s` (`1,508.6 tok/s`), `291.14 MiB` traced peak.
  - `2L, d=64, B=16, T=32` (`125,248` params, 120 steps): `27.92s` (`2,200.8 tok/s`), **`792.27 MiB`** traced peak (autograd intermediate tensors scale linearly with batch size `B`).
  - `3L, d=64, B=8, T=32` (`175,552` params, 120 steps): `24.83s` (`1,237.3 tok/s`), `484.05 MiB` traced peak.
  - `240`-step Phase 3 baseline (`checkpoints/phase3_compositional_baseline`): `49.05s` total training + full eval (`0.4468` test loss / `1.56` PPL).
- **Autoregressive Generation Throughput (`TextGenerator`, uncached `2L, d=64, T=32`, `36` tokens):** `~62–131 tokens/sec` on CPU (`0.28–0.58s` per 36-token completion).

*Note: PyTorch CPU wheel `tokens/sec` remains unmeasured while Gate 0 stays deferred.*

---

## 2. How Model Compute & Memory Are Calculated (Beginner Math)

### A. Training Compute Formula ($C \approx 6 \cdot N \cdot D$)
Following Kaplan et al. (2020) and Hoffmann et al. (2022, Chinchilla):
- Let **$N$** = number of trainable model parameters.
- Let **$D$** = total number of training tokens processed.
- A dense Transformer forward pass uses roughly **$2N$ FLOPs** (floating-point multiply/add operations) per token; the backward pass (computing gradients for activations and weights) uses roughly **$4N$ FLOPs** per token.
- Total training compute:
  $$C \approx 6 \cdot N \cdot D \text{ FLOPs}$$

*(Note: Compute-optimal Chinchilla scaling roughly pairs $D \approx 20 \cdot N$ tokens for standard pretraining, though tiny educational models are often trained with more or fewer tokens depending on corpus complexity.)*

### B. Static Training Memory Breakdown (`float32` on CPU / Standard AdamW)
Every parameter in standard `fp32` training occupies **4 bytes** across 4 persistent buffers:
1. Model weights: $4N$ bytes
2. Gradients: $4N$ bytes
3. AdamW first moment ($m$): $4N$ bytes
4. AdamW second moment ($v$): $4N$ bytes  
**Static state total = $16 \cdot N$ bytes** (before batch activations, temporary buffers, Python runtime, or OS memory!).

*(Mixed-precision `bf16` + `fp32` master weights on GPU changes memory layout, while activation checkpointing trades ~33% extra compute for large activation memory savings.)*

---

## 3. Model Tiers & Hardware Feasibility Estimates

### Stated Assumptions for Estimates Below
- **T420 CPU Assumption:** Without FMA and AVX2, a 2-core 2.10 GHz Sandy Bridge CPU has a theoretical `fp32` AVX peak around `~33.6 GFLOP/s` (`2 cores × 2.1 GHz × 8 fp32 ops/cycle` without FMA; actual end-to-end Transformer training efficiency on memory-bound attention + Python overhead typically achieves ~5%–20% of peak, i.e., roughly `~2–7 GFLOP/s` effective). **Treat this as an unbenchmarked hypothesis until Phase 1 measures real `tokens/sec`.**
- **Entry Cloud GPU Assumption (e.g., NVIDIA T4 16GB / L4 24GB / RTX 3060–4090):** Effective `fp16`/`bf16` training throughput typically spans `~20 TFLOP/s` (T4) to `~100+ TFLOP/s` (4090/A100)—roughly **3,000x to 15,000x faster** than a 2011 mobile dual-core CPU!

| Tier | Model Scale ($N$) | Example Config | Chinchilla ~20x Tokens ($D$) | Total Training FLOPs ($6ND$) | Static RAM (`16N`, `fp32`) | ThinkPad T420 CPU Feasibility | External GPU Feasibility |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Tier 0: Microscope / Toy** | `1K – 250K` | MLP (`d=8..64`) or 2-layer Transformer (`d=64`) | `50K – 5M` | `~3e8 – 7.5e12` | `< 4 MB` | **Seconds to ~30 min** (Ideal local target!) | Instant |
| **Tier 1: Micro-LM** | `1M – 10M` | 4–6 layers, `d=128..256`, `V=2K..4K` | `20M – 200M` | `~1.2e14 – 1.2e16` | `16 – 160 MB` (plus activations) | **Hours to weeks** (`1M` toy runs feasible; `10M` full 200M-token convergence impractical locally) | **~Minutes to ~2 hours** on 1x T4/L4/3090 |
| **Tier 2: Small Developmental** | `30M – 125M` | 8–12 layers, `d=384..768`, `V=8K..32K` | `600M – 2.5B` | `~1.1e17 – 1.9e18` | `480 MB – 2.0 GB` (+ several GB activations) | **Infeasible for training** (Months; thermal & RAM constrained). **Inference of small trained ckpts IS feasible locally!** | **~Hours to ~1–2 days** on 1x L4/A100/4090 |
| **Tier 3: Mid-Scale Research** | `350M – 1B+` | 24 layers, `d=1024..2048`, `V=32K` | `7B – 20B+` | `~1.5e19 – 1.2e20+` | `5.6 – 16+ GB` (needs `bf16` + distributed) | **Impossible locally** (Exceeds RAM and CPU time by years) | **Days on multi-GPU cluster** (4x–8x A100/H100) |

---

## 4. Which Experiments Stay Local vs. Move to External GPUs

### Run Locally on ThinkPad T420 (Phases 0–3 Evaluation/Generation, Phase 4 Inference, Small Phase 8 Tests)
1. **All code engineering, unit tests (`pytest`), type checking, and linting.**
2. **BPE tokenizer training & encoding benchmarks** on `1 MB – 100 MB` text corpora.
3. **Phase 1 Microscope Mode** (autograd validation, tiny MLPs, individual neuron visualization).
4. **Phase 2–3 Micro-Transformer training, leak-free eval & generalization ablations** (`<= 1M` params on toy/compositional corpora, causal mask checks, deterministic checkpoint & generation parity).
5. **Phase 4 Local Inference & Phase 5 Memory Engine:** Running inference on trained `1M–30M` checkpoints downloaded back from GPU runs!
6. **Dashboard UI hosting & offline replay** of `events.jsonl` logs and `registry.json` evaluation artifacts recorded locally or on remote GPUs.

### Require External GPU Compute (Scaled Pretraining `10M–125M`, Phase 6, Phase 7, Scaled Phase 8)
1. **Scaled Coherent Pretraining:** Training `10M–125M` parameter models on `200M–2.5B` tokens (e.g., TinyStories / FineWeb-Edu subsets) to reach open-domain English fluency (infeasible on pure-NumPy 2-core T420 CPU).
2. **Phase 6 SFT & Reasoning Sweeps:** Multi-epoch fine-tuning and evaluation suites over full benchmarks.
3. **Phase 7 Multi-Seed Architecture Ablations:** Training 3+ seeds each of baseline Transformer vs. candidate Genesis memory/SSM hybrids under matched token budgets.
4. **Phase 8 Scaled Continual Learning Stress Tests:** Repeated consolidation cycles with large replay buffers.

---

## 5. Practical Workflow for Future GPU Transition

When Phase 3 begins, Project Genesis should maintain a **single unified codebase**:
- Use a `device` abstraction (`cpu` vs. `cuda` with `bf16`/`fp16` autocast disabled cleanly on CPU).
- Develop and verify every model change with a **tiny 10-second CPU smoke test on the T420** (`batch=2, seq_len=32`) before spending any external GPU time.
- Save checkpoints and `events.jsonl` telemetry logs from remote GPU runs, then copy lightweight checkpoints back to the ThinkPad T420 for local inference, memory experiments, and Architecture Mode inspection.
