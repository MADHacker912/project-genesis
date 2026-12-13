# Project Genesis — Neural Model Evolution

**Status:** Architectural Policy (Effective R0+)  
**Baseline Preserved:** `checkpoints/phase3_compositional_baseline/best` (`125,248` parameters) remains preserved as a versioned baseline.

---

## 1. Removing the 125,248-Parameter Ceiling

Project Genesis is no longer constrained to `125,248` parameters. Future models may scale:
- Parameter count, embedding dimension (`d_model`), Transformer depth (`n_layers`), and attention heads (`n_heads`).
- Context window (`max_seq_len >= 256–512+` with KV caching).
- Tokenizer vocabulary size (`V = 4,096–16,384+`).
- Improved neural architectures (e.g., GQA, RoPE scaling, hybrid memory modules).

Every architectural scale-up must demonstrate measurable improvements on leak-free held-out evaluation benchmarks and never silently overwrite existing versioned checkpoints.

---

## 2. Progressive Training Roadmap

1. **General Language Pretraining** (open-licensed English & code corpora).
2. **Compositional Learning** (structured generalization).
3. **Supervised Instruction Fine-Tuning** (loss-masked SFT).
4. **Reasoning-Focused Training & Process Supervision** (step-level verification).
5. **Knowledge-Grounded Training** (conditioning on retrieved `genesis-library` evidence).
6. **Preference Optimization** (calibration & honest abstention).
7. **Continual Learning** (replay-balanced updates with snapshot rollback).

Small experiments and inference run locally on the ThinkPad T420 CPU; large pretraining and SFT runs target external GPU compute when authorized.
