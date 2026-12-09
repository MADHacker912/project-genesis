# `dashboard/` — Neural Network Observatory Frontend

**Status:** Phases 1–3 Implemented (`Microscope Mode v1` + `Architecture Mode v1` + `Evaluation & Generation Inspector`).

Serves directly from the Python stdlib observatory server (`.venv/bin/genesis serve-dashboard`) with zero external CDN dependencies:
- **Strict Zero-Fake-Data Policy:** Renders `NO ACTIVE TELEMETRY STREAM` unless connected to a live SSE run or loaded from recorded `experiments/runs/<run_id>/events.jsonl` / `registry.json`.
- **Microscope Mode v1:** Interactive neuron/edge graph showing signed weights, step weight deltas (`Δw`), forward activations (`a`), backprop gradients (`∂L/∂a`, `∂L/∂w`), neuron inspector, step scrubber, loss/accuracy chart, and per-sample prediction table.
- **Architecture Mode v1:** Interactive Transformer block topology (`Token Emb + RoPE` -> `Blocks` -> `Final RMSNorm + LM Head`), hoverable `T × T` causal attention head heatmaps, per-block weight histograms, activation/gradient norms, loss/val-loss/checkpoint timeline, and real greedy probe generations.
- **Evaluation & Generation Inspector (Phase 3):** Displays real train/validation/test losses, perplexity, token accuracy, train-validation gaps, sequence-length curves, experiment registry checkpoints with best-validation and early-stopping status, plus interactive local checkpoint decoding (`temperature`, `top_k`, clickable token probability & Shannon entropy inspection).
