# `configs/` — Reproducible Experiment Configurations (Planned)

**Status:** Phase 0 (Planning).

Starting in Phase 1, every training, tokenization, evaluation, and continual-learning run will be driven by a version-controlled configuration file recording:
- Random seed(s)
- Dataset manifest hash & split identifiers
- Tokenizer vocabulary size and configuration
- Model architecture hyperparameters
- Optimizer, learning rate schedule, and batch settings
- Telemetry sampling interval and target mode (`microscope` vs. `architecture`)
