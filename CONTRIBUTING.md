# Contributing to Project Genesis

Thank you for your interest in contributing to **Project Genesis** — an open-source, from-scratch research and engineering project building a language intelligence system, continual learning pipeline, and live neural network visualization platform.

All contributions are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

---

## Core Engineering Principles (Non-Negotiable)

Before proposing a pull request or opening a feature issue, make sure your work respects all core project rules:

1. **Train From Scratch Only**: No pretrained model weights, no loading external LLM checkpoints, and no calling external LLM APIs (OpenAI, Gemini, Claude, etc.) inside Project Genesis's runtime intelligence engine.
2. **Real Telemetry Only**: Every number, activation, gradient, weight delta, attention map, and loss metric shown in the visualization dashboard must come directly from real execution telemetry. Never generate fake animations, mock metrics, or synthetic curves disguised as live model activity.
3. **Intellectual Honesty**: Clearly distinguish between implementing established papers (e.g., standard Transformers, BPE, EWC) and proposing original architectural hypotheses. Back every novel claim with reproducible ablation experiments.
4. **Beginner-Accessible Code & Docs**: Write modular code with clear type hints, docstrings explaining *why* (not just *what*), and plain-language explanations for complex math or systems concepts.
5. **Privacy & Security Hygiene**: Never commit API keys, `.env` secrets, credentials, private datasets, copyrighted corpora without license verification, or personal user conversations.

---

## Development Workflow

Follow this six-step workflow for every change:

1. **Implement small, scoped changes**: Work within the current milestone phase. Avoid giant unreviewed code dumps.
2. **Write and run automated tests**: Every module, tokenizer edge case, math invariant, and safety check must have deterministic unit/integration tests (`pytest`). Never skip or fake test results.
3. **Review code & reproducibility**: Verify deterministic seeding, config logging, type hints, and adherence to [`docs/ARCHITECTURE_DECISIONS.md`](docs/ARCHITECTURE_DECISIONS.md).
4. **Update documentation**: Update relevant docs, datasheets, or Architecture Decision Records (ADRs) when designs or interfaces change.
5. **Commit meaningful changes**: Use clear, descriptive commit messages (e.g., `feat(tokenizer): implement byte-level BPE trainer and round-trip tests`).
6. **Push and verify GitHub sync**: Push every verified task/milestone cleanly to `origin/main` (never force-push), confirm remote GitHub HEAD matches your local commit SHA, and verify the working tree is clean with zero ignored secrets, datasets, or binary weights staged.

---

## Checklist Before Opening a Pull Request

- [ ] No pretrained weights or external LLM runtime dependencies introduced.
- [ ] All unit and integration tests pass on a fresh run after the final edit.
- [ ] Any dataset added or referenced includes a provenance entry following [`docs/DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md).
- [ ] Any architectural or dependency change includes an ADR entry in [`docs/ARCHITECTURE_DECISIONS.md`](docs/ARCHITECTURE_DECISIONS.md).
- [ ] Visualization changes preserve strict telemetry provenance (no fake/random data).
- [ ] No private logs, API keys, or binary checkpoints staged in git.

---

## Questions & Discussions

If you are new to machine learning or systems programming, you are explicitly welcome here! Start by reading [`docs/PROJECT_CHARTER.md`](docs/PROJECT_CHARTER.md) and [`docs/TECHNICAL_BLUEPRINT.md`](docs/TECHNICAL_BLUEPRINT.md) to see how each part fits together.
