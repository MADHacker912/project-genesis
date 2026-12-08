# Project Genesis — Project Charter

**Version:** 1.0 (Phase 0 Foundation)  
**License:** Apache License 2.0  
**Repository Status:** Research, Architecture, and Blueprint Phase (No trained model exists yet)

---

## 1. Mission Statement

**Project Genesis** is a long-term, open-source research and engineering initiative to design, build, train, visualize, and study a language intelligence system **completely from scratch**.

This project exists because using an API key or loading someone else's pretrained checkpoint does not teach how intelligence-like behavior emerges from math, data, optimization, and software systems. Every core component—tokenizer, neural network layers, training loop, inference engine, memory system, continual learning safeguards, and live neural observatory—will be built, inspected, and tested from first principles.

---

## 2. Core Vision & Developmental Inspiration

Project Genesis organizes its long-term research around a staged learning lifecycle inspired by how humans progress from raw perception to structured language, memory, reasoning, personality, and lifelong refinement:

| Stage | Developmental Concept | Concrete Engineering Translation |
| --- | --- | --- |
| **1. Initialization** | Blank, unshaped capacity | Random weight initialization with deterministic seeds (`seed` logged). Zero pretrained weights. |
| **2. Observation** | Processing structured input | Dataset curation, byte/token streaming, statistical vocabulary learning, and initial pattern fitting. |
| **3. Language Acquisition** | Vocabulary, grammar, structure | From-scratch BPE tokenization and next-token autoregressive pretraining on clean text corpora. |
| **4. Interaction** | Communicating with humans | Local inference engine, KV-caching, sampling controls, and turn-based dialogue formatting. |
| **5. Memory** | Retaining & retrieving experiences | Persistent structured episodic + semantic memory store external to raw model weights. |
| **6. Reasoning** | Solving unfamiliar problems | Structured multi-step evaluation tasks, supervised reasoning traces, and verifiable logic tests. |
| **7. Personality** | Consistent behavioral style | Explicit system conditioning, supervised dialogue fine-tuning, and preference alignment (DPO). |
| **8. Continual Learning** | Improving safely over time | Verified candidate filtering, replay mixing, regression benchmark gates, and rollback protection. |

### Crucial Scientific Clarification

> **Human learning is a design inspiration, not a biological equivalence claim.**  
> Biological brains operate through spiking electrochemical synapses, neuromodulators, and embodied survival feedback. Artificial neural networks operate through matrix multiplications, floating-point tensors, backpropagation, and discrete gradient steps. Project Genesis makes **no claim** of consciousness, sentience, or biological equivalence.

---

## 3. Non-Negotiable Technical Rules

Every contributor and automated check must uphold these core constraints:

1. **Random Initialization Only**: All model weights start from documented random initialization (e.g., scaled normal/Xavier/Kaiming variants). Importing or fine-tuning third-party pretrained LLM weights is strictly forbidden.
2. **Zero External LLM APIs in Runtime**: OpenAI, Gemini, Claude, or third-party inference endpoints must never power Project Genesis's runtime generation, reasoning, or chat loop.
3. **Permitted Low-Level Libraries**: Foundational numerical and engineering libraries (`Python`, `NumPy`, `PyTorch`, `FastAPI`/web visualization tools, `pytest`) are allowed because they provide tensor arithmetic and autograd primitives rather than pretrained intelligence.
4. **End-to-End Ownership**: We build our own tokenizer, neural architecture modules, training engine, inference loop, memory retrieval system, continual learning pipeline, and live telemetry dashboard.
5. **100% Real Telemetry in Visualization**: The neural network dashboard (both Microscope Mode and Architecture Mode) must reflect actual runtime tensors, weights, activations, gradients, and loss emitted by the training/inference engine. Fake waveforms, random neuron flashes, or simulated progress are strictly prohibited.
6. **Reproducibility First**: Every experiment records exact random seeds, git commit hashes, dataset versions/hashes, software versions, and configuration files.
7. **Scientific Honesty**: Implementing a standard Transformer independently is a valuable engineering milestone—not a novel invention. Any claim of an original Project Genesis architectural improvement must be backed by controlled baseline comparisons and ablation tests.

---

## 4. Open-Source & Security Governance

- **License**: Apache License 2.0 ([`../LICENSE`](../LICENSE)).
- **Primary Source Control**: GitHub (to be linked once repository availability and authorization are confirmed by the project owner).
- **Development Cycle**: Implement scoped changes -> Run automated tests -> Review code -> Update documentation -> Commit cleanly -> Push verified updates.
- **Privacy & Secret Hygiene**: Never commit API keys, credentials, `.env` files, private datasets, or personal conversation logs to version control.

---

## 5. What Project Genesis Is NOT

To keep expectations grounded and honest, Project Genesis is **not**:
- A quick weekend project to beat commercial frontier models (which cost millions of dollars in GPU clusters and trillions of tokens).
- A chatbot wrapper around external APIs or open-weight checkpoints like Llama/Mistral/Qwen.
- A finished AI at Phase 0. At Phase 0, **zero model parameters have been trained**; this charter marks the foundation before Phase 1 code begins.
