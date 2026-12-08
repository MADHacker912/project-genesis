# Neural Network Visualization Specification

**Status:** Phase 0 Architecture Specification  
**Core Rule:** **100% Real Telemetry Only.** Never simulate activity, fabricate metrics, or animate fake neuron firings.

---

## 1. Purpose & Design Philosophy

For a beginner learning how neural networks work—and for researchers debugging vanishing gradients, dead neurons, or forgetting—black-box training scripts printing `loss: 2.41` are not enough. Project Genesis treats observability as a first-class subsystem alongside the model itself.

The Neural Observatory runs as a decoupled local web dashboard (`dashboard/`) consuming real tensor telemetry emitted by `src/genesis/telemetry/`.

---

## 2. Hard Invariant: Zero Fake Data & Provenance Guarantee

Every visualization component must uphold these strict rules:

1. **No Synthetic Fallback Animations:** If no engine is running and no saved run log is loaded, the dashboard displays an explicit idle state: **`NO ACTIVE TELEMETRY STREAM`**. Never render decorative pulsing graphs or `random()` neuron glow.
2. **Traceable Event Provenance:** Every payload emitted by `TelemetryEmitter` includes:
   - `run_id` (UUID for the execution)
   - `git_sha` (exact code revision, or `"uncommitted"` flag)
   - `model_signature` (architecture name + parameter count + random seed)
   - `step` (monotonically increasing integer training/inference step)
   - `timestamp_ns` (monotonic clock)
   - `source` (`"train"`, `"eval"`, `"inference"`, or `"continual_gate"`)
3. **Immutable Audit Log:** Every streamed event can simultaneously write to `experiments/runs/<run_id>/events.jsonl` so any dashboard frame can be replayed offline and verified against actual saved tensors.
4. **Explicit Sampling Disclosure:** When Architecture Mode summarizes large tensors (e.g., plotting attention for token subset or weight histogram bins) instead of plotting all millions of weights, the UI displays the exact aggregation method and sampling step (`step_interval`).

---

## 3. Mode A: Microscope Mode (Small Networks & Individual Neurons)

**Target Models:** Toy MLPs, single-layer perceptron/autograd experiments, and micro-attention units where individual neurons and connections remain human-legible (typically `<= 64` neurons per layer and `<= 2,048` total trainable parameters).

### What Microscope Mode Visualizes
1. **Directed Network Graph:**
   - Every **input feature / token**, **hidden neuron**, and **output logit** appears as an explicit node.
   - Every **connection (weight)** appears as a directed edge between layers.
   - **Weight Value Encoding:** Edge color encodes sign (e.g., cool blue = negative, warm amber/coral = positive); thickness encodes magnitude `|w|`.
   - **Weight Change (`Δw`) Pulse:** Highlights exact edges whose weights changed significantly on the latest optimizer step (`w_t - w_{t-1}`).
2. **Live Neuron Activations:**
   - Node fill brightness/value reflects the exact scalar activation `a_i` produced during the latest forward pass for a specific input sample.
   - Hovering/clicking any neuron inspects: `pre_activation (z)`, `activation (a)`, `bias (b)`, and incoming weighted inputs.
3. **Backpropagation Gradients:**
   - Toggleable **Gradient Overlay** shows `∂L/∂a` on nodes and `∂L/∂w` on edges from the backward pass, making vanishing or exploding gradients immediately visible to beginners.
4. **Interactive Time Travel (Step Scrubber):**
   - Step forward/backward through logged steps (`step 0 -> step N`) to watch how random weights organize into meaningful detectors during training.
5. **Real Metrics Strip:**
   - Exact loss curve, accuracy/error on current batch, and live predicted probability bars for the active input.

### Microscope Event Schema (`microscope_step`)
```json
{
  "schema_version": "1.0",
  "mode": "microscope",
  "run_id": "20261208-run01",
  "step": 42,
  "loss": 0.1834,
  "sample_label": "input=[1, 0]",
  "layers": [
    {
      "layer_id": "hidden_0",
      "activations": [0.812, -0.041, 0.553],
      "grad_activations": [-0.021, 0.004, -0.015],
      "weights": [[0.42, -0.81], [0.11, 0.19], [-0.33, 0.74]],
      "weight_deltas": [[0.003, -0.002], [0.001, 0.0], [-0.002, 0.004]],
      "grad_weights": [[-0.03, 0.02], [-0.01, 0.0], [0.02, -0.04]],
      "biases": [0.05, -0.12, 0.01]
    }
  ]
}
```

---

## 4. Mode B: Architecture Mode (Transformers & Larger Models)

**Target Models:** Multi-layer Decoder-Only Transformers and experimental memory/SSM architectures (`100K` to `100M+` parameters) where drawing millions of individual edges is neither legible nor performant in a browser.

### What Architecture Mode Visualizes
1. **Interactive Block Topology:**
   - Shows Token Embedding (`+ RoPE`), stack of Transformer Blocks (`Block 0 .. Block L-1`, expanding into `RMSNorm -> Causal Attention -> Residual -> RMSNorm -> SwiGLU FFN`), Final `RMSNorm`, and `LM Head`.
   - Clicking any block opens its layer telemetry panel.
2. **Attention Head Inspector (`T × T` Causal Maps):**
   - Renders real `softmax(QK^T / sqrt(d_k))` attention heatmaps for selected `(layer, head)` pairs across real input tokens (inspired by Vig 2019, BertViz).
   - Clearly visualizes the lower-triangular causal mask (zeros above the diagonal) and lets users observe emergent heads (e.g., previous-token heads or induction patterns).
3. **Layer Health & Gradient Flow Diagnostics:**
   - Per-layer **Weight L2 Norm**, **Gradient L2 Norm** (detecting exploding/vanishing layers early), **Activation Variance**, and **Dead-Neuron / Near-Zero Ratio** in FFN gates.
   - Weight/gradient summary histograms (bin counts computed in Python, not raw multi-million-float payloads).
4. **Training Progress & Evaluation Curves:**
   - Training loss, held-out validation loss, **perplexity** (`exp(loss)`), learning rate schedule, gradient norm before/after clipping, and measured `tokens/sec`.
5. **Checkpoint & Continual Learning Timeline:**
   - Timeline markers for saved checkpoints, validation gates, continual learning updates, and **any automatic rollbacks** (highlighting why an update failed the regression gate).

---

## 5. System Architecture & T420 Performance Budget

To run smoothly on the Lenovo ThinkPad T420 (`2C/4T i3-2310M`, `11 GiB RAM`, integrated HD 3000 graphics):
- **Never serialize full large tensors every step:** Architecture Mode computes lightweight summaries (`mean`, `std`, `l2_norm`, `min`, `max`, compact 32-bin histograms, and 1 sample sequence's attention heads) every `K` steps (configurable, e.g., `K = 10` or `50`).
- **Overhead Target:** Telemetry extraction and streaming must add **`< 5%` wall-clock overhead** to CPU training loops.
- **Transport:** Lightweight Python local server (`FastAPI` or `aiohttp` + `WebSocket`, or standard library `http.server` + SSE/WebSocket) paired with fast Canvas/SVG rendering in `dashboard/` (no heavy Electron runtime or GPU-hungry 3D WebGL shaders required).
- **Offline Replay:** Any saved `events.jsonl` run can be opened directly in the dashboard after training finishes, including runs executed on an external cloud GPU!
