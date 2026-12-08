(() => {
  "use strict";

  const state = {
    uiMode: "microscope", // "microscope" or "architecture"
    events: [],
    currentIndex: 0,
    activeRunId: null,
    activeSample: 0,
    overlay: "weights",
    selectedNode: null,
    renderedNodes: [],
    selectedBlockIdx: 0,
    selectedHeadIdx: 0,
    renderedBlocks: [],
    attnGridRect: null,
    playing: false,
    playTimer: null,
    sse: null,
  };

  const el = {
    tabMicro: document.getElementById("tab-microscope"),
    tabArch: document.getElementById("tab-architecture"),
    microControls: document.getElementById("microscope-controls"),
    archControls: document.getElementById("architecture-controls"),
    microView: document.getElementById("microscope-view"),
    archView: document.getElementById("architecture-view"),
    runSelect: document.getElementById("run-select"),
    refreshRunsBtn: document.getElementById("refresh-runs-btn"),
    trainForm: document.getElementById("train-form"),
    startTrainBtn: document.getElementById("start-train-btn"),
    trainStatusMsg: document.getElementById("train-status-msg"),
    tfTrainForm: document.getElementById("tf-train-form"),
    startTfBtn: document.getElementById("start-tf-btn"),
    tfStatusMsg: document.getElementById("tf-status-msg"),
    overlaySelect: document.getElementById("overlay-select"),
    sampleSelect: document.getElementById("sample-select"),
    blockSelect: document.getElementById("block-select"),
    headSelect: document.getElementById("head-select"),
    inspectorTitle: document.getElementById("inspector-title"),
    inspectorBody: document.getElementById("inspector-body"),
    streamBadge: document.getElementById("stream-badge"),
    stepSummary: document.getElementById("step-summary"),
    firstBtn: document.getElementById("first-step-btn"),
    prevBtn: document.getElementById("prev-step-btn"),
    playPauseBtn: document.getElementById("play-pause-btn"),
    nextBtn: document.getElementById("next-step-btn"),
    lastBtn: document.getElementById("last-step-btn"),
    stepSlider: document.getElementById("step-slider"),
    microCanvas: document.getElementById("microscope-canvas"),
    lossCanvas: document.getElementById("loss-canvas"),
    chartReadout: document.getElementById("chart-readout"),
    gradNormReadout: document.getElementById("grad-norm-readout"),
    predTableBody: document.querySelector("#predictions-table tbody"),
    archBlocksCanvas: document.getElementById("arch-blocks-canvas"),
    attnCanvas: document.getElementById("attn-canvas"),
    archLossCanvas: document.getElementById("arch-loss-canvas"),
    weightHistCanvas: document.getElementById("weight-hist-canvas"),
    archParamReadout: document.getElementById("arch-param-readout"),
    attnHoverReadout: document.getElementById("attn-hover-readout"),
    archChartReadout: document.getElementById("arch-chart-readout"),
    archHistLabel: document.getElementById("arch-hist-label"),
    probeGenBox: document.getElementById("probe-gen-box"),
  };

  function signedColor(value, scale) {
    const norm = Math.max(-1, Math.min(1, value / Math.max(scale, 1e-6)));
    const alpha = 0.25 + 0.75 * Math.abs(norm);
    if (Math.abs(norm) < 0.03) {
      return "rgba(72, 79, 88, 0.55)";
    }
    return norm >= 0
      ? `rgba(247, 129, 102, ${alpha.toFixed(3)})`
      : `rgba(88, 166, 255, ${alpha.toFixed(3)})`;
  }

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(rect.width * dpr));
    const height = Math.max(1, Math.floor(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function switchUiMode(mode) {
    state.uiMode = mode;
    const isArch = mode === "architecture";
    el.tabMicro.classList.toggle("active", !isArch);
    el.tabArch.classList.toggle("active", isArch);
    el.microControls.classList.toggle("hidden", isArch);
    el.archControls.classList.toggle("hidden", !isArch);
    el.microView.classList.toggle("hidden", isArch);
    el.archView.classList.toggle("hidden", !isArch);
    el.inspectorTitle.textContent = isArch ? "Block & Layer Telemetry" : "Neuron Inspector";
    renderCurrentStep();
  }

  function updateScrubberControls() {
    const hasEvents = state.events.length > 0;
    const maxIdx = Math.max(0, state.events.length - 1);
    el.firstBtn.disabled = !hasEvents || state.currentIndex <= 0;
    el.prevBtn.disabled = !hasEvents || state.currentIndex <= 0;
    el.nextBtn.disabled = !hasEvents || state.currentIndex >= maxIdx;
    el.lastBtn.disabled = !hasEvents || state.currentIndex >= maxIdx;
    el.playPauseBtn.disabled = !hasEvents || state.events.length < 2;
    el.stepSlider.disabled = !hasEvents;
    el.stepSlider.max = String(maxIdx);
    el.stepSlider.value = String(state.currentIndex);
    el.playPauseBtn.textContent = state.playing ? "Pause" : "Play";
  }

  function populateSampleSelect(event) {
    if (!event || !event.sample_labels) {
      el.sampleSelect.innerHTML = '<option value="0">--</option>';
      el.sampleSelect.disabled = true;
      return;
    }
    state.activeSample = Math.max(0, Math.min(state.activeSample, event.sample_labels.length - 1));
    el.sampleSelect.innerHTML = "";
    event.sample_labels.forEach((lbl, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${idx}: ${lbl}`;
      el.sampleSelect.appendChild(opt);
    });
    el.sampleSelect.value = String(state.activeSample);
    el.sampleSelect.disabled = false;
  }

  function populateBlockHeadSelectors(event) {
    if (!event || event.mode !== "architecture") {
      el.blockSelect.innerHTML = '<option value="0">Block 0</option>';
      el.headSelect.innerHTML = '<option value="0">Head 0</option>';
      el.blockSelect.disabled = true;
      el.headSelect.disabled = true;
      return;
    }
    el.blockSelect.innerHTML = "";
    for (let b = 0; b < event.n_layers; b += 1) {
      const opt = document.createElement("option");
      opt.value = String(b);
      opt.textContent = `Block ${b}`;
      el.blockSelect.appendChild(opt);
    }
    state.selectedBlockIdx = Math.min(state.selectedBlockIdx, Math.max(0, event.n_layers - 1));
    el.blockSelect.value = String(state.selectedBlockIdx);
    el.blockSelect.disabled = false;

    el.headSelect.innerHTML = "";
    for (let h = 0; h < event.n_heads; h += 1) {
      const opt = document.createElement("option");
      opt.value = String(h);
      opt.textContent = `Head ${h}`;
      el.headSelect.appendChild(opt);
    }
    state.selectedHeadIdx = Math.min(state.selectedHeadIdx, Math.max(0, event.n_heads - 1));
    el.headSelect.value = String(state.selectedHeadIdx);
    el.headSelect.disabled = false;
  }

  // ==================== MICROSCOPE MODE RENDERING ====================

  function renderMicroInspector(event) {
    if (!event || event.mode !== "microscope") {
      el.inspectorBody.textContent =
        "No Microscope telemetry loaded. Select a MicroMLP run or train one.";
      return;
    }
    if (!state.selectedNode) {
      el.inspectorBody.textContent =
        "Click any neuron node on the canvas to inspect its real forward value, bias, backprop gradient, and edge weights.";
      return;
    }
    const { layerIndex, neuronIndex } = state.selectedNode;
    const sampleIdx = Math.min(state.activeSample, event.inputs.length - 1);
    if (layerIndex === 0) {
      const label = event.input_labels[neuronIndex] || `in_${neuronIndex}`;
      const val = event.inputs[sampleIdx][neuronIndex];
      el.inspectorBody.textContent =
        `Input Node: ${label}\n` +
        `Sample #${sampleIdx}: ${event.sample_labels[sampleIdx]}\n` +
        `Value: ${val.toFixed(6)}`;
      return;
    }

    const layer = event.layers[layerIndex - 1];
    if (!layer || neuronIndex >= layer.out_features) {
      state.selectedNode = null;
      renderMicroInspector(event);
      return;
    }

    const z = layer.pre_activations[sampleIdx][neuronIndex];
    const a = layer.activations[sampleIdx][neuronIndex];
    const ga = layer.grad_activations[sampleIdx][neuronIndex];
    const b = layer.biases[neuronIndex];
    const gb = layer.grad_biases[neuronIndex];

    const incomingLines = [];
    for (let i = 0; i < layer.in_features; i += 1) {
      const w = layer.weights[i][neuronIndex];
      const dw = layer.weight_deltas[i][neuronIndex];
      const gw = layer.grad_weights[i][neuronIndex];
      incomingLines.push(
        `  in[${i}] w=${w.toFixed(4)} Δw=${dw >= 0 ? "+" : ""}${dw.toFixed(5)} ∂L/∂w=${gw.toFixed(4)}`
      );
    }

    el.inspectorBody.textContent =
      `Layer: ${layer.layer_id} (${layer.activation_fn}) · Neuron #${neuronIndex}\n` +
      `pre_act (z) = ${z.toFixed(6)}\n` +
      `act     (a) = ${a.toFixed(6)}\n` +
      `∂L/∂a       = ${ga.toFixed(6)}\n` +
      `bias    (b) = ${b.toFixed(6)} (∂L/∂b=${gb.toFixed(5)})\n` +
      `Incoming weights:\n${incomingLines.join("\n")}`;
  }

  function renderPredictionsTable(event) {
    if (!event || event.mode !== "microscope") {
      el.predTableBody.innerHTML =
        '<tr><td colspan="3" class="empty-cell">No Microscope telemetry loaded.</td></tr>';
      el.gradNormReadout.textContent = "";
      return;
    }
    el.gradNormReadout.textContent = `grad_norm=${event.grad_norm.toFixed(4)}`;
    el.predTableBody.innerHTML = "";
    event.sample_labels.forEach((lbl, idx) => {
      const tr = document.createElement("tr");
      if (idx === state.activeSample) tr.className = "active-row";
      tr.style.cursor = "pointer";
      tr.addEventListener("click", () => {
        state.activeSample = idx;
        el.sampleSelect.value = String(idx);
        renderCurrentStep();
      });

      const tdLbl = document.createElement("td");
      tdLbl.textContent = lbl;

      const tdTarget = document.createElement("td");
      if (event.task_type === "binary") {
        tdTarget.textContent = String(event.targets[idx][0]);
      } else {
        const clsIdx = event.targets[idx];
        tdTarget.textContent = event.output_labels[clsIdx] || String(clsIdx);
      }

      const tdPred = document.createElement("td");
      if (event.task_type === "binary") {
        tdPred.textContent = `p=${event.predictions[idx][0].toFixed(4)}`;
      } else {
        const probs = event.predictions[idx];
        const topIdx = probs.indexOf(Math.max(...probs));
        const topLbl = event.output_labels[topIdx] || String(topIdx);
        tdPred.textContent = `${topLbl} (${probs[topIdx].toFixed(3)})`;
      }

      tr.appendChild(tdLbl);
      tr.appendChild(tdTarget);
      tr.appendChild(tdPred);
      el.predTableBody.appendChild(tr);
    });
  }

  function renderMicroscopeGraph(event) {
    const { ctx, width, height } = resizeCanvas(el.microCanvas);
    ctx.clearRect(0, 0, width, height);
    state.renderedNodes = [];

    if (!event || event.mode !== "microscope") {
      ctx.fillStyle = "#8b949e";
      ctx.font = "13px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "NO ACTIVE TELEMETRY STREAM — Select a Microscope run or click 'Train MicroMLP'.",
        width / 2,
        height / 2
      );
      return;
    }

    const sampleIdx = Math.min(state.activeSample, event.inputs.length - 1);
    const columnCount = 1 + event.layers.length;
    const padX = Math.min(110, width * 0.14);
    const padY = 44;
    const usableW = Math.max(120, width - padX * 2);
    const usableH = Math.max(120, height - padY * 2);

    const columns = [
      {
        title: "Input",
        nodes: event.input_labels.map((lbl, i) => ({
          label: lbl,
          value: event.inputs[sampleIdx][i],
          grad: 0,
        })),
      },
    ];

    event.layers.forEach((layer) => {
      columns.push({
        title: `${layer.layer_id} (${layer.activation_fn})`,
        nodes: Array.from({ length: layer.out_features }, (_, j) => ({
          label: `${layer.layer_id}[${j}]`,
          value: layer.activations[sampleIdx][j],
          grad: layer.grad_activations[sampleIdx][j],
        })),
      });
    });

    const nodePositions = columns.map((col, colIdx) => {
      const x = padX + (columnCount === 1 ? usableW / 2 : (usableW * colIdx) / (columnCount - 1));
      const count = col.nodes.length;
      return col.nodes.map((node, rowIdx) => {
        const y = padY + ((rowIdx + 0.5) * usableH) / Math.max(count, 1);
        return { x, y, ...node, layerIndex: colIdx, neuronIndex: rowIdx };
      });
    });

    let edgeMax = 0.05;
    event.layers.forEach((layer) => {
      const matrix =
        state.overlay === "gradients"
          ? layer.grad_weights
          : state.overlay === "deltas"
          ? layer.weight_deltas
          : layer.weights;
      matrix.forEach((row) => row.forEach((v) => {
        edgeMax = Math.max(edgeMax, Math.abs(v));
      }));
    });

    event.layers.forEach((layer, lIdx) => {
      const srcNodes = nodePositions[lIdx];
      const dstNodes = nodePositions[lIdx + 1];
      const matrix =
        state.overlay === "gradients"
          ? layer.grad_weights
          : state.overlay === "deltas"
          ? layer.weight_deltas
          : layer.weights;

      for (let i = 0; i < srcNodes.length; i += 1) {
        for (let j = 0; j < dstNodes.length; j += 1) {
          const val = matrix[i][j];
          ctx.beginPath();
          ctx.moveTo(srcNodes[i].x, srcNodes[i].y);
          ctx.lineTo(dstNodes[j].x, dstNodes[j].y);
          ctx.strokeStyle = signedColor(val, edgeMax);
          ctx.lineWidth = 1 + 3.2 * Math.min(1, Math.abs(val) / edgeMax);
          ctx.stroke();
        }
      }
    });

    const nodeRadius = Math.max(
      12,
      Math.min(20, usableH / (Math.max(...columns.map((c) => c.nodes.length)) * 3.1))
    );
    nodePositions.forEach((colNodes, colIdx) => {
      ctx.fillStyle = "#8b949e";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(columns[colIdx].title, colNodes[0].x, 20);

      colNodes.forEach((n) => {
        const displayVal = state.overlay === "gradients" && colIdx > 0 ? n.grad : n.value;
        const valScale = state.overlay === "gradients" ? 0.5 : 1.0;

        ctx.beginPath();
        ctx.arc(n.x, n.y, nodeRadius, 0, Math.PI * 2);
        ctx.fillStyle = signedColor(displayVal, valScale);
        ctx.fill();

        const isSelected =
          state.selectedNode &&
          state.selectedNode.layerIndex === n.layerIndex &&
          state.selectedNode.neuronIndex === n.neuronIndex;
        ctx.lineWidth = isSelected ? 2.5 : 1.5;
        ctx.strokeStyle = isSelected ? "#f0f6fc" : "#30363d";
        ctx.stroke();

        ctx.fillStyle = "#f0f6fc";
        ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(displayVal.toFixed(2), n.x, n.y);

        if (colIdx === 0 || colIdx === nodePositions.length - 1) {
          ctx.fillStyle = "#c9d1d9";
          ctx.textAlign = colIdx === 0 ? "right" : "left";
          const lblText =
            colIdx === 0 ? n.label : event.output_labels[n.neuronIndex] || n.label;
          ctx.fillText(
            lblText,
            colIdx === 0 ? n.x - nodeRadius - 8 : n.x + nodeRadius + 8,
            n.y
          );
        }

        state.renderedNodes.push({ ...n, radius: nodeRadius });
      });
    });
  }

  function renderMicroLossChart() {
    const { ctx, width, height } = resizeCanvas(el.lossCanvas);
    ctx.clearRect(0, 0, width, height);

    const microEvents = state.events.filter((e) => e.mode === "microscope");
    if (microEvents.length === 0) {
      el.chartReadout.textContent = "";
      ctx.fillStyle = "#8b949e";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No logged steps to plot.", width / 2, height / 2);
      return;
    }

    const losses = microEvents.map((e) => e.loss);
    const accs = microEvents.map((e) => e.accuracy);
    const maxLoss = Math.max(0.1, ...losses);
    const minLoss = Math.min(0.0, ...losses);
    const padL = 42;
    const padR = 16;
    const padT = 14;
    const padB = 24;
    const plotW = Math.max(40, width - padL - padR);
    const plotH = Math.max(40, height - padT - padB);
    const n = microEvents.length;

    ctx.strokeStyle = "#21262d";
    ctx.lineWidth = 1;
    [0, 0.5, 1].forEach((frac) => {
      const y = padT + plotH * frac;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    });

    const xFor = (idx) => (n === 1 ? padL : padL + (plotW * idx) / (n - 1));

    ctx.beginPath();
    accs.forEach((acc, i) => {
      const x = xFor(i);
      const y = padT + plotH * (1 - Math.max(0, Math.min(1, acc)));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#58a6ff";
    ctx.lineWidth = 1.75;
    ctx.stroke();

    ctx.beginPath();
    losses.forEach((loss, i) => {
      const x = xFor(i);
      const frac = (loss - minLoss) / Math.max(maxLoss - minLoss, 1e-6);
      const y = padT + plotH * (1 - frac);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#f78166";
    ctx.lineWidth = 2;
    ctx.stroke();

    const curX = xFor(Math.min(state.currentIndex, n - 1));
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + plotH);
    ctx.strokeStyle = "#8b949e";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#8b949e";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText(maxLoss.toFixed(2), padL - 6, padT + 8);
    ctx.fillText(minLoss.toFixed(2), padL - 6, padT + plotH);

    const curEvt = microEvents[Math.min(state.currentIndex, n - 1)];
    el.chartReadout.textContent = `loss=${curEvt.loss.toFixed(4)} · acc=${(curEvt.accuracy * 100).toFixed(1)}%`;
  }

  // ==================== ARCHITECTURE MODE RENDERING ====================

  function renderArchInspector(event) {
    if (!event || event.mode !== "architecture") {
      el.inspectorBody.textContent =
        "No Architecture telemetry loaded. Select a Transformer run or click 'Train Transformer'.";
      return;
    }
    const block = event.blocks[state.selectedBlockIdx] || event.blocks[0];
    if (!block) return;

    el.inspectorBody.textContent =
      `Block ${block.block_idx} Telemetry (Step ${event.step})\n` +
      `RMSNorm1 mean w = ${block.norm1_weight_mean.toFixed(4)}\n` +
      `RMSNorm2 mean w = ${block.norm2_weight_mean.toFixed(4)}\n` +
      `Attn ||W||_2    = ${block.attn_weight_l2.toFixed(4)}\n` +
      `Attn ||∇W||_2   = ${block.attn_grad_l2.toFixed(4)}\n` +
      `Attn act std    = ${block.attn_act_stats.std.toFixed(4)}\n` +
      `SwiGLU ||W||_2  = ${block.ffn_weight_l2.toFixed(4)}\n` +
      `SwiGLU ||∇W||_2 = ${block.ffn_grad_l2.toFixed(4)}\n` +
      `SwiGLU deadfrac = ${(block.ffn_dead_ratio * 100).toFixed(1)}%\n` +
      `Block out ||a|| = ${block.block_out_stats.l2.toFixed(3)}\n` +
      `Emb ||W||_2     = ${event.embedding.weight_l2.toFixed(3)} (||∇||=${event.embedding.grad_l2.toFixed(3)})\n` +
      `LM Head tied    = ${event.lm_head.tied_embeddings}`;
  }

  function renderArchBlockDiagram(event) {
    const { ctx, width, height } = resizeCanvas(el.archBlocksCanvas);
    ctx.clearRect(0, 0, width, height);
    state.renderedBlocks = [];

    if (!event || event.mode !== "architecture") {
      el.archParamReadout.textContent = "";
      ctx.fillStyle = "#8b949e";
      ctx.font = "13px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "NO ACTIVE TELEMETRY STREAM — Select a Transformer run or click 'Train Transformer'.",
        width / 2,
        height / 2
      );
      return;
    }

    el.archParamReadout.textContent =
      `${event.parameter_count.toLocaleString()} params · V=${event.vocab_size} · d=${event.d_model}`;

    const nodes = [
      {
        kind: "emb",
        title: "Token Emb + RoPE",
        line1: `||W||=${event.embedding.weight_l2.toFixed(2)}  ||∇||=${event.embedding.grad_l2.toFixed(2)}`,
        line2: `act std=${event.embedding.act_stats.std.toFixed(3)}`,
      },
      ...event.blocks.map((b) => ({
        kind: "block",
        blockIdx: b.block_idx,
        title: `Block ${b.block_idx}: RMSNorm → Causal MHA → SwiGLU`,
        line1: `attn ||W||=${b.attn_weight_l2.toFixed(2)}  ffn ||W||=${b.ffn_weight_l2.toFixed(2)}`,
        line2: `||∇||=${(b.attn_grad_l2 + b.ffn_grad_l2).toFixed(3)}  act||a||=${b.block_out_stats.l2.toFixed(1)}  dead=${(b.ffn_dead_ratio * 100).toFixed(0)}%`,
      })),
      {
        kind: "head",
        title: `Final RMSNorm → LM Head${event.lm_head.tied_embeddings ? " (Tied)" : ""}`,
        line1: `||W||=${event.lm_head.weight_l2.toFixed(2)}  norm_w=${event.final_norm.weight_mean.toFixed(3)}`,
        line2: `loss=${event.loss.toFixed(4)}  ppl=${event.perplexity.toFixed(2)}`,
      },
    ];

    const padX = 20;
    const padY = 14;
    const boxW = Math.max(160, width - padX * 2);
    const gap = 10;
    const boxH = Math.min(64, Math.max(42, (height - padY * 2 - gap * (nodes.length - 1)) / nodes.length));
    const totalH = boxH * nodes.length + gap * (nodes.length - 1);
    const startY = Math.max(padY, (height - totalH) / 2);

    nodes.forEach((node, idx) => {
      const y = startY + idx * (boxH + gap);
      const isSelected = node.kind === "block" && node.blockIdx === state.selectedBlockIdx;

      if (idx > 0) {
        ctx.beginPath();
        ctx.moveTo(width / 2, y - gap);
        ctx.lineTo(width / 2, y);
        ctx.strokeStyle = "#58a6ff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      ctx.fillStyle = isSelected ? "#1c2634" : "#161b22";
      ctx.strokeStyle = isSelected ? "#58a6ff" : "#30363d";
      ctx.lineWidth = isSelected ? 2 : 1;
      ctx.beginPath();
      ctx.roundRect(padX, y, boxW, boxH, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isSelected ? "#79c0ff" : "#c9d1d9";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(node.title, padX + 12, y + 7);

      ctx.fillStyle = "#8b949e";
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(node.line1, padX + 12, y + 24);
      if (boxH >= 52) {
        ctx.fillText(node.line2, padX + 12, y + 38);
      }

      if (node.kind === "block") {
        state.renderedBlocks.push({ x: padX, y, w: boxW, h: boxH, blockIdx: node.blockIdx });
      }
    });
  }

  function renderAttentionHeatmap(event) {
    const { ctx, width, height } = resizeCanvas(el.attnCanvas);
    ctx.clearRect(0, 0, width, height);
    state.attnGridRect = null;

    if (!event || event.mode !== "architecture") {
      ctx.fillStyle = "#8b949e";
      ctx.font = "13px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No attention matrix loaded.", width / 2, height / 2);
      return;
    }

    const block = event.blocks[state.selectedBlockIdx] || event.blocks[0];
    const headMatrix = block && block.attention_heads[state.selectedHeadIdx];
    const tokens = event.probe_tokens || [];
    if (!headMatrix || headMatrix.length === 0) return;

    const seqLen = headMatrix.length;
    const padL = 56;
    const padT = 36;
    const padR = 14;
    const padB = 14;
    const gridSize = Math.max(40, Math.min(width - padL - padR, height - padT - padB));
    const cell = gridSize / seqLen;
    const originX = padL + Math.max(0, (width - padL - padR - gridSize) / 2);
    const originY = padT;

    state.attnGridRect = { x: originX, y: originY, size: gridSize, cell, seqLen, tokens, headMatrix };

    for (let r = 0; r < seqLen; r += 1) {
      for (let c = 0; c < seqLen; c += 1) {
        const w = headMatrix[r][c];
        const x = originX + c * cell;
        const y = originY + r * cell;
        if (c > r) {
          ctx.fillStyle = "#11161d";
        } else {
          const alpha = Math.max(0.06, Math.min(1.0, w));
          ctx.fillStyle = `rgba(247, 129, 102, ${alpha.toFixed(3)})`;
        }
        ctx.fillRect(x, y, cell - 0.5, cell - 0.5);
      }
    }

    ctx.strokeStyle = "#30363d";
    ctx.lineWidth = 1;
    ctx.strokeRect(originX, originY, gridSize, gridSize);

    // Axis token labels
    ctx.fillStyle = "#8b949e";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    const stepLbl = seqLen > 16 ? 2 : 1;
    for (let i = 0; i < seqLen; i += stepLbl) {
      const tok = (tokens[i] || String(i)).replace(/\n/g, "\\n").slice(0, 6);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(tok, originX - 5, originY + (i + 0.5) * cell);

      ctx.save();
      ctx.translate(originX + (i + 0.5) * cell, originY - 5);
      ctx.rotate(-Math.PI / 4);
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(tok, 0, 0);
      ctx.restore();
    }
  }

  function renderArchLossChart() {
    const { ctx, width, height } = resizeCanvas(el.archLossCanvas);
    ctx.clearRect(0, 0, width, height);

    const archEvents = state.events.filter((e) => e.mode === "architecture");
    if (archEvents.length === 0) {
      el.archChartReadout.textContent = "";
      ctx.fillStyle = "#8b949e";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No logged Transformer steps to plot.", width / 2, height / 2);
      return;
    }

    const losses = archEvents.map((e) => e.loss);
    const valLosses = archEvents.map((e) => e.val_loss).filter((v) => v !== null && v !== undefined);
    const maxLoss = Math.max(0.5, ...losses, ...valLosses);
    const minLoss = Math.max(0.0, Math.min(...losses, ...valLosses) * 0.9);
    const padL = 44;
    const padR = 16;
    const padT = 16;
    const padB = 24;
    const plotW = Math.max(40, width - padL - padR);
    const plotH = Math.max(40, height - padT - padB);
    const n = archEvents.length;

    ctx.strokeStyle = "#21262d";
    ctx.lineWidth = 1;
    [0, 0.5, 1].forEach((f) => {
      const y = padT + plotH * f;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    });

    const xFor = (i) => (n === 1 ? padL : padL + (plotW * i) / (n - 1));
    const yFor = (val) =>
      padT + plotH * (1 - (val - minLoss) / Math.max(maxLoss - minLoss, 1e-6));

    // Train loss curve
    ctx.beginPath();
    archEvents.forEach((evt, i) => {
      const x = xFor(i);
      const y = yFor(evt.loss);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#f78166";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Validation loss points & checkpoint timeline markers
    archEvents.forEach((evt, i) => {
      const x = xFor(i);
      if (evt.val_loss !== null && evt.val_loss !== undefined) {
        const y = yFor(evt.val_loss);
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = "#58a6ff";
        ctx.fill();
      }
      if (evt.checkpoint_saved) {
        ctx.beginPath();
        ctx.moveTo(x, padT + plotH);
        ctx.lineTo(x, padT + plotH - 10);
        ctx.strokeStyle = "#79c0ff";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    });

    const curIdx = Math.min(state.currentIndex, n - 1);
    const curX = xFor(curIdx);
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + plotH);
    ctx.strokeStyle = "#8b949e";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#8b949e";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText(maxLoss.toFixed(2), padL - 6, padT + 8);
    ctx.fillText(minLoss.toFixed(2), padL - 6, padT + plotH);

    const curEvt = archEvents[curIdx];
    const valTxt =
      curEvt.val_loss !== null && curEvt.val_loss !== undefined
        ? ` · val=${curEvt.val_loss.toFixed(3)}`
        : "";
    el.archChartReadout.textContent =
      `loss=${curEvt.loss.toFixed(4)}${valTxt} · ppl=${curEvt.perplexity.toFixed(2)}`;
  }

  function renderWeightHistogramAndGeneration(event) {
    const { ctx, width, height } = resizeCanvas(el.weightHistCanvas);
    ctx.clearRect(0, 0, width, height);

    if (!event || event.mode !== "architecture") {
      el.archHistLabel.textContent = "";
      el.probeGenBox.textContent = "No probe generation recorded for this step.";
      return;
    }

    const block = event.blocks[state.selectedBlockIdx] || event.blocks[0];
    if (block && block.weight_hist) {
      const counts = block.weight_hist.counts;
      const bins = block.weight_hist.bins;
      const maxC = Math.max(1, ...counts);
      const padL = 12;
      const padR = 12;
      const padT = 10;
      const padB = 20;
      const plotW = Math.max(40, width - padL - padR);
      const plotH = Math.max(30, height - padT - padB);
      const barW = plotW / counts.length;

      counts.forEach((cnt, idx) => {
        const h = (cnt / maxC) * plotH;
        const x = padL + idx * barW + 1;
        const y = padT + plotH - h;
        const mid = (bins[idx] + bins[idx + 1]) / 2;
        ctx.fillStyle = mid >= 0 ? "#f78166" : "#58a6ff";
        ctx.fillRect(x, y, Math.max(2, barW - 2), h);
      });

      ctx.fillStyle = "#8b949e";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "left";
      ctx.fillText(bins[0].toFixed(3), padL, height - 6);
      ctx.textAlign = "right";
      ctx.fillText(bins[bins.length - 1].toFixed(3), width - padR, height - 6);
      el.archHistLabel.textContent = `Block ${block.block_idx} weights`;
    }

    // Find latest probe_generated up through currentIndex so scrubbed steps show latest eval generation.
    let genText = null;
    let genStep = null;
    for (let i = state.currentIndex; i >= 0; i -= 1) {
      const evt = state.events[i];
      if (evt && evt.probe_generated) {
        genText = evt.probe_generated;
        genStep = evt.step;
        break;
      }
    }
    el.probeGenBox.textContent = genText
      ? `[Greedy Decode @ Step ${genStep}]\n${genText}`
      : "No greedy probe sample generated yet.";
  }

  // ==================== SHARED CONTROLLER ====================

  function renderCurrentStep() {
    const event = state.events[state.currentIndex] || null;
    if (event) {
      el.streamBadge.textContent = `RUN: ${event.run_id}`;
      el.streamBadge.classList.add("live");
      if (event.mode === "architecture") {
        el.stepSummary.textContent =
          `corpus=${event.corpus} · step=${event.step}/${state.events.length - 1} · lr=${event.learning_rate} · ${event.tokens_per_sec} tok/s · git=${event.git_sha}`;
      } else {
        el.stepSummary.textContent =
          `task=${event.task} · step=${event.step}/${state.events.length - 1} · git=${event.git_sha}`;
      }
    } else {
      el.streamBadge.textContent = "NO ACTIVE TELEMETRY STREAM";
      el.streamBadge.classList.remove("live");
      el.stepSummary.textContent = "";
    }

    updateScrubberControls();

    if (state.uiMode === "architecture") {
      renderArchBlockDiagram(event);
      renderAttentionHeatmap(event);
      renderArchLossChart();
      renderWeightHistogramAndGeneration(event);
      renderArchInspector(event);
    } else {
      renderMicroscopeGraph(event);
      renderMicroLossChart();
      renderPredictionsTable(event);
      renderMicroInspector(event);
    }
  }

  function stopPlayback() {
    state.playing = false;
    if (state.playTimer !== null) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    updateScrubberControls();
  }

  function togglePlayback() {
    if (state.playing) {
      stopPlayback();
      return;
    }
    if (state.events.length < 2) return;
    if (state.currentIndex >= state.events.length - 1) state.currentIndex = 0;
    state.playing = true;
    updateScrubberControls();
    state.playTimer = setInterval(() => {
      if (state.currentIndex >= state.events.length - 1) {
        stopPlayback();
        return;
      }
      state.currentIndex += 1;
      renderCurrentStep();
    }, 80);
  }

  async function refreshRuns(selectRunId = null) {
    const res = await fetch("/api/runs");
    const data = await res.json();
    const prevVal = selectRunId || el.runSelect.value;
    el.runSelect.innerHTML = '<option value="">-- Select recorded run --</option>';
    data.runs.forEach((run) => {
      const opt = document.createElement("option");
      opt.value = run.run_id;
      const modeTag = run.mode === "architecture" ? "arch" : "micro";
      const label = run.task || run.corpus || "run";
      const lossTxt = run.final_loss !== undefined ? `loss=${run.final_loss}` : "running";
      opt.textContent = `[${modeTag}] ${run.run_id} (${label}, ${lossTxt})`;
      el.runSelect.appendChild(opt);
    });
    if (prevVal && data.runs.some((r) => r.run_id === prevVal)) {
      el.runSelect.value = prevVal;
    }
  }

  async function loadRun(runId) {
    stopPlayback();
    if (!runId) {
      state.events = [];
      state.currentIndex = 0;
      state.activeRunId = null;
      state.selectedNode = null;
      populateSampleSelect(null);
      populateBlockHeadSelectors(null);
      renderCurrentStep();
      return;
    }
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/events`);
    if (!res.ok) return;
    const data = await res.json();
    state.activeRunId = runId;
    state.events = data.events || [];
    state.currentIndex = Math.max(0, state.events.length - 1);
    state.selectedNode = null;
    const first = state.events[0] || null;
    if (first && first.mode === "architecture") {
      populateBlockHeadSelectors(first);
      switchUiMode("architecture");
    } else {
      populateSampleSelect(first);
      switchUiMode("microscope");
    }
  }

  let refreshDebounce = null;

  function connectSSE() {
    if (state.sse) state.sse.close();
    const sse = new EventSource("/api/stream");
    sse.addEventListener("step", (msg) => {
      const event = JSON.parse(msg.data);
      if (state.activeRunId !== event.run_id) {
        state.activeRunId = event.run_id;
        state.events = [];
        state.selectedNode = null;
        if (event.mode === "architecture") {
          populateBlockHeadSelectors(event);
          if (state.uiMode !== "architecture") switchUiMode("architecture");
        } else {
          populateSampleSelect(event);
          if (state.uiMode !== "microscope") switchUiMode("microscope");
        }
      }
      state.events.push(event);
      state.currentIndex = state.events.length - 1;
      renderCurrentStep();
      if (event.step === 0 || event.step % 25 === 0) {
        refreshRuns(event.run_id);
      }
      if (refreshDebounce !== null) clearTimeout(refreshDebounce);
      refreshDebounce = setTimeout(() => refreshRuns(event.run_id), 450);
    });
    state.sse = sse;
  }

  el.tabMicro.addEventListener("click", () => switchUiMode("microscope"));
  el.tabArch.addEventListener("click", () => switchUiMode("architecture"));
  el.refreshRunsBtn.addEventListener("click", () => refreshRuns());
  el.runSelect.addEventListener("change", () => loadRun(el.runSelect.value));
  el.overlaySelect.addEventListener("change", () => {
    state.overlay = el.overlaySelect.value;
    renderCurrentStep();
  });
  el.sampleSelect.addEventListener("change", () => {
    state.activeSample = Number(el.sampleSelect.value) || 0;
    renderCurrentStep();
  });
  el.blockSelect.addEventListener("change", () => {
    state.selectedBlockIdx = Number(el.blockSelect.value) || 0;
    renderCurrentStep();
  });
  el.headSelect.addEventListener("change", () => {
    state.selectedHeadIdx = Number(el.headSelect.value) || 0;
    renderCurrentStep();
  });

  el.firstBtn.addEventListener("click", () => {
    stopPlayback();
    state.currentIndex = 0;
    renderCurrentStep();
  });
  el.prevBtn.addEventListener("click", () => {
    stopPlayback();
    state.currentIndex = Math.max(0, state.currentIndex - 1);
    renderCurrentStep();
  });
  el.nextBtn.addEventListener("click", () => {
    stopPlayback();
    state.currentIndex = Math.min(state.events.length - 1, state.currentIndex + 1);
    renderCurrentStep();
  });
  el.lastBtn.addEventListener("click", () => {
    stopPlayback();
    state.currentIndex = Math.max(0, state.events.length - 1);
    renderCurrentStep();
  });
  el.playPauseBtn.addEventListener("click", togglePlayback);
  el.stepSlider.addEventListener("input", () => {
    stopPlayback();
    state.currentIndex = Number(el.stepSlider.value) || 0;
    renderCurrentStep();
  });

  el.microCanvas.addEventListener("click", (evt) => {
    if (state.renderedNodes.length === 0) return;
    const rect = el.microCanvas.getBoundingClientRect();
    const cx = evt.clientX - rect.left;
    const cy = evt.clientY - rect.top;
    const hit = state.renderedNodes.find((n) => {
      const dx = cx - n.x;
      const dy = cy - n.y;
      return dx * dx + dy * dy <= (n.radius + 4) * (n.radius + 4);
    });
    if (hit) {
      state.selectedNode = { layerIndex: hit.layerIndex, neuronIndex: hit.neuronIndex };
      renderCurrentStep();
    }
  });

  el.archBlocksCanvas.addEventListener("click", (evt) => {
    if (state.renderedBlocks.length === 0) return;
    const rect = el.archBlocksCanvas.getBoundingClientRect();
    const cx = evt.clientX - rect.left;
    const cy = evt.clientY - rect.top;
    const hit = state.renderedBlocks.find(
      (b) => cx >= b.x && cx <= b.x + b.w && cy >= b.y && cy <= b.y + b.h
    );
    if (hit) {
      state.selectedBlockIdx = hit.blockIdx;
      el.blockSelect.value = String(hit.blockIdx);
      renderCurrentStep();
    }
  });

  el.attnCanvas.addEventListener("mousemove", (evt) => {
    const g = state.attnGridRect;
    if (!g) return;
    const rect = el.attnCanvas.getBoundingClientRect();
    const cx = evt.clientX - rect.left;
    const cy = evt.clientY - rect.top;
    const col = Math.floor((cx - g.x) / g.cell);
    const row = Math.floor((cy - g.y) / g.cell);
    if (row >= 0 && row < g.seqLen && col >= 0 && col < g.seqLen) {
      const qTok = (g.tokens[row] || row).replace(/\n/g, "\\n");
      const kTok = (g.tokens[col] || col).replace(/\n/g, "\\n");
      const val = g.headMatrix[row][col];
      const note = col > row ? "masked (0.0)" : val.toFixed(4);
      el.attnHoverReadout.textContent = `Q[${row}: ${qTok}] -> K[${col}: ${kTok}] = ${note}`;
    }
  });

  el.trainForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    stopPlayback();
    el.startTrainBtn.disabled = true;
    el.trainStatusMsg.textContent = "Starting real MicroMLP training...";
    const form = new FormData(el.trainForm);
    const payload = {
      task: form.get("task"),
      optimizer: form.get("optimizer"),
      hidden_activation: form.get("hidden_activation"),
      steps: Number(form.get("steps")),
      seed: Number(form.get("seed")),
      step_delay_ms: 30,
    };

    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        el.trainStatusMsg.textContent = data.error || "Failed to start training.";
      } else {
        state.activeRunId = data.run_id;
        state.events = [];
        state.currentIndex = 0;
        switchUiMode("microscope");
        el.trainStatusMsg.textContent = `Streaming ${data.run_id}...`;
      }
    } catch (err) {
      el.trainStatusMsg.textContent = `Network error: ${err.message}`;
    } finally {
      el.startTrainBtn.disabled = false;
    }
  });

  el.tfTrainForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    stopPlayback();
    el.startTfBtn.disabled = true;
    el.tfStatusMsg.textContent = "Training BPE + Transformer from scratch...";
    const form = new FormData(el.tfTrainForm);
    const payload = {
      corpus: form.get("corpus"),
      n_layers: Number(form.get("n_layers")),
      n_heads: Number(form.get("n_heads")),
      d_model: Number(form.get("d_model")),
      steps: Number(form.get("steps")),
      seed: 42,
      step_delay_ms: 10,
    };

    try {
      const res = await fetch("/api/train-transformer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        el.tfStatusMsg.textContent = data.error || "Failed to start Transformer training.";
      } else {
        state.activeRunId = data.run_id;
        state.events = [];
        state.currentIndex = 0;
        switchUiMode("architecture");
        el.tfStatusMsg.textContent = `Streaming ${data.run_id}...`;
      }
    } catch (err) {
      el.tfStatusMsg.textContent = `Network error: ${err.message}`;
    } finally {
      el.startTfBtn.disabled = false;
    }
  });

  window.addEventListener("resize", () => renderCurrentStep());

  refreshRuns();
  connectSSE();
  renderCurrentStep();
})();
