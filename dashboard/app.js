(() => {
  "use strict";

  const state = {
    uiMode: "microscope", // "microscope", "architecture", "evaluation", or "chat"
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
    checkpoints: [],
    experimentsData: null,
    selectedEvalExperiment: null,
    latestEvalReport: null,
    latestGeneration: null,
    selectedGenStepIdx: 0,
    chatSessionId: 1,
    chatMessages: [],
    chatSelectedMsgId: null,
    chatSelectedTokenIdx: 0,
    chatInFlight: false,
    playing: false,
    playTimer: null,
    sse: null,
  };

  const el = {
    tabMicro: document.getElementById("tab-microscope"),
    tabArch: document.getElementById("tab-architecture"),
    tabEval: document.getElementById("tab-evaluation"),
    tabChat: document.getElementById("tab-chat"),
    microControls: document.getElementById("microscope-controls"),
    archControls: document.getElementById("architecture-controls"),
    evalControls: document.getElementById("evaluation-controls"),
    chatControls: document.getElementById("chat-controls"),
    microView: document.getElementById("microscope-view"),
    archView: document.getElementById("architecture-view"),
    evalView: document.getElementById("evaluation-view"),
    chatView: document.getElementById("chat-view"),
    chatNewSessionBtn: document.getElementById("chat-new-session-btn"),
    chatClearBtn: document.getElementById("chat-clear-btn"),
    chatSessionMeta: document.getElementById("chat-session-meta"),
    chatCkptSelect: document.getElementById("chat-ckpt-select"),
    chatRefreshCkptsBtn: document.getElementById("chat-refresh-ckpts-btn"),
    chatTempInput: document.getElementById("chat-temp-input"),
    chatTopkInput: document.getElementById("chat-topk-input"),
    chatMaxTokInput: document.getElementById("chat-maxtok-input"),
    chatSeedInput: document.getElementById("chat-seed-input"),
    chatAutoBosInput: document.getElementById("chat-autobos-input"),
    chatEosInput: document.getElementById("chat-eos-input"),
    chatShowProbsInput: document.getElementById("chat-showprobs-input"),
    chatActiveCkptBadge: document.getElementById("chat-active-ckpt-badge"),
    chatMessages: document.getElementById("chat-messages"),
    chatEmptyState: document.getElementById("chat-empty-state"),
    chatLoadingBar: document.getElementById("chat-loading-bar"),
    chatErrorBanner: document.getElementById("chat-error-banner"),
    chatComposerForm: document.getElementById("chat-composer-form"),
    chatInput: document.getElementById("chat-input"),
    chatSendBtn: document.getElementById("chat-send-btn"),
    chatInspStatus: document.getElementById("chat-insp-status"),
    chatInspSummary: document.getElementById("chat-insp-summary"),
    chatInspTokens: document.getElementById("chat-insp-tokens"),
    chatInspTokenDetail: document.getElementById("chat-insp-token-detail"),
    starterChips: document.querySelectorAll(".starter-chip"),
    evalCkptSelect: document.getElementById("eval-ckpt-select"),
    refreshCkptsBtn: document.getElementById("refresh-ckpts-btn"),
    evalCorpusSelect: document.getElementById("eval-corpus-select"),
    runEvalBtn: document.getElementById("run-eval-btn"),
    evalStatusMsg: document.getElementById("eval-status-msg"),
    genExpForm: document.getElementById("gen-exp-form"),
    startExpBtn: document.getElementById("start-exp-btn"),
    expStatusMsg: document.getElementById("exp-status-msg"),
    evTrainKpi: document.getElementById("ev-train-kpi"),
    evValKpi: document.getElementById("ev-val-kpi"),
    evTestKpi: document.getElementById("ev-test-kpi"),
    evGapKpi: document.getElementById("ev-gap-kpi"),
    evBestKpi: document.getElementById("ev-best-kpi"),
    evProgressKpi: document.getElementById("ev-progress-kpi"),
    evCurveReadout: document.getElementById("ev-curve-readout"),
    seqLenReadout: document.getElementById("seq-len-readout"),
    evalCurveCanvas: document.getElementById("eval-curve-canvas"),
    seqLenCanvas: document.getElementById("seq-len-canvas"),
    bestRegBadge: document.getElementById("best-reg-badge"),
    evalExpTableBody: document.querySelector("#eval-experiments-table tbody"),
    generationForm: document.getElementById("generation-form"),
    genCkptSelect: document.getElementById("gen-ckpt-select"),
    genPromptInput: document.getElementById("gen-prompt-input"),
    genTempInput: document.getElementById("gen-temp-input"),
    genTopkInput: document.getElementById("gen-topk-input"),
    genMaxTokInput: document.getElementById("gen-maxtok-input"),
    genSeedInput: document.getElementById("gen-seed-input"),
    genSubmitBtn: document.getElementById("gen-submit-btn"),
    genSpeedReadout: document.getElementById("gen-speed-readout"),
    genOutputTokens: document.getElementById("gen-output-tokens"),
    genTokenProbsBox: document.getElementById("gen-token-probs-box"),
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
    const isEval = mode === "evaluation";
    const isChat = mode === "chat";
    const isMicro = !isArch && !isEval && !isChat;

    el.tabMicro.classList.toggle("active", isMicro);
    el.tabArch.classList.toggle("active", isArch);
    el.tabEval.classList.toggle("active", isEval);
    el.tabChat.classList.toggle("active", isChat);

    el.microControls.classList.toggle("hidden", !isMicro);
    el.archControls.classList.toggle("hidden", !isArch);
    el.evalControls.classList.toggle("hidden", !isEval);
    el.chatControls.classList.toggle("hidden", !isChat);

    el.microView.classList.toggle("hidden", !isMicro);
    el.archView.classList.toggle("hidden", !isArch);
    el.evalView.classList.toggle("hidden", !isEval);
    el.chatView.classList.toggle("hidden", !isChat);

    if (isEval) {
      el.inspectorTitle.textContent = "Dataset & Provenance";
      refreshEvaluationWorkspace();
    } else if (isChat) {
      el.inspectorTitle.textContent = "Chat Provenance";
      refreshChatCheckpoints();
    } else {
      el.inspectorTitle.textContent = isArch ? "Block & Layer Telemetry" : "Neuron Inspector";
    }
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
    } else if (state.uiMode === "evaluation") {
      renderEvaluationWorkspace();
    } else if (state.uiMode === "chat") {
      renderChatWorkspace();
    } else {
      renderMicroscopeGraph(event);
      renderMicroLossChart();
      renderPredictionsTable(event);
      renderMicroInspector(event);
    }
  }

  // ==================== EVALUATION & GENERATION WORKSPACE (PHASE 3) ====================

  function _normalizeExperimentEntry(raw, sourceKind) {
    if (sourceKind === "registry") {
      const m = raw.evaluation_metrics || {};
      const tr = m.final_train || {};
      const va = m.final_validation || {};
      const te = m.final_test || {};
      const gaps = m.gaps || {};
      return {
        experiment_id: raw.experiment_id,
        source: "registry",
        steps_completed: raw.training_steps,
        best_val_step: raw.best_val_step,
        best_val_loss: raw.best_val_loss,
        early_stopped: Boolean(raw.early_stopped),
        train_loss: tr.loss ?? raw.train_loss,
        train_acc: tr.token_accuracy,
        val_loss: va.loss ?? raw.val_loss,
        val_acc: va.token_accuracy,
        test_loss: te.loss,
        test_ppl: te.perplexity,
        test_acc: te.token_accuracy,
        train_val_gap: gaps.train_val_gap_final ?? ((va.loss ?? 0) - (tr.loss ?? 0)),
        train_test_gap: gaps.train_test_gap_final ?? ((te.loss ?? 0) - (tr.loss ?? 0)),
        seq_len_analysis: m.sequence_length_analysis || [],
        eval_curve: m.eval_curve || [],
        dataset_id: raw.dataset_id,
        dataset_hash: raw.dataset_hash,
        checkpoint_ref: raw.checkpoint_ref,
        elapsed_sec: raw.training_duration_sec,
        peak_traced_mib: m.peak_traced_mib,
        parameter_count: (raw.model_config || {}).parameter_count,
      };
    }
    const cfg = raw.config || {};
    const tr = raw.final_train || {};
    const va = raw.final_val || {};
    const te = raw.final_test || {};
    return {
      experiment_id: cfg.experiment_id,
      source: "benchmark",
      steps_completed: raw.steps_completed,
      best_val_step: raw.best_val_step,
      best_val_loss: raw.best_val_loss,
      early_stopped: Boolean(raw.early_stopped),
      train_loss: tr.loss,
      train_acc: tr.token_accuracy,
      val_loss: va.loss,
      val_acc: va.token_accuracy,
      test_loss: te.loss,
      test_ppl: te.perplexity,
      test_acc: te.token_accuracy,
      train_val_gap: raw.train_val_gap_final,
      train_test_gap: raw.train_test_gap_final,
      seq_len_analysis: raw.sequence_length_analysis || [],
      eval_curve: raw.eval_curve || [],
      dataset_id: (raw.dataset || {}).dataset_id,
      dataset_hash: ((raw.dataset || {}).hashes || {}).dataset_sha256,
      checkpoint_ref: "",
      elapsed_sec: raw.elapsed_sec,
      peak_traced_mib: raw.peak_traced_mib,
      parameter_count: raw.parameter_count,
    };
  }

  async function refreshEvaluationWorkspace() {
    try {
      const [ckRes, expRes] = await Promise.all([
        fetch("/api/checkpoints"),
        fetch("/api/experiments"),
      ]);
      if (ckRes.ok) {
        const ckData = await ckRes.json();
        state.checkpoints = ckData.checkpoints || [];
        populateCheckpointSelectors();
      }
      if (expRes.ok) {
        state.experimentsData = await expRes.json();
        if (!state.selectedEvalExperiment) {
          const allExps = getCombinedExperiments();
          if (allExps.length > 0) {
            state.selectedEvalExperiment = allExps[0];
          }
        }
      }
    } catch (_err) {
      // Leave clean empty state on transient errors.
    }
    renderEvaluationWorkspace();
  }

  function populateCheckpointSelectors() {
    const prevEval = el.evalCkptSelect.value;
    const prevGen = el.genCkptSelect.value;
    const prevChat = el.chatCkptSelect.value;
    const opts = state.checkpoints.map((c) => {
      const tag = c.is_best_val ? " [best]" : "";
      const valTxt = c.val_loss !== null && c.val_loss !== undefined ? ` val=${Number(c.val_loss).toFixed(3)}` : "";
      return {
        value: c.checkpoint_id,
        label: `${c.checkpoint_id}${tag} (step=${c.step}${valTxt})`,
      };
    });

    const preferredDefault =
      opts.find((o) => o.value === "phase3_compositional_baseline/best") ||
      opts.find((o) => o.value.endsWith("/best")) ||
      opts[0];

    [el.evalCkptSelect, el.genCkptSelect, el.chatCkptSelect].forEach((sel, idx) => {
      sel.innerHTML = opts.length === 0 ? '<option value="">-- No checkpoints found --</option>' : "";
      opts.forEach((o) => {
        const opt = document.createElement("option");
        opt.value = o.value;
        opt.textContent = o.label;
        sel.appendChild(opt);
      });
      const prev = idx === 0 ? prevEval : idx === 1 ? prevGen : prevChat;
      if (prev && opts.some((o) => o.value === prev)) {
        sel.value = prev;
      } else if (preferredDefault) {
        sel.value = preferredDefault.value;
      }
    });
    updateChatCheckpointBadge();
  }

  function getCombinedExperiments() {
    if (!state.experimentsData) return [];
    const reg = (state.experimentsData.registry_experiments || []).map((r) =>
      _normalizeExperimentEntry(r, "registry")
    );
    const bench = (state.experimentsData.documented_benchmark_runs || []).map((r) =>
      _normalizeExperimentEntry(r, "benchmark")
    );
    return reg.concat(bench);
  }

  function renderEvaluationWorkspace() {
    const allExps = getCombinedExperiments();
    const report = state.latestEvalReport;
    const selected = state.selectedEvalExperiment || allExps[0] || null;

    if (report) {
      const s = report.splits;
      el.evTrainKpi.textContent = `${s.train.loss.toFixed(4)} (${(s.train.token_accuracy * 100).toFixed(1)}%)`;
      el.evValKpi.textContent = `${s.validation.loss.toFixed(4)} (${(s.validation.token_accuracy * 100).toFixed(1)}%)`;
      el.evTestKpi.textContent = `${s.test.loss.toFixed(4)} · PPL ${s.test.perplexity.toFixed(2)}`;
      el.evGapKpi.textContent = `val ${report.gaps.train_val_loss_gap >= 0 ? "+" : ""}${report.gaps.train_val_loss_gap.toFixed(4)} · test ${report.gaps.train_test_loss_gap >= 0 ? "+" : ""}${report.gaps.train_test_loss_gap.toFixed(4)}`;
      el.evBestKpi.textContent = `eval checkpoint: ${report.checkpoint_id}`;
      el.evProgressKpi.textContent = `test acc ${(s.test.token_accuracy * 100).toFixed(1)}% · ${s.test.num_tokens} tok`;
      el.inspectorBody.textContent =
        `checkpoint=${report.checkpoint_id}\n` +
        `dataset=${report.dataset.dataset_id}\n` +
        `leak_free=${report.dataset_stats.leak_free}\n` +
        `active_vocab=${report.dataset_stats.train_unique_tokens}/${report.dataset_stats.vocab_size}\n` +
        `oots_test=${s.test.oots_token_count}\n` +
        `notes=${(report.diagnosis_notes || []).join("; ") || "clean fit"}`;
      renderSeqLenChart(report.sequence_length_analysis || []);
    } else if (selected) {
      el.evTrainKpi.textContent =
        selected.train_loss !== undefined ? `${selected.train_loss.toFixed(4)} (${((selected.train_acc || 0) * 100).toFixed(1)}%)` : "--";
      el.evValKpi.textContent =
        selected.val_loss !== undefined ? `${selected.val_loss.toFixed(4)} (${((selected.val_acc || 0) * 100).toFixed(1)}%)` : "--";
      el.evTestKpi.textContent =
        selected.test_loss !== undefined ? `${selected.test_loss.toFixed(4)} · PPL ${(selected.test_ppl || 0).toFixed(2)}` : "--";
      el.evGapKpi.textContent =
        selected.train_val_gap !== undefined
          ? `val ${selected.train_val_gap >= 0 ? "+" : ""}${selected.train_val_gap.toFixed(4)} · test ${(selected.train_test_gap || 0) >= 0 ? "+" : ""}${(selected.train_test_gap || 0).toFixed(4)}`
          : "--";
      el.evBestKpi.textContent = `step=${selected.best_val_step} (${Number(selected.best_val_loss || 0).toFixed(4)}) · ES=${selected.early_stopped ? "YES" : "NO"}`;
      el.evProgressKpi.textContent = `${selected.steps_completed} steps · ${((selected.test_acc || 0) * 100).toFixed(1)}% test acc`;
      el.inspectorBody.textContent =
        `experiment=${selected.experiment_id}\n` +
        `source=${selected.source}\n` +
        `dataset=${selected.dataset_id || "unknown"}\n` +
        `hash=${(selected.dataset_hash || "").slice(0, 16)}...\n` +
        `params=${selected.parameter_count || "?"}\n` +
        `time=${selected.elapsed_sec || "?"}s · mem=${selected.peak_traced_mib || "?"} MiB`;
      renderSeqLenChart(selected.seq_len_analysis || []);
    } else {
      el.inspectorBody.textContent = "No evaluation or registered experiment loaded yet.";
      renderSeqLenChart([]);
    }

    renderEvalCurveChart(selected ? selected.eval_curve || [] : [], selected ? selected.best_val_step : null);
    renderExperimentsTable(allExps, selected);
  }

  function renderEvalCurveChart(curve, bestStep) {
    const { ctx, width, height } = resizeCanvas(el.evalCurveCanvas);
    ctx.clearRect(0, 0, width, height);
    if (!curve || curve.length === 0) {
      ctx.fillStyle = "#8b949e";
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Select an experiment row below to view train vs validation loss trajectory.", width / 2, height / 2);
      return;
    }

    const padL = 46;
    const padR = 16;
    const padT = 18;
    const padB = 26;
    const plotW = Math.max(40, width - padL - padR);
    const plotH = Math.max(40, height - padT - padB);
    const losses = curve.flatMap((pt) => [pt.train_loss, pt.val_loss]).filter((v) => v !== null && v !== undefined);
    const minL = Math.max(0, Math.min(...losses) * 0.92);
    const maxL = Math.max(minL + 0.1, Math.max(...losses) * 1.05);
    const maxS = Math.max(1, curve[curve.length - 1].step);
    const xFor = (s) => padL + (s / maxS) * plotW;
    const yFor = (v) => padT + (1 - (v - minL) / (maxL - minL)) * plotH;

    ctx.strokeStyle = "#21262d";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g += 1) {
      const y = padT + (g / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    }

    if (bestStep !== null && bestStep !== undefined) {
      const bx = xFor(bestStep);
      ctx.save();
      ctx.strokeStyle = "#3fb950";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(bx, padT);
      ctx.lineTo(bx, padT + plotH);
      ctx.stroke();
      ctx.restore();
    }

    // Train loss solid
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const px = xFor(pt.step);
      const py = yFor(pt.train_loss);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#58a6ff";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Val loss dashed
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const px = xFor(pt.step);
      const py = yFor(pt.val_loss);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#f78166";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#8b949e";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText(maxL.toFixed(2), padL - 6, padT + 8);
    ctx.fillText(minL.toFixed(2), padL - 6, padT + plotH);
    ctx.textAlign = "left";
    ctx.fillText("Train (blue) vs Val (coral) · Best ckpt (green)", padL, height - 6);
    const last = curve[curve.length - 1];
    el.evCurveReadout.textContent = `step ${last.step}: train=${last.train_loss.toFixed(4)} val=${last.val_loss.toFixed(4)}`;
  }

  function renderSeqLenChart(rows) {
    const { ctx, width, height } = resizeCanvas(el.seqLenCanvas);
    ctx.clearRect(0, 0, width, height);
    if (!rows || rows.length === 0) {
      ctx.fillStyle = "#8b949e";
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No sequence-length breakdown available yet.", width / 2, height / 2);
      return;
    }

    const padL = 44;
    const padR = 16;
    const padT = 20;
    const padB = 28;
    const plotW = Math.max(40, width - padL - padR);
    const plotH = Math.max(40, height - padT - padB);
    const maxLoss = Math.max(0.5, ...rows.map((r) => r.loss)) * 1.15;
    const slotW = plotW / rows.length;
    const barW = Math.min(44, slotW * 0.58);

    rows.forEach((row, idx) => {
      const barH = (row.loss / maxLoss) * plotH;
      const cx = padL + idx * slotW + slotW / 2;
      const bx = cx - barW / 2;
      const by = padT + plotH - barH;
      ctx.fillStyle = "rgba(88, 166, 255, 0.78)";
      ctx.fillRect(bx, by, barW, barH);

      ctx.fillStyle = "#c9d1d9";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillText(row.loss.toFixed(2), cx, Math.max(padT + 10, by - 4));
      ctx.fillStyle = "#8b949e";
      ctx.fillText(`L=${row.context_length}`, cx, height - 12);
      ctx.fillText(`${(row.token_accuracy * 100).toFixed(0)}%`, cx, height - 2);
    });

    const first = rows[0];
    const last = rows[rows.length - 1];
    el.seqLenReadout.textContent = `L=${first.context_length}: ${first.loss.toFixed(3)} -> L=${last.context_length}: ${last.loss.toFixed(3)} (${(last.token_accuracy * 100).toFixed(1)}% acc)`;
  }

  function renderExperimentsTable(allExps, selected) {
    el.evalExpTableBody.innerHTML = "";
    if (!allExps || allExps.length === 0) {
      el.evalExpTableBody.innerHTML = '<tr><td colspan="7" class="empty-cell">No recorded experiments found.</td></tr>';
      return;
    }

    const bestOverall = allExps.reduce(
      (best, cur) => (Number(cur.best_val_loss || 1e9) < Number(best.best_val_loss || 1e9) ? cur : best),
      allExps[0]
    );
    el.bestRegBadge.textContent = `Best Val: ${bestOverall.experiment_id} (${Number(bestOverall.best_val_loss || 0).toFixed(4)})`;

    allExps.forEach((exp) => {
      const tr = document.createElement("tr");
      tr.style.cursor = "pointer";
      if (selected && exp.experiment_id === selected.experiment_id && exp.source === selected.source) {
        tr.classList.add("active-row");
      }
      const isBest = exp.experiment_id === bestOverall.experiment_id;
      const statusTxt = `${exp.early_stopped ? "EARLY STOP" : exp.source}${isBest ? " · ★BEST" : ""}`;
      tr.innerHTML = `
        <td>${exp.experiment_id}</td>
        <td>${exp.steps_completed} (${exp.best_val_step})</td>
        <td>${Number(exp.train_loss || 0).toFixed(4)}</td>
        <td>${Number(exp.val_loss || 0).toFixed(4)}</td>
        <td>${Number(exp.test_loss || 0).toFixed(4)} (${Number(exp.test_ppl || 0).toFixed(2)})</td>
        <td>${((exp.test_acc || 0) * 100).toFixed(1)}%</td>
        <td>${statusTxt}</td>
      `;
      tr.addEventListener("click", () => {
        state.selectedEvalExperiment = exp;
        state.latestEvalReport = null;
        renderEvaluationWorkspace();
      });
      el.evalExpTableBody.appendChild(tr);
    });
  }

  function renderTokenChipsAndDetail(tokensEl, detailEl, steps, selectedIdx, onSelect) {
    tokensEl.innerHTML = "";
    if (!steps || steps.length === 0) {
      tokensEl.textContent = "Token probability breakdown hidden or no tokens generated.";
      detailEl.textContent =
        "Enable 'Show token probabilities' and generate text to inspect step probabilities and candidates.";
      return;
    }

    steps.forEach((st, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "tok-chip";
      if (idx === selectedIdx) chip.classList.add("selected-chip");
      const alpha = Math.max(0.1, Math.min(0.45, st.probability * 0.45));
      chip.style.background = `rgba(88, 166, 255, ${alpha.toFixed(2)})`;
      chip.textContent = st.token_text.replace(/\n/g, "\\n");
      chip.title = `p=${(st.probability * 100).toFixed(1)}% · H=${st.entropy.toFixed(2)}`;
      chip.addEventListener("click", () => onSelect(idx));
      tokensEl.appendChild(chip);
    });

    const curStep = steps[selectedIdx];
    if (curStep) {
      const lines = [
        `step=${curStep.step_index} token=${JSON.stringify(curStep.token_text)} (id=${curStep.token_id})`,
        `sampling_prob=${(curStep.probability * 100).toFixed(2)}% · raw_prob=${(curStep.raw_probability * 100).toFixed(2)}% · entropy=${curStep.entropy.toFixed(4)} nats`,
        "Top candidates:",
        ...(curStep.top_candidates || []).map(
          (c, i) => `  ${i + 1}. ${JSON.stringify(c.token)} (id=${c.token_id}) p=${(c.prob * 100).toFixed(2)}% logit=${c.logit.toFixed(2)}`
        ),
      ];
      detailEl.textContent = lines.join("\n");
    }
  }

  function renderGenerationOutput() {
    const gen = state.latestGeneration;
    el.genOutputTokens.innerHTML = "";
    if (!gen) {
      el.genOutputTokens.textContent = "Select a trained checkpoint and click Generate Text.";
      el.genTokenProbsBox.textContent =
        "Click any generated token to inspect top-k next-token probabilities and Shannon entropy.";
      return;
    }

    el.genSpeedReadout.textContent = `${gen.tokens_generated} tok · ${gen.stop_reason} · ${gen.tokens_per_sec} tok/s`;

    const promptSpan = document.createElement("span");
    promptSpan.className = "tok-chip prompt-chip";
    promptSpan.textContent = gen.effective_prompt || gen.prompt;
    el.genOutputTokens.appendChild(promptSpan);

    const chipsHolder = document.createElement("span");
    chipsHolder.style.display = "contents";
    el.genOutputTokens.appendChild(chipsHolder);
    renderTokenChipsAndDetail(
      chipsHolder,
      el.genTokenProbsBox,
      gen.token_steps || [],
      state.selectedGenStepIdx,
      (idx) => {
        state.selectedGenStepIdx = idx;
        renderGenerationOutput();
      }
    );
  }

  // ==================== GENESIS CHAT LAB (PHASE 4) ====================

  function updateChatCheckpointBadge() {
    const ckpt = el.chatCkptSelect.value;
    const match = state.checkpoints.find((c) => c.checkpoint_id === ckpt);
    if (!ckpt) {
      el.chatActiveCkptBadge.textContent = "No checkpoint selected";
      return;
    }
    const pTxt = match && match.parameter_count ? ` · ${Number(match.parameter_count).toLocaleString()} params` : "";
    const stepTxt = match ? ` · step ${match.step}` : "";
    el.chatActiveCkptBadge.textContent = `${ckpt}${stepTxt}${pTxt}`;
  }

  async function refreshChatCheckpoints() {
    try {
      const res = await fetch("/api/checkpoints");
      if (res.ok) {
        const data = await res.json();
        state.checkpoints = data.checkpoints || [];
        populateCheckpointSelectors();
      }
    } catch (_err) {
      // Keep UI usable cleanly on transient errors.
    }
    renderChatWorkspace();
  }

  function showChatError(message) {
    if (!message) {
      el.chatErrorBanner.classList.add("hidden");
      el.chatErrorBanner.textContent = "";
      return;
    }
    el.chatErrorBanner.textContent = message;
    el.chatErrorBanner.classList.remove("hidden");
  }

  function renderChatWorkspace() {
    updateChatCheckpointBadge();
    const promptCount = state.chatMessages.filter((m) => m.role === "user").length;
    el.chatSessionMeta.textContent = `Session #${state.chatSessionId} · ${promptCount} prompt${promptCount === 1 ? "" : "s"}`;

    el.chatLoadingBar.classList.toggle("hidden", !state.chatInFlight);
    el.chatSendBtn.disabled = state.chatInFlight;
    el.chatMessages.innerHTML = "";

    if (state.chatMessages.length === 0) {
      const empty = document.createElement("div");
      empty.className = "chat-empty-state";
      empty.id = "chat-empty-state";
      empty.textContent =
        "Enter a story prompt below or pick a starter from the sidebar to generate text directly from your local Phase 3 checkpoint.";
      el.chatMessages.appendChild(empty);
    } else {
      state.chatMessages.forEach((msg) => {
        const bubble = document.createElement("article");
        bubble.className = `chat-bubble ${msg.role === "user" ? "chat-user" : "chat-genesis"}`;
        if (msg.id === state.chatSelectedMsgId) {
          bubble.classList.add("chat-selected");
        }

        const header = document.createElement("div");
        header.className = "chat-bubble-header";
        const roleLabel = document.createElement("span");
        roleLabel.textContent =
          msg.role === "user"
            ? `Prompt #${msg.turn} · ${msg.timestamp}`
            : `Genesis Continuation · ${msg.telemetry.checkpoint_id}`;
        header.appendChild(roleLabel);
        bubble.appendChild(header);

        const body = document.createElement("div");
        body.className = "chat-bubble-body";
        body.textContent = msg.text;
        bubble.appendChild(body);

        if (msg.role === "genesis" && msg.telemetry) {
          const footer = document.createElement("div");
          footer.className = "chat-bubble-footer";
          const metaSpan = document.createElement("span");
          const t = msg.telemetry;
          metaSpan.textContent = `${t.tokens_generated} tok · ${t.elapsed_ms} ms · ${t.tokens_per_sec} tok/s · stop=${t.stop_reason}`;
          footer.appendChild(metaSpan);

          const inspBtn = document.createElement("button");
          inspBtn.type = "button";
          inspBtn.className = "btn-secondary chat-inspect-link";
          inspBtn.textContent = msg.id === state.chatSelectedMsgId ? "Inspecting" : "Inspect";
          inspBtn.addEventListener("click", () => {
            state.chatSelectedMsgId = msg.id;
            state.chatSelectedTokenIdx = 0;
            renderChatWorkspace();
          });
          footer.appendChild(inspBtn);
          bubble.appendChild(footer);
        }

        el.chatMessages.appendChild(bubble);
      });
      el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
    }

    renderChatInspector();
  }

  function renderChatInspector() {
    const msg =
      state.chatMessages.find((m) => m.id === state.chatSelectedMsgId && m.role === "genesis") ||
      [...state.chatMessages].reverse().find((m) => m.role === "genesis") ||
      null;

    if (!msg || !msg.telemetry) {
      el.chatInspStatus.textContent = "Awaiting prompt";
      el.chatInspSummary.textContent =
        "Select or send a prompt to inspect latency, checkpoint metadata, effective prompt tokens, and next-token probabilities.";
      el.chatInspTokens.textContent = "No tokens generated yet.";
      el.chatInspTokenDetail.textContent =
        "Token-level probabilities, Shannon entropy, and top-k candidates appear here.";
      if (state.uiMode === "chat") {
        el.inspectorBody.textContent =
          `session=#${state.chatSessionId}\ncheckpoint=${el.chatCkptSelect.value || "none"}\nwaiting for prompt...`;
      }
      return;
    }

    const t = msg.telemetry;
    el.chatInspStatus.textContent = `${t.tokens_generated} tok · ${t.elapsed_ms} ms`;
    const bosNote = t.bos_prepended ? "yes (<|bos|> prepended)" : "no";
    const truncNote = t.prompt_truncated
      ? `YES (truncated to last ${t.max_seq_len} of ${t.prompt_token_count} prompt tokens)`
      : `no (${t.context_window_used}/${t.max_seq_len} context tokens)`;

    const summaryLines = [
      `checkpoint: ${t.checkpoint_id} (${Number(t.model_parameter_count).toLocaleString()} params, ${t.cache_hit ? "cached in RAM" : "freshly loaded"})`,
      `raw_input: ${JSON.stringify(t.raw_prompt)}`,
      `effective_prompt: ${JSON.stringify(t.effective_prompt)}`,
      `auto_bos_applied: ${bosNote}`,
      `prompt_truncated: ${truncNote}`,
      `generated: ${t.tokens_generated} tokens · latency: ${t.elapsed_ms} ms · speed: ${t.tokens_per_sec} tok/s · stop: ${t.stop_reason}`,
      `settings: temp=${t.config.temperature} · top_k=${t.config.top_k} · max_tokens=${t.config.max_new_tokens} · seed=${t.config.seed}`,
    ];
    el.chatInspSummary.textContent = summaryLines.join("\n");

    if (state.uiMode === "chat") {
      el.inspectorBody.textContent =
        `session=#${state.chatSessionId}\ncheckpoint=${t.checkpoint_id}\nparams=${t.model_parameter_count}\ncache_hit=${t.cache_hit}\nlatency=${t.elapsed_ms}ms\ntok/s=${t.tokens_per_sec}\nstop=${t.stop_reason}`;
    }

    renderTokenChipsAndDetail(
      el.chatInspTokens,
      el.chatInspTokenDetail,
      t.token_steps || [],
      state.chatSelectedTokenIdx,
      (idx) => {
        state.chatSelectedTokenIdx = idx;
        renderChatInspector();
      }
    );
  }

  function startNewChatSession() {
    state.chatSessionId += 1;
    state.chatMessages = [];
    state.chatSelectedMsgId = null;
    state.chatSelectedTokenIdx = 0;
    showChatError("");
    renderChatWorkspace();
    el.chatInput.focus();
  }

  function clearCurrentChatConversation() {
    state.chatMessages = [];
    state.chatSelectedMsgId = null;
    state.chatSelectedTokenIdx = 0;
    showChatError("");
    renderChatWorkspace();
    el.chatInput.focus();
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
  el.tabEval.addEventListener("click", () => switchUiMode("evaluation"));
  el.tabChat.addEventListener("click", () => switchUiMode("chat"));
  el.refreshCkptsBtn.addEventListener("click", () => refreshEvaluationWorkspace());
  el.chatRefreshCkptsBtn.addEventListener("click", () => refreshChatCheckpoints());
  el.chatCkptSelect.addEventListener("change", () => updateChatCheckpointBadge());
  el.chatNewSessionBtn.addEventListener("click", startNewChatSession);
  el.chatClearBtn.addEventListener("click", clearCurrentChatConversation);

  el.starterChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      el.chatInput.value = chip.dataset.prompt || "";
      el.chatInput.focus();
    });
  });

  el.chatInput.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter" && !evt.shiftKey && !evt.isComposing) {
      evt.preventDefault();
      el.chatComposerForm.requestSubmit();
    }
  });

  el.chatComposerForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    if (state.chatInFlight) return;

    const rawPrompt = el.chatInput.value;
    if (!rawPrompt || !rawPrompt.trim()) {
      showChatError("Enter a non-empty prompt to generate a text continuation.");
      return;
    }

    const checkpointId = el.chatCkptSelect.value;
    if (!checkpointId) {
      showChatError("Select a trained checkpoint first (expected checkpoints/phase3_compositional_baseline/best).");
      return;
    }

    showChatError("");
    const targetSessionId = state.chatSessionId;
    const turnIdx = state.chatMessages.filter((m) => m.role === "user").length + 1;
    const nowTxt = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

    state.chatMessages.push({
      id: `u-${targetSessionId}-${turnIdx}`,
      role: "user",
      turn: turnIdx,
      text: rawPrompt,
      timestamp: nowTxt,
    });
    el.chatInput.value = "";
    state.chatInFlight = true;
    renderChatWorkspace();

    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          checkpoint_id: checkpointId,
          prompt: rawPrompt,
          temperature: Number(el.chatTempInput.value),
          top_k: Number(el.chatTopkInput.value),
          max_new_tokens: Number(el.chatMaxTokInput.value),
          seed: Number(el.chatSeedInput.value),
          auto_bos: Boolean(el.chatAutoBosInput.checked),
          stop_on_eos: Boolean(el.chatEosInput.checked),
          show_token_probs: Boolean(el.chatShowProbsInput.checked),
        }),
      });
      const data = await res.json();
      if (state.chatSessionId !== targetSessionId) return;

      if (!res.ok) {
        showChatError(data.error || "Local generation failed.");
      } else {
        const genMsgId = `g-${targetSessionId}-${turnIdx}`;
        const contText = data.generated_text || data.full_text || "(empty continuation)";
        state.chatMessages.push({
          id: genMsgId,
          role: "genesis",
          turn: turnIdx,
          text: contText,
          telemetry: data,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
        });
        state.chatSelectedMsgId = genMsgId;
        state.chatSelectedTokenIdx = 0;
      }
    } catch (err) {
      if (state.chatSessionId === targetSessionId) {
        showChatError(`Network error communicating with local observatory: ${err.message}`);
      }
    } finally {
      state.chatInFlight = false;
      renderChatWorkspace();
      el.chatInput.focus();
    }
  });
  el.runEvalBtn.addEventListener("click", async () => {
    const checkpointId = el.evalCkptSelect.value;
    if (!checkpointId) {
      el.evalStatusMsg.textContent = "Select a checkpoint first.";
      return;
    }
    el.runEvalBtn.disabled = true;
    el.evalStatusMsg.textContent = "Running deterministic leak-free eval...";
    try {
      const res = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          checkpoint_id: checkpointId,
          corpus: el.evalCorpusSelect.value,
          seed: 42,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        el.evalStatusMsg.textContent = data.error || "Evaluation failed.";
      } else {
        state.latestEvalReport = data;
        el.evalStatusMsg.textContent = `Eval OK: test_loss=${data.splits.test.loss.toFixed(4)} PPL=${data.splits.test.perplexity.toFixed(2)}`;
        renderEvaluationWorkspace();
      }
    } catch (err) {
      el.evalStatusMsg.textContent = `Network error: ${err.message}`;
    } finally {
      el.runEvalBtn.disabled = false;
    }
  });

  el.genExpForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    el.startExpBtn.disabled = true;
    el.expStatusMsg.textContent = "Running controlled Phase 3 training + eval...";
    const form = new FormData(el.genExpForm);
    try {
      const res = await fetch("/api/train-generalization", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          steps: Number(form.get("steps")),
          weight_decay: Number(form.get("weight_decay")),
          dropout: Number(form.get("dropout")),
          early_stopping_patience: Number(form.get("early_stopping_patience")),
          seed: 42,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        el.expStatusMsg.textContent = data.error || "Failed to start experiment.";
      } else {
        el.expStatusMsg.textContent = `Running ${data.run_id}... refresh checkpoints when done.`;
        const pollDone = setInterval(async () => {
          const hRes = await fetch("/api/health");
          if (hRes.ok) {
            const h = await hRes.json();
            if (!h.active_run_id) {
              clearInterval(pollDone);
              el.expStatusMsg.textContent = `Completed ${data.run_id} (best + latest saved).`;
              refreshEvaluationWorkspace();
            }
          }
        }, 1200);
      }
    } catch (err) {
      el.expStatusMsg.textContent = `Network error: ${err.message}`;
    } finally {
      el.startExpBtn.disabled = false;
    }
  });

  el.generationForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    const checkpointId = el.genCkptSelect.value;
    if (!checkpointId) {
      el.genSpeedReadout.textContent = "Select a checkpoint first.";
      return;
    }
    el.genSubmitBtn.disabled = true;
    el.genSpeedReadout.textContent = "Decoding locally...";
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          checkpoint_id: checkpointId,
          prompt: el.genPromptInput.value,
          temperature: Number(el.genTempInput.value),
          top_k: Number(el.genTopkInput.value),
          max_new_tokens: Number(el.genMaxTokInput.value),
          seed: Number(el.genSeedInput.value),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        el.genSpeedReadout.textContent = data.error || "Generation failed.";
      } else {
        state.latestGeneration = data;
        state.selectedGenStepIdx = 0;
        renderGenerationOutput();
      }
    } catch (err) {
      el.genSpeedReadout.textContent = `Network error: ${err.message}`;
    } finally {
      el.genSubmitBtn.disabled = false;
    }
  });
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
