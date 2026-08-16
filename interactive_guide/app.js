/**
 * WTAD 風塔感測器無監督異常偵測 - 互動式教學系統核心邏輯 (動態流程與全模型深度升級版)
 */

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initNavigation();
  initPipelineStepper();
  initDynamicFlowPlayer();
  initSimulators();
  initModelArena();
  initDeepModelArchitectures();
  initFaultLab();
  initRealEvents();
  initTuningLab();
  initGallery();
  initQuiz();
});

/* ==========================================================================
   1. Theme Management (Dark / Light)
   ========================================================================== */
function initTheme() {
  const toggleBtn = document.getElementById("themeToggleBtn");
  const savedTheme = localStorage.getItem("wtad_theme") || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);
  updateThemeIcon(savedTheme);

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("wtad_theme", next);
      updateThemeIcon(next);
      redrawAllCanvases();
    });
  }
}

function updateThemeIcon(theme) {
  const btn = document.getElementById("themeToggleBtn");
  if (btn) {
    btn.innerHTML = theme === "dark" ? "☀️" : "🌙";
    btn.title = theme === "dark" ? "切換至淺色模式" : "切換至深色模式";
  }
}

/* ==========================================================================
   2. Main Navigation & Tab Switching
   ========================================================================== */
function initNavigation() {
  const navLinks = document.querySelectorAll(".nav-link, .tab-btn");
  navLinks.forEach(link => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      const targetId = link.getAttribute("data-tab");
      if (!targetId) return;

      document.querySelectorAll(".nav-link").forEach(l => {
        l.classList.toggle("active", l.getAttribute("data-tab") === targetId);
      });
      document.querySelectorAll(".tab-btn").forEach(l => {
        l.classList.toggle("active", l.getAttribute("data-tab") === targetId);
      });

      document.querySelectorAll(".tab-content-pane").forEach(pane => {
        pane.classList.toggle("active", pane.id === targetId);
      });

      setTimeout(redrawAllCanvases, 50);
    });
  });
}

function redrawAllCanvases() {
  drawCircularSim();
  drawTowerShadowSim();
  drawEifSliceSim();
  drawFaultLab();
  drawTuningSweep();
  drawCalmWindSim();
  drawFlowTrack();
  drawModelVisualizers();
}

/* ==========================================================================
   3. Stage 1 ~ 7 Pipeline Stepper
   ========================================================================== */
let currentStageIndex = 0;

function initPipelineStepper() {
  const stepperContainer = document.getElementById("pipelineStepper");
  if (!stepperContainer) return;

  stepperContainer.innerHTML = WTAD_DATA.stages.map((stage, idx) => `
    <div class="step-card ${idx === 0 ? 'active' : ''}" data-stage-idx="${idx}">
      <div class="step-card-num">STAGE ${stage.num}</div>
      <div class="step-card-name">${stage.name.split(' (')[0]}</div>
    </div>
  `).join("");

  stepperContainer.querySelectorAll(".step-card").forEach(card => {
    card.addEventListener("click", () => {
      const idx = parseInt(card.getAttribute("data-stage-idx"));
      renderStageDetail(idx);
    });
  });

  renderStageDetail(0);
}

function renderStageDetail(idx) {
  currentStageIndex = idx;
  const stage = WTAD_DATA.stages[idx];
  
  document.querySelectorAll(".step-card").forEach((c, i) => {
    c.classList.toggle("active", i === idx);
  });

  const detailBox = document.getElementById("stageDetailBox");
  if (!detailBox) return;

  let extraContentHtml = "";

  if (stage.traps) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-amber);">⚠️ 解析陷阱與真實損毀應對：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.traps.map(t => `
            <div style="background: var(--bg-surface-elevated); padding: 10px 14px; border-radius: var(--radius-sm); border-left: 3px solid var(--accent-amber);">
              <b style="font-size: 0.88rem; color: var(--text-primary);">${t.title}</b>
              <p style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px;">${t.desc}</p>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else if (stage.featuresOverview) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-cyan);">📐 核心特徵類別一覽：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.featuresOverview.map(f => `
            <div style="background: var(--bg-surface-elevated); padding: 8px 12px; border-radius: var(--radius-sm);">
              <b style="font-size: 0.85rem; color: var(--accent-cyan);">${f.category}</b>
              <p style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px;">${f.items}</p>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else if (stage.designHighlights) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-teal);">💡 標準化設計亮點：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.designHighlights.map(h => `
            <div style="background: var(--bg-surface-elevated); padding: 8px 12px; border-radius: var(--radius-sm); border-left: 3px solid var(--accent-teal);">
              <b style="font-size: 0.85rem; color: var(--text-primary);">${h.title}</b>
              <p style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px;">${h.desc}</p>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else if (stage.modelsList) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-purple);">🤖 四大模型核心機制：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.modelsList.map(m => `
            <div style="background: var(--bg-surface-elevated); padding: 8px 12px; border-radius: var(--radius-sm);">
              <b style="font-size: 0.88rem; color: var(--text-accent);">${m.name}</b> <span style="font-size: 0.75rem; color: var(--text-muted);">(${m.type})</span>
              <p style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px;">${m.principle}</p>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else if (stage.faults) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-rose);">💥 三類合成故障注入矩陣：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.faults.map(f => `
            <div style="background: var(--bg-surface-elevated); padding: 8px 12px; border-radius: var(--radius-sm); border-left: 3px solid var(--accent-rose);">
              <b style="font-size: 0.88rem; color: var(--text-primary);">${f.type}</b> — <span style="font-size: 0.8rem; color: var(--accent-cyan);">${f.levels}</span>
              <p style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px;">${f.sim} ➔ <em>${f.realMap}</em></p>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else if (stage.acceptanceResults) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-teal);">🏆 5 大真實事件驗收判準：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.acceptanceResults.map(a => `
            <div style="background: var(--bg-surface-elevated); padding: 8px 12px; border-radius: var(--radius-sm); display: flex; justify-content: space-between; align-items: center;">
              <div>
                <b style="font-size: 0.85rem; color: var(--text-primary);">#${a.id} ${a.event}</b>
                <p style="font-size: 0.78rem; color: var(--text-muted);">${a.method} ➔ ${a.result}</p>
              </div>
              <span class="badge-pass">${a.status}</span>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else if (stage.sweepInsights) {
    extraContentHtml = `
      <div style="margin-top: 18px;">
        <h4 style="font-size: 0.95rem; margin-bottom: 8px; color: var(--accent-cyan);">🔬 調參掃描結論：</h4>
        <div style="display: grid; gap: 8px;">
          ${stage.sweepInsights.map(s => `
            <div style="background: var(--bg-surface-elevated); padding: 8px 12px; border-radius: var(--radius-sm);">
              <b style="font-size: 0.85rem; color: var(--accent-cyan);">${s.param}</b>
              <p style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 2px;">${s.result}</p>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  }

  detailBox.innerHTML = `
    <div class="glass-panel stage-main-info">
      <div class="stage-header-row">
        <div>
          <span class="stage-tag-badge">STAGE ${stage.num}</span>
          <h3 style="font-size: 1.4rem; margin-top: 6px;">${stage.name}</h3>
        </div>
        <div style="text-align: right;">
          <span class="stage-script-tag">${stage.script}</span>
          <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 4px;">模組: ${stage.module}</div>
        </div>
      </div>

      <div class="stage-core-idea-box">
        <strong>核心設計思想</strong>
        <span style="font-size: 0.92rem; color: var(--text-primary);">${stage.coreIdea}</span>
      </div>

      <div class="stage-io-grid">
        <div class="stage-io-card">
          <span>輸入 (INPUT)</span>
          <p>${stage.input}</p>
        </div>
        <div class="stage-io-card">
          <span>輸出 (OUTPUT)</span>
          <p>${stage.output}</p>
        </div>
      </div>

      ${extraContentHtml}

      <div style="margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--border-subtle); display: flex; justify-content: space-between; align-items: center;">
        <span style="font-size: 0.85rem; color: var(--accent-teal); font-weight: 600;">✨ 關鍵成效：${stage.keyStats}</span>
        <div style="display: flex; gap: 8px;">
          <button class="action-btn" id="prevStageBtn" ${idx === 0 ? 'disabled style="opacity:0.4;cursor:not-allowed"' : ''}>◀</button>
          <button class="action-btn" id="nextStageBtn" ${idx === WTAD_DATA.stages.length - 1 ? 'disabled style="opacity:0.4;cursor:not-allowed"' : ''}>▶</button>
        </div>
      </div>
    </div>
  `;

  document.getElementById("prevStageBtn")?.addEventListener("click", () => {
    if (currentStageIndex > 0) renderStageDetail(currentStageIndex - 1);
  });
  document.getElementById("nextStageBtn")?.addEventListener("click", () => {
    if (currentStageIndex < WTAD_DATA.stages.length - 1) renderStageDetail(currentStageIndex + 1);
  });
}

/* ==========================================================================
   4. Dynamic End-to-End Pipeline Stream Simulator
   ========================================================================== */
let isFlowPlaying = false;
let flowProgress = 0; // 0 to 1
let flowAnimationId = null;
let currentScenario = WTAD_DATA.pipelineScenarios[0];

function initDynamicFlowPlayer() {
  const playBtn = document.getElementById("btnPlayFlow");
  const stepBtn = document.getElementById("btnStepFlow");
  const resetBtn = document.getElementById("btnResetFlow");
  const scenarioSelect = document.getElementById("scenarioSelector");

  if (scenarioSelect) {
    scenarioSelect.innerHTML = WTAD_DATA.pipelineScenarios.map(s => `
      <option value="${s.id}">${s.title}</option>
    `).join("");

    scenarioSelect.addEventListener("change", (e) => {
      currentScenario = WTAD_DATA.pipelineScenarios.find(s => s.id === e.target.value) || WTAD_DATA.pipelineScenarios[0];
      flowProgress = 0;
      updateTelemetryUI();
      drawFlowTrack();
    });
  }

  if (playBtn) {
    playBtn.addEventListener("click", () => {
      isFlowPlaying = !isFlowPlaying;
      playBtn.innerHTML = isFlowPlaying ? "⏸️ 暫停資料流" : "▶️ 啟動端到端動態推論";
      if (isFlowPlaying) animateFlow();
    });
  }

  if (stepBtn) {
    stepBtn.addEventListener("click", () => {
      isFlowPlaying = false;
      if (playBtn) playBtn.innerHTML = "▶️ 繼續動態推論";
      flowProgress = (flowProgress + 0.2) % 1.05;
      updateTelemetryUI();
      drawFlowTrack();
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      isFlowPlaying = false;
      flowProgress = 0;
      if (playBtn) playBtn.innerHTML = "▶️ 啟動端到端動態推論";
      updateTelemetryUI();
      drawFlowTrack();
    });
  }

  updateTelemetryUI();
  drawFlowTrack();
}

function animateFlow() {
  if (!isFlowPlaying) return;
  flowProgress += 0.006;
  if (flowProgress > 1.0) {
    flowProgress = 0.0; // loop
  }
  updateTelemetryUI();
  drawFlowTrack();
  flowAnimationId = requestAnimationFrame(animateFlow);
}

function updateTelemetryUI() {
  const s = currentScenario;
  // Node active states
  const activeNodeIdx = Math.min(Math.floor(flowProgress * 5), 4);
  document.querySelectorAll(".flow-node-box").forEach((box, idx) => {
    box.classList.toggle("active", idx === activeNodeIdx);
  });

  // Telemetry DOM
  const rawBox = document.getElementById("telemRaw");
  const featBox = document.getElementById("telemFeat");
  const normBox = document.getElementById("telemNorm");
  const scoreBox = document.getElementById("telemScore");
  const alertBox = document.getElementById("telemAlert");

  if (rawBox) {
    rawBox.innerHTML = `
      <div class="telemetry-data-row"><span>WS_100E:</span><span>${s.raw1Hz.ws100e} m/s</span></div>
      <div class="telemetry-data-row"><span>WS_100W:</span><span>${s.raw1Hz.ws100w} m/s</span></div>
      <div class="telemetry-data-row"><span>WD_97:</span><span>${s.raw1Hz.wd97}°</span></div>
    `;
  }
  if (featBox) {
    featBox.innerHTML = `
      <div class="telemetry-data-row"><span>pair_ratio:</span><span>${s.stage2Feats.pair_ratio}</span></div>
      <div class="telemetry-data-row"><span>pair_corr:</span><span>${s.stage2Feats.pair_corr}</span></div>
      <div class="telemetry-data-row"><span>maxrun_active:</span><span>${s.stage2Feats.maxrun_active} s</span></div>
    `;
  }
  if (normBox) {
    normBox.innerHTML = `
      <div class="telemetry-data-row"><span>pair_ratio_z:</span><span>${s.stage3Z.pair_ratio_strat_z} σ</span></div>
      <div class="telemetry-data-row"><span>maxrun_z:</span><span>${s.stage3Z.maxrun_z || 0.1} σ</span></div>
    `;
  }
  if (scoreBox) {
    scoreBox.innerHTML = `
      <div class="telemetry-data-row"><span>Baseline Z:</span><span>${s.modelScores.baseline}</span></div>
      <div class="telemetry-data-row"><span>IForest:</span><span>${s.modelScores.iforest}</span></div>
      <div class="telemetry-data-row"><span>Extended IF:</span><span>${s.modelScores.eif}</span></div>
      <div class="telemetry-data-row"><span>OCSVM:</span><span>${s.modelScores.ocsvm}</span></div>
    `;
  }
  if (alertBox) {
    alertBox.innerHTML = `
      <div style="font-size:1.1rem;font-weight:800;color:${s.alertResult.includes('ALARM') ? 'var(--accent-rose)' : 'var(--accent-teal)'};">
        ${s.alertResult}
      </div>
      <p style="font-size:0.8rem;color:var(--text-secondary);margin-top:4px;">${s.explanation}</p>
    `;
  }
}

function drawFlowTrack() {
  const canvas = document.getElementById("canvasFlowTrack");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // 5 Node Centers
  const nodeX = [w * 0.1, w * 0.3, w * 0.5, w * 0.7, w * 0.9];
  const nodeY = h * 0.5;

  // Draw Connecting Glow Line
  ctx.strokeStyle = "rgba(99, 102, 241, 0.25)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(nodeX[0], nodeY);
  for (let i = 1; i < 5; i++) ctx.lineTo(nodeX[i], nodeY);
  ctx.stroke();

  // Progress Filled Glow Line
  const currentX = nodeX[0] + (nodeX[4] - nodeX[0]) * flowProgress;
  ctx.strokeStyle = "var(--accent-cyan)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(nodeX[0], nodeY);
  ctx.lineTo(currentX, nodeY);
  ctx.stroke();

  // Draw 5 Nodes
  const nodeLabels = ["1. Ingest", "2. Features", "3. Normalize", "4. Models", "5. Alarm"];
  for (let i = 0; i < 5; i++) {
    const isPassed = currentX >= nodeX[i];
    ctx.fillStyle = isPassed ? "var(--accent-cyan)" : "var(--bg-surface-elevated)";
    ctx.strokeStyle = isPassed ? "#ffffff" : "var(--border-subtle)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(nodeX[i], nodeY, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = isPassed ? "var(--text-primary)" : "var(--text-muted)";
    ctx.font = "bold 11px 'Plus Jakarta Sans'";
    ctx.textAlign = "center";
    ctx.fillText(nodeLabels[i], nodeX[i], nodeY + 28);
  }

  // Draw Animated Glowing Data Packet
  ctx.fillStyle = "#ffffff";
  ctx.shadowColor = "var(--accent-cyan)";
  ctx.shadowBlur = 14;
  ctx.beginPath();
  ctx.arc(currentX, nodeY, 8, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowBlur = 0; // reset
}

/* ==========================================================================
   5. Deep Model Architectures & Detailed Visualizers
   ========================================================================== */
function initDeepModelArchitectures() {
  const container = document.getElementById("deepModelContainer");
  if (!container) return;

  container.innerHTML = WTAD_DATA.modelArchitectures.map(m => `
    <div class="glass-panel model-arch-card" id="archCard_${m.id}">
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h4 style="font-size:1.18rem;color:var(--text-primary);">${m.name}</h4>
          <span class="stage-tag-badge">${m.category}</span>
        </div>

        <div class="math-code-box">
          ${m.mathFormula}
        </div>

        <div style="font-size:0.85rem;color:var(--accent-teal);margin-bottom:10px;font-family:var(--font-mono);">
          ⏱️ 訓練/評估耗時：${m.trainingTime}
        </div>

        <h5 style="font-size:0.88rem;color:var(--accent-cyan);margin:10px 0 6px;">⚙️ 逐步偵測執行流程：</h5>
        <ul style="list-style:none;padding:0;font-size:0.82rem;color:var(--text-secondary);display:grid;gap:4px;">
          ${m.detectionFlow.map(step => `<li>${step}</li>`).join("")}
        </ul>
      </div>

      <div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border-subtle);font-size:0.82rem;">
        <p style="color:var(--text-muted);margin-bottom:4px;">🎯 <strong>定位與價值：</strong>${m.whyNeeded}</p>
      </div>
    </div>
  `).join("");

  drawModelVisualizers();
}

function drawModelVisualizers() {
  drawBaselineWaterfall();
  drawITreeVisualizer();
  drawNystroemSVMVisualizer();
}

/* Model 1: Baseline Waterfall */
function drawBaselineWaterfall() {
  const canvas = document.getElementById("canvasBaselineWaterfall");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  const topFeats = [
    { name: "WS_100E_maxrun_z", z: 18.5, isMax: true },
    { name: "pair_corr_z", z: 8.2, isMax: false },
    { name: "pair_diff_z", z: 3.8, isMax: false },
    { name: "WS_100E_ti_z", z: 2.1, isMax: false },
    { name: "alpha_resid_z", z: 1.4, isMax: false },
    { name: "WS_38W_std_z", z: 0.6, isMax: false }
  ];

  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.beginPath(); ctx.moveTo(140, 10); ctx.lineTo(140, h - 20); ctx.stroke();

  topFeats.forEach((f, idx) => {
    const y = 25 + idx * 34;
    ctx.fillStyle = "var(--text-secondary)";
    ctx.font = "11px 'Fira Code'";
    ctx.textAlign = "right";
    ctx.fillText(f.name, 130, y + 12);

    const barW = Math.min((f.z / 20) * (w - 200), w - 210);
    ctx.fillStyle = f.isMax ? "var(--accent-rose)" : "var(--model-baseline)";
    ctx.fillRect(145, y, barW, 18);

    ctx.fillStyle = "var(--text-primary)";
    ctx.font = "bold 11px 'Fira Code'";
    ctx.textAlign = "left";
    ctx.fillText(`${f.z} σ ${f.isMax ? '➔ max(|z|) 判定異常' : ''}`, 155 + barW, y + 13);
  });
}

/* Model 2: iTree Structure Traversal */
function drawITreeVisualizer() {
  const canvas = document.getElementById("canvasITree");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Root
  const rx = w * 0.5, ry = 25;
  // Level 1
  const l1x = w * 0.25, r1x = w * 0.75, l1y = 80;
  // Level 2 (Outlier isolated early!)
  const isoX = w * 0.12, normX = w * 0.38, l2y = 140;

  // Draw Edges
  ctx.strokeStyle = "var(--accent-cyan)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(rx, ry); ctx.lineTo(l1x, l1y);
  ctx.moveTo(rx, ry); ctx.lineTo(r1x, l1y);
  ctx.moveTo(l1x, l1y); ctx.lineTo(isoX, l2y);
  ctx.moveTo(l1x, l1y); ctx.lineTo(normX, l2y);
  ctx.stroke();

  // Highlight Traversal Path for Anomaly (Depth = 2, highly anomalous!)
  ctx.strokeStyle = "var(--accent-rose)";
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(rx, ry); ctx.lineTo(l1x, l1y); ctx.lineTo(isoX, l2y);
  ctx.stroke();

  // Draw Node Badges
  drawTreeNode(ctx, rx, ry, "root: pair_ratio < 0.92?", false);
  drawTreeNode(ctx, l1x, l1y, "maxrun > 60s?", false);
  drawTreeNode(ctx, r1x, l1y, "pair_corr < 0.9?", false);
  drawTreeNode(ctx, isoX, l2y, "🔴 異常孤立葉 (h=2)", true);
  drawTreeNode(ctx, normX, l2y, "🌿 正常密集分佈", false);
}

function drawTreeNode(ctx, x, y, text, isAnomaly) {
  ctx.fillStyle = isAnomaly ? "rgba(244, 63, 94, 0.25)" : "var(--bg-surface-elevated)";
  ctx.strokeStyle = isAnomaly ? "var(--accent-rose)" : "var(--border-active)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(x - 55, y - 14, 110, 28, 6);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = isAnomaly ? "var(--accent-rose)" : "var(--text-primary)";
  ctx.font = "10px 'Plus Jakarta Sans'";
  ctx.textAlign = "center";
  ctx.fillText(text, x, y + 4);
}

/* Model 4: Nystroem Kernel Mapping */
function drawNystroemSVMVisualizer() {
  const canvas = document.getElementById("canvasNystroem");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Left: 78D raw space, Right: 300D Nystroem Space with Hyperplane
  const midX = w * 0.5;

  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.beginPath(); ctx.moveTo(midX, 10); ctx.lineTo(midX, h - 10); ctx.stroke();

  ctx.fillStyle = "var(--text-muted)";
  ctx.font = "11px 'Plus Jakarta Sans'";
  ctx.textAlign = "center";
  ctx.fillText("原始 78 維特徵空間 (O(n³) 瓶頸)", midX * 0.5, 20);
  ctx.fillText("Nystroem 300維近似空間 + 線性超平面", midX * 1.5, 20);

  // Draw Mapping Arrow
  drawArrow(ctx, midX - 30, h * 0.5, midX + 30, h * 0.5, "var(--accent-cyan)", 2.5);

  // Draw Separating Hyperplane on Right
  ctx.strokeStyle = "var(--accent-teal)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(midX + 30, h * 0.8);
  ctx.lineTo(w - 30, h * 0.2);
  ctx.stroke();

  ctx.fillStyle = "var(--accent-teal)";
  ctx.fillText("w^T Z(x) = ρ (邊界)", w - 70, h * 0.2 - 6);
}

/* ==========================================================================
   6. Simulators, Fault Lab, Real Events, Tuning & Quiz
   ========================================================================== */
let deg1 = 350, deg2 = 10;

function initSimulators() {
  const slider1 = document.getElementById("circAngle1");
  const slider2 = document.getElementById("circAngle2");
  if (slider1 && slider2) {
    slider1.addEventListener("input", (e) => {
      deg1 = parseFloat(e.target.value);
      document.getElementById("circVal1").innerText = `${deg1.toFixed(0)}°`;
      drawCircularSim();
    });
    slider2.addEventListener("input", (e) => {
      deg2 = parseFloat(e.target.value);
      document.getElementById("circVal2").innerText = `${deg2.toFixed(0)}°`;
      drawCircularSim();
    });
  }

  const towerSlider = document.getElementById("towerWdSlider");
  if (towerSlider) {
    towerSlider.addEventListener("input", (e) => {
      drawTowerShadowSim(parseFloat(e.target.value));
    });
  }

  const btnEifSlice = document.getElementById("btnGenerateSlices");
  const toggleMode = document.getElementById("sliceModeSelect");
  if (btnEifSlice) btnEifSlice.addEventListener("click", () => generateNewSlices());
  if (toggleMode) toggleMode.addEventListener("change", () => drawEifSliceSim());

  const calmToggle = document.getElementById("calmFilterToggle");
  if (calmToggle) calmToggle.addEventListener("change", () => drawCalmWindSim());
}

function drawCircularSim() {
  const canvas = document.getElementById("canvasCircular");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.38;

  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.15)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = "var(--text-muted)";
  ctx.font = "12px 'Plus Jakarta Sans'";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("0° (北 N)", cx, cy - r - 16);
  ctx.fillText("90° (東 E)", cx + r + 26, cy);
  ctx.fillText("180° (南 S)", cx, cy + r + 16);
  ctx.fillText("270° (西 W)", cx - r - 26, cy);

  const getXY = (deg) => {
    const rad = ((deg - 90) * Math.PI) / 180;
    return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad), rad };
  };

  const p1 = getXY(deg1);
  const p2 = getXY(deg2);

  drawArrow(ctx, cx, cy, p1.x, p1.y, "#38bdf8", 2.5);
  drawArrow(ctx, cx, cy, p2.x, p2.y, "#06b6d4", 2.5);

  const arithMean = (deg1 + deg2) / 2;
  const pArith = getXY(arithMean);
  drawDashedLine(ctx, cx, cy, pArith.x, pArith.y, "#f43f5e", 2.5);

  const r1 = (deg1 * Math.PI) / 180, r2 = (deg2 * Math.PI) / 180;
  const sinMean = (Math.sin(r1) + Math.sin(r2)) / 2;
  const cosMean = (Math.cos(r1) + Math.cos(r2)) / 2;
  let circMean = (Math.atan2(sinMean, cosMean) * 180) / Math.PI;
  circMean = (circMean % 360 + 360) % 360;
  if (circMean >= 360 - 1e-9) circMean = 0;

  const pCirc = getXY(circMean);
  drawArrow(ctx, cx, cy, pCirc.x, pCirc.y, "#10b981", 3.5);

  const arithElem = document.getElementById("arithMeanResult");
  const circElem = document.getElementById("circMeanResult");
  if (arithElem) arithElem.innerText = `${arithMean.toFixed(1)}° (錯誤南風)`;
  if (circElem) circElem.innerText = `${circMean.toFixed(1)}° (正確北風)`;
}

function drawArrow(ctx, fromx, fromy, tox, toy, color, lineWidth) {
  const headlen = 10;
  const dx = tox - fromx;
  const dy = toy - fromy;
  const angle = Math.atan2(dy, dx);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  ctx.moveTo(fromx, fromy);
  ctx.lineTo(tox, toy);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(tox, toy);
  ctx.lineTo(tox - headlen * Math.cos(angle - Math.PI / 6), toy - headlen * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(tox - headlen * Math.cos(angle + Math.PI / 6), toy - headlen * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
}

function drawDashedLine(ctx, fromx, fromy, tox, toy, color, lineWidth) {
  ctx.save();
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  ctx.moveTo(fromx, fromy);
  ctx.lineTo(tox, toy);
  ctx.stroke();
  ctx.restore();
}

/* Sim 2: Tower Shadow Polar Simulation */
function drawTowerShadowSim(currentWd = 285) {
  const canvas = document.getElementById("canvasTowerShadow");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.38;

  ctx.clearRect(0, 0, w, h);

  const wdValElem = document.getElementById("towerWdVal");
  if (wdValElem) wdValElem.innerText = `${currentWd.toFixed(0)}°`;

  for (let i = 0; i < 24; i++) {
    const startAng = ((i * 15 - 90) * Math.PI) / 180;
    const endAng = (((i + 1) * 15 - 90) * Math.PI) / 180;
    const isWakeSector = (i * 15 >= 240 && i * 15 < 300);

    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, startAng, endAng);
    ctx.closePath();
    ctx.fillStyle = isWakeSector ? "rgba(244, 63, 94, 0.18)" : (i % 2 === 0 ? "rgba(255, 255, 255, 0.03)" : "rgba(255, 255, 255, 0.06)");
    ctx.fill();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.stroke();
  }

  ctx.fillStyle = "#94a3b8";
  ctx.beginPath();
  ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx - 24, cy);
  ctx.lineTo(cx + 24, cy);
  ctx.stroke();

  ctx.fillStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(cx + 24, cy, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillText("100E", cx + 38, cy + 3);

  ctx.fillStyle = "#a855f7";
  ctx.beginPath();
  ctx.arc(cx - 24, cy, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillText("100W", cx - 44, cy + 3);

  const windRad = ((currentWd - 90) * Math.PI) / 180;
  const windStartX = cx + (r + 20) * Math.cos(windRad);
  const windStartY = cy + (r + 20) * Math.sin(windRad);
  drawArrow(ctx, windStartX, windStartY, cx + 30 * Math.cos(windRad), cy + 30 * Math.sin(windRad), "#f59e0b", 3);

  let ratio = 1.0;
  if (currentWd >= 240 && currentWd <= 300) {
    const peak = 1.0 - 0.105 * Math.sin(((currentWd - 240) / 60) * Math.PI);
    ratio = peak;
  }
  const globalZ = ((ratio - 1.0) / 0.0075).toFixed(2);
  const stratZ = ((ratio - (currentWd >= 240 && currentWd <= 300 ? 0.90 : 1.0)) / 0.015).toFixed(2);

  const rawElem = document.getElementById("rawRatioResult");
  const globElem = document.getElementById("globalZResult");
  const stratElem = document.getElementById("stratZResult");
  if (rawElem) rawElem.innerText = ratio.toFixed(3);
  if (globElem) {
    globElem.innerText = `${globalZ} σ`;
    globElem.style.color = Math.abs(globalZ) > 3 ? "var(--accent-rose)" : "var(--text-primary)";
  }
  if (stratElem) {
    stratElem.innerText = `${stratZ} σ`;
    stratElem.style.color = "var(--accent-teal)";
  }
}

/* Sim 3: IF vs EIF Slices */
let samplePoints = [];
let sliceLines = [];

function generateNewSlices() {
  const canvas = document.getElementById("canvasEifSlice");
  if (!canvas) return;
  const w = canvas.width, h = canvas.height;

  if (samplePoints.length === 0) {
    samplePoints = [];
    const n = 120;
    for (let i = 0; i < n; i++) {
      const u1 = Math.random() * 2 - 1;
      const u2 = Math.random() * 2 - 1;
      const x = u1 * 0.7 + u2 * 0.3;
      const y = u1 * 0.7 - u2 * 0.25;
      samplePoints.push({
        x: w * 0.5 + x * w * 0.38,
        y: h * 0.5 + y * h * 0.38,
        isAnomaly: (i >= n - 4)
      });
    }
  }

  const mode = document.getElementById("sliceModeSelect")?.value || "eif";
  sliceLines = [];
  const numCuts = 6;

  for (let i = 0; i < numCuts; i++) {
    if (mode === "if") {
      const isX = Math.random() > 0.5;
      sliceLines.push({
        type: "axis",
        isX,
        val: isX ? Math.random() * w : Math.random() * h
      });
    } else {
      const angle = Math.random() * Math.PI * 2;
      const px = w * 0.2 + Math.random() * w * 0.6;
      const py = h * 0.2 + Math.random() * h * 0.6;
      sliceLines.push({
        type: "oblique",
        px, py, angle
      });
    }
  }

  drawEifSliceSim();
}

function drawEifSliceSim() {
  const canvas = document.getElementById("canvasEifSlice");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;

  if (samplePoints.length === 0) generateNewSlices();

  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 30) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let y = 0; y < h; y += 30) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  sliceLines.forEach((line, idx) => {
    ctx.strokeStyle = `hsl(${(idx * 55) % 360}, 85%, 65%)`;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    if (line.type === "axis") {
      if (line.isX) {
        ctx.moveTo(line.val, 0); ctx.lineTo(line.val, h);
      } else {
        ctx.moveTo(0, line.val); ctx.lineTo(w, line.val);
      }
    } else {
      const len = w * 1.5;
      const dx = Math.cos(line.angle) * len;
      const dy = Math.sin(line.angle) * len;
      ctx.moveTo(line.px - dx, line.py - dy);
      ctx.lineTo(line.px + dx, line.py + dy);
    }
    ctx.stroke();
  });

  samplePoints.forEach(p => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.isAnomaly ? 6 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = p.isAnomaly ? "var(--accent-rose)" : "rgba(99, 102, 241, 0.75)";
    ctx.fill();
    if (p.isAnomaly) {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  });
}

/* Model Arena Comparison Logic */
function initModelArena() {
  const container = document.getElementById("modelCardsContainer");
  if (!container) return;

  const r1Models = WTAD_DATA.modelComparison.filter(m => m.regime.includes("R1"));

  container.innerHTML = r1Models.map(m => `
    <div class="glass-panel model-card" data-model="${m.modelKey}">
      <div class="model-card-header">
        <h4 class="model-card-title">${m.model}</h4>
        <span class="model-role-badge">R1 全體資料</span>
      </div>
      <div class="model-metrics-list">
        <div class="metric-row">
          <span class="metric-name">F1 Score</span>
          <span class="metric-number" style="color:var(--text-accent)">${m.f1.toFixed(3)}</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">PR-AUC</span>
          <span class="metric-number" style="color:var(--accent-cyan)">${m.prAuc.toFixed(3)}</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">Precision</span>
          <span class="metric-number">${(m.precision * 100).toFixed(1)}%</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">Recall</span>
          <span class="metric-number">${(m.recall * 100).toFixed(1)}%</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">平均延遲 (窗)</span>
          <span class="metric-number">${m.delay.toFixed(1)} 窗</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">訓練耗時</span>
          <span class="metric-number">${m.trainSec.toFixed(1)} s</span>
        </div>
      </div>
      <p class="model-pros-cons">${getModelSummaryText(m.modelKey)}</p>
    </div>
  `).join("");
}

function getModelSummaryText(key) {
  switch (key) {
    case "baseline_z": return "🔹 <strong>對照基準</strong>：卡值與大離群精確度高，但完全無法識別多維度協同異常（漂移/雜訊）。無訓練耗時。";
    case "isolation_forest": return "🔸 <strong>長週期監控首選</strong>：Precision 高 (62.2%)，警報集中度高，是唯一 3/3 通過真實事件驗收的贏家。";
    case "extended_iforest": return "✨ <strong>合成故障冠軍</strong>：F1 高達 0.524，斜超平面切開高相關流形，卡值/雜訊延遲僅 1.2 窗最快響應。";
    case "ocsvm": return "🎯 <strong>高召回與漂移之王</strong>：Recall (67.2%) 與 PR-AUC (0.513) 全面最高，唯一有效捕捉 10% 增益漂移 (45%)。";
    default: return "";
  }
}

/* Fault Simulator & Live Scoring Lab */
let currentFault = "stuck";
let faultSeverity = 1.0;

function initFaultLab() {
  const faultBtns = document.querySelectorAll(".fault-btn");
  faultBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      faultBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentFault = btn.getAttribute("data-fault");
      drawFaultLab();
    });
  });

  const sevSlider = document.getElementById("faultSevSlider");
  if (sevSlider) {
    sevSlider.addEventListener("input", (e) => {
      faultSeverity = parseFloat(e.target.value);
      const valLabel = document.getElementById("faultSevVal");
      if (valLabel) valLabel.innerText = `${faultSeverity.toFixed(1)}x`;
      drawFaultLab();
    });
  }
}

function drawFaultLab() {
  const canvas = document.getElementById("canvasFaultWave");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  const n = 300;
  const cleanWave = [];
  const contaminatedWave = [];

  for (let i = 0; i < n; i++) {
    const t = i / 30;
    const base = 8.5 + 2.0 * Math.sin(t) + 0.8 * Math.sin(t * 2.8) + (Math.random() - 0.5) * 0.6;
    cleanWave.push(base);

    let val = base;
    if (i >= 100 && i <= 240) {
      if (currentFault === "stuck") {
        val = cleanWave[100];
      } else if (currentFault === "drift") {
        const ramp = ((i - 100) / 140) * (0.05 * faultSeverity);
        val = base * (1.0 + ramp);
      } else if (currentFault === "noise") {
        val = base + (Math.random() - 0.5) * 2.2 * faultSeverity;
      }
    }
    contaminatedWave.push(val);
  }

  ctx.strokeStyle = "rgba(99, 102, 241, 0.4)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (i / n) * w;
    const y = h * 0.5 - (cleanWave[i] - 8.5) * 14;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.strokeStyle = "var(--accent-rose)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (i / n) * w;
    const y = h * 0.5 - (contaminatedWave[i] - 8.5) * 14;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = "rgba(244, 63, 94, 0.12)";
  ctx.fillRect((100 / n) * w, 0, ((240 - 100) / n) * w, h);

  let scoreBaseline = 0.4, scoreIF = 0.35, scoreEIF = 0.5, scoreOCSVM = 0.6;

  if (currentFault === "stuck") {
    scoreBaseline = 0.95; scoreIF = 0.45 * faultSeverity; scoreEIF = 0.98; scoreOCSVM = 1.0;
  } else if (currentFault === "drift") {
    scoreBaseline = 0.12; scoreIF = 0.18; scoreEIF = 0.22; scoreOCSVM = 0.42 * faultSeverity;
  } else if (currentFault === "noise") {
    scoreBaseline = 0.35 * faultSeverity; scoreIF = 0.72 * faultSeverity; scoreEIF = 0.45 * faultSeverity; scoreOCSVM = 0.92 * faultSeverity;
  }

  updateLiveScoreBar("scoreBaseline", scoreBaseline);
  updateLiveScoreBar("scoreIF", scoreIF);
  updateLiveScoreBar("scoreEIF", scoreEIF);
  updateLiveScoreBar("scoreOCSVM", scoreOCSVM);
}

function updateLiveScoreBar(id, score) {
  const bar = document.getElementById(id);
  const clamped = Math.min(Math.max(score, 0), 1.0);
  if (bar) {
    bar.style.width = `${(clamped * 100).toFixed(0)}%`;
    bar.style.background = clamped > 0.5 ? "var(--accent-rose)" : "var(--accent-teal)";
    const label = bar.parentElement.nextElementSibling;
    if (label) label.innerText = clamped.toFixed(2);
  }
}

/* Real-World Events */
function initRealEvents() {
  const container = document.getElementById("acceptanceCardsContainer");
  if (!container) return;

  container.innerHTML = WTAD_DATA.stages[5].acceptanceResults.map(a => `
    <div class="glass-panel acceptance-card ${a.status === 'PASS' ? '' : 'fail'}">
      <div class="acceptance-card-header">
        <h4 class="acceptance-title">#${a.id} ${a.event}</h4>
        <span class="badge-pass">${a.status}</span>
      </div>
      <p style="font-size: 0.88rem; color: var(--text-secondary); margin: 6px 0;"><strong>驗證方法：</strong>${a.method}</p>
      <p style="font-size: 0.85rem; color: var(--text-muted);"><strong>預期判準：</strong>${a.expect}</p>
      <div style="margin-top: 10px; padding: 6px 10px; background: var(--bg-surface-elevated); border-radius: 4px; font-family: var(--font-mono); font-size: 0.85rem; color: var(--accent-teal);">
        實測結果：${a.result}
      </div>
    </div>
  `).join("");
}

function drawCalmWindSim() {
  const canvas = document.getElementById("canvasCalmWind");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const isFiltered = document.getElementById("calmFilterToggle")?.checked;

  ctx.clearRect(0, 0, w, h);

  const rawRun = 2291;
  const activeRun = 28;
  const displayRun = isFiltered ? activeRun : rawRun;

  ctx.fillStyle = isFiltered ? "var(--accent-teal)" : "var(--accent-rose)";
  const barWidth = Math.min((displayRun / 2500) * (w - 100), w - 40);
  ctx.fillRect(40, h * 0.4, barWidth, 34);

  ctx.fillStyle = "var(--text-primary)";
  ctx.font = "bold 15px 'Fira Code'";
  ctx.fillText(`${displayRun} 秒`, 50 + barWidth, h * 0.4 + 22);

  ctx.font = "12px 'Plus Jakarta Sans'";
  ctx.fillStyle = "var(--text-muted)";
  ctx.fillText(isFiltered ? "✅ 已採用 maxrun_active (排除起動門檻靜風)" : "⚠️ 未過濾原始 maxrun (誤判為嚴重卡值)", 40, h * 0.4 - 12);
}

/* Hyperparameter Tuning Lab */
function initTuningLab() {
  const select = document.getElementById("tuneParamSelect");
  if (select) {
    select.addEventListener("change", () => drawTuningSweep());
  }
}

function drawTuningSweep() {
  const canvas = document.getElementById("canvasTuningSweep");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const param = document.getElementById("tuneParamSelect")?.value || "max_samples";

  ctx.clearRect(0, 0, w, h);

  let xLabels = [], yVals = [];

  if (param === "max_samples") {
    xLabels = ["256 (預設)", "1024", "4096", "16384", "65536 (採用)"];
    yVals = [0.180, 0.255, 0.358, 0.438, 0.503];
  } else if (param === "max_features") {
    xLabels = ["0.2", "0.4", "0.6", "0.8", "1.0 (採用)"];
    yVals = [0.490, 0.498, 0.483, 0.495, 0.503];
  } else if (param === "n_estimators") {
    xLabels = ["50", "100", "300 (採用)", "600"];
    yVals = [0.502, 0.503, 0.503, 0.512];
  }

  ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(60, 20); ctx.lineTo(60, h - 40);
  ctx.lineTo(w - 20, h - 40);
  ctx.stroke();

  const baseY = h - 40 - (0.50 - 0.1) * ((h - 80) / 0.45);
  ctx.fillStyle = "rgba(245, 158, 11, 0.15)";
  ctx.fillRect(60, baseY - 12, w - 80, 24);

  ctx.fillStyle = "var(--accent-amber)";
  ctx.font = "11px 'Plus Jakarta Sans'";
  ctx.fillText("種子隨機雜訊波動區間 (±0.011)", w - 210, baseY - 18);

  ctx.strokeStyle = "var(--accent-cyan)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  const step = (w - 100) / (xLabels.length - 1);
  const pts = [];

  xLabels.forEach((lbl, i) => {
    const px = 70 + i * step;
    const py = h - 40 - ((yVals[i] - 0.1) / 0.45) * (h - 80);
    pts.push({ x: px, y: py });
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);

    ctx.fillStyle = "var(--text-muted)";
    ctx.font = "11px 'Fira Code'";
    ctx.textAlign = "center";
    ctx.fillText(lbl, px, h - 18);
  });
  ctx.stroke();

  pts.forEach((p, i) => {
    ctx.fillStyle = "var(--accent-cyan)";
    ctx.beginPath(); ctx.arc(p.x, p.y, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 11px 'Fira Code'";
    ctx.textAlign = "center";
    ctx.fillText(yVals[i].toFixed(3), p.x, p.y - 10);
  });
}

/* Figures Gallery Modal */
function initGallery() {
  const container = document.getElementById("galleryGrid");
  if (!container) return;

  container.innerHTML = WTAD_DATA.figures.map((fig, idx) => `
    <div class="glass-panel figure-card" data-fig-idx="${idx}">
      <div class="figure-img-wrapper">
        <img src="../reports/figures/${fig.file}" alt="${fig.title}" loading="lazy" onerror="this.src='data:image/svg+xml;utf8,<svg xmlns=\\'http://www.w3.org/2000/svg\\' width=\\'300\\' height=\\'200\\'><rect fill=\\'%231e293b\\' width=\\'300\\' height=\\'200\\'/><text fill=\\'%2394a3b8\\' x=\\'50%\\' y=\\'50%\\' text-anchor=\\'middle\\'>${fig.file}</text></svg>'">
      </div>
      <h4>${fig.title}</h4>
      <p>${fig.desc}</p>
    </div>
  `).join("");

  const modal = document.getElementById("imageModal");
  const modalImg = document.getElementById("modalImg");
  const modalTitle = document.getElementById("modalTitle");
  const modalDesc = document.getElementById("modalDesc");
  const closeBtn = document.getElementById("modalCloseBtn");

  container.querySelectorAll(".figure-card").forEach(card => {
    card.addEventListener("click", () => {
      const idx = parseInt(card.getAttribute("data-fig-idx"));
      const fig = WTAD_DATA.figures[idx];
      if (modal && modalImg) {
        modalImg.src = `../reports/figures/${fig.file}`;
        if (modalTitle) modalTitle.innerText = fig.title;
        if (modalDesc) modalDesc.innerText = fig.desc;
        modal.classList.add("open");
      }
    });
  });

  if (closeBtn && modal) {
    closeBtn.addEventListener("click", () => modal.classList.remove("open"));
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("open");
    });
  }
}

/* Interactive Quiz Checkpoint Engine */
let answeredCount = 0;
let correctCount = 0;

function initQuiz() {
  const container = document.getElementById("quizContainer");
  if (!container) return;

  container.innerHTML = WTAD_DATA.quizzes.map((q, qIdx) => `
    <div class="glass-panel quiz-card" id="quizCard_${q.id}">
      <div class="quiz-header">
        <span class="quiz-index">QUESTION 0${q.id} / 08</span>
        <span class="badge" style="background:var(--bg-surface-elevated);font-size:0.75rem;padding:3px 8px;border-radius:4px;">單選題</span>
      </div>
      <h4 class="quiz-question">${q.question}</h4>
      <div class="quiz-options">
        ${q.options.map((opt, optIdx) => `
          <button class="option-btn" data-qid="${q.id}" data-opt-idx="${optIdx}">
            <span style="font-family:var(--font-mono);font-weight:700;color:var(--text-muted);">${String.fromCharCode(65 + optIdx)}.</span>
            <span>${opt}</span>
          </button>
        `).join("")}
      </div>
      <div class="quiz-explanation" id="expl_${q.id}">
        <strong>💡 解析說明：</strong>
        <p style="margin-top:4px;">${q.explanation}</p>
      </div>
    </div>
  `).join("") + `
    <div class="quiz-score-banner" id="quizScoreBanner" style="display:none;">
      <h3 style="font-size:1.5rem;margin-bottom:8px;">🏆 挑戰完成！</h3>
      <p id="quizScoreSummary" style="font-size:1.1rem;color:var(--text-accent);"></p>
    </div>
  `;

  container.querySelectorAll(".option-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const qid = parseInt(btn.getAttribute("data-qid"));
      const optIdx = parseInt(btn.getAttribute("data-opt-idx"));
      handleQuizAnswer(qid, optIdx);
    });
  });
}

function handleQuizAnswer(qid, optIdx) {
  const quiz = WTAD_DATA.quizzes.find(q => q.id === qid);
  if (!quiz) return;

  const card = document.getElementById(`quizCard_${qid}`);
  if (!card || card.getAttribute("data-answered") === "true") return;

  card.setAttribute("data-answered", "true");
  answeredCount++;

  const buttons = card.querySelectorAll(".option-btn");
  const isCorrect = (optIdx === quiz.correctIndex);
  if (isCorrect) correctCount++;

  buttons.forEach((b, idx) => {
    b.style.pointerEvents = "none";
    if (idx === quiz.correctIndex) {
      b.classList.add("selected-correct");
    } else if (idx === optIdx && !isCorrect) {
      b.classList.add("selected-wrong");
    }
  });

  const expl = document.getElementById(`expl_${qid}`);
  if (expl) expl.classList.add("show");

  if (answeredCount === WTAD_DATA.quizzes.length) {
    const banner = document.getElementById("quizScoreBanner");
    const summary = document.getElementById("quizScoreSummary");
    if (banner && summary) {
      banner.style.display = "block";
      const pct = ((correctCount / WTAD_DATA.quizzes.length) * 100).toFixed(0);
      summary.innerHTML = `您的總得分為：<strong>${correctCount} / ${WTAD_DATA.quizzes.length} (${pct}%)</strong>。<br>${correctCount >= 7 ? '🎉 太棒了！您已完全掌握風塔感測器無監督異常偵測的核心精髓！' : '👍 觀念已經很不錯，可再次複習上方模擬器深化理解！'}`;
    }
  }
}
