// Lab 5: Facial Recognition using PCA (Eigenfaces) & RBF SVM
import {
  LAB_BY_ID,
  escHtml,
  renderKpisHtml,
  renderLabChrome,
  renderQaHtml,
  renderTableHtml,
  renderTelemetryHtml,
} from "../utils/ui_kit.js";

let cachedPcaData = null;

async function loadPcaData() {
  if (!cachedPcaData) {
    const resp = await fetch("web/data/lab5_pca_data.json");
    cachedPcaData = await resp.json();
  }
  return cachedPcaData;
}

function drawGrayFace(canvas, pixels, w, h) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const idata = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = pixels[i];
    const p = i * 4;
    idata.data[p] = v;
    idata.data[p + 1] = v;
    idata.data[p + 2] = v;
    idata.data[p + 3] = 255;
  }
  ctx.putImageData(idata, 0, 0);
}

function drawVarianceChart(canvas, cumVar, kSelected, k90) {
  const w = 640,
    h = 300;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(10, 14, 22, 0.92)";
  ctx.fillRect(0, 0, w, h);

  const padL = 52,
    padR = 24,
    padT = 24,
    padB = 40;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const n = cumVar.length;

  // Grid lines
  ctx.strokeStyle = "rgba(255,255,255,0.10)";
  ctx.lineWidth = 1;
  ctx.font = "11px -apple-system, sans-serif";
  ctx.fillStyle = "rgba(255,255,255,0.65)";
  for (let tick = 0; tick <= 5; tick++) {
    const yVal = tick * 0.2;
    const y = padT + ph - yVal * ph;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(yVal * 100)}%`, 12, y + 4);
  }
  for (const xTick of [1, 30, 60, 85, 120, 150]) {
    const x = padL + ((xTick - 1) / (n - 1)) * pw;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ph);
    ctx.stroke();
    ctx.fillText(String(xTick), x - 8, h - 14);
  }

  // 90% dashed threshold
  const y90 = padT + ph - 0.9 * ph;
  ctx.save();
  ctx.setLineDash([6, 5]);
  ctx.strokeStyle = "#FF375F";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(padL, y90);
  ctx.lineTo(padL + pw, y90);
  ctx.stroke();

  const x90 = padL + ((k90 - 1) / (n - 1)) * pw;
  ctx.strokeStyle = "#30D158";
  ctx.beginPath();
  ctx.moveTo(x90, padT);
  ctx.lineTo(x90, padT + ph);
  ctx.stroke();
  ctx.restore();

  // Main curve
  ctx.strokeStyle = "#0A84FF";
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = padL + (i / (n - 1)) * pw;
    const y = padT + ph - cumVar[i] * ph;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // k90 dot
  ctx.fillStyle = "#30D158";
  ctx.beginPath();
  ctx.arc(x90, y90, 5.5, 0, Math.PI * 2);
  ctx.fill();

  // Selected k dot
  const xSel = padL + ((kSelected - 1) / (n - 1)) * pw;
  const ySel = padT + ph - cumVar[kSelected - 1] * ph;
  ctx.fillStyle = "#BF5AF2";
  ctx.beginPath();
  ctx.arc(xSel, ySel, 6.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#FFFFFF";
  ctx.font = "bold 11px -apple-system, sans-serif";
  ctx.fillText(`90% Threshold at k = ${k90}`, x90 + 8, y90 - 8);
  ctx.fillStyle = "#BF5AF2";
  ctx.fillText(`Active k=${kSelected} (${(cumVar[kSelected - 1] * 100).toFixed(1)}%)`, padL + 10, padT + 16);
}

function drawConfusionMatrix(canvas, cm, names) {
  const n = names.length;
  const cell = 52;
  const padL = 128,
    padT = 26,
    padB = 90,
    padR = 20;
  canvas.width = padL + n * cell + padR;
  canvas.height = padT + n * cell + padB;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(10, 14, 22, 0.92)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  let maxV = 1;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (cm[i][j] > maxV) maxV = cm[i][j];

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const val = cm[i][j];
      const ratio = val / maxV;
      ctx.fillStyle = `rgba(10, 132, 255, ${(0.08 + ratio * 0.85).toFixed(2)})`;
      ctx.fillRect(padL + j * cell, padT + i * cell, cell - 2, cell - 2);
      ctx.fillStyle = ratio > 0.45 ? "#FFFFFF" : "#D1D1D6";
      ctx.font = "bold 13px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(String(val), padL + j * cell + cell / 2, padT + i * cell + cell / 2 + 5);
    }
    const shortName = names[i].split(" ").slice(-1)[0];
    ctx.fillStyle = "#D1D1D6";
    ctx.font = "11px -apple-system, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(names[i], padL - 8, padT + i * cell + cell / 2 + 4);

    ctx.save();
    ctx.translate(padL + i * cell + cell / 2, padT + n * cell + 12);
    ctx.rotate(-Math.PI / 4);
    ctx.textAlign = "right";
    ctx.fillText(shortName, 0, 0);
    ctx.restore();
  }
}

export async function mountLab5(container, appCtx) {
  const accent = LAB_BY_ID.lab_05.accent;
  const objectiveHtml = `
    <p><strong>Objective:</strong> Apply randomized PCA on the Labeled Faces in the Wild (LFW) dataset (<code>1,288</code> portraits, <code>50×37 = 1,850</code> pixels, 7 classes) to extract Eigenfaces, determine exact components required for ≥ 90% variance (<code>k=85</code>), evaluate whitening on an RBF SVM, and audit misclassified portraits.</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_05", objectiveHtml, appCtx)}
    <div id="l5-loading" class="status-banner"><div class="spinner" style="width:18px;height:18px;"></div><span>Loading LFW Eigenfaces &amp; RBF SVM dataset bundle…</span></div>
    <div id="l5-body" style="display:none;">
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">PCA Dimensionality &amp; Whitening Control Deck</div>
        <div class="control-grid-2" style="align-items:center;">
          <div class="ctrl-field">
            <div class="ctrl-label"><span>PCA Components (k)</span><span class="ctrl-val" id="l5-vk">150</span></div>
            <select class="g-select" id="l5-k">
              <option value="30">k = 30 Components</option>
              <option value="60">k = 60 Components</option>
              <option value="85">k = 85 Components (90% Variance Threshold)</option>
              <option value="100">k = 100 Components</option>
              <option value="120">k = 120 Components</option>
              <option value="150" selected>k = 150 Components (Lab Default)</option>
            </select>
          </div>
          <label class="check-row"><input type="checkbox" id="l5-whiten" checked /> <span>Enable PCA Whitening (<code>whiten=True</code> — toggle to compare SVM accuracy!)</span></label>
        </div>
      </div>

      <div id="l5-telemetry"></div>
      <div id="l5-kpis"></div>

      <div class="seg-tabs" id="l5-tabs">
        <button class="seg-tab active" data-tab="eig">Eigenfaces &amp; Reconstruction</button>
        <button class="seg-tab" data-tab="svm">RBF SVM &amp; Confusion Matrix</button>
        <button class="seg-tab" data-tab="var">Cumulative Variance (Q1–Q3)</button>
        <button class="seg-tab" data-tab="fail">Programmatic Failure Audit (Q4)</button>
      </div>

      <div id="l5-pane-eig" class="glass-panel">
        <div class="canvas-grid-2" style="grid-template-columns:1.25fr 1fr;">
          <div>
            <div class="section-label">First 12 Principal Components (Eigenfaces 0–11)</div>
            <div class="face-grid-4" id="l5-first12"></div>
          </div>
          <div>
            <div class="section-label">First 3 (Global Structure) vs. Last 3 (High-Freq Noise)</div>
            <div class="face-grid-3" id="l5-firstlast"></div>
            <hr class="divider" />
            <div class="section-label">Live Face Reconstruction Explorer</div>
            <div class="ctrl-field">
              <div class="ctrl-label"><span>Reconstruction Components</span><span class="ctrl-val" id="l5-vrk">85</span></div>
              <select class="g-select" id="l5-rk">
                <option value="10">10 Eigenfaces (Blurry Global Shape)</option>
                <option value="30">30 Eigenfaces</option>
                <option value="60">60 Eigenfaces</option>
                <option value="85" selected>85 Eigenfaces (90% Variance)</option>
                <option value="120">120 Eigenfaces</option>
                <option value="150">150 Eigenfaces (94.6% Variance)</option>
              </select>
            </div>
            <div class="face-grid-4" id="l5-recon"></div>
          </div>
        </div>
      </div>

      <div id="l5-pane-svm" class="glass-panel" style="display:none;">
        <div class="canvas-grid-2" style="grid-template-columns:1.1fr 1fr;align-items:start;">
          <div>
            <div class="section-label">Per-Class Precision, Recall &amp; F1-Score</div>
            <div id="l5-rep-table"></div>
          </div>
          <div class="canvas-card">
            <div class="section-label">RBF SVM Confusion Matrix</div>
            <canvas id="l5-cm"></canvas>
          </div>
        </div>
      </div>

      <div id="l5-pane-var" class="glass-panel" style="display:none;">
        <div class="canvas-grid-2" style="grid-template-columns:1.3fr 1fr;align-items:start;">
          <div class="canvas-card">
            <div class="section-label">Cumulative Explained Variance vs. PCA Components</div>
            <canvas id="l5-var-chart"></canvas>
          </div>
          <div style="font-size:0.86rem;color:var(--text-secondary);line-height:1.56;">
            <p><strong>Q1 — Dimensionality vs. Variance:</strong> Exactly <strong style="color:#30D158;">85 components</strong> are required to retain ≥ 90% of facial variance (a 95.4% compression from 1,850 raw pixels).</p>
            <p><strong>Q2 — First 3 vs. Last 3 Eigenfaces:</strong> Eigenfaces 0–2 capture smooth global illumination gradients, facial oval, and eye/nose symmetry; Eigenfaces 147–149 encode tiny residual eigenvalues dominated by high-frequency spatial noise.</p>
            <p><strong>Q3 — Why Whitening Helps RBF SVM:</strong> Dividing each projection by <code>√λ_i</code> produces unit-variance isotropic features (<code>Cov = I</code>), preventing dominant lighting components from overwhelming subtle identity dimensions inside the Euclidean RBF kernel <code>exp(-γ||a - b||²)</code>.</p>
          </div>
        </div>
      </div>

      <div id="l5-pane-fail" class="glass-panel" style="display:none;">
        <div class="canvas-grid-2" style="grid-template-columns:1.35fr 1fr;align-items:start;">
          <div>
            <div class="section-label">Programmatically Extracted Misclassified Test Portraits</div>
            <div class="face-grid-4" id="l5-fails"></div>
          </div>
          <div style="font-size:0.86rem;color:var(--text-secondary);line-height:1.56;">
            <div class="section-label">Computer-Vision Failure Hypotheses</div>
            <p><strong>1. Illumination &amp; Shadows:</strong> Harsh directional lighting shifts pixel intensities along top illumination eigenmodes.</p>
            <p><strong>2. Out-of-Plane Pose:</strong> Yaw/pitch rotations misalign eyes and mouths relative to frontal Eigenface templates.</p>
            <p><strong>3. Occlusions &amp; Expressions:</strong> Eyeglasses, microphones, and wide smiles alter local pixel neighborhoods.</p>
            <p><strong>4. Class Imbalance:</strong> Dominant LFW classes (George W. Bush: 530 samples) create dense boundary regions.</p>
          </div>
        </div>
      </div>
    </div>

    ${renderQaHtml(
      "Follow-Up Questions (1 – 5) Complete Answers",
      [
        ["Why is dimensionality reduction important in computer vision?", "Raw images live in massive correlated spaces (1,850 dims even at 50×37). PCA mitigates the curse of dimensionality, removes pixel noise, speeds up training/inference, and prevents overfitting."],
        ["Difference between PC1 and PC2?", "PC1 points along the single axis of maximum global variance (ambient lighting/brightness); PC2 is strictly orthogonal (90°) to PC1 while capturing the maximum remaining variance."],
        ["What information is lost reducing 1,000 features to 100?", "Trailing components discard high-frequency spatial details—sharp edges, fine wrinkles, eyelashes, and sensor noise—causing smoother reconstructions."],
        ["How is PCA applied to face recognition?", "Subtract mean face <code>μ</code>, project faces into compact k-dimensional Eigenface weights <code>z = W^T(x - μ)</code>, and classify query vectors via RBF SVM or nearest neighbor."],
        ["Why center image features before PCA?", "PCA finds variance axes through the origin; without zero-centering (<code>x - μ</code>), PC1 gets pulled toward the sample mean brightness vector instead of genuine facial variations."],
      ],
      accent
    )}
  `;

  const el = (id) => container.querySelector(id);
  const data = await loadPcaData();
  el("#l5-loading").style.display = "none";
  el("#l5-body").style.display = "";

  const { h, w, n_samples, n_features, n_classes, n_train, n_test, target_names } = data.dataset;

  // Render static Eigenface galleries once
  const f12El = el("#l5-first12");
  f12El.innerHTML = data.eigenfaces_first12
    .map((_, i) => `<div class="canvas-card"><canvas id="l5-e-${i}"></canvas><div class="canvas-caption">Eigenface ${i}</div></div>`)
    .join("");
  data.eigenfaces_first12.forEach((px, i) => drawGrayFace(el(`#l5-e-${i}`), px, w, h));

  const flEl = el("#l5-firstlast");
  const flItems = [
    { idx: 0, tag: "Global", px: data.eigenfaces_first12[0] },
    { idx: 1, tag: "Global", px: data.eigenfaces_first12[1] },
    { idx: 2, tag: "Global", px: data.eigenfaces_first12[2] },
    ...data.eigenfaces_last3.map((o) => ({ idx: o.index, tag: "Noise", px: o.pixels })),
  ];
  flEl.innerHTML = flItems
    .map((o, i) => `<div class="canvas-card"><canvas id="l5-fl-${i}"></canvas><div class="canvas-caption">EF ${o.idx} (${o.tag})</div></div>`)
    .join("");
  flItems.forEach((o, i) => drawGrayFace(el(`#l5-fl-${i}`), o.px, w, h));

  function updateReconstructions() {
    const rk = el("#l5-rk").value;
    el("#l5-vrk").textContent = rk;
    const recEl = el("#l5-recon");
    recEl.innerHTML = data.reconstructions
      .map(
        (r, i) =>
          `<div class="canvas-card"><canvas id="l5-rec-${i}"></canvas><div class="canvas-caption">${escHtml(r.name.split(" ").slice(-1)[0])} (k=${rk})</div></div>`
      )
      .join("");
    data.reconstructions.forEach((r, i) => drawGrayFace(el(`#l5-rec-${i}`), r.by_k[rk], w, h));
  }

  function updateRun() {
    const k = Number(el("#l5-k").value);
    const whiten = el("#l5-whiten").checked;
    el("#l5-vk").textContent = k;
    const run = data.runs[`${k}_${whiten ? 1 : 0}`];

    el("#l5-telemetry").innerHTML = renderTelemetryHtml(
      [
        ["LFW Dataset", `${n_samples.toLocaleString()} faces (${n_train} train / ${n_test} test)`],
        ["Image Grid", `${h} × ${w} (${n_features} features)`],
        ["PCA Fit", `${run.pca_ms} ms`],
        ["SVM Fit", `${run.svm_ms} ms`],
      ],
      accent
    );

    el("#l5-kpis").innerHTML = renderKpisHtml(
      [
        ["RBF SVM Accuracy", `${(run.accuracy * 100).toFixed(2)}%`, whiten ? "whiten=True (Isotropic)" : "whiten=False (Unscaled)"],
        ["Variance Retained", `${(run.var_retained * 100).toFixed(2)}%`, `k90 Threshold = ${data.k_90}`],
        ["Compression Ratio", `${((1 - k / n_features) * 100).toFixed(1)}%`, `${n_features} → ${k} dims`],
        ["Misclassified Faces", `${run.misclassified_count} / ${n_test}`, `${n_classes} Subjects`],
      ],
      accent
    );

    const repRows = Object.entries(run.report).map(([lbl, v]) => [
      escHtml(lbl),
      v.precision.toFixed(3),
      v.recall.toFixed(3),
      v.f1.toFixed(3),
      v.support,
    ]);
    el("#l5-rep-table").innerHTML = renderTableHtml(["Class / Summary", "Precision", "Recall", "F1-Score", "Support"], repRows);
    drawConfusionMatrix(el("#l5-cm"), run.confusion_matrix, target_names);
    drawVarianceChart(el("#l5-var-chart"), data.cum_var, k, data.k_90);

    const failsEl = el("#l5-fails");
    failsEl.innerHTML = run.failures
      .map(
        (f, i) =>
          `<div class="canvas-card"><canvas id="l5-fail-${i}"></canvas><div class="canvas-caption" style="color:#FF453A;">True: ${escHtml(f.true_name)}<br>Pred: ${escHtml(f.pred_name)}</div></div>`
      )
      .join("");
    run.failures.forEach((f, i) => drawGrayFace(el(`#l5-fail-${i}`), f.pixels, w, h));
  }

  container.querySelectorAll("#l5-tabs .seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#l5-tabs .seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ["eig", "svm", "var", "fail"].forEach((t) => {
        el(`#l5-pane-${t}`).style.display = btn.dataset.tab === t ? "" : "none";
      });
    });
  });

  el("#l5-k").addEventListener("change", updateRun);
  el("#l5-whiten").addEventListener("change", updateRun);
  el("#l5-rk").addEventListener("change", updateReconstructions);

  updateReconstructions();
  updateRun();
}
