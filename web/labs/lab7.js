// Lab 7: Image Segmentation Techniques (Classical + Browser DeepLabV3 ONNX)
import {
  LAB_BY_ID,
  bindFileUploader,
  drawImageDataToCanvas,
  escHtml,
  grayToImageData,
  imageToImageData,
  loadImage,
  renderLabChrome,
  renderQaHtml,
  renderTableHtml,
  renderTelemetryHtml,
} from "../utils/ui_kit.js";
import {
  adaptiveThreshold,
  clamp,
  computeSegMetrics,
  edgeBasedSegment,
  gaussianBlurGray,
  otsuThreshold,
  regionGrowing,
  toGrayscale,
  watershedSegment,
} from "../utils/cv_core.js";

let deeplabSessionPromise = null;

async function getDeepLabSession() {
  if (!deeplabSessionPromise) {
    if (typeof window.ort === "undefined") {
      throw new Error("ONNX Runtime Web failed to load.");
    }
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    deeplabSessionPromise = window.ort.InferenceSession.create("web/models/deeplabv3_mobilenet_v3_large.onnx", {
      executionProviders: ["wasm"],
    }).catch((err) => {
      deeplabSessionPromise = null;
      throw err;
    });
  }
  return deeplabSessionPromise;
}

const VOC_CATEGORIES = [
  "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
  "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
  "pottedplant", "sheep", "sofa", "train", "tvmonitor",
];

const VOC_PALETTE = (() => {
  const pal = [];
  for (let j = 0; j < 21; j++) {
    let lab = j,
      r = 0,
      g = 0,
      b = 0,
      i = 0;
    while (lab) {
      r |= ((lab >> 0) & 1) << (7 - i);
      g |= ((lab >> 1) & 1) << (7 - i);
      b |= ((lab >> 2) & 1) << (7 - i);
      i++;
      lab >>= 3;
    }
    pal.push([r, g, b]);
  }
  return pal;
})();

export async function mountLab7(container, appCtx) {
  const accent = LAB_BY_ID.lab_07.accent;
  const objectiveHtml = `
    <p><strong>Objective:</strong> Apply and benchmark four segmentation paradigms directly in the browser: <b>Thresholding</b> (Global Otsu &amp; Adaptive), <b>Region-Based</b> (click-to-seed Region Growing &amp; Watershed), <b>Edge-Based</b> (Canny closed contours), and <b>Deep Semantic Segmentation</b> (DeepLabV3-MobileNetV3 ONNX).</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_07", objectiveHtml, appCtx)}

    <div class="seg-tabs" id="l7-tabs">
      <button class="seg-tab active" data-tab="classic">Methods 1–3: Classical Segmentation &amp; IoU</button>
      <button class="seg-tab" data-tab="semantic">Method 4: DeepLabV3 Semantic ONNX</button>
    </div>

    <div id="l7-pane-classic">
      <details class="glass-drawer">
        <summary>Upload Custom Segmentation Image (Optional — Touching Coins + Ground Truth Pre-Loaded)</summary>
        <div class="drawer-body">
          <div class="file-drop"><span>Upload custom grayscale/color image</span><input type="file" id="l7-up-c" accept="image/*" /></div>
        </div>
      </details>
      <div id="l7-tele-c"></div>

      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">Classical Segmentation Control Deck (Tip: Click on the Region Growing canvas to relocate seed!)</div>
        <div class="control-grid-4">
          <div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Adaptive Block</span><span class="ctrl-val" id="l7-vblk">105</span></div><input type="range" id="l7-blk" min="15" max="155" step="10" value="105" /></div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Adaptive C</span><span class="ctrl-val" id="l7-vc">-12</span></div><input type="range" id="l7-c" min="-30" max="20" step="2" value="-12" /></div>
          </div>
          <div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Region Seed X</span><span class="ctrl-val" id="l7-vsx">105</span></div><input type="range" id="l7-sx" min="0" max="519" value="105" /></div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Region Seed Y</span><span class="ctrl-val" id="l7-vsy">110</span></div><input type="range" id="l7-sy" min="0" max="439" value="110" /></div>
          </div>
          <div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Similarity τ</span><span class="ctrl-val" id="l7-vtau">35</span></div><input type="range" id="l7-tau" min="5" max="80" step="5" value="35" /></div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Watershed Ratio</span><span class="ctrl-val" id="l7-vws">0.42</span></div><input type="range" id="l7-ws" min="0.15" max="0.80" step="0.05" value="0.42" /></div>
          </div>
          <div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Canny Low</span><span class="ctrl-val" id="l7-vclo">60</span></div><input type="range" id="l7-clo" min="10" max="200" step="10" value="60" /></div>
            <div class="ctrl-field"><div class="ctrl-label"><span>Canny High</span><span class="ctrl-val" id="l7-vchi">150</span></div><input type="range" id="l7-chi" min="50" max="300" step="10" value="150" /></div>
          </div>
        </div>
      </div>

      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">1. Thresholding Segmentation (Global Otsu vs. Adaptive)</div>
        <div class="canvas-grid-4">
          <div class="canvas-card"><canvas id="l7-gray"></canvas><div class="canvas-caption">Grayscale Input</div></div>
          <div class="canvas-card"><canvas id="l7-otsu"></canvas><div class="canvas-caption" id="l7-cap-otsu">Global Otsu</div></div>
          <div class="canvas-card"><canvas id="l7-amean"></canvas><div class="canvas-caption">Adaptive Mean</div></div>
          <div class="canvas-card"><canvas id="l7-agauss"></canvas><div class="canvas-caption">Adaptive Gaussian</div></div>
        </div>
      </div>

      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">2. Region-Based Segmentation (Region Growing &amp; Watershed)</div>
        <div class="canvas-grid-4">
          <div class="canvas-card"><canvas id="l7-rgov" style="cursor:crosshair;"></canvas><div class="canvas-caption" id="l7-cap-rg">Region Growing Overlay</div></div>
          <div class="canvas-card"><canvas id="l7-rgm"></canvas><div class="canvas-caption">Region Growing Mask</div></div>
          <div class="canvas-card"><canvas id="l7-dist"></canvas><div class="canvas-caption">Distance Transform</div></div>
          <div class="canvas-card"><canvas id="l7-ws-vis"></canvas><div class="canvas-caption" id="l7-cap-ws">Watershed Regions</div></div>
        </div>
      </div>

      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">3. Edge-Based Segmentation vs. Ground-Truth Mask</div>
        <div class="canvas-grid-4">
          <div class="canvas-card"><canvas id="l7-canny"></canvas><div class="canvas-caption">Canny Edges</div></div>
          <div class="canvas-card"><canvas id="l7-efill"></canvas><div class="canvas-caption" id="l7-cap-edge">Filled Contours</div></div>
          <div class="canvas-card"><canvas id="l7-eov"></canvas><div class="canvas-caption">Edge Contour Overlay</div></div>
          <div class="canvas-card"><canvas id="l7-gt"></canvas><div class="canvas-caption">Reference / Ground Truth</div></div>
        </div>
      </div>

      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">Quantitative Benchmark (IoU / Jaccard Index, Dice &amp; Execution Time)</div>
        <div id="l7-iou-table"></div>
      </div>
    </div>

    <div id="l7-pane-semantic" style="display:none;">
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">DeepLabV3-MobileNetV3-Large Semantic ONNX Studio</div>
        <div class="control-grid-2" style="align-items:center;">
          <div class="file-drop"><span>Upload a natural scene (optional)</span><input type="file" id="l7-up-s" accept="image/*" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Overlay Opacity (α)</span><span class="ctrl-val" id="l7-valpha">0.55</span></div><input type="range" id="l7-alpha" min="0.10" max="0.90" step="0.05" value="0.55" /></div>
        </div>
      </div>
      <div id="l7-sem-status" class="status-banner"><div class="spinner" style="width:18px;height:18px;"></div><span>Loading DeepLabV3-MobileNetV3 ONNX model (11.3 MB)…</span></div>
      <div id="l7-tele-s"></div>
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="canvas-grid-3">
          <div class="canvas-card"><canvas id="l7-s-orig"></canvas><div class="canvas-caption">Original Natural Scene</div></div>
          <div class="canvas-card"><canvas id="l7-s-mask"></canvas><div class="canvas-caption">Semantic Class Mask</div></div>
          <div class="canvas-card"><canvas id="l7-s-ov"></canvas><div class="canvas-caption" id="l7-cap-sov">Blended Semantic Overlay</div></div>
        </div>
      </div>
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">Detected PASCAL VOC Semantic Class Legend</div>
        <div id="l7-sem-table"></div>
      </div>
    </div>

    <div class="glass-panel">
      <div class="section-label">Required Post-Lab Technique Comparison Matrix</div>
      ${renderTableHtml(
        ["Technique", "Core Mechanism", "Key Advantage", "Key Limitation", "Ideal Use Case"],
        [
          ["Thresholding (Otsu / Adaptive)", "Classifies pixels by intensity vs. global or local T.", "Extremely fast O(N), zero training data.", "Ignores spatial continuity; fails on overlapping brightness.", "Document OCR, backlit silhouettes."],
          ["Region-Based (Growing / Watershed)", "Groups connected homogeneous pixels or splits distance basins.", "Closed regions; Watershed splits touching objects.", "Sensitive to seeds; prone to over-segmentation.", "Cell/nuclei counting, touching coins."],
          ["Edge-Based (Canny + Contours)", "Detects abrupt gradients and fills enclosed contours.", "Sharp borders across smooth lighting gradients.", "Unclosed edge gaps leak during filling.", "Mechanical part gauging, lane edges."],
          ["Semantic (DeepLabV3 / U-Net)", "Deep CNN encoder-decoder labeling every pixel.", "High-level context across clutter &amp; shadows.", "Heavier compute; merges same-class touching instances.", "Autonomous driving, robotics parsing."],
        ]
      )}
    </div>

    ${renderQaHtml(
      "Required Post-Lab Question Summary",
      [
        [
          "Explain the differences between thresholding, region-based, edge-based, and semantic segmentation techniques.",
          "<b>Thresholding</b> segments purely by pixel intensity; <b>Region-Based</b> enforces spatial connectivity and homogeneity (with Watershed separating touching instances via distance peaks); <b>Edge-Based</b> extracts and closes boundary gradients; and <b>Deep Semantic Segmentation</b> classifies every pixel into high-level real-world object categories.",
        ],
      ],
      accent
    )}
  `;

  const el = (id) => container.querySelector(id);
  let semLoaded = false;

  container.querySelectorAll("#l7-tabs .seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#l7-tabs .seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const isSem = btn.dataset.tab === "semantic";
      el("#l7-pane-classic").style.display = isSem ? "none" : "";
      el("#l7-pane-semantic").style.display = isSem ? "" : "none";
      if (isSem && !semLoaded) {
        semLoaded = true;
        runSemantic();
      }
    });
  });

  // ---------------- CLASSICAL SEGMENTATION ----------------
  let cImgData = null,
    cGray = null,
    gtGray = null,
    cLabel = "Bundled Sample (lab7_coins_touching.png)";

  function runClassical() {
    if (!cImgData) return;
    const { width: w, height: h, data } = cImgData;
    const blk = Number(el("#l7-blk").value);
    const cVal = Number(el("#l7-c").value);
    const sx = clamp(Number(el("#l7-sx").value), 0, w - 1);
    const sy = clamp(Number(el("#l7-sy").value), 0, h - 1);
    const tau = Number(el("#l7-tau").value);
    const wsRatio = Number(el("#l7-ws").value);
    const cLo = Number(el("#l7-clo").value);
    const cHi = Math.max(cLo + 20, Number(el("#l7-chi").value));

    el("#l7-vblk").textContent = blk;
    el("#l7-vc").textContent = cVal;
    el("#l7-vsx").textContent = sx;
    el("#l7-vsy").textContent = sy;
    el("#l7-vtau").textContent = tau;
    el("#l7-vws").textContent = wsRatio.toFixed(2);
    el("#l7-vclo").textContent = cLo;
    el("#l7-vchi").textContent = cHi;

    const blur = gaussianBlurGray(cGray, w, h, 5);

    const t0 = performance.now();
    const otsu = otsuThreshold(blur);
    const otsuMs = performance.now() - t0;

    const t1 = performance.now();
    const aMean = adaptiveThreshold(blur, w, h, blk, cVal, false);
    const aGauss = adaptiveThreshold(blur, w, h, blk, cVal, true);
    const adaptMs = performance.now() - t1;

    const t2 = performance.now();
    const rgMask = regionGrowing(blur, w, h, sx, sy, tau);
    const rgMs = performance.now() - t2;

    const t3 = performance.now();
    const ws = watershedSegment(otsu.mask, w, h, wsRatio);
    const wsMs = performance.now() - t3;

    const t4 = performance.now();
    const edgeSeg = edgeBasedSegment(blur, w, h, cLo, cHi);
    const edgeMs = performance.now() - t4;

    drawImageDataToCanvas(el("#l7-gray"), grayToImageData(cGray, w, h));
    drawImageDataToCanvas(el("#l7-otsu"), grayToImageData(otsu.mask, w, h));
    el("#l7-cap-otsu").textContent = `Global Otsu (T = ${otsu.thresh})`;
    drawImageDataToCanvas(el("#l7-amean"), grayToImageData(aMean, w, h));
    drawImageDataToCanvas(el("#l7-agauss"), grayToImageData(aGauss, w, h));

    // Region Growing overlay + red seed crosshair
    const rgOv = new ImageData(new Uint8ClampedArray(data), w, h);
    for (let i = 0; i < w * h; i++) {
      if (rgMask[i] > 0) {
        const p = i * 4;
        rgOv.data[p] = Math.round(rgOv.data[p] * 0.5 + 48 * 0.5);
        rgOv.data[p + 1] = Math.round(rgOv.data[p + 1] * 0.5 + 209 * 0.5);
        rgOv.data[p + 2] = Math.round(rgOv.data[p + 2] * 0.5 + 88 * 0.5);
      }
    }
    const cRgOv = el("#l7-rgov");
    drawImageDataToCanvas(cRgOv, rgOv);
    const ctxRg = cRgOv.getContext("2d");
    ctxRg.strokeStyle = "#FF375F";
    ctxRg.lineWidth = 2.5;
    ctxRg.beginPath();
    ctxRg.moveTo(sx - 9, sy);
    ctxRg.lineTo(sx + 9, sy);
    ctxRg.moveTo(sx, sy - 9);
    ctxRg.lineTo(sx, sy + 9);
    ctxRg.stroke();
    el("#l7-cap-rg").textContent = `Region Growing (Seed=(${sx},${sy}), τ=${tau})`;

    drawImageDataToCanvas(el("#l7-rgm"), grayToImageData(rgMask, w, h));
    drawImageDataToCanvas(el("#l7-dist"), grayToImageData(ws.distU8, w, h));

    // Watershed colorized instances + red boundaries
    const wsOv = new ImageData(new Uint8ClampedArray(data), w, h);
    const wsColors = [
      [10, 132, 255], [48, 209, 88], [255, 159, 10], [191, 90, 242],
      [100, 210, 255], [255, 214, 10], [94, 92, 230], [255, 100, 130], [50, 173, 230],
    ];
    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      if (ws.boundary[i] > 0) {
        wsOv.data[p] = 255;
        wsOv.data[p + 1] = 45;
        wsOv.data[p + 2] = 85;
      } else if (ws.labels[i] >= 2) {
        const col = wsColors[(ws.labels[i] - 2) % wsColors.length];
        wsOv.data[p] = Math.round(wsOv.data[p] * 0.45 + col[0] * 0.55);
        wsOv.data[p + 1] = Math.round(wsOv.data[p + 1] * 0.45 + col[1] * 0.55);
        wsOv.data[p + 2] = Math.round(wsOv.data[p + 2] * 0.45 + col[2] * 0.55);
      }
    }
    drawImageDataToCanvas(el("#l7-ws-vis"), wsOv);
    el("#l7-cap-ws").textContent = `Watershed (${ws.objectCount} separated regions)`;

    // Edge-based
    drawImageDataToCanvas(el("#l7-canny"), grayToImageData(edgeSeg.cannyEdges, w, h));
    drawImageDataToCanvas(el("#l7-efill"), grayToImageData(edgeSeg.filledMask, w, h));
    el("#l7-cap-edge").textContent = `Filled Contours (${edgeSeg.contourCount} objects)`;

    const eOv = new ImageData(new Uint8ClampedArray(data), w, h);
    for (let i = 0; i < w * h; i++) {
      if (edgeSeg.cannyEdges[i] > 0) {
        const p = i * 4;
        eOv.data[p] = 100;
        eOv.data[p + 1] = 210;
        eOv.data[p + 2] = 255;
      }
    }
    drawImageDataToCanvas(el("#l7-eov"), eOv);

    const refGt = gtGray || otsu.mask;
    drawImageDataToCanvas(el("#l7-gt"), grayToImageData(refGt, w, h));

    const methods = [
      ["Global Otsu Thresholding", otsu.mask, otsuMs],
      ["Adaptive Mean Thresholding", aMean, adaptMs * 0.5],
      ["Adaptive Gaussian Thresholding", aGauss, adaptMs * 0.5],
      ["Region Growing (Single Seed)", rgMask, rgMs],
      ["Watershed (Touching Objects)", ws.fgMask, wsMs],
      ["Edge-Based (Canny + Filled)", edgeSeg.filledMask, edgeMs],
    ];
    const rows = methods.map(([name, mask, ms]) => {
      const m = computeSegMetrics(mask, refGt);
      return [name, m.iou.toFixed(4), m.dice.toFixed(4), m.acc.toFixed(4), `${m.fgPct.toFixed(2)}%`, ms.toFixed(1)];
    });

    el("#l7-tele-c").innerHTML = renderTelemetryHtml(
      [
        ["Active Input", cLabel],
        ["Resolution", `${w} × ${h}`],
        ["Ground Truth", gtGray ? "Exact GT Loaded" : "Otsu Reference"],
      ],
      accent
    );
    el("#l7-iou-table").innerHTML = renderTableHtml(
      ["Method", "IoU (Jaccard)", "Dice (F1)", "Pixel Accuracy", "Foreground (%)", "Time (ms)"],
      rows
    );
  }

  // Click-to-seed on Region Growing canvas
  el("#l7-rgov").addEventListener("click", (ev) => {
    if (!cImgData) return;
    const rect = ev.target.getBoundingClientRect();
    el("#l7-sx").value = clamp(Math.round(((ev.clientX - rect.left) / rect.width) * cImgData.width), 0, cImgData.width - 1);
    el("#l7-sy").value = clamp(Math.round(((ev.clientY - rect.top) / rect.height) * cImgData.height), 0, cImgData.height - 1);
    runClassical();
  });

  ["#l7-blk", "#l7-c", "#l7-sx", "#l7-sy", "#l7-tau", "#l7-ws", "#l7-clo", "#l7-chi"].forEach((s) =>
    el(s).addEventListener("input", runClassical)
  );
  bindFileUploader(el("#l7-up-c"), (img, lbl) => {
    cImgData = imageToImageData(img, 540);
    cGray = toGrayscale(cImgData);
    gtGray = null;
    cLabel = lbl;
    el("#l7-sx").max = cImgData.width - 1;
    el("#l7-sy").max = cImgData.height - 1;
    runClassical();
  });

  // ---------------- SEMANTIC SEGMENTATION (DeepLabV3 ONNX) ----------------
  let semImg = null,
    semLabel = "Bundled Scene (lab7_semantic_scene.png)",
    lastPredSmall = null,
    lastInferMs = 0;

  function renderSemanticOverlay() {
    if (!semImg || !lastPredSmall) return;
    const alpha = Number(el("#l7-alpha").value);
    el("#l7-valpha").textContent = alpha.toFixed(2);
    const idata = imageToImageData(semImg, 680);
    const { width: w, height: h, data } = idata;
    drawImageDataToCanvas(el("#l7-s-orig"), idata);

    const S = 320;
    const maskImg = new ImageData(w, h);
    const ovImg = new ImageData(w, h);
    const counts = new Uint32Array(21);

    for (let y = 0; y < h; y++) {
      const sy = Math.min(S - 1, Math.floor((y * S) / h));
      for (let x = 0; x < w; x++) {
        const sx = Math.min(S - 1, Math.floor((x * S) / w));
        const cls = lastPredSmall[sy * S + sx];
        counts[cls]++;
        const [cr, cg, cb] = VOC_PALETTE[cls] || [0, 0, 0];
        const p = (y * w + x) * 4;
        maskImg.data[p] = cr;
        maskImg.data[p + 1] = cg;
        maskImg.data[p + 2] = cb;
        maskImg.data[p + 3] = 255;

        ovImg.data[p] = Math.round((1 - alpha) * data[p] + alpha * cr);
        ovImg.data[p + 1] = Math.round((1 - alpha) * data[p + 1] + alpha * cg);
        ovImg.data[p + 2] = Math.round((1 - alpha) * data[p + 2] + alpha * cb);
        ovImg.data[p + 3] = 255;
      }
    }
    drawImageDataToCanvas(el("#l7-s-mask"), maskImg);
    drawImageDataToCanvas(el("#l7-s-ov"), ovImg);
    el("#l7-cap-sov").textContent = `Blended Semantic Overlay (α=${alpha.toFixed(2)})`;

    const detected = [];
    for (let c = 0; c < 21; c++) {
      if (counts[c] > 0) detected.push({ c, cnt: counts[c] });
    }
    detected.sort((a, b) => b.cnt - a.cnt);

    el("#l7-tele-s").innerHTML = renderTelemetryHtml(
      [
        ["Active Input", semLabel],
        ["Model", "DeepLabV3-MobileNetV3 ONNX (WASM)"],
        ["Inference Time", `${lastInferMs.toFixed(0)} ms`],
        ["Classes Detected", `${detected.length}`],
      ],
      accent
    );

    const total = w * h;
    el("#l7-sem-table").innerHTML = renderTableHtml(
      ["ID", "Class Label", "Swatch", "Pixels", "Coverage (%)"],
      detected.map(({ c, cnt }) => {
        const [r, g, b] = VOC_PALETTE[c];
        return [
          c,
          escHtml(VOC_CATEGORIES[c]),
          `<span style="display:inline-block;width:18px;height:18px;border-radius:5px;background:rgb(${r},${g},${b});border:1px solid rgba(255,255,255,0.25);vertical-align:middle;margin-right:6px;"></span>rgb(${r},${g},${b})`,
          cnt.toLocaleString(),
          `${((100 * cnt) / total).toFixed(2)}%`,
        ];
      })
    );
  }

  async function runSemantic() {
    el("#l7-sem-status").style.display = "flex";
    try {
      if (!semImg) semImg = await loadImage("assets/samples/lab7_semantic_scene.png");
      const sess = await getDeepLabSession();
      const S = 320;
      const tmp = document.createElement("canvas");
      tmp.width = S;
      tmp.height = S;
      const ctx = tmp.getContext("2d");
      ctx.drawImage(semImg, 0, 0, S, S);
      const rgba = ctx.getImageData(0, 0, S, S).data;

      const mean = [0.485, 0.456, 0.406];
      const std = [0.229, 0.224, 0.225];
      const plane = S * S;
      const input = new Float32Array(3 * plane);
      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        input[i] = (rgba[p] / 255.0 - mean[0]) / std[0];
        input[plane + i] = (rgba[p + 1] / 255.0 - mean[1]) / std[1];
        input[2 * plane + i] = (rgba[p + 2] / 255.0 - mean[2]) / std[2];
      }
      const tensor = new window.ort.Tensor("float32", input, [1, 3, S, S]);
      const t0 = performance.now();
      const out = await sess.run({ [sess.inputNames[0]]: tensor });
      lastInferMs = performance.now() - t0;

      const logits = out[sess.outputNames[0]].data; // [1, 21, 320, 320]
      const pred = new Uint8Array(plane);
      for (let i = 0; i < plane; i++) {
        let bestC = 0,
          bestV = -Infinity;
        for (let c = 0; c < 21; c++) {
          const v = logits[c * plane + i];
          if (v > bestV) {
            bestV = v;
            bestC = c;
          }
        }
        pred[i] = bestC;
      }
      lastPredSmall = pred;
      el("#l7-sem-status").style.display = "none";
      renderSemanticOverlay();
    } catch (err) {
      el("#l7-sem-status").innerHTML = `<span>⚠️ ${escHtml(err.message)}</span>`;
    }
  }

  el("#l7-alpha").addEventListener("input", renderSemanticOverlay);
  bindFileUploader(el("#l7-up-s"), (img, lbl) => {
    semImg = img;
    semLabel = lbl;
    runSemantic();
  });

  const [coinsImg, gtImg] = await Promise.all([
    loadImage("assets/samples/lab7_coins_touching.png"),
    loadImage("assets/samples/lab7_coins_gt.png"),
  ]);
  cImgData = imageToImageData(coinsImg, 540);
  cGray = toGrayscale(cImgData);
  gtGray = toGrayscale(imageToImageData(gtImg, 540));
  el("#l7-sx").max = cImgData.width - 1;
  el("#l7-sy").max = cImgData.height - 1;
  runClassical();
}
