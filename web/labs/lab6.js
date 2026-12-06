// Lab 6: Real-Time Object Detection with Browser-Native YOLOv11n ONNX Runtime Web
import {
  LAB_BY_ID,
  bindFileUploader,
  escHtml,
  loadImage,
  renderKpisHtml,
  renderLabChrome,
  renderQaHtml,
  renderTableHtml,
  renderTelemetryHtml,
} from "../utils/ui_kit.js";

let yoloSessionPromise = null;
let cachedManifest = null;

async function getManifest() {
  if (!cachedManifest) {
    const r = await fetch("web/data/lab6_dataset_manifest.json");
    cachedManifest = await r.json();
  }
  return cachedManifest;
}

async function getYoloSession() {
  if (!yoloSessionPromise) {
    if (typeof window.ort === "undefined") {
      throw new Error("ONNX Runtime Web CDN failed to load. Check internet connection.");
    }
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    yoloSessionPromise = window.ort.InferenceSession.create("web/models/yolo11n.onnx", {
      executionProviders: ["wasm"],
    }).catch((err) => {
      yoloSessionPromise = null;
      throw err;
    });
  }
  return yoloSessionPromise;
}

function iouBox(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

async function runYoloOnSource(sourceEl, srcW, srcH, confThresh, iouThresh, cocoNames) {
  const session = await getYoloSession();
  const S = 640;

  // Letterbox resize preserving aspect ratio
  const scale = Math.min(S / srcW, S / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  const padX = Math.floor((S - newW) / 2);
  const padY = Math.floor((S - newH) / 2);

  const tmp = document.createElement("canvas");
  tmp.width = S;
  tmp.height = S;
  const ctx = tmp.getContext("2d");
  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, S, S);
  ctx.drawImage(sourceEl, 0, 0, srcW, srcH, padX, padY, newW, newH);
  const rgba = ctx.getImageData(0, 0, S, S).data;

  // Convert RGBA -> Float32 NCHW [1, 3, 640, 640] normalized [0..1]
  const plane = S * S;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    input[i] = rgba[p] / 255.0;
    input[plane + i] = rgba[p + 1] / 255.0;
    input[2 * plane + i] = rgba[p + 2] / 255.0;
  }

  const tensor = new window.ort.Tensor("float32", input, [1, 3, S, S]);
  const t0 = performance.now();
  const outMap = await session.run({ [session.inputNames[0]]: tensor });
  const inferMs = performance.now() - t0;

  const out = outMap[session.outputNames[0]];
  const data = out.data; // [1, 84, 8400]
  const numClasses = out.dims[1] - 4;
  const numAnchors = out.dims[2];

  const cands = [];
  for (let a = 0; a < numAnchors; a++) {
    let bestScore = 0;
    let bestCls = 0;
    for (let c = 0; c < numClasses; c++) {
      const sc = data[(4 + c) * numAnchors + a];
      if (sc > bestScore) {
        bestScore = sc;
        bestCls = c;
      }
    }
    if (bestScore < confThresh) continue;
    const cx = data[0 * numAnchors + a];
    const cy = data[1 * numAnchors + a];
    const bw = data[2 * numAnchors + a];
    const bh = data[3 * numAnchors + a];
    const x1 = Math.max(0, (cx - bw / 2 - padX) / scale);
    const y1 = Math.max(0, (cy - bh / 2 - padY) / scale);
    const x2 = Math.min(srcW, (cx + bw / 2 - padX) / scale);
    const y2 = Math.min(srcH, (cy + bh / 2 - padY) / scale);
    if (x2 > x1 && y2 > y1) {
      cands.push({
        clsId: bestCls,
        clsName: cocoNames[bestCls] || `class_${bestCls}`,
        conf: bestScore,
        x1,
        y1,
        x2,
        y2,
      });
    }
  }

  cands.sort((a, b) => b.conf - a.conf);
  const kept = [];
  for (const box of cands) {
    let suppress = false;
    for (const k of kept) {
      if (k.clsId === box.clsId && iouBox(k, box) > iouThresh) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.push(box);
  }
  return { detections: kept, inferMs };
}

function drawDetections(canvas, sourceEl, srcW, srcH, detections) {
  canvas.width = srcW;
  canvas.height = srcH;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(sourceEl, 0, 0, srcW, srcH);
  const colors = ["#FF375F", "#0A84FF", "#30D158", "#FF9F0A", "#BF5AF2", "#64D2FF"];
  ctx.font = "bold 14px -apple-system, sans-serif";
  detections.forEach((d) => {
    const col = colors[d.clsId % colors.length];
    ctx.strokeStyle = col;
    ctx.lineWidth = 3;
    ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
    const tag = `${d.clsName} ${(d.conf * 100).toFixed(0)}%`;
    const tw = ctx.measureText(tag).width + 12;
    const ty = Math.max(22, d.y1);
    ctx.fillStyle = col;
    ctx.fillRect(d.x1, ty - 22, tw, 22);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(tag, d.x1 + 6, ty - 6);
  });
}

export async function mountLab6(container, appCtx) {
  const accent = LAB_BY_ID.lab_06.accent;
  const objectiveHtml = `
    <p><strong>Learning Outcomes:</strong> Run browser-native <b>YOLOv11n ONNX</b> object detection across images and live webcam frames, tune Confidence &amp; IoU NMS thresholds, inspect custom YOLO-format annotations and <code>data.yaml</code>, and review Precision / Recall / mAP@50 validation metrics.</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_06", objectiveHtml, appCtx)}

    <div class="seg-tabs" id="l6-tabs">
      <button class="seg-tab active" data-tab="p1">Part 1: Pre-trained YOLOv11n ONNX Studio</button>
      <button class="seg-tab" data-tab="p2">Part 2: Custom Dataset &amp; GT Inspector</button>
      <button class="seg-tab" data-tab="p3">Part 3 &amp; 4: Training &amp; Validation Metrics</button>
    </div>

    <div id="l6-pane-p1">
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">YOLOv11n ONNX Runtime Controls</div>
        <div class="control-grid-3" style="align-items:center;">
          <div class="ctrl-field"><div class="ctrl-label"><span>Confidence Threshold</span><span class="ctrl-val" id="l6-vconf">0.25</span></div><input type="range" id="l6-conf" min="0.05" max="0.90" step="0.05" value="0.25" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>IoU NMS Threshold</span><span class="ctrl-val" id="l6-viou">0.45</span></div><input type="range" id="l6-iou" min="0.10" max="0.90" step="0.05" value="0.45" /></div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button class="g-btn active" id="l6-run-btn">▶ Run Detection</button>
            <button class="g-btn" id="l6-cam-btn">📷 Start Webcam</button>
          </div>
        </div>
        <div class="file-drop" style="margin-top:8px;">
          <span style="font-size:0.83rem;">Upload a custom image (optional — bundled multi-object scene pre-loaded)</span>
          <input type="file" id="l6-upload" accept="image/*" />
        </div>
      </div>

      <div id="l6-status" class="status-banner"><div class="spinner" style="width:18px;height:18px;"></div><span>Loading YOLOv11n ONNX model (10.7 MB) into browser WASM…</span></div>
      <div id="l6-telemetry"></div>

      <div class="glass-panel" style="margin-bottom:14px;">
        <video id="l6-video" playsinline muted style="display:none;"></video>
        <div class="canvas-grid-2">
          <div class="canvas-card"><canvas id="l6-orig"></canvas><div class="canvas-caption">Input Scene</div></div>
          <div class="canvas-card"><canvas id="l6-det"></canvas><div class="canvas-caption" id="l6-cap-det">YOLOv11n Detections</div></div>
        </div>
      </div>

      <div class="glass-panel">
        <div class="section-label">Detected Bounding Boxes &amp; Confidence Scores</div>
        <div id="l6-det-table"></div>
      </div>
    </div>

    <div id="l6-pane-p2" style="display:none;">
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="control-grid-2">
          <div>
            <div class="section-label">Dataset Directory Structure</div>
            <pre class="code-box" id="l6-tree"></pre>
          </div>
          <div>
            <div class="section-label">data.yaml Configuration</div>
            <pre class="code-box" id="l6-yaml"></pre>
          </div>
        </div>
      </div>
      <div class="glass-panel">
        <div class="section-label">Interactive Ground-Truth Bounding Box Verifier</div>
        <div class="control-grid-2" style="margin-bottom:12px;">
          <select class="g-select" id="l6-split"><option value="train">Split: train (8 images)</option><option value="val">Split: val (4 images)</option></select>
          <select class="g-select" id="l6-img-sel"></select>
        </div>
        <div class="canvas-grid-2" style="grid-template-columns:1.15fr 1fr;align-items:start;">
          <div class="canvas-card"><canvas id="l6-gt-canvas"></canvas><div class="canvas-caption" id="l6-gt-cap">Ground Truth</div></div>
          <div>
            <div class="section-label">Normalized YOLO Label (.txt)</div>
            <pre class="code-box" id="l6-gt-txt" style="margin-bottom:12px;"></pre>
            <div id="l6-gt-table"></div>
          </div>
        </div>
      </div>
    </div>

    <div id="l6-pane-p3" style="display:none;">
      <div class="glass-panel" style="margin-bottom:14px;">
        <div class="section-label">Training &amp; Validation Commands (Lab Manual Reference)</div>
        <div class="control-grid-2">
          <pre class="code-box"># CLI Training &amp; Validation
yolo task=detect mode=train model=yolo11n.pt data=data.yaml epochs=100 imgsz=640
yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=data.yaml</pre>
          <pre class="code-box"># Python API
from ultralytics import YOLO
model = YOLO('yolo11n.pt')
model.train(data='data.yaml', epochs=100, imgsz=640)
metrics = model.val()</pre>
        </div>
      </div>
      <div id="l6-val-kpis"></div>
      <div class="glass-panel">
        <div class="section-label">Custom Fine-Tuning Evaluation Summary (Ultralytics YOLOv11n)</div>
        <p style="font-size:0.86rem;color:var(--text-secondary);line-height:1.55;">
          Fine-tuned <code>yolo11n.pt</code> on <code>assets/custom_yolo_dataset/data.yaml</code> (3 classes: <code>person</code>, <code>cat</code>, <code>cup</code>) and evaluated via <code>model.val()</code>. To run interactive live PyTorch retraining on your own GPU/CPU, execute the local Python Streamlit app (<code>streamlit run app.py</code>).
        </p>
      </div>
    </div>

    ${renderQaHtml(
      "Required Post-Lab Question Answered",
      [
        [
          "What is object detection in computer vision, and how does it differ from image classification? Explain using a real-world example.",
          "<b>Image Classification</b> outputs a single whole-image category label with zero spatial coordinates. <b>Object Detection</b> simultaneously predicts tight <b>bounding boxes</b> <code>(x_min, y_min, x_max, y_max)</code>, class labels, and confidence scores for every individual object instance.<br><br><b>Example:</b> In an autonomous vehicle's forward camera, classification could only output <code>\"street\"</code>, whereas YOLOv11 localizes each <code>car</code>, <code>pedestrian</code>, and <code>traffic light</code> with exact pixel positions for collision avoidance.",
        ],
      ],
      accent
    )}
  `;

  const el = (id) => container.querySelector(id);
  const manifest = await getManifest();
  let currentImg = await loadImage("assets/samples/lab6_street_scene.png");
  let srcLabel = "Bundled Scene (lab6_street_scene.png)";
  let camStream = null;
  let camRunning = false;

  // Register cleanup when navigating away from Lab 6
  const stopCamera = () => {
    camRunning = false;
    if (camStream) {
      camStream.getTracks().forEach((tr) => tr.stop());
      camStream = null;
    }
    const btn = el("#l6-cam-btn");
    if (btn) {
      btn.textContent = "📷 Start Webcam";
      btn.classList.remove("active");
    }
  };
  appCtx.onCleanup(stopCamera);

  // Tabs
  container.querySelectorAll("#l6-tabs .seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#l6-tabs .seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ["p1", "p2", "p3"].forEach((t) => {
        el(`#l6-pane-${t}`).style.display = btn.dataset.tab === t ? "" : "none";
      });
    });
  });

  // Part 2 Dataset explorer setup
  el("#l6-tree").textContent = `custom_yolo_dataset/
├── images/
│   ├── train/ (${manifest.splits.train.length} files)
│   └── val/ (${manifest.splits.val.length} files)
├── labels/
│   ├── train/ (${manifest.splits.train.length} files)
│   └── val/ (${manifest.splits.val.length} files)
└── data.yaml`;
  el("#l6-yaml").textContent = manifest.yaml_text;

  const customColors = { 0: "#FF375F", 1: "#30D158", 2: "#0A84FF" };
  async function renderGtSample() {
    const split = el("#l6-split").value;
    const idx = Number(el("#l6-img-sel").value) || 0;
    const entry = manifest.splits[split][idx];
    if (!entry) return;
    const im = await loadImage(entry.image_url);
    const c = el("#l6-gt-canvas");
    c.width = im.naturalWidth;
    c.height = im.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(im, 0, 0);
    ctx.font = "bold 16px -apple-system, sans-serif";
    const rows = [];
    entry.boxes.forEach((b) => {
      const col = customColors[b.class_id] || "#FFD60A";
      const x1 = (b.xc - b.w / 2) * c.width;
      const y1 = (b.yc - b.h / 2) * c.height;
      const bw = b.w * c.width;
      const bh = b.h * c.height;
      const name = manifest.custom_names[String(b.class_id)] || b.class_id;
      ctx.strokeStyle = col;
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, bw, bh);
      ctx.fillStyle = col;
      ctx.fillText(`${b.class_id}: ${name}`, x1 + 6, Math.max(20, y1 - 6));
      rows.push([b.class_id, escHtml(name), b.xc.toFixed(4), b.yc.toFixed(4), b.w.toFixed(4), b.h.toFixed(4)]);
    });
    el("#l6-gt-cap").textContent = `Ground Truth: ${entry.name}`;
    el("#l6-gt-txt").textContent = entry.label_text;
    el("#l6-gt-table").innerHTML = renderTableHtml(["ID", "Class", "x_center", "y_center", "width", "height"], rows);
  }

  function populateSplitOptions() {
    const split = el("#l6-split").value;
    el("#l6-img-sel").innerHTML = manifest.splits[split]
      .map((e, i) => `<option value="${i}">${escHtml(e.name)}</option>`)
      .join("");
    renderGtSample();
  }
  el("#l6-split").addEventListener("change", populateSplitOptions);
  el("#l6-img-sel").addEventListener("change", renderGtSample);
  populateSplitOptions();

  // Part 3 Metrics
  const tm = manifest.training_metrics;
  el("#l6-val-kpis").innerHTML = renderKpisHtml(
    [
      ["Precision (B)", tm.precision.toFixed(4), `${tm.epochs} Epochs @ ${tm.imgsz}px`],
      ["Recall (B)", tm.recall.toFixed(4), "Validation Set"],
      ["mAP@50 (B)", tm.map50.toFixed(4), "IoU = 0.50"],
      ["mAP@50-95 (B)", tm.map50_95.toFixed(4), "COCO Mean"],
    ],
    accent
  );

  // Part 1 Inference runner
  async function runImageInference() {
    const conf = Number(el("#l6-conf").value);
    const iou = Number(el("#l6-iou").value);
    el("#l6-vconf").textContent = conf.toFixed(2);
    el("#l6-viou").textContent = iou.toFixed(2);

    const w = currentImg.naturalWidth || currentImg.width;
    const h = currentImg.naturalHeight || currentImg.height;
    const cOrig = el("#l6-orig");
    cOrig.width = w;
    cOrig.height = h;
    cOrig.getContext("2d").drawImage(currentImg, 0, 0, w, h);

    try {
      const { detections, inferMs } = await runYoloOnSource(currentImg, w, h, conf, iou, manifest.coco_names);
      el("#l6-status").style.display = "none";
      drawDetections(el("#l6-det"), currentImg, w, h, detections);
      el("#l6-cap-det").textContent = `YOLOv11n ONNX (${detections.length} objects • ${inferMs.toFixed(0)} ms)`;
      el("#l6-telemetry").innerHTML = renderTelemetryHtml(
        [
          ["Active Input", srcLabel],
          ["Model", "YOLOv11n ONNX (WASM)"],
          ["Detections", `${detections.length} objects`],
          ["Inference Latency", `${inferMs.toFixed(1)} ms`],
        ],
        accent
      );
      if (detections.length > 0) {
        el("#l6-det-table").innerHTML = renderTableHtml(
          ["#", "Class", "Confidence", "x1", "y1", "x2", "y2", "Box Size"],
          detections.map((d, i) => [
            i + 1,
            escHtml(d.clsName),
            d.conf.toFixed(3),
            d.x1.toFixed(1),
            d.y1.toFixed(1),
            d.x2.toFixed(1),
            d.y2.toFixed(1),
            `${Math.round(d.x2 - d.x1)}×${Math.round(d.y2 - d.y1)}`,
          ])
        );
      } else {
        el("#l6-det-table").innerHTML = `<div style="font-size:0.85rem;color:var(--text-muted);">No objects above confidence ${conf.toFixed(2)}. Lower the Confidence slider.</div>`;
      }
    } catch (err) {
      el("#l6-status").innerHTML = `<span>⚠️ ${escHtml(err.message)}</span>`;
    }
  }

  async function webcamLoop() {
    if (!camRunning) return;
    const vid = el("#l6-video");
    if (vid.readyState >= 2 && vid.videoWidth > 0) {
      const conf = Number(el("#l6-conf").value);
      const iou = Number(el("#l6-iou").value);
      const cOrig = el("#l6-orig");
      cOrig.width = vid.videoWidth;
      cOrig.height = vid.videoHeight;
      cOrig.getContext("2d").drawImage(vid, 0, 0);
      const { detections, inferMs } = await runYoloOnSource(
        vid,
        vid.videoWidth,
        vid.videoHeight,
        conf,
        iou,
        manifest.coco_names
      );
      drawDetections(el("#l6-det"), vid, vid.videoWidth, vid.videoHeight, detections);
      el("#l6-cap-det").textContent = `Live Webcam YOLOv11n (${detections.length} objects • ${inferMs.toFixed(0)} ms)`;
    }
    if (camRunning) setTimeout(webcamLoop, 120);
  }

  el("#l6-cam-btn").addEventListener("click", async () => {
    if (camRunning) {
      stopCamera();
      runImageInference();
      return;
    }
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      const vid = el("#l6-video");
      vid.srcObject = camStream;
      await vid.play();
      camRunning = true;
      el("#l6-cam-btn").textContent = "⏹ Stop Webcam";
      el("#l6-cam-btn").classList.add("active");
      webcamLoop();
    } catch (err) {
      alert(`Camera access unavailable: ${err.message}`);
    }
  });

  el("#l6-run-btn").addEventListener("click", () => {
    if (!camRunning) runImageInference();
  });
  ["#l6-conf", "#l6-iou"].forEach((s) =>
    el(s).addEventListener("change", () => {
      if (!camRunning) runImageInference();
    })
  );
  ["#l6-conf", "#l6-iou"].forEach((s) =>
    el(s).addEventListener("input", () => {
      el("#l6-vconf").textContent = Number(el("#l6-conf").value).toFixed(2);
      el("#l6-viou").textContent = Number(el("#l6-iou").value).toFixed(2);
    })
  );
  bindFileUploader(el("#l6-upload"), (img, lbl) => {
    stopCamera();
    currentImg = img;
    srcLabel = lbl;
    runImageInference();
  });

  await runImageInference();
}
