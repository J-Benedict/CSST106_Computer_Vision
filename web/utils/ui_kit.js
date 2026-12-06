// Shared UI catalog, SVG icons, and DOM helpers for CSST106 Vision Studio (github.io)

export const GITHUB_REPO_URL = "https://github.com/J-Benedict/CSST106_Computer_Vision";
export const REPORT_DOCX_URL = "CSST106_Lab_Report.docx";

export const LAB_CATALOG = [
  {
    id: "lab_01",
    num: "01",
    badge: "Module 01",
    week: "Weeks 1–2",
    category: "Image Processing",
    accent: "#0A84FF",
    icon: "image",
    short_title: "Image Manipulation",
    title: "Digital Image Representation & Manipulation",
    description:
      "Inspect 2D/3D pixel arrays, compare BGR vs. RGB channel planes, paint live pixel patches, and execute interactive ROI cropping, true-scale resizing, and rotation.",
    pipeline: ["BGR / RGB Tensor", "Live Patch & ROI Slice", "True-Scale & Affine Rotate"],
    highlights: [
      "Real-time ROI crop, true-scale resize viewport & 8× interpolation loupe",
      "Interactive (x, y) pixel crosshair & live RGB patch painter",
      "BGR vs. RGB channel plane splitter & 2D grayscale conversion",
    ],
    preview_fig: "assets/report_figures/lab1_summary.png",
    manual_url: "assets/manuals/Lab_01_Manual.docx",
    manual_file: "Lab_01_Manual.docx",
  },
  {
    id: "lab_02",
    num: "02",
    badge: "Module 02",
    week: "Weeks 3–4",
    category: "Image Processing",
    accent: "#5E5CE6",
    icon: "wave",
    short_title: "Sobel & Canny Edges",
    title: "Edge Detection: Sobel Gradients vs. Canny",
    description:
      "Suppress high-frequency noise with Gaussian smoothing, compute directional Sobel X/Y magnitudes, and tune Canny NMS hysteresis thresholds live in the browser.",
    pipeline: ["Gaussian Smoothing", "Sobel X / Y Magnitude", "Canny NMS & Hysteresis"],
    highlights: [
      "Configurable Gaussian blur & Sobel derivative kernels",
      "Interactive Canny T1/T2 hysteresis thresholding with live edge density",
      "6-panel edge comparison & real-time latency benchmark",
    ],
    preview_fig: "assets/report_figures/lab2_summary.png",
    manual_url: "assets/manuals/Lab_02_Manual.docx",
    manual_file: "Lab_02_Manual.docx",
  },
  {
    id: "lab_03",
    num: "03",
    badge: "Module 03",
    week: "Weeks 4–5",
    category: "Image Processing",
    accent: "#30D158",
    icon: "bars",
    short_title: "Histogram & CLAHE",
    title: "Histogram Equalization & Contrast Studio",
    description:
      "Redistribute compressed intensities via global equalization (Grayscale & YUV luminance), percentile linear stretching, and tile-based adaptive CLAHE with live CDF plots.",
    pipeline: ["Gray / YUV Luminance", "Global Eq & Stretch", "Adaptive CLAHE + CDF"],
    highlights: [
      "Color-preserving YUV luminance (Y) equalization vs. Grayscale mode",
      "Live percentile linear stretching (α gain, β bias) & CLAHE tile tuning",
      "4-panel intensity histograms, normalized CDF curves & Shannon entropy",
    ],
    preview_fig: "assets/report_figures/lab3_gray_summary.png",
    manual_url: "assets/manuals/Lab_03_Manual.docx",
    manual_file: "Lab_03_Manual.docx",
  },
  {
    id: "lab_04",
    num: "04",
    badge: "Module 04",
    week: "Week 6",
    category: "Features & ML",
    accent: "#FF9F0A",
    icon: "nodes",
    short_title: "SURF, SIFT & ORB",
    title: "Local Feature Detection & Descriptor Matching",
    description:
      "Detect scale- and orientation-invariant keypoints with SURF (and upright U-SURF), filter correspondences via Lowe's ratio test, and benchmark against SIFT and ORB.",
    pipeline: ["Hessian / DoG Keypoints", "64-D / 128-D / Binary", "Lowe Ratio Matching"],
    highlights: [
      "Client-side Multi-Scale DoH + 64-D Haar SURF & U-SURF detector",
      "Rich keypoint scale/angle visualization & cross-image matching",
      "Live speed & match count benchmark: SURF vs. U-SURF vs. SIFT vs. ORB",
    ],
    preview_fig: "assets/report_figures/lab4_summary.png",
    manual_url: "assets/manuals/Lab_04_Manual.docx",
    manual_file: "Lab_04_Manual.docx",
  },
  {
    id: "lab_05",
    num: "05",
    badge: "Module 05",
    week: "Weeks 7–8",
    category: "Features & ML",
    accent: "#BF5AF2",
    icon: "face",
    short_title: "PCA Eigenfaces",
    title: "Facial Recognition via PCA Eigenfaces & SVM",
    description:
      "Compress 1,850-D LFW portraits into orthogonal Eigenfaces using whitened PCA, identify the 90% variance threshold (k=85), and evaluate RBF SVM accuracy & failure modes.",
    pipeline: ["LFW 1,850-D Faces", "Whitened PCA Basis", "RBF SVM & Failure Audit"],
    highlights: [
      "First 12 Eigenfaces gallery, First 3 vs. Last 3 & live k-component reconstruction",
      "Interactive Cumulative Explained Variance curve (k90 = 85)",
      "Live Whitening toggle (True vs. False), Confusion Matrix & Failure Gallery",
    ],
    preview_fig: "assets/report_figures/lab5_eigenfaces.png",
    manual_url: "assets/manuals/Lab_05_Manual.docx",
    manual_file: "Lab_05_Manual.docx",
  },
  {
    id: "lab_06",
    num: "06",
    badge: "Module 06",
    week: "Weeks 8–9",
    category: "Deep Learning",
    accent: "#FF375F",
    icon: "focus",
    short_title: "YOLOv11 Detection",
    title: "Real-Time Object Detection with YOLOv11",
    description:
      "Run real YOLOv11n ONNX inference directly in your browser across bundled scenes, custom images, or live webcam, inspect normalized YOLO dataset annotations, and view fine-tuning metrics.",
    pipeline: ["Image / Webcam Frame", "YOLOv11n ONNX + NMS", "Custom Dataset & mAP"],
    highlights: [
      "Browser-native ONNX Runtime Web YOLOv11n inference (80 COCO classes)",
      "Live webcam detection + Confidence & IoU NMS tuning",
      "Interactive custom YOLO dataset ground-truth box verifier & validation summary",
    ],
    preview_fig: "assets/report_figures/lab6_summary.png",
    manual_url: "assets/manuals/Lab_06_Manual.docx",
    manual_file: "Lab_06_Manual.docx",
  },
  {
    id: "lab_07",
    num: "07",
    badge: "Module 07",
    week: "Week 13",
    category: "Deep Learning",
    accent: "#64D2FF",
    icon: "layers",
    short_title: "Image Segmentation",
    title: "Classical & Deep Semantic Image Segmentation",
    description:
      "Compare Otsu & Adaptive thresholding, click-to-seed Region Growing, marker Watershed for touching objects, Canny contours, and browser ONNX DeepLabV3 semantic parsing.",
    pipeline: ["Otsu / Adaptive / Canny", "Region Grow & Watershed", "DeepLabV3 ONNX + IoU"],
    highlights: [
      "Interactive click-or-slider seed Region Growing & Watershed separation",
      "Live IoU (Jaccard), Dice & runtime benchmark against ground truth",
      "Browser-native DeepLabV3-MobileNetV3 ONNX semantic mask & class legend",
    ],
    preview_fig: "assets/report_figures/lab7_classical.png",
    manual_url: "assets/manuals/Lab_07_Manual.docx",
    manual_file: "Lab_07_Manual.docx",
  },
];

export const LAB_BY_ID = Object.fromEntries(LAB_CATALOG.map((item) => [item.id, item]));

const SVG_PATHS = {
  aperture:
    '<circle cx="12" cy="12" r="10"/><path d="m14.31 8 5.74 9.94M9.69 8h11.48M7.38 12l5.74-9.94M9.69 16 3.95 6.06M14.31 16H2.83m13.79-4-5.74 9.94"/>',
  image:
    '<rect width="18" height="18" x="3" y="3" rx="3"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>',
  wave: '<polyline points="22 12 18 12 15 20 9 4 6 12 2 12"/>',
  bars: '<line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/>',
  nodes:
    '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M8.2 7.5 11 15.8"/><path d="M15.8 7.5 13 15.8"/><path d="M8.5 6h7"/>',
  face: '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M9 10h.01"/><path d="M15 10h.01"/><path d="M9.5 15a3.5 3.5 0 0 0 5 0"/>',
  focus:
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><rect x="7.5" y="7.5" width="9" height="9" rx="1.5"/>',
  layers: '<circle cx="10" cy="10" r="6"/><circle cx="14.5" cy="14.5" r="6"/>',
};

export function getSvgIcon(name, color, size = 20) {
  const body = SVG_PATHS[name] || SVG_PATHS.aperture;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
}

export function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function renderLabChrome(labId, objectiveHtml, appCtx) {
  const lab = LAB_BY_ID[labId];
  const accent = lab.accent;
  const themeLabel = appCtx.getTheme() === "dark" ? "☀️ Light" : "🌙 Dark";

  const quickNums = LAB_CATALOG.map(
    (item) =>
      `<button class="g-btn ${item.id === labId ? "active" : ""}" data-nav="${item.id}" title="${escHtml(item.badge + ": " + item.short_title)}">${item.num}</button>`
  ).join("");

  return `
    <div class="lab-nav-row">
      <button class="g-btn" data-nav="overview">← Studio Home</button>
      <div class="lab-num-strip">${quickNums}</div>
      <button class="g-btn" data-action="toggle-theme">${themeLabel}</button>
    </div>

    <div class="glass-panel lab-hero">
      <div class="spot-header" style="margin-bottom:0;flex:1;min-width:260px;">
        <div class="icon-box" style="background:${accent}22;border:1px solid ${accent}4D;">
          ${getSvgIcon(lab.icon, accent, 24)}
        </div>
        <div>
          <div class="pill-row">
            <span class="pill" style="background:${accent}22;color:${accent};border-color:${accent}4D;">${escHtml(lab.badge)}</span>
            <span class="pill">${escHtml(lab.week)}</span>
            <span class="pill">${escHtml(lab.category)}</span>
          </div>
          <div class="spot-title">${escHtml(lab.title)}</div>
          <div style="font-size:0.85rem;color:var(--text-secondary);margin-top:4px;">${escHtml(lab.description)}</div>
        </div>
      </div>
      <div class="topbar-actions">
        <a class="g-btn" href="${REPORT_DOCX_URL}" download="CSST106_Lab_Report.docx">📄 Lab Report</a>
        <a class="g-btn" href="${lab.manual_url}" download="${lab.manual_file}">📘 Lab Manual</a>
      </div>
    </div>

    <details class="glass-drawer">
      <summary>Objective &amp; Procedure Overview</summary>
      <div class="drawer-body">${objectiveHtml}</div>
    </details>
  `;
}

export function renderTelemetryHtml(items, accent = "#0A84FF") {
  const chips = items
    .map(
      ([label, val]) =>
        `<div class="tele-chip"><span style="width:7px;height:7px;border-radius:50%;background:${accent};display:inline-block;"></span><span>${escHtml(label)}:</span> <strong>${escHtml(val)}</strong></div>`
    )
    .join("");
  return `<div class="telemetry-strip">${chips}</div>`;
}

export function renderKpisHtml(items, accent = "#0A84FF") {
  const cards = items
    .map(
      ([label, val, sub]) => `
      <div class="kpi-card">
        <div class="kpi-label" style="color:${accent};">${escHtml(label)}</div>
        <div class="kpi-val">${escHtml(val)}</div>
        <div class="kpi-sub">${escHtml(sub)}</div>
      </div>`
    )
    .join("");
  return `<div class="kpi-grid">${cards}</div>`;
}

export function renderTableHtml(headers, rows) {
  const ths = headers.map((h) => `<th>${escHtml(h)}</th>`).join("");
  const trs = rows
    .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
    .join("");
  return `<div class="data-table-wrap"><table class="data-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`;
}

export function renderQaHtml(sectionTitle, qaItems, accent = "#0A84FF") {
  const cards = qaItems
    .map(
      ([q, a], idx) => `
      <div class="qa-card">
        <div class="qa-q">
          <span class="pill" style="background:${accent}22;color:${accent};border-color:${accent}4D;margin-right:6px;">Q${idx + 1}</span>
          ${escHtml(q)}
        </div>
        <div class="qa-a">${a}</div>
      </div>`
    )
    .join("");
  return `<div class="qa-section"><div class="section-label">${escHtml(sectionTitle)}</div>${cards}</div>`;
}

export function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

export function imageToImageData(img, maxDim = 960) {
  let w = img.naturalWidth || img.width;
  let h = img.naturalHeight || img.height;
  if (Math.max(w, h) > maxDim) {
    const scale = maxDim / Math.max(w, h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

export function drawImageDataToCanvas(canvas, imgData) {
  if (!canvas || !imgData) return;
  canvas.width = imgData.width;
  canvas.height = imgData.height;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(imgData, 0, 0);
}

export function grayToImageData(gray, w, h) {
  const out = new ImageData(w, h);
  const d = out.data;
  for (let i = 0; i < w * h; i++) {
    const v = gray[i];
    const p = i * 4;
    d[p] = v;
    d[p + 1] = v;
    d[p + 2] = v;
    d[p + 3] = 255;
  }
  return out;
}

export function bindFileUploader(inputEl, onLoaded) {
  if (!inputEl) return;
  inputEl.addEventListener("change", () => {
    const file = inputEl.files && inputEl.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async (ev) => {
      try {
        const img = await loadImage(ev.target.result);
        onLoaded(img, `Upload (${file.name})`);
      } catch (err) {
        console.error(err);
      }
    };
    reader.readAsDataURL(file);
  });
}
