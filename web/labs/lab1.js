// Lab 1: Digital Image Representation & Manipulation (Client-Side Interactive Studio)
import {
  LAB_BY_ID,
  bindFileUploader,
  drawImageDataToCanvas,
  grayToImageData,
  imageToImageData,
  loadImage,
  renderKpisHtml,
  renderLabChrome,
  renderQaHtml,
  renderTableHtml,
  renderTelemetryHtml,
} from "../utils/ui_kit.js";
import { clamp, toGrayscale } from "../utils/cv_core.js";

export async function mountLab1(container, appCtx) {
  const accent = LAB_BY_ID.lab_01.accent;
  const objectiveHtml = `
    <p><strong>Objective:</strong> Understand how digital images are represented as 2D/3D pixel matrices, contrast OpenCV's BGR vs. RGB channel ordering, convert to 2D grayscale, inspect &amp; paint pixel patches live, and perform interactive ROI cropping, true-scale resizing, and geometric rotation.</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_01", objectiveHtml, appCtx)}
    <details class="glass-drawer">
      <summary>Input Image Source (Bundled Sample or Custom Upload)</summary>
      <div class="drawer-body">
        <div class="file-drop">
          <span>Upload a custom color image (PNG/JPG) — bundled sample pre-loaded</span>
          <input type="file" id="l1-upload" accept="image/*" />
        </div>
      </div>
    </details>
    <div id="l1-telemetry"></div>

    <div class="seg-tabs" id="l1-tabs">
      <button class="seg-tab active" data-tab="geom">1. Live Manipulation Studio (Crop • Resize • Rotate)</button>
      <button class="seg-tab" data-tab="pixel">2. Interactive Pixel Explorer &amp; Patch Painter</button>
      <button class="seg-tab" data-tab="color">3. Color Spaces &amp; BGR Channel Planes</button>
    </div>

    <div id="l1-pane-geom">
      <div class="studio-split">
        <div class="glass-panel">
          <div class="section-label">ROI Crop Bounds</div>
          <div class="ctrl-field"><div class="ctrl-label"><span>ROI Left (x1)</span><span class="ctrl-val" id="v-x1">40</span></div><input type="range" id="s-x1" min="0" max="600" value="40" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>ROI Right (x2)</span><span class="ctrl-val" id="v-x2">390</span></div><input type="range" id="s-x2" min="2" max="640" value="390" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>ROI Top (y1)</span><span class="ctrl-val" id="v-y1">65</span></div><input type="range" id="s-y1" min="0" max="460" value="65" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>ROI Bottom (y2)</span><span class="ctrl-val" id="v-y2">420</span></div><input type="range" id="s-y2" min="2" max="480" value="420" /></div>
          <hr class="divider" />
          <div class="section-label">Resize &amp; Interpolation</div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Resize Scale (%)</span><span class="ctrl-val" id="v-scale">65%</span></div><input type="range" id="s-scale" min="15" max="160" step="5" value="65" /></div>
          <div class="ctrl-field">
            <div class="ctrl-label"><span>Interpolation Mode</span></div>
            <select class="g-select" id="s-interp">
              <option value="smooth">INTER_LINEAR / BICUBIC (Smooth)</option>
              <option value="nearest">INTER_NEAREST (Nearest Pixel)</option>
            </select>
          </div>
          <hr class="divider" />
          <div class="section-label">Geometric Rotation</div>
          <div class="ctrl-field">
            <div class="ctrl-label"><span>Rotation Mode</span></div>
            <select class="g-select" id="s-rot-mode">
              <option value="custom" selected>Custom Angle</option>
              <option value="90">90° Clockwise</option>
              <option value="180">180°</option>
              <option value="270">270° Counterclockwise</option>
            </select>
          </div>
          <div class="ctrl-field" id="l1-angle-wrap"><div class="ctrl-label"><span>Live Angle (° CCW)</span><span class="ctrl-val" id="v-angle">25°</span></div><input type="range" id="s-angle" min="-180" max="180" step="5" value="25" /></div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px;">
          <div class="glass-panel">
            <div class="section-label">Live Crop &amp; Rotation Output</div>
            <div class="canvas-grid-3">
              <div class="canvas-card"><canvas id="c-roi"></canvas><div class="canvas-caption" id="cap-roi">Live ROI Frame</div></div>
              <div class="canvas-card"><canvas id="c-crop"></canvas><div class="canvas-caption" id="cap-crop">Cropped Output</div></div>
              <div class="canvas-card"><canvas id="c-rot"></canvas><div class="canvas-caption" id="cap-rot">Rotated Output</div></div>
            </div>
          </div>
          <div class="glass-panel">
            <div class="section-label">True-Scale Resize Viewport &amp; 8× Interpolation Loupe</div>
            <div class="canvas-grid-2" style="grid-template-columns:1.45fr 1fr;align-items:center;">
              <div class="canvas-card" style="align-items:center;">
                <canvas id="c-resize" style="width:auto;max-width:100%;"></canvas>
                <div class="canvas-caption" id="cap-resize">Actual Relative Scale</div>
              </div>
              <div class="canvas-card">
                <canvas id="c-loupe"></canvas>
                <div class="canvas-caption" id="cap-loupe">8× Pixel Loupe</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div id="l1-pane-pixel" style="display:none;">
      <div class="studio-split">
        <div class="glass-panel">
          <div class="section-label">Crosshair &amp; Patch Brush</div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Pixel X (Column)</span><span class="ctrl-val" id="v-px">210</span></div><input type="range" id="s-px" min="0" max="639" value="210" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Pixel Y (Row)</span><span class="ctrl-val" id="v-py">190</span></div><input type="range" id="s-py" min="0" max="479" value="190" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Brush Patch Size (px)</span><span class="ctrl-val" id="v-patch">48</span></div><input type="range" id="s-patch" min="5" max="120" step="2" value="48" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Patch Paint Color</span></div><input type="color" id="s-color" value="#00E5FF" /></div>
          <div class="swatch-grid" id="l1-swatches"></div>
          <div style="font-size:0.78rem;color:var(--text-muted);margin-top:10px;">Tip: Click directly on the Live Painted Canvas to move the crosshair!</div>
        </div>
        <div class="glass-panel">
          <div class="section-label">Live Modified Canvas &amp; Zoomed Crosshair</div>
          <div class="canvas-grid-2" style="grid-template-columns:1.55fr 1fr;">
            <div class="canvas-card"><canvas id="c-mod" style="cursor:crosshair;"></canvas><div class="canvas-caption" id="cap-mod">Live Painted Patch</div></div>
            <div class="canvas-card"><canvas id="c-zoom"></canvas><div class="canvas-caption" id="cap-zoom">Zoomed Region</div></div>
          </div>
          <div class="spacer-sm"></div>
          <div id="l1-px-table"></div>
        </div>
      </div>
    </div>

    <div id="l1-pane-color" style="display:none;">
      <div class="glass-panel">
        <div class="section-label">RGB vs. Raw OpenCV BGR Ordering &amp; 2D Grayscale</div>
        <div class="canvas-grid-3">
          <div class="canvas-card"><canvas id="c-rgb"></canvas><div class="canvas-caption">Proper RGB Display</div></div>
          <div class="canvas-card"><canvas id="c-bgr"></canvas><div class="canvas-caption">Raw OpenCV BGR (Red &amp; Blue Swapped)</div></div>
          <div class="canvas-card"><canvas id="c-gray"></canvas><div class="canvas-caption">2D Grayscale Luminance</div></div>
        </div>
        <hr class="divider" />
        <div class="section-label">Individual BGR Color Planes — cv2.split(img)</div>
        <div class="canvas-grid-3">
          <div class="canvas-card"><canvas id="c-b"></canvas><div class="canvas-caption">Blue Channel (B)</div></div>
          <div class="canvas-card"><canvas id="c-g"></canvas><div class="canvas-caption">Green Channel (G)</div></div>
          <div class="canvas-card"><canvas id="c-r"></canvas><div class="canvas-caption">Red Channel (R)</div></div>
        </div>
      </div>
    </div>

    <div id="l1-kpis"></div>
    ${renderQaHtml(
      "Lab Discussion & Report Questions Answered",
      [
        [
          "2D vs. 3D Array Representation",
          "A grayscale image is a <b>2D matrix</b> <code>(Height, Width)</code> storing luminance intensities in <code>[0, 255]</code>. A color image is a <b>3D tensor</b> <code>(Height, Width, 3)</code> stacking three 2D planes, indexed row-first as <code>img[y, x]</code>.",
        ],
        [
          "Color Spaces & OpenCV BGR Ordering",
          "OpenCV stores images in <b>BGR</b> order while web canvases display <b>RGB</b>; failing to swap channels turns reds blue and blues orange. Grayscale uses perceptual luminance <code>Y = 0.299R + 0.587G + 0.114B</code>, cutting memory by 3×.",
        ],
        [
          "Real-Life Computer Vision Applications",
          "Medical X-ray/MRI slice inspection, autonomous driving lane ROI cropping, industrial pixel defect inspection, and document scanning orientation normalization.",
        ],
      ],
      accent
    )}
  `;

  // Wire segmented tabs
  const tabs = container.querySelectorAll("#l1-tabs .seg-tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabs.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      container.querySelector("#l1-pane-geom").style.display = target === "geom" ? "" : "none";
      container.querySelector("#l1-pane-pixel").style.display = target === "pixel" ? "" : "none";
      container.querySelector("#l1-pane-color").style.display = target === "color" ? "" : "none";
    });
  });

  let srcImgData = null;
  let srcLabel = "Bundled Sample (lab1_color_scene.png)";

  const el = (id) => container.querySelector(id);
  const hexToRgb = (hex) => [
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
  ];

  function renderColorPlanes() {
    const { width: w, height: h, data } = srcImgData;
    drawImageDataToCanvas(el("#c-rgb"), srcImgData);
    const bgrSwap = new ImageData(w, h);
    const rPl = new ImageData(w, h);
    const gPl = new ImageData(w, h);
    const bPl = new ImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      const r = data[p],
        g = data[p + 1],
        b = data[p + 2];
      bgrSwap.data[p] = b;
      bgrSwap.data[p + 1] = g;
      bgrSwap.data[p + 2] = r;
      bgrSwap.data[p + 3] = 255;

      bPl.data[p + 2] = b;
      bPl.data[p + 3] = 255;
      gPl.data[p + 1] = g;
      gPl.data[p + 3] = 255;
      rPl.data[p] = r;
      rPl.data[p + 3] = 255;
    }
    drawImageDataToCanvas(el("#c-bgr"), bgrSwap);
    drawImageDataToCanvas(el("#c-gray"), grayToImageData(toGrayscale(srcImgData), w, h));
    drawImageDataToCanvas(el("#c-b"), bPl);
    drawImageDataToCanvas(el("#c-g"), gPl);
    drawImageDataToCanvas(el("#c-r"), rPl);
  }

  function updateAll() {
    if (!srcImgData) return;
    const { width: w, height: h, data } = srcImgData;

    // Geometry controls
    let x1 = Number(el("#s-x1").value);
    let x2 = Number(el("#s-x2").value);
    let y1 = Number(el("#s-y1").value);
    let y2 = Number(el("#s-y2").value);
    if (x2 <= x1 + 4) x2 = Math.min(w, x1 + 10);
    if (y2 <= y1 + 4) y2 = Math.min(h, y1 + 10);
    const scalePct = Number(el("#s-scale").value);
    const interp = el("#s-interp").value;
    const rotMode = el("#s-rot-mode").value;
    const angleDeg = Number(el("#s-angle").value);

    el("#v-x1").textContent = x1;
    el("#v-x2").textContent = x2;
    el("#v-y1").textContent = y1;
    el("#v-y2").textContent = y2;
    el("#v-scale").textContent = `${scalePct}%`;
    el("#v-angle").textContent = `${angleDeg}°`;
    el("#l1-angle-wrap").style.display = rotMode === "custom" ? "" : "none";

    // Offscreen source canvas
    const srcC = document.createElement("canvas");
    srcC.width = w;
    srcC.height = h;
    srcC.getContext("2d").putImageData(srcImgData, 0, 0);

    // 1. Live ROI Overlay
    const cRoi = el("#c-roi");
    cRoi.width = w;
    cRoi.height = h;
    const ctxRoi = cRoi.getContext("2d");
    ctxRoi.drawImage(srcC, 0, 0);
    ctxRoi.strokeStyle = "#FFD60A";
    ctxRoi.lineWidth = 4;
    ctxRoi.strokeRect(x1, y1, x2 - x1, y2 - y1);
    el("#cap-roi").textContent = `Live ROI (${x1}, ${y1}) → (${x2}, ${y2})`;

    // 2. Live Cropped Output
    const cw = Math.max(1, x2 - x1);
    const ch = Math.max(1, y2 - y1);
    const cCrop = el("#c-crop");
    cCrop.width = cw;
    cCrop.height = ch;
    cCrop.getContext("2d").drawImage(srcC, x1, y1, cw, ch, 0, 0, cw, ch);
    el("#cap-crop").textContent = `Cropped Result (${cw} × ${ch})`;

    // 3. Live Rotated Output
    const cRot = el("#c-rot");
    const rotRad =
      rotMode === "90"
        ? Math.PI / 2
        : rotMode === "180"
          ? Math.PI
          : rotMode === "270"
            ? -Math.PI / 2
            : (-angleDeg * Math.PI) / 180;
    const rwRot = rotMode === "90" || rotMode === "270" ? h : w;
    const rhRot = rotMode === "90" || rotMode === "270" ? w : h;
    cRot.width = rwRot;
    cRot.height = rhRot;
    const ctxRot = cRot.getContext("2d");
    ctxRot.fillStyle = "#12151c";
    ctxRot.fillRect(0, 0, rwRot, rhRot);
    ctxRot.save();
    ctxRot.translate(rwRot / 2, rhRot / 2);
    ctxRot.rotate(rotRad);
    ctxRot.drawImage(srcC, -w / 2, -h / 2);
    ctxRot.restore();
    el("#cap-rot").textContent =
      rotMode === "custom" ? `Rotated (${angleDeg}° CCW)` : `Rotated (${rotMode}°)`;

    // 4. True-Scale Resize Viewport + 8x Interpolation Loupe
    const newW = Math.max(24, Math.round((w * scalePct) / 100));
    const newH = Math.max(24, Math.round((h * scalePct) / 100));
    const cRes = el("#c-resize");
    cRes.width = newW;
    cRes.height = newH;
    const ctxRes = cRes.getContext("2d");
    ctxRes.imageSmoothingEnabled = interp === "smooth";
    ctxRes.imageSmoothingQuality = "high";
    ctxRes.drawImage(srcC, 0, 0, newW, newH);
    cRes.style.width = `${clamp(newW, 56, 540)}px`;
    el("#cap-resize").textContent = `True-Scale Viewport: ${newW} × ${newH} px (${scalePct}%)`;

    const cLoupe = el("#c-loupe");
    cLoupe.width = 220;
    cLoupe.height = 220;
    const ctxL = cLoupe.getContext("2d");
    ctxL.imageSmoothingEnabled = false;
    const halfL = Math.max(6, Math.min(18, Math.floor(newW / 4), Math.floor(newH / 4)));
    ctxL.drawImage(
      cRes,
      Math.floor(newW / 2) - halfL,
      Math.floor(newH / 2) - halfL,
      halfL * 2,
      halfL * 2,
      0,
      0,
      220,
      220
    );
    el("#cap-loupe").textContent = `8× Pixel Loupe (${interp === "nearest" ? "INTER_NEAREST" : "INTER_LINEAR"})`;

    // Pixel Explorer & Patch Painter
    const px = clamp(Number(el("#s-px").value), 0, w - 1);
    const py = clamp(Number(el("#s-py").value), 0, h - 1);
    const pSize = Number(el("#s-patch").value);
    const [nr, ng, nb] = hexToRgb(el("#s-color").value);
    el("#v-px").textContent = px;
    el("#v-py").textContent = py;
    el("#v-patch").textContent = pSize;

    const pIdx = (py * w + px) * 4;
    const or = data[pIdx],
      og = data[pIdx + 1],
      ob = data[pIdx + 2];
    const oGray = Math.round(0.299 * or + 0.587 * og + 0.114 * ob);

    el("#l1-swatches").innerHTML = `
      <div class="swatch-box">
        <div class="swatch-color" style="background:rgb(${or},${og},${ob});"></div>
        <div style="font-size:0.75rem;font-weight:700;">Sampled Pixel</div>
        <div style="font-size:0.72rem;color:var(--text-muted);">RGB [${or}, ${og}, ${ob}]</div>
      </div>
      <div class="swatch-box">
        <div class="swatch-color" style="background:rgb(${nr},${ng},${nb});"></div>
        <div style="font-size:0.75rem;font-weight:700;">Brush Color</div>
        <div style="font-size:0.72rem;color:var(--text-muted);">RGB [${nr}, ${ng}, ${nb}]</div>
      </div>
    `;

    const cMod = el("#c-mod");
    cMod.width = w;
    cMod.height = h;
    const ctxMod = cMod.getContext("2d");
    ctxMod.drawImage(srcC, 0, 0);
    const half = Math.floor(pSize / 2);
    ctxMod.fillStyle = `rgb(${nr},${ng},${nb})`;
    ctxMod.fillRect(px - half, py - half, pSize, pSize);
    ctxMod.strokeStyle = "#FFFFFF";
    ctxMod.lineWidth = 2;
    ctxMod.beginPath();
    ctxMod.moveTo(px - 10, py);
    ctxMod.lineTo(px + 10, py);
    ctxMod.moveTo(px, py - 10);
    ctxMod.lineTo(px, py + 10);
    ctxMod.stroke();
    el("#cap-mod").textContent = `Live Painted Patch (${pSize}×${pSize} px) at (${px}, ${py})`;

    const cZoom = el("#c-zoom");
    cZoom.width = 240;
    cZoom.height = 240;
    const ctxZ = cZoom.getContext("2d");
    ctxZ.imageSmoothingEnabled = false;
    const zr = Math.max(45, pSize);
    const zx0 = clamp(px - zr, 0, Math.max(0, w - zr * 2));
    const zy0 = clamp(py - zr, 0, Math.max(0, h - zr * 2));
    ctxZ.drawImage(cMod, zx0, zy0, Math.min(w, zr * 2), Math.min(h, zr * 2), 0, 0, 240, 240);
    el("#cap-zoom").textContent = `Zoomed Region Around (${px}, ${py})`;

    el("#l1-px-table").innerHTML = renderTableHtml(
      ["Property", "Inspected Value"],
      [
        ["Coordinates (x, y)", `(${px}, ${py})`],
        ["NumPy Index", `<code>img[${py}, ${px}]</code>`],
        ["OpenCV [B, G, R]", `[${ob}, ${og}, ${or}]`],
        ["Standard [R, G, B]", `[${or}, ${og}, ${ob}]`],
        ["Grayscale Luminance", `${oGray}`],
        ["Painted Patch RGB", `[${nr}, ${ng}, ${nb}]`],
      ]
    );

    el("#l1-telemetry").innerHTML = renderTelemetryHtml(
      [
        ["Active Input", srcLabel],
        ["Tensor Shape", `(${h}, ${w}, 3)`],
        ["Total Pixels", (w * h).toLocaleString()],
        ["Buffer Size", `${(w * h * 3).toLocaleString()} B`],
      ],
      accent
    );

    el("#l1-kpis").innerHTML = renderKpisHtml(
      [
        ["Original Dimensions", `${w} × ${h} × 3`, "Height × Width × Channels"],
        ["Cropped ROI Size", `${cw} × ${ch}`, `Bounds (${x1},${y1},${x2},${y2})`],
        ["Resized Dimensions", `${newW} × ${newH}`, `${scalePct}% Scale`],
        ["Rotated Dimensions", `${rwRot} × ${rhRot}`, rotMode === "custom" ? `${angleDeg}° CCW` : `${rotMode}°`],
      ],
      accent
    );
  }

  function applyLoadedImage(img, label) {
    srcImgData = imageToImageData(img, 760);
    srcLabel = label;
    const { width: w, height: h } = srcImgData;
    el("#s-x1").max = w - 2;
    el("#s-x2").max = w;
    el("#s-x2").value = Math.min(390, w);
    el("#s-y1").max = h - 2;
    el("#s-y2").max = h;
    el("#s-y2").value = Math.min(420, h);
    el("#s-px").max = w - 1;
    el("#s-px").value = Math.min(210, w - 1);
    el("#s-py").max = h - 1;
    el("#s-py").value = Math.min(190, h - 1);
    renderColorPlanes();
    updateAll();
  }

  // Click-to-paint on pixel canvas
  el("#c-mod").addEventListener("click", (ev) => {
    if (!srcImgData) return;
    const rect = ev.target.getBoundingClientRect();
    const cx = Math.round(((ev.clientX - rect.left) / rect.width) * srcImgData.width);
    const cy = Math.round(((ev.clientY - rect.top) / rect.height) * srcImgData.height);
    el("#s-px").value = clamp(cx, 0, srcImgData.width - 1);
    el("#s-py").value = clamp(cy, 0, srcImgData.height - 1);
    updateAll();
  });

  ["#s-x1", "#s-x2", "#s-y1", "#s-y2", "#s-scale", "#s-interp", "#s-rot-mode", "#s-angle", "#s-px", "#s-py", "#s-patch", "#s-color"].forEach(
    (sel) => el(sel).addEventListener("input", updateAll)
  );
  bindFileUploader(el("#l1-upload"), applyLoadedImage);

  const defaultImg = await loadImage("assets/samples/lab1_color_scene.png");
  applyLoadedImage(defaultImg, "Bundled Sample (lab1_color_scene.png)");
}
