// Lab 2: Edge Detection Technique (Sobel vs. Canny)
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
import { computeCanny, computeSobel, gaussianBlurGray, toGrayscale } from "../utils/cv_core.js";

export async function mountLab2(container, appCtx) {
  const accent = LAB_BY_ID.lab_02.accent;
  const objectiveHtml = `
    <p><strong>Objective:</strong> Implement Gaussian noise reduction, directional Sobel first-order gradient operators (X, Y, and Combined Magnitude), and Canny multi-stage edge detection (Non-Maximum Suppression &amp; Hysteresis Thresholding) directly in the browser.</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_02", objectiveHtml, appCtx)}
    <details class="glass-drawer">
      <summary>Input Image Source (Bundled Sample or Custom Upload)</summary>
      <div class="drawer-body">
        <div class="file-drop">
          <span>Upload a custom image (optional — bundled architecture/geometry scene pre-loaded)</span>
          <input type="file" id="l2-upload" accept="image/*" />
        </div>
      </div>
    </details>
    <div id="l2-telemetry"></div>

    <div class="glass-panel" style="margin-bottom:14px;">
      <div class="section-label">Filter &amp; Hysteresis Control Deck</div>
      <div class="control-grid-4">
        <div class="ctrl-field"><div class="ctrl-label"><span>Gaussian Blur Kernel</span><span class="ctrl-val" id="l2-vb">3×3</span></div><input type="range" id="l2-blur" min="1" max="9" step="2" value="3" /></div>
        <div class="ctrl-field"><div class="ctrl-label"><span>Sobel Kernel Size</span><span class="ctrl-val" id="l2-vs">3×3</span></div><input type="range" id="l2-sobel" min="1" max="5" step="2" value="3" /></div>
        <div class="ctrl-field"><div class="ctrl-label"><span>Canny Lower (T1)</span><span class="ctrl-val" id="l2-vlo">100</span></div><input type="range" id="l2-lo" min="10" max="240" step="5" value="100" /></div>
        <div class="ctrl-field"><div class="ctrl-label"><span>Canny Upper (T2)</span><span class="ctrl-val" id="l2-vhi">200</span></div><input type="range" id="l2-hi" min="25" max="340" step="5" value="200" /></div>
      </div>
    </div>

    <div class="glass-panel" style="margin-bottom:14px;">
      <div class="section-label">6-Panel Real-Time Edge Map Comparison</div>
      <div class="canvas-grid-3" style="margin-bottom:12px;">
        <div class="canvas-card"><canvas id="l2-orig"></canvas><div class="canvas-caption">Original Grayscale</div></div>
        <div class="canvas-card"><canvas id="l2-blur-c"></canvas><div class="canvas-caption" id="l2-cap-blur">Gaussian Blur (3×3)</div></div>
        <div class="canvas-card"><canvas id="l2-sx"></canvas><div class="canvas-caption">Sobel X (Vertical Edges)</div></div>
      </div>
      <div class="canvas-grid-3">
        <div class="canvas-card"><canvas id="l2-sy"></canvas><div class="canvas-caption">Sobel Y (Horizontal Edges)</div></div>
        <div class="canvas-card"><canvas id="l2-comb"></canvas><div class="canvas-caption">Sobel Combined Magnitude</div></div>
        <div class="canvas-card"><canvas id="l2-canny"></canvas><div class="canvas-caption" id="l2-cap-canny">Canny Edges (100, 200)</div></div>
      </div>
    </div>

    <div id="l2-kpis"></div>
    <div class="glass-panel">
      <div class="section-label">Quantitative Edge Detection Benchmark</div>
      <div id="l2-table"></div>
    </div>

    ${renderQaHtml(
      "Post-Lab Question & Comparative Analysis",
      [
        [
          "Explain the differences between the edge maps produced by Sobel and Canny edge detection.",
          "<b>Sobel</b> computes continuous first-order partial derivatives (<code>Gx</code>, <code>Gy</code>) combined via <code>√(Gx² + Gy²)</code>, yielding thick graded intensity ridges that remain sensitive to noise.<br><br><b>Canny</b> adds <b>Non-Maximum Suppression (NMS)</b> to thin edges to crisp <b>1-pixel-wide contours</b> plus <b>Hysteresis Double Thresholding</b> (T1/T2) that retains weak pixels only when connected to strong edges—producing clean, unbroken object boundaries.",
        ],
      ],
      accent
    )}
  `;

  const el = (id) => container.querySelector(id);
  let graySrc = null,
    imgW = 0,
    imgH = 0,
    srcLabel = "Bundled Sample (lab2_architecture_edges.png)";

  function run() {
    if (!graySrc) return;
    const blurK = Number(el("#l2-blur").value);
    const sobelK = Number(el("#l2-sobel").value);
    const lo = Number(el("#l2-lo").value);
    const hi = Math.max(lo + 15, Number(el("#l2-hi").value));
    el("#l2-vb").textContent = `${blurK}×${blurK}`;
    el("#l2-vs").textContent = `${sobelK}×${sobelK}`;
    el("#l2-vlo").textContent = lo;
    el("#l2-vhi").textContent = hi;

    const blurred = gaussianBlurGray(graySrc, imgW, imgH, blurK);

    const t0 = performance.now();
    const sobel = computeSobel(blurred, imgW, imgH, sobelK);
    const sobelMs = performance.now() - t0;

    const t1 = performance.now();
    const canny = computeCanny(blurred, imgW, imgH, lo, hi);
    const cannyMs = performance.now() - t1;

    drawImageDataToCanvas(el("#l2-orig"), grayToImageData(graySrc, imgW, imgH));
    drawImageDataToCanvas(el("#l2-blur-c"), grayToImageData(blurred, imgW, imgH));
    drawImageDataToCanvas(el("#l2-sx"), grayToImageData(sobel.sobelxU8, imgW, imgH));
    drawImageDataToCanvas(el("#l2-sy"), grayToImageData(sobel.sobelyU8, imgW, imgH));
    drawImageDataToCanvas(el("#l2-comb"), grayToImageData(sobel.combinedU8, imgW, imgH));
    drawImageDataToCanvas(el("#l2-canny"), grayToImageData(canny.edges, imgW, imgH));

    el("#l2-cap-blur").textContent = `Gaussian Blur (${blurK}×${blurK})`;
    el("#l2-cap-canny").textContent = `Canny Edges (${lo}, ${hi})`;

    const totalPx = imgW * imgH;
    el("#l2-telemetry").innerHTML = renderTelemetryHtml(
      [
        ["Active Input", srcLabel],
        ["Resolution", `${imgW} × ${imgH}`],
        ["Runtime", "Browser Canvas 2D"],
      ],
      accent
    );

    el("#l2-kpis").innerHTML = renderKpisHtml(
      [
        ["Peak Sobel Magnitude", sobel.maxMag.toFixed(1), `Kernel ${sobelK}×${sobelK}`],
        ["Mean Sobel Gradient", sobel.meanMag.toFixed(2), `${sobelMs.toFixed(1)} ms`],
        ["Canny Edge Pixels", canny.count.toLocaleString(), `T1=${lo}, T2=${hi}`],
        ["Canny Edge Density", `${((100 * canny.count) / totalPx).toFixed(2)}%`, `${cannyMs.toFixed(1)} ms`],
      ],
      accent
    );

    el("#l2-table").innerHTML = renderTableHtml(
      ["Detector", "Parameters", "Edge Pixels", "Coverage (%)", "Latency (ms)"],
      [
        [
          "Sobel Combined Magnitude",
          `ksize=${sobelK}`,
          sobel.activeCount.toLocaleString(),
          `${((100 * sobel.activeCount) / totalPx).toFixed(2)}%`,
          sobelMs.toFixed(2),
        ],
        [
          "Canny Edge Detector",
          `low=${lo}, high=${hi}`,
          canny.count.toLocaleString(),
          `${((100 * canny.count) / totalPx).toFixed(2)}%`,
          cannyMs.toFixed(2),
        ],
      ]
    );
  }

  function applyImg(img, label) {
    const idata = imageToImageData(img, 768);
    graySrc = toGrayscale(idata);
    imgW = idata.width;
    imgH = idata.height;
    srcLabel = label;
    run();
  }

  ["#l2-blur", "#l2-sobel", "#l2-lo", "#l2-hi"].forEach((s) => el(s).addEventListener("input", run));
  bindFileUploader(el("#l2-upload"), applyImg);

  const defImg = await loadImage("assets/samples/lab2_architecture_edges.png");
  applyImg(defImg, "Bundled Sample (lab2_architecture_edges.png)");
}
