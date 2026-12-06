// Lab 3: Histogram Equalization, Linear Contrast Stretching & CLAHE
import {
  LAB_BY_ID,
  bindFileUploader,
  drawImageDataToCanvas,
  grayToImageData,
  imageToImageData,
  loadImage,
  renderLabChrome,
  renderQaHtml,
  renderTableHtml,
  renderTelemetryHtml,
} from "../utils/ui_kit.js";
import {
  applyClaheChannel,
  computeChannelStats,
  computeHistCdf,
  equalizeHistChannel,
  linearStretchChannel,
  rgbToYuvSplit,
  toGrayscale,
  yuvToRgbImageData,
} from "../utils/cv_core.js";

function drawHistCdfChart(canvas, channel, barColor) {
  const { hist, cdf } = computeHistCdf(channel);
  const w = 320,
    h = 155;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(0,0,0,0.20)";
  ctx.fillRect(0, 0, w, h);

  let maxH = 1;
  for (let i = 0; i < 256; i++) if (hist[i] > maxH) maxH = hist[i];

  const padL = 8,
    padR = 8,
    padT = 10,
    padB = 18;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  // Bars
  ctx.fillStyle = barColor;
  const bw = pw / 256;
  for (let i = 0; i < 256; i++) {
    const bh = (hist[i] / maxH) * ph;
    ctx.fillRect(padL + i * bw, padT + ph - bh, Math.max(1, bw), bh);
  }

  // CDF Curve
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i < 256; i++) {
    const x = padL + (i / 255) * pw;
    const y = padT + ph - cdf[i] * ph;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = "rgba(255,255,255,0.65)";
  ctx.font = "10px -apple-system, sans-serif";
  ctx.fillText("0", padL, h - 4);
  ctx.fillText("128", padL + pw / 2 - 10, h - 4);
  ctx.fillText("255", padL + pw - 18, h - 4);
}

export async function mountLab3(container, appCtx) {
  const accent = LAB_BY_ID.lab_03.accent;
  const objectiveHtml = `
    <p><strong>Objective:</strong> Enhance low-contrast grayscale and color imagery via Global Histogram Equalization (using YUV luminance <code>Y</code> for color), Percentile Linear Contrast Stretching (<code>α</code> gain / <code>β</code> bias), and tile-based adaptive CLAHE, while comparing intensity histograms, CDF curves, and Shannon entropy.</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_03", objectiveHtml, appCtx)}
    <div id="l3-telemetry"></div>

    <div class="glass-panel" style="margin-bottom:14px;">
      <div class="section-label">Mode &amp; Contrast Control Deck</div>
      <div class="control-grid-2" style="margin-bottom:12px;align-items:center;">
        <div class="seg-tabs" id="l3-mode-tabs" style="margin-bottom:0;">
          <button class="seg-tab active" data-mode="gray">Grayscale</button>
          <button class="seg-tab" data-mode="color">Color (YUV Luminance)</button>
        </div>
        <div class="file-drop">
          <span style="font-size:0.82rem;">Custom image (optional)</span>
          <input type="file" id="l3-upload" accept="image/*" />
        </div>
      </div>
      <div class="control-grid-4">
        <div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Stretch Low %</span><span class="ctrl-val" id="l3-vlo">2%</span></div><input type="range" id="l3-lo" min="0" max="20" step="1" value="2" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Stretch High %</span><span class="ctrl-val" id="l3-vhi">98%</span></div><input type="range" id="l3-hi" min="80" max="100" step="1" value="98" /></div>
        </div>
        <div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Linear Gain (α)</span><span class="ctrl-val" id="l3-va">1.00</span></div><input type="range" id="l3-a" min="0.5" max="2.0" step="0.05" value="1.0" /></div>
          <div class="ctrl-field"><div class="ctrl-label"><span>Brightness Bias (β)</span><span class="ctrl-val" id="l3-vb">0</span></div><input type="range" id="l3-b" min="-50" max="50" step="2" value="0" /></div>
        </div>
        <div class="ctrl-field"><div class="ctrl-label"><span>CLAHE Clip Limit</span><span class="ctrl-val" id="l3-vclip">2.5</span></div><input type="range" id="l3-clip" min="0.5" max="10" step="0.5" value="2.5" /></div>
        <div class="ctrl-field"><div class="ctrl-label"><span>CLAHE Tile Grid</span><span class="ctrl-val" id="l3-vtile">8×8</span></div><input type="range" id="l3-tile" min="2" max="16" step="2" value="8" /></div>
      </div>
    </div>

    <div class="glass-panel" style="margin-bottom:14px;">
      <div class="section-label">Visual Comparison &amp; Live Intensity Histograms + CDF Curves</div>
      <div class="canvas-grid-4" style="margin-bottom:12px;">
        <div class="canvas-card"><canvas id="l3-i0"></canvas><div class="canvas-caption">Original</div></div>
        <div class="canvas-card"><canvas id="l3-i1"></canvas><div class="canvas-caption">Global Hist Eq</div></div>
        <div class="canvas-card"><canvas id="l3-i2"></canvas><div class="canvas-caption">Linear Stretch</div></div>
        <div class="canvas-card"><canvas id="l3-i3"></canvas><div class="canvas-caption">CLAHE</div></div>
      </div>
      <div class="canvas-grid-4">
        <div class="canvas-card"><canvas id="l3-h0"></canvas><div class="canvas-caption">Original Hist + CDF</div></div>
        <div class="canvas-card"><canvas id="l3-h1"></canvas><div class="canvas-caption">Global Eq Hist + CDF</div></div>
        <div class="canvas-card"><canvas id="l3-h2"></canvas><div class="canvas-caption">Linear Stretch Hist + CDF</div></div>
        <div class="canvas-card"><canvas id="l3-h3"></canvas><div class="canvas-caption">CLAHE Hist + CDF</div></div>
      </div>
    </div>

    <div class="glass-panel">
      <div class="section-label">Quantitative Contrast &amp; Entropy Metrics</div>
      <div id="l3-table"></div>
    </div>

    ${renderQaHtml(
      "Lab Observations & Required Post-Lab Questions Answered",
      [
        ["What is histogram equalization?", "A non-linear intensity transformation redistributing pixel brightness across <code>[0, 255]</code> so the histogram approximates a uniform distribution."],
        ["Why do we need histogram equalization?", "Poor lighting, haze, or sensor compression traps pixels in a narrow intensity band; equalization expands contrast automatically for humans and downstream vision models."],
        ["How does histogram equalization work mathematically?", "From normalized probabilities <code>p(r_k) = n_k / N</code>, the cumulative distribution <code>CDF(r_k) = Σ p(r_j)</code> maps each level to <code>s_k = round(255 × CDF(r_k))</code>."],
        ["How does CLAHE work?", "CLAHE splits the image into an <code>M × M</code> tile grid, clips histogram peaks at <code>clipLimit</code> and redistributes excess counts uniformly before local CDF mapping, then bilinearly blends tile borders to prevent noise blow-up and blocking artifacts."],
        ["Real-world applications & noise observation", "Used in medical X-rays/CT, satellite haze removal, and low-light autonomous driving. Global equalization amplifies flat-background sensor noise where the CDF is steep, whereas CLAHE recovers local details cleanly."],
      ],
      accent
    )}
  `;

  const el = (id) => container.querySelector(id);
  let mode = "gray";
  let customImg = null;
  let bundledGray = null;
  let bundledColor = null;
  let activeLabel = "Bundled Low-Contrast Sample";

  function run() {
    const img = customImg || (mode === "gray" ? bundledGray : bundledColor);
    if (!img) return;
    const idata = imageToImageData(img, 540);
    const { width: w, height: h } = idata;

    const pLo = Number(el("#l3-lo").value);
    const pHi = Number(el("#l3-hi").value);
    const alpha = Number(el("#l3-a").value);
    const beta = Number(el("#l3-b").value);
    const clip = Number(el("#l3-clip").value);
    const tile = Number(el("#l3-tile").value);

    el("#l3-vlo").textContent = `${pLo}%`;
    el("#l3-vhi").textContent = `${pHi}%`;
    el("#l3-va").textContent = alpha.toFixed(2);
    el("#l3-vb").textContent = beta;
    el("#l3-vclip").textContent = clip.toFixed(1);
    el("#l3-vtile").textContent = `${tile}×${tile}`;

    let lums, imgs;
    if (mode === "gray") {
      const g0 = toGrayscale(idata);
      const g1 = equalizeHistChannel(g0);
      const g2 = linearStretchChannel(g0, pLo, pHi, alpha, beta);
      const g3 = applyClaheChannel(g0, w, h, clip, tile);
      lums = [g0, g1, g2, g3];
      imgs = lums.map((g) => grayToImageData(g, w, h));
    } else {
      const { Y, U, V } = rgbToYuvSplit(idata);
      const y1 = equalizeHistChannel(Y);
      const y2 = linearStretchChannel(Y, pLo, pHi, alpha, beta);
      const y3 = applyClaheChannel(Y, w, h, clip, tile);
      lums = [Y, y1, y2, y3];
      imgs = [
        idata,
        yuvToRgbImageData(y1, U, V, w, h),
        yuvToRgbImageData(y2, U, V, w, h),
        yuvToRgbImageData(y3, U, V, w, h),
      ];
    }

    const barColors = ["#0A84FF", "#FF9F0A", "#30D158", "#FF375F"];
    const names = ["Original", "Global Hist Eq", "Linear Stretch", "CLAHE"];
    const rows = [];
    for (let i = 0; i < 4; i++) {
      drawImageDataToCanvas(el(`#l3-i${i}`), imgs[i]);
      drawHistCdfChart(el(`#l3-h${i}`), lums[i], barColors[i]);
      const st = computeChannelStats(lums[i]);
      rows.push([
        names[i],
        st.mean.toFixed(2),
        st.std.toFixed(2),
        `[${st.minV}, ${st.maxV}]`,
        st.entropy.toFixed(3),
      ]);
    }

    el("#l3-telemetry").innerHTML = renderTelemetryHtml(
      [
        ["Active Input", customImg ? activeLabel : mode === "gray" ? "lab3_low_contrast.png" : "lab3_color_low_contrast.png"],
        ["Mode", mode === "gray" ? "Grayscale" : "Color (YUV Luminance)"],
        ["Resolution", `${w} × ${h}`],
        ["CLAHE", `clip=${clip}, grid=${tile}×${tile}`],
      ],
      accent
    );

    el("#l3-table").innerHTML = renderTableHtml(
      ["Method", "Mean Luminance", "Contrast (Std Dev)", "Min–Max Range", "Entropy (bits/px)"],
      rows
    );
  }

  container.querySelectorAll("#l3-mode-tabs .seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#l3-mode-tabs .seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      mode = btn.dataset.mode;
      run();
    });
  });
  ["#l3-lo", "#l3-hi", "#l3-a", "#l3-b", "#l3-clip", "#l3-tile"].forEach((s) => el(s).addEventListener("input", run));
  bindFileUploader(el("#l3-upload"), (img, label) => {
    customImg = img;
    activeLabel = label;
    run();
  });

  [bundledGray, bundledColor] = await Promise.all([
    loadImage("assets/samples/lab3_low_contrast.png"),
    loadImage("assets/samples/lab3_color_low_contrast.png"),
  ]);
  run();
}
