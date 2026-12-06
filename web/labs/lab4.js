// Lab 4: SURF, U-SURF, SIFT & ORB Feature Detection and Matching
import {
  LAB_BY_ID,
  bindFileUploader,
  imageToImageData,
  loadImage,
  renderKpisHtml,
  renderLabChrome,
  renderQaHtml,
  renderTableHtml,
  renderTelemetryHtml,
} from "../utils/ui_kit.js";
import { detectORB, detectSIFT, detectSURF, matchDescriptors, toGrayscale } from "../utils/cv_core.js";

function drawRichKeypoints(canvas, imgData, kps, color = "#FF9F0A") {
  canvas.width = imgData.width;
  canvas.height = imgData.height;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(imgData, 0, 0);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  for (let i = 0; i < kps.length; i++) {
    const kp = kps[i];
    const r = Math.max(4, kp.size * 0.45);
    ctx.beginPath();
    ctx.arc(kp.x, kp.y, r, 0, Math.PI * 2);
    ctx.stroke();
    const rad = (kp.angle * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(kp.x, kp.y);
    ctx.lineTo(kp.x + Math.cos(rad) * r, kp.y + Math.sin(rad) * r);
    ctx.stroke();
  }
}

function drawMatchesCanvas(canvas, img1, kps1, img2, kps2, matches, maxDraw = 40) {
  const w = img1.width + img2.width;
  const h = Math.max(img1.height, img2.height);
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#0b0e14";
  ctx.fillRect(0, 0, w, h);
  ctx.putImageData(img1, 0, 0);
  ctx.putImageData(img2, img1.width, 0);

  const count = Math.min(maxDraw, matches.length);
  const palette = ["#0A84FF", "#30D158", "#FF9F0A", "#BF5AF2", "#FF375F", "#64D2FF"];
  ctx.lineWidth = 1.6;
  for (let m = 0; m < count; m++) {
    const p1 = kps1[matches[m].i];
    const p2 = kps2[matches[m].j];
    const col = palette[m % palette.length];
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(img1.width + p2.x, p2.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(p1.x, p1.y, 3.5, 0, Math.PI * 2);
    ctx.arc(img1.width + p2.x, p2.y, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

export async function mountLab4(container, appCtx) {
  const accent = LAB_BY_ID.lab_04.accent;
  const objectiveHtml = `
    <p><strong>Objective:</strong> Implement Multi-Scale Determinant-of-Hessian + 64-D Haar Wavelet <b>SURF</b> (and upright <b>U-SURF</b>), draw rich keypoints with scale and orientation rays, match features via Lowe's Ratio Test, and benchmark against <b>SIFT</b> (128-D DoG) and <b>ORB</b> (256-bit FAST+BRIEF).</p>
  `;

  container.innerHTML = `
    ${renderLabChrome("lab_04", objectiveHtml, appCtx)}
    <details class="glass-drawer">
      <summary>Input Image Pair (Reference Object &amp; Target Scene)</summary>
      <div class="drawer-body">
        <div class="control-grid-2">
          <div class="file-drop"><span>Reference Object</span><input type="file" id="l4-up1" accept="image/*" /></div>
          <div class="file-drop"><span>Target Scene</span><input type="file" id="l4-up2" accept="image/*" /></div>
        </div>
      </div>
    </details>

    <div class="glass-panel" style="margin-bottom:14px;">
      <div class="section-label">Detector &amp; Matcher Control Deck</div>
      <div class="control-grid-3" style="align-items:center;">
        <div class="ctrl-field"><div class="ctrl-label"><span>SURF Hessian Threshold</span><span class="ctrl-val" id="l4-vh">400</span></div><input type="range" id="l4-hess" min="50" max="1800" step="50" value="400" /></div>
        <label class="check-row"><input type="checkbox" id="l4-upright" /> <span>Enable U-SURF Mode (Upright, No Rotation Invariance)</span></label>
        <div class="ctrl-field"><div class="ctrl-label"><span>Lowe's Ratio Threshold</span><span class="ctrl-val" id="l4-vr">0.75</span></div><input type="range" id="l4-ratio" min="0.55" max="0.95" step="0.05" value="0.75" /></div>
      </div>
    </div>

    <div id="l4-telemetry"></div>
    <div id="l4-kpis"></div>

    <div class="seg-tabs" id="l4-tabs">
      <button class="seg-tab active" data-tab="kp">Rich Keypoints</button>
      <button class="seg-tab" data-tab="surf">SURF Matches</button>
      <button class="seg-tab" data-tab="sift">SIFT Matches</button>
      <button class="seg-tab" data-tab="orb">ORB Matches</button>
      <button class="seg-tab" data-tab="bench">Benchmark Table</button>
    </div>

    <div id="l4-pane-kp" class="glass-panel">
      <div class="canvas-grid-2">
        <div class="canvas-card"><canvas id="l4-kp1"></canvas><div class="canvas-caption" id="l4-cap1">Reference Keypoints</div></div>
        <div class="canvas-card"><canvas id="l4-kp2"></canvas><div class="canvas-caption" id="l4-cap2">Target Scene Keypoints</div></div>
      </div>
    </div>
    <div id="l4-pane-surf" class="glass-panel" style="display:none;"><div class="canvas-card"><canvas id="l4-msurf"></canvas><div class="canvas-caption" id="l4-cm-surf">SURF Matches</div></div></div>
    <div id="l4-pane-sift" class="glass-panel" style="display:none;"><div class="canvas-card"><canvas id="l4-msift"></canvas><div class="canvas-caption" id="l4-cm-sift">SIFT Matches</div></div></div>
    <div id="l4-pane-orb" class="glass-panel" style="display:none;"><div class="canvas-card"><canvas id="l4-morb"></canvas><div class="canvas-caption" id="l4-cm-orb">ORB Matches</div></div></div>
    <div id="l4-pane-bench" class="glass-panel" style="display:none;">
      <div class="section-label">SURF vs. U-SURF vs. SIFT vs. ORB Performance</div>
      <div id="l4-bench-table"></div>
    </div>

    ${renderQaHtml(
      "Required Post-Lab Questions Answered",
      [
        ["What effect does changing the Hessian threshold have on keypoint count?", "Higher <code>hessianThreshold</code> strictly filters weak Determinant-of-Hessian responses, sharply reducing keypoint count to only the strongest blob landmarks; lower thresholds capture finer texture details along with more background clutter."],
        ["What are SURF descriptors used for, and why are they important?", "Each 64-D float vector aggregates Haar wavelet responses <code>[Σdx, Σdy, Σ|dx|, Σ|dy|]</code> over a <code>4×4</code> oriented patch, creating a scale-, rotation-, and illumination-invariant signature for cross-view matching, homography, and tracking."],
        ["How does SURF compare to SIFT and ORB in detection and speed?", "<b>SIFT (128-D float):</b> Highest sub-pixel accuracy and scale invariance, slowest runtime. <b>SURF (64-D float):</b> Faster integral-image Hessian approximation with strong repeatability. <b>ORB (256-bit binary):</b> Orders of magnitude faster via Hamming XOR distance and patent-free, ideal for real-time SLAM."],
      ],
      accent
    )}
  `;

  const el = (id) => container.querySelector(id);
  container.querySelectorAll("#l4-tabs .seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#l4-tabs .seg-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ["kp", "surf", "sift", "orb", "bench"].forEach((t) => {
        el(`#l4-pane-${t}`).style.display = btn.dataset.tab === t ? "" : "none";
      });
    });
  });

  let imgData1 = null,
    imgData2 = null;
  let gray1 = null,
    gray2 = null;
  let label1 = "lab4_object_ref.png",
    label2 = "lab4_scene_target.png";

  function run() {
    if (!gray1 || !gray2) return;
    const hess = Number(el("#l4-hess").value);
    const upright = el("#l4-upright").checked;
    const ratio = Number(el("#l4-ratio").value);
    el("#l4-vh").textContent = hess;
    el("#l4-vr").textContent = ratio.toFixed(2);

    const t0 = performance.now();
    const s1 = detectSURF(gray1, imgData1.width, imgData1.height, hess, upright);
    const s2 = detectSURF(gray2, imgData2.width, imgData2.height, hess, upright);
    const surfDetMs = performance.now() - t0;
    const tm0 = performance.now();
    const surfM = matchDescriptors(s1, s2, ratio);
    const surfMatchMs = performance.now() - tm0;

    // Opposite mode for table comparison
    const tAlt = performance.now();
    const a1 = detectSURF(gray1, imgData1.width, imgData1.height, hess, !upright);
    const a2 = detectSURF(gray2, imgData2.width, imgData2.height, hess, !upright);
    const altDetMs = performance.now() - tAlt;
    const altM = matchDescriptors(a1, a2, ratio);

    // SIFT
    const t1 = performance.now();
    const f1 = detectSIFT(gray1, imgData1.width, imgData1.height);
    const f2 = detectSIFT(gray2, imgData2.width, imgData2.height);
    const siftDetMs = performance.now() - t1;
    const tm1 = performance.now();
    const siftM = matchDescriptors(f1, f2, ratio);
    const siftMatchMs = performance.now() - tm1;

    // ORB
    const t2 = performance.now();
    const o1 = detectORB(gray1, imgData1.width, imgData1.height);
    const o2 = detectORB(gray2, imgData2.width, imgData2.height);
    const orbDetMs = performance.now() - t2;
    const tm2 = performance.now();
    const orbM = matchDescriptors(o1, o2, ratio);
    const orbMatchMs = performance.now() - tm2;

    drawRichKeypoints(el("#l4-kp1"), imgData1, s1.keypoints, accent);
    drawRichKeypoints(el("#l4-kp2"), imgData2, s2.keypoints, accent);
    el("#l4-cap1").textContent = `Reference Keypoints (${s1.keypoints.length} detected)`;
    el("#l4-cap2").textContent = `Target Scene Keypoints (${s2.keypoints.length} detected)`;

    drawMatchesCanvas(el("#l4-msurf"), imgData1, s1.keypoints, imgData2, s2.keypoints, surfM);
    drawMatchesCanvas(el("#l4-msift"), imgData1, f1.keypoints, imgData2, f2.keypoints, siftM);
    drawMatchesCanvas(el("#l4-morb"), imgData1, o1.keypoints, imgData2, o2.keypoints, orbM);
    el("#l4-cm-surf").textContent = `${upright ? "U-SURF" : "SURF"} Matches (${surfM.length} Lowe ratio matches, top 40 shown)`;
    el("#l4-cm-sift").textContent = `SIFT Matches (${siftM.length} Lowe ratio matches, top 40 shown)`;
    el("#l4-cm-orb").textContent = `ORB Matches (${orbM.length} Lowe ratio matches, top 40 shown)`;

    el("#l4-telemetry").innerHTML = renderTelemetryHtml(
      [
        ["SURF Engine", "Client-Side DoH + 64-D Haar"],
        ["Pair", `${label1} vs. ${label2}`],
        ["Mode", upright ? "U-SURF (Upright)" : "Standard SURF (Rotation-Invariant)"],
      ],
      accent
    );

    el("#l4-kpis").innerHTML = renderKpisHtml(
      [
        ["SURF Keypoints (Ref)", s1.keypoints.length.toLocaleString(), `Hessian ≥ ${hess}`],
        ["SURF Keypoints (Scene)", s2.keypoints.length.toLocaleString(), "Rich Scale & Angle"],
        ["SURF Good Matches", surfM.length.toLocaleString(), `Lowe Ratio ≤ ${ratio.toFixed(2)}`],
        ["SIFT / ORB Matches", `${siftM.length} / ${orbM.length}`, "Cross-Algorithm Benchmark"],
      ],
      accent
    );

    const activeName = upright ? "U-SURF (Upright)" : "SURF (Rotation-Invariant)";
    const altName = upright ? "SURF (Rotation-Invariant)" : "U-SURF (Upright)";
    el("#l4-bench-table").innerHTML = renderTableHtml(
      ["Algorithm", "Keypoints (Ref)", "Keypoints (Scene)", "Descriptor", "Detect (ms)", "Match (ms)", "Good Matches"],
      [
        [activeName, s1.keypoints.length, s2.keypoints.length, "64-D Float32 (Haar)", surfDetMs.toFixed(1), surfMatchMs.toFixed(1), surfM.length],
        [altName, a1.keypoints.length, a2.keypoints.length, "64-D Float32 (Haar)", altDetMs.toFixed(1), surfMatchMs.toFixed(1), altM.length],
        ["SIFT (DoG)", f1.keypoints.length, f2.keypoints.length, "128-D Float32", siftDetMs.toFixed(1), siftMatchMs.toFixed(1), siftM.length],
        ["ORB (FAST+BRIEF)", o1.keypoints.length, o2.keypoints.length, "256-bit Binary", orbDetMs.toFixed(1), orbMatchMs.toFixed(1), orbM.length],
      ]
    );
  }

  bindFileUploader(el("#l4-up1"), (img, lbl) => {
    imgData1 = imageToImageData(img, 360);
    gray1 = toGrayscale(imgData1);
    label1 = lbl;
    run();
  });
  bindFileUploader(el("#l4-up2"), (img, lbl) => {
    imgData2 = imageToImageData(img, 540);
    gray2 = toGrayscale(imgData2);
    label2 = lbl;
    run();
  });
  ["#l4-hess", "#l4-upright", "#l4-ratio"].forEach((s) => el(s).addEventListener("input", run));

  const [i1, i2] = await Promise.all([
    loadImage("assets/samples/lab4_object_ref.png"),
    loadImage("assets/samples/lab4_scene_target.png"),
  ]);
  imgData1 = imageToImageData(i1, 320);
  imgData2 = imageToImageData(i2, 540);
  gray1 = toGrayscale(imgData1);
  gray2 = toGrayscale(imgData2);
  run();
}
