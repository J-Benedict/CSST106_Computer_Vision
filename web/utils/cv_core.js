// High-performance client-side Computer Vision library for CSST106 github.io

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function toGrayscale(imgData) {
  const { width: w, height: h, data } = imgData;
  const gray = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    gray[i] = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
  }
  return gray;
}

// Separable 1D Gaussian blur on Uint8Array grayscale
export function gaussianBlurGray(gray, w, h, ksize = 3) {
  const k = ksize % 2 === 1 ? ksize : ksize + 1;
  if (k <= 1) return new Uint8Array(gray);
  const r = (k - 1) >> 1;
  const sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
  const kernel = new Float32Array(k);
  let sum = 0;
  for (let i = -r; i <= r; i++) {
    const val = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + r] = val;
    sum += val;
  }
  for (let i = 0; i < k; i++) kernel[i] /= sum;

  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const sx = clamp(x + i, 0, w - 1);
        acc += gray[row + sx] * kernel[i + r];
      }
      tmp[row + x] = acc;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const sy = clamp(y + i, 0, h - 1);
        acc += tmp[sy * w + x] * kernel[i + r];
      }
      out[y * w + x] = clamp(Math.round(acc), 0, 255);
    }
  }
  return out;
}

// ---------------- LAB 2: SOBEL & CANNY ----------------
export function computeSobel(gray, w, h, ksize = 3) {
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  const mag = new Float32Array(w * h);
  const sxU8 = new Uint8Array(w * h);
  const syU8 = new Uint8Array(w * h);
  const combU8 = new Uint8Array(w * h);

  // Use 3x3 Sobel or scaled 5x5 approximation for larger ksize
  const scale = ksize >= 5 ? 0.5 : 1.0;
  let maxMag = 0;
  let sumMag = 0;

  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      let dx, dy;
      if (ksize === 1) {
        dx = gray[r1 + x + 1] - gray[r1 + x - 1];
        dy = gray[r2 + x] - gray[r0 + x];
      } else {
        dx =
          -gray[r0 + x - 1] +
          gray[r0 + x + 1] -
          2 * gray[r1 + x - 1] +
          2 * gray[r1 + x + 1] -
          gray[r2 + x - 1] +
          gray[r2 + x + 1];
        dy =
          -gray[r0 + x - 1] -
          2 * gray[r0 + x] -
          gray[r0 + x + 1] +
          gray[r2 + x - 1] +
          2 * gray[r2 + x] +
          gray[r2 + x + 1];
      }
      const idx = r1 + x;
      gx[idx] = dx;
      gy[idx] = dy;
      const m = Math.hypot(dx, dy);
      mag[idx] = m;
      if (m > maxMag) maxMag = m;
      sumMag += m;
      sxU8[idx] = clamp(Math.round(Math.abs(dx) * scale), 0, 255);
      syU8[idx] = clamp(Math.round(Math.abs(dy) * scale), 0, 255);
    }
  }
  const invMax = maxMag > 1e-6 ? 255.0 / maxMag : 0;
  let activeCount = 0;
  for (let i = 0; i < w * h; i++) {
    const v = clamp(Math.round(mag[i] * invMax), 0, 255);
    combU8[i] = v;
    if (v >= 50) activeCount++;
  }
  return {
    gx,
    gy,
    mag,
    sobelxU8: sxU8,
    sobelyU8: syU8,
    combinedU8: combU8,
    maxMag,
    meanMag: sumMag / (w * h),
    activeCount,
  };
}

export function computeCanny(gray, w, h, lowThresh = 100, highThresh = 200) {
  const { gx, gy, mag } = computeSobel(gray, w, h, 3);
  const nms = new Float32Array(w * h);

  // Non-Maximum Suppression along quantized gradient angle
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const m = mag[idx];
      if (m < lowThresh * 0.5) continue;
      let angle = (Math.atan2(gy[idx], gx[idx]) * 180) / Math.PI;
      if (angle < 0) angle += 180;

      let m1 = 0,
        m2 = 0;
      if ((angle >= 0 && angle < 22.5) || (angle >= 157.5 && angle <= 180)) {
        m1 = mag[idx - 1];
        m2 = mag[idx + 1];
      } else if (angle >= 22.5 && angle < 67.5) {
        m1 = mag[(y - 1) * w + x + 1];
        m2 = mag[(y + 1) * w + x - 1];
      } else if (angle >= 67.5 && angle < 112.5) {
        m1 = mag[(y - 1) * w + x];
        m2 = mag[(y + 1) * w + x];
      } else {
        m1 = mag[(y - 1) * w + x - 1];
        m2 = mag[(y + 1) * w + x + 1];
      }
      if (m >= m1 && m >= m2) nms[idx] = m;
    }
  }

  // Dual-threshold hysteresis via BFS queue
  const edges = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  let head = 0,
    tail = 0;

  for (let i = 0; i < w * h; i++) {
    if (nms[i] >= highThresh) {
      edges[i] = 255;
      queue[tail++] = i;
    }
  }

  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % w;
    const cy = (cur - cx) / w;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = cy + dy;
      if (ny < 1 || ny >= h - 1) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = cx + dx;
        if (nx < 1 || nx >= w - 1) continue;
        const nIdx = ny * w + nx;
        if (edges[nIdx] === 0 && nms[nIdx] >= lowThresh) {
          edges[nIdx] = 255;
          queue[tail++] = nIdx;
        }
      }
    }
  }

  let count = 0;
  for (let i = 0; i < w * h; i++) if (edges[i] > 0) count++;
  return { edges, count };
}

// ---------------- LAB 3: HISTOGRAM, LINEAR STRETCH & CLAHE ----------------
export function computeHistCdf(channel) {
  const hist = new Uint32Array(256);
  for (let i = 0; i < channel.length; i++) hist[channel[i]]++;
  const cdf = new Float32Array(256);
  let acc = 0;
  const total = channel.length || 1;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    cdf[i] = acc / total;
  }
  return { hist, cdf };
}

export function computeChannelStats(channel) {
  const { hist } = computeHistCdf(channel);
  const n = channel.length || 1;
  let sum = 0,
    minV = 255,
    maxV = 0;
  for (let i = 0; i < n; i++) {
    const v = channel[i];
    sum += v;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const diff = channel[i] - mean;
    varSum += diff * diff;
  }
  const std = Math.sqrt(varSum / n);
  let entropy = 0;
  for (let i = 0; i < 256; i++) {
    if (hist[i] > 0) {
      const p = hist[i] / n;
      entropy -= p * Math.log2(p);
    }
  }
  return { mean, std, minV, maxV, entropy };
}

export function equalizeHistChannel(channel) {
  const { hist } = computeHistCdf(channel);
  let cdfMin = 0;
  let acc = 0;
  const lut = new Uint8Array(256);
  const total = channel.length;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (cdfMin === 0 && acc > 0) cdfMin = acc;
    lut[i] = total > cdfMin ? clamp(Math.round(((acc - cdfMin) / (total - cdfMin)) * 255), 0, 255) : i;
  }
  const out = new Uint8Array(total);
  for (let i = 0; i < total; i++) out[i] = lut[channel[i]];
  return out;
}

export function linearStretchChannel(channel, pLow = 2, pHigh = 98, alpha = 1.0, beta = 0) {
  const { hist } = computeHistCdf(channel);
  const n = channel.length;
  const targetLo = (pLow / 100) * n;
  const targetHi = (pHigh / 100) * n;
  let lo = 0,
    hi = 255,
    acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= targetLo) {
      lo = i;
      break;
    }
  }
  acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= targetHi) {
      hi = i;
      break;
    }
  }
  const span = Math.max(1, hi - lo);
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const s = clamp(((channel[i] - lo) * 255.0) / span, 0, 255);
    out[i] = clamp(Math.round(alpha * s + beta), 0, 255);
  }
  return out;
}

// Tile-based Bilinear Contrast Limited Adaptive Histogram Equalization (CLAHE)
export function applyClaheChannel(channel, w, h, clipLimit = 2.5, tileGrid = 8) {
  const gx = Math.max(2, tileGrid);
  const gy = Math.max(2, tileGrid);
  const tileW = w / gx;
  const tileH = h / gy;
  const luts = new Array(gx * gy);

  for (let ty = 0; ty < gy; ty++) {
    const y0 = Math.floor(ty * tileH);
    const y1 = ty === gy - 1 ? h : Math.floor((ty + 1) * tileH);
    for (let tx = 0; tx < gx; tx++) {
      const x0 = Math.floor(tx * tileW);
      const x1 = tx === gx - 1 ? w : Math.floor((tx + 1) * tileW);
      const hist = new Float32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * w;
        for (let x = x0; x < x1; x++) {
          hist[channel[row + x]]++;
          count++;
        }
      }
      const limit = Math.max(1, (clipLimit * count) / 256.0);
      let excess = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > limit) {
          excess += hist[i] - limit;
          hist[i] = limit;
        }
      }
      const redist = excess / 256.0;
      const lut = new Uint8Array(256);
      let cdf = 0;
      for (let i = 0; i < 256; i++) {
        cdf += hist[i] + redist;
        lut[i] = clamp(Math.round((cdf / (count || 1)) * 255), 0, 255);
      }
      luts[ty * gx + tx] = lut;
    }
  }

  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) / tileH - 0.5;
    const ty0 = clamp(Math.floor(fy), 0, gy - 1);
    const ty1 = clamp(ty0 + 1, 0, gy - 1);
    const wy = clamp(fy - ty0, 0, 1);

    for (let x = 0; x < w; x++) {
      const fx = (x + 0.5) / tileW - 0.5;
      const tx0 = clamp(Math.floor(fx), 0, gx - 1);
      const tx1 = clamp(tx0 + 1, 0, gx - 1);
      const wx = clamp(fx - tx0, 0, 1);

      const v = channel[y * w + x];
      const v00 = luts[ty0 * gx + tx0][v];
      const v10 = luts[ty0 * gx + tx1][v];
      const v01 = luts[ty1 * gx + tx0][v];
      const v11 = luts[ty1 * gx + tx1][v];
      const top = v00 * (1 - wx) + v10 * wx;
      const bot = v01 * (1 - wx) + v11 * wx;
      out[y * w + x] = clamp(Math.round(top * (1 - wy) + bot * wy), 0, 255);
    }
  }
  return out;
}

export function rgbToYuvSplit(imgData) {
  const n = imgData.width * imgData.height;
  const d = imgData.data;
  const Y = new Uint8Array(n);
  const U = new Float32Array(n);
  const V = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const r = d[p],
      g = d[p + 1],
      b = d[p + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    Y[i] = clamp(Math.round(y), 0, 255);
    U[i] = -0.14713 * r - 0.28886 * g + 0.436 * b;
    V[i] = 0.615 * r - 0.51499 * g - 0.10001 * b;
  }
  return { Y, U, V };
}

export function yuvToRgbImageData(Y, U, V, w, h) {
  const out = new ImageData(w, h);
  const d = out.data;
  for (let i = 0; i < w * h; i++) {
    const y = Y[i],
      u = U[i],
      v = V[i];
    const p = i * 4;
    d[p] = clamp(Math.round(y + 1.13983 * v), 0, 255);
    d[p + 1] = clamp(Math.round(y - 0.39465 * u - 0.5806 * v), 0, 255);
    d[p + 2] = clamp(Math.round(y + 2.03211 * u), 0, 255);
    d[p + 3] = 255;
  }
  return out;
}

// ---------------- LAB 4: SURF / U-SURF / SIFT-DoG / ORB ----------------
function blurFloat(src, w, h, sigma) {
  const r = Math.max(1, Math.round(2.0 * sigma));
  const k = 2 * r + 1;
  const kernel = new Float32Array(k);
  let sum = 0;
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + r] = v;
    sum += v;
  }
  for (let i = 0; i < k; i++) kernel[i] /= sum;
  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) acc += src[row + clamp(x + i, 0, w - 1)] * kernel[i + r];
      tmp[row + x] = acc;
    }
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) acc += tmp[clamp(y + i, 0, h - 1) * w + x] * kernel[i + r];
      out[y * w + x] = acc;
    }
  }
  return out;
}

function extractHaarDescriptors(grayF, w, h, kps, upright = false, descDim = 64) {
  const dxMap = new Float32Array(w * h);
  const dyMap = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w,
      r1 = y * w,
      r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      dxMap[r1 + x] = grayF[r1 + x + 1] - grayF[r1 + x - 1];
      dyMap[r1 + x] = grayF[r2 + x] - grayF[r0 + x];
    }
  }

  const descs = new Float32Array(kps.length * descDim);
  const subCenters = [-4.5, -1.5, 1.5, 4.5];
  const sampleOff = [-1.0, 0.0, 1.0];

  for (let k = 0; k < kps.length; k++) {
    const kp = kps[k];
    let angleRad = 0;
    if (!upright) {
      const win = Math.max(4, Math.round(3 * kp.sigma));
      let sdx = 0,
        sdy = 0;
      const x0 = Math.max(1, Math.round(kp.x) - win);
      const x1 = Math.min(w - 2, Math.round(kp.x) + win);
      const y0 = Math.max(1, Math.round(kp.y) - win);
      const y1 = Math.min(h - 2, Math.round(kp.y) + win);
      for (let yy = y0; yy <= y1; yy++) {
        for (let xx = x0; xx <= x1; xx++) {
          sdx += dxMap[yy * w + xx];
          sdy += dyMap[yy * w + xx];
        }
      }
      angleRad = Math.atan2(sdy, sdx);
    }
    kp.angle = ((angleRad * 180) / Math.PI + 360) % 360;
    const cosA = Math.cos(angleRad);
    const sinA = Math.sin(angleRad);
    const base = k * descDim;
    let dIdx = 0;

    for (let sy = 0; sy < 4; sy++) {
      for (let sx = 0; sx < 4; sx++) {
        let sumX = 0,
          sumY = 0,
          sumAbsX = 0,
          sumAbsY = 0;
        let sumPosX = 0,
          sumNegX = 0,
          sumPosY = 0,
          sumNegY = 0;
        for (let oy = 0; oy < 3; oy++) {
          const v = subCenters[sy] + sampleOff[oy];
          for (let ox = 0; ox < 3; ox++) {
            const u = subCenters[sx] + sampleOff[ox];
            const px = clamp(Math.round(kp.x + kp.sigma * (u * cosA - v * sinA)), 0, w - 1);
            const py = clamp(Math.round(kp.y + kp.sigma * (u * sinA + v * cosA)), 0, h - 1);
            const gx = dxMap[py * w + px];
            const gy = dyMap[py * w + px];
            const rx = gx * cosA + gy * sinA;
            const ry = -gx * sinA + gy * cosA;
            sumX += rx;
            sumY += ry;
            sumAbsX += Math.abs(rx);
            sumAbsY += Math.abs(ry);
            if (descDim === 128) {
              if (rx > 0) sumPosX += rx;
              else sumNegX -= rx;
              if (ry > 0) sumPosY += ry;
              else sumNegY -= ry;
            }
          }
        }
        descs[base + dIdx++] = sumX;
        descs[base + dIdx++] = sumY;
        descs[base + dIdx++] = sumAbsX;
        descs[base + dIdx++] = sumAbsY;
        if (descDim === 128) {
          descs[base + dIdx++] = sumPosX;
          descs[base + dIdx++] = sumNegX;
          descs[base + dIdx++] = sumPosY;
          descs[base + dIdx++] = sumNegY;
        }
      }
    }
    let norm = 1e-7;
    for (let i = 0; i < descDim; i++) norm += descs[base + i] * descs[base + i];
    norm = Math.sqrt(norm);
    for (let i = 0; i < descDim; i++) descs[base + i] /= norm;
  }
  return descs;
}

export function detectSURF(gray, w, h, hessianThreshold = 400, upright = false, maxKps = 400) {
  const grayF = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) grayF[i] = gray[i] / 255.0;
  const scales = [1.4, 2.2, 3.2, 4.6];
  const respPyr = scales.map((sigma) => {
    const b = blurFloat(grayF, w, h, sigma);
    const det = new Float32Array(w * h);
    const s2 = sigma * sigma;
    for (let y = 2; y < h - 2; y++) {
      const r0 = (y - 1) * w,
        r1 = y * w,
        r2 = (y + 1) * w;
      for (let x = 2; x < w - 2; x++) {
        const lxx = (b[r1 + x - 1] - 2 * b[r1 + x] + b[r1 + x + 1]) * s2;
        const lyy = (b[r0 + x] - 2 * b[r1 + x] + b[r2 + x]) * s2;
        const lxy = 0.25 * (b[r2 + x + 1] - b[r2 + x - 1] - b[r0 + x + 1] + b[r0 + x - 1]) * s2;
        const v = lxx * lyy - 0.81 * lxy * lxy;
        det[r1 + x] = v > 0 ? v * 220000.0 : 0;
      }
    }
    return det;
  });

  const kps = [];
  for (let s = 0; s < scales.length; s++) {
    const cur = respPyr[s];
    for (let y = 10; y < h - 10; y++) {
      for (let x = 10; x < w - 10; x++) {
        const idx = y * w + x;
        const val = cur[idx];
        if (val < hessianThreshold) continue;
        let isMax = true;
        for (let dy = -1; dy <= 1 && isMax; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            if (cur[(y + dy) * w + x + dx] > val) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax && s > 0 && respPyr[s - 1][idx] > val) isMax = false;
        if (isMax && s < scales.length - 1 && respPyr[s + 1][idx] > val) isMax = false;
        if (isMax) {
          kps.push({ x, y, sigma: scales[s], size: scales[s] * 7.5, angle: 0, response: val });
        }
      }
    }
  }
  kps.sort((a, b) => b.response - a.response);
  const top = kps.slice(0, maxKps);
  const descs = extractHaarDescriptors(grayF, w, h, top, upright, 64);
  return { keypoints: top, descriptors: descs, dim: 64 };
}

export function detectSIFT(gray, w, h, maxKps = 450) {
  const grayF = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) grayF[i] = gray[i] / 255.0;
  const sigmas = [1.2, 1.8, 2.7, 4.0, 5.8];
  const blurred = sigmas.map((s) => blurFloat(grayF, w, h, s));
  const dogs = [];
  for (let i = 0; i < blurred.length - 1; i++) {
    const d = new Float32Array(w * h);
    for (let j = 0; j < w * h; j++) d[j] = Math.abs(blurred[i + 1][j] - blurred[i][j]);
    dogs.push(d);
  }
  const kps = [];
  for (let s = 0; s < dogs.length; s++) {
    const cur = dogs[s];
    for (let y = 10; y < h - 10; y++) {
      for (let x = 10; x < w - 10; x++) {
        const idx = y * w + x;
        const v = cur[idx];
        if (v < 0.032) continue;
        let ok = true;
        for (let dy = -1; dy <= 1 && ok; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            if (cur[(y + dy) * w + x + dx] > v) {
              ok = false;
              break;
            }
          }
        }
        if (ok && s > 0 && dogs[s - 1][idx] > v) ok = false;
        if (ok && s < dogs.length - 1 && dogs[s + 1][idx] > v) ok = false;
        if (ok) kps.push({ x, y, sigma: sigmas[s + 1], size: sigmas[s + 1] * 7.0, angle: 0, response: v });
      }
    }
  }
  kps.sort((a, b) => b.response - a.response);
  const top = kps.slice(0, maxKps);
  const descs = extractHaarDescriptors(grayF, w, h, top, false, 128);
  return { keypoints: top, descriptors: descs, dim: 128 };
}

// Fast FAST-9 + Rotated Binary BRIEF (256-bit) ORB detector
const BRIEF_PAIRS = (() => {
  const pairs = new Int8Array(256 * 4);
  let seed = 1062026;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 4294967296) * 2 - 1;
  };
  for (let i = 0; i < 256; i++) {
    pairs[i * 4 + 0] = Math.round(rand() * 11);
    pairs[i * 4 + 1] = Math.round(rand() * 11);
    pairs[i * 4 + 2] = Math.round(rand() * 11);
    pairs[i * 4 + 3] = Math.round(rand() * 11);
  }
  return pairs;
})();

const CIRCLE16 = [
  [0, -3], [1, -3], [2, -2], [3, -1],
  [3, 0], [3, 1], [2, 2], [1, 3],
  [0, 3], [-1, 3], [-2, 2], [-3, 1],
  [-3, 0], [-3, -1], [-2, -2], [-1, -3],
];

export function detectORB(gray, w, h, maxKps = 500) {
  const blurred = gaussianBlurGray(gray, w, h, 3);
  const thresh = 22;
  const raw = [];
  for (let y = 14; y < h - 14; y += 2) {
    for (let x = 14; x < w - 14; x += 2) {
      const c = blurred[y * w + x];
      let bright = 0,
        dark = 0,
        score = 0;
      for (let i = 0; i < 16; i++) {
        const diff = blurred[(y + CIRCLE16[i][1]) * w + (x + CIRCLE16[i][0])] - c;
        if (diff > thresh) {
          bright++;
          score += diff;
        } else if (diff < -thresh) {
          dark++;
          score -= diff;
        }
      }
      if (bright >= 9 || dark >= 9) {
        // Compute intensity centroid orientation
        let m10 = 0,
          m01 = 0;
        for (let dy = -5; dy <= 5; dy++) {
          for (let dx = -5; dx <= 5; dx++) {
            const v = blurred[(y + dy) * w + (x + dx)];
            m10 += dx * v;
            m01 += dy * v;
          }
        }
        const angRad = Math.atan2(m01, m10);
        raw.push({
          x,
          y,
          sigma: 2.0,
          size: 16,
          angle: ((angRad * 180) / Math.PI + 360) % 360,
          angRad,
          response: score,
        });
      }
    }
  }
  raw.sort((a, b) => b.response - a.response);
  // Simple spatial suppression radius 5px
  const top = [];
  for (let i = 0; i < raw.length && top.length < maxKps; i++) {
    const p = raw[i];
    let near = false;
    for (let j = 0; j < top.length; j++) {
      if (Math.abs(top[j].x - p.x) < 5 && Math.abs(top[j].y - p.y) < 5) {
        near = true;
        break;
      }
    }
    if (!near) top.push(p);
  }
  // 256-bit packed into 8 Uint32 words per keypoint
  const descs = new Uint32Array(top.length * 8);
  for (let k = 0; k < top.length; k++) {
    const kp = top[k];
    const cosA = Math.cos(kp.angRad);
    const sinA = Math.sin(kp.angRad);
    for (let b = 0; b < 256; b++) {
      const x1 = BRIEF_PAIRS[b * 4 + 0];
      const y1 = BRIEF_PAIRS[b * 4 + 1];
      const x2 = BRIEF_PAIRS[b * 4 + 2];
      const y2 = BRIEF_PAIRS[b * 4 + 3];
      const px1 = clamp(Math.round(kp.x + x1 * cosA - y1 * sinA), 0, w - 1);
      const py1 = clamp(Math.round(kp.y + x1 * sinA + y1 * cosA), 0, h - 1);
      const px2 = clamp(Math.round(kp.x + x2 * cosA - y2 * sinA), 0, w - 1);
      const py2 = clamp(Math.round(kp.y + x2 * sinA + y2 * cosA), 0, h - 1);
      if (blurred[py1 * w + px1] < blurred[py2 * w + px2]) {
        descs[k * 8 + (b >>> 5)] |= 1 << (b & 31);
      }
    }
  }
  return { keypoints: top, descriptors: descs, binary: true };
}

function popcount32(x) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export function matchDescriptors(det1, det2, ratioThresh = 0.75) {
  const n1 = det1.keypoints.length;
  const n2 = det2.keypoints.length;
  if (n1 < 2 || n2 < 2) return [];
  const good = [];

  if (det1.binary) {
    const d1 = det1.descriptors;
    const d2 = det2.descriptors;
    for (let i = 0; i < n1; i++) {
      let best = 9999,
        second = 9999,
        bestJ = -1;
      const b1 = i * 8;
      for (let j = 0; j < n2; j++) {
        const b2 = j * 8;
        let dist = 0;
        for (let k = 0; k < 8; k++) dist += popcount32(d1[b1 + k] ^ d2[b2 + k]);
        if (dist < best) {
          second = best;
          best = dist;
          bestJ = j;
        } else if (dist < second) {
          second = dist;
        }
      }
      if (bestJ >= 0 && best < ratioThresh * second) {
        good.push({ i, j: bestJ, dist: best });
      }
    }
  } else {
    const dim = det1.dim;
    const d1 = det1.descriptors;
    const d2 = det2.descriptors;
    for (let i = 0; i < n1; i++) {
      let best = Infinity,
        second = Infinity,
        bestJ = -1;
      const b1 = i * dim;
      for (let j = 0; j < n2; j++) {
        const b2 = j * dim;
        let sq = 0;
        for (let k = 0; k < dim; k++) {
          const diff = d1[b1 + k] - d2[b2 + k];
          sq += diff * diff;
        }
        const dist = Math.sqrt(sq);
        if (dist < best) {
          second = best;
          best = dist;
          bestJ = j;
        } else if (dist < second) {
          second = dist;
        }
      }
      if (bestJ >= 0 && best < ratioThresh * second) {
        good.push({ i, j: bestJ, dist: best });
      }
    }
  }
  good.sort((a, b) => a.dist - b.dist);
  return good;
}

// ---------------- LAB 7: CLASSICAL SEGMENTATION & IoU ----------------
export function otsuThreshold(gray) {
  const { hist } = computeHistCdf(gray);
  const total = gray.length;
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];
  let sumB = 0,
    wB = 0,
    maxVar = -1,
    thresh = 127;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const varBetween = wB * wF * (mB - mF) * (mB - mF);
    if (varBetween > maxVar) {
      maxVar = varBetween;
      thresh = t;
    }
  }
  const mask = new Uint8Array(total);
  for (let i = 0; i < total; i++) mask[i] = gray[i] > thresh ? 255 : 0;
  return { thresh, mask };
}

// Fast Integral-Image Adaptive Mean & Gaussian-approx Thresholding
export function adaptiveThreshold(gray, w, h, blockSize = 105, cConst = -12, gaussian = false) {
  const src = gaussian ? gaussianBlurGray(gray, w, h, 9) : gray;
  const integral = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    for (let x = 0; x < w; x++) {
      rowSum += src[y * w + x];
      integral[(y + 1) * (w + 1) + (x + 1)] = integral[y * (w + 1) + (x + 1)] + rowSum;
    }
  }
  const r = Math.max(1, blockSize >> 1);
  const mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(w - 1, x + r);
      const area = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum =
        integral[(y1 + 1) * (w + 1) + (x1 + 1)] -
        integral[y0 * (w + 1) + (x1 + 1)] -
        integral[(y1 + 1) * (w + 1) + x0] +
        integral[y0 * (w + 1) + x0];
      const localThresh = sum / area - cConst;
      mask[y * w + x] = gray[y * w + x] > localThresh ? 255 : 0;
    }
  }
  return mask;
}

export function regionGrowing(gray, w, h, seedX, seedY, tau = 35) {
  const sx = clamp(Math.round(seedX), 0, w - 1);
  const sy = clamp(Math.round(seedY), 0, h - 1);
  const seedVal = gray[sy * w + sx];
  const mask = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  let head = 0,
    tail = 0;
  const start = sy * w + sx;
  mask[start] = 255;
  queue[tail++] = start;

  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % w;
    const cy = (cur - cx) / w;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = cy + dy;
      if (ny < 0 || ny >= h) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = cx + dx;
        if (nx < 0 || nx >= w) continue;
        const nIdx = ny * w + nx;
        if (mask[nIdx] === 0 && Math.abs(gray[nIdx] - seedVal) <= tau) {
          mask[nIdx] = 255;
          queue[tail++] = nIdx;
        }
      }
    }
  }
  return mask;
}

function morphOp(mask, w, h, radius, dilate = true) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let val = dilate ? 0 : 255;
      outer: for (let dy = -radius; dy <= radius; dy++) {
        const ny = clamp(y + dy, 0, h - 1);
        for (let dx = -radius; dx <= radius; dx++) {
          const nx = clamp(x + dx, 0, w - 1);
          const p = mask[ny * w + nx];
          if (dilate && p > 0) {
            val = 255;
            break outer;
          }
          if (!dilate && p === 0) {
            val = 0;
            break outer;
          }
        }
      }
      out[y * w + x] = val;
    }
  }
  return out;
}

// Distance Transform + Marker Watershed separating touching coins
export function watershedSegment(otsuMask, w, h, peakRatio = 0.42) {
  // Morphological opening
  const eroded = morphOp(otsuMask, w, h, 2, false);
  const opening = morphOp(eroded, w, h, 2, true);

  // Two-pass Chamfer Euclidean distance transform
  const dist = new Float32Array(w * h);
  const INF = 1e6;
  for (let i = 0; i < w * h; i++) dist[i] = opening[i] > 0 ? INF : 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (dist[i] === 0) continue;
      dist[i] = Math.min(
        dist[i],
        dist[i - 1] + 1,
        dist[i - w] + 1,
        dist[i - w - 1] + 1.414,
        dist[i - w + 1] + 1.414
      );
    }
  }
  let maxDist = 0;
  for (let y = h - 2; y >= 1; y--) {
    for (let x = w - 2; x >= 1; x--) {
      const i = y * w + x;
      if (dist[i] === 0) continue;
      dist[i] = Math.min(
        dist[i],
        dist[i + 1] + 1,
        dist[i + w] + 1,
        dist[i + w + 1] + 1.414,
        dist[i + w - 1] + 1.414
      );
      if (dist[i] > maxDist && dist[i] < INF) maxDist = dist[i];
    }
  }

  const distU8 = new Uint8Array(w * h);
  const fgThresh = peakRatio * maxDist;
  const sureFg = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    distU8[i] = maxDist > 0 ? clamp(Math.round((dist[i] / maxDist) * 255), 0, 255) : 0;
    if (dist[i] >= fgThresh && opening[i] > 0) sureFg[i] = 255;
  }

  // Connected components labeling on sure foreground
  const labels = new Int32Array(w * h);
  const queue = new Int32Array(w * h);
  let nextLbl = 2; // 1 = background, >=2 = distinct object instances
  for (let i = 0; i < w * h; i++) {
    if (sureFg[i] > 0 && labels[i] === 0) {
      let head = 0,
        tail = 0;
      labels[i] = nextLbl;
      queue[tail++] = i;
      while (head < tail) {
        const cur = queue[head++];
        const cx = cur % w,
          cy = (cur - cx) / w;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= w) continue;
            const ni = ny * w + nx;
            if (sureFg[ni] > 0 && labels[ni] === 0) {
              labels[ni] = nextLbl;
              queue[tail++] = ni;
            }
          }
        }
      }
      nextLbl++;
    }
  }

  // Priority-bucket Watershed expansion from distance peaks outward across opening mask
  const buckets = Array.from({ length: 256 }, () => []);
  for (let i = 0; i < w * h; i++) {
    if (labels[i] >= 2) buckets[255 - distU8[i]].push(i);
    else if (opening[i] === 0) labels[i] = 1;
  }

  const boundary = new Uint8Array(w * h);
  for (let b = 0; b < 256; b++) {
    const q = buckets[b];
    for (let qi = 0; qi < q.length; qi++) {
      const cur = q[qi];
      const lbl = labels[cur];
      const cx = cur % w,
        cy = (cur - cx) / w;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= w) continue;
          const ni = ny * w + nx;
          if (opening[ni] === 0) continue;
          if (labels[ni] === 0) {
            labels[ni] = lbl;
            buckets[Math.max(b, 255 - distU8[ni])].push(ni);
          } else if (labels[ni] >= 2 && labels[ni] !== lbl) {
            boundary[ni] = 255;
          }
        }
      }
    }
  }

  const fgMask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (labels[i] >= 2 && boundary[i] === 0) fgMask[i] = 255;
  }
  return {
    labels,
    boundary,
    fgMask,
    distU8,
    objectCount: Math.max(0, nextLbl - 2),
  };
}

// Edge-Based Segmentation (Canny + Morphological Closing + Flood-Fill Interior)
export function edgeBasedSegment(gray, w, h, cannyLow = 60, cannyHigh = 150) {
  const { edges } = computeCanny(gray, w, h, cannyLow, cannyHigh);
  const dilated = morphOp(edges, w, h, 3, true);
  const closed = morphOp(dilated, w, h, 2, false);

  // Exterior flood-fill from image border to identify background; interior = enclosed contours!
  const bg = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  let head = 0,
    tail = 0;
  const enqueue = (idx) => {
    if (closed[idx] === 0 && bg[idx] === 0) {
      bg[idx] = 255;
      queue[tail++] = idx;
    }
  };
  for (let x = 0; x < w; x++) {
    enqueue(x);
    enqueue((h - 1) * w + x);
  }
  for (let y = 0; y < h; y++) {
    enqueue(y * w);
    enqueue(y * w + (w - 1));
  }
  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % w,
      cy = (cur - cx) / w;
    if (cx > 0) enqueue(cur - 1);
    if (cx < w - 1) enqueue(cur + 1);
    if (cy > 0) enqueue(cur - w);
    if (cy < h - 1) enqueue(cur + w);
  }

  const filled = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    filled[i] = bg[i] === 0 ? 255 : 0;
  }
  // Count enclosed contour blobs
  const seen = new Uint8Array(w * h);
  let count = 0;
  for (let i = 0; i < w * h; i++) {
    if (filled[i] > 0 && seen[i] === 0) {
      let qh = 0,
        qt = 0;
      seen[i] = 1;
      queue[qt++] = i;
      while (qh < qt) {
        const cur = queue[qh++];
        const cx = cur % w,
          cy = (cur - cx) / w;
        if (cx > 0 && filled[cur - 1] > 0 && !seen[cur - 1]) {
          seen[cur - 1] = 1;
          queue[qt++] = cur - 1;
        }
        if (cx < w - 1 && filled[cur + 1] > 0 && !seen[cur + 1]) {
          seen[cur + 1] = 1;
          queue[qt++] = cur + 1;
        }
        if (cy > 0 && filled[cur - w] > 0 && !seen[cur - w]) {
          seen[cur - w] = 1;
          queue[qt++] = cur - w;
        }
        if (cy < h - 1 && filled[cur + w] > 0 && !seen[cur + w]) {
          seen[cur + w] = 1;
          queue[qt++] = cur + w;
        }
      }
      if (qt > 80) count++;
    }
  }
  return { cannyEdges: edges, filledMask: filled, contourCount: count };
}

export function computeSegMetrics(predMask, gtMask) {
  let inter = 0,
    uni = 0,
    predSum = 0,
    gtSum = 0,
    correct = 0;
  const n = predMask.length;
  for (let i = 0; i < n; i++) {
    const p = predMask[i] > 127;
    const g = gtMask[i] > 127;
    if (p) predSum++;
    if (g) gtSum++;
    if (p && g) inter++;
    if (p || g) uni++;
    if (p === g) correct++;
  }
  const iou = uni > 0 ? inter / uni : 0;
  const dice = predSum + gtSum > 0 ? (2 * inter) / (predSum + gtSum) : 0;
  const acc = correct / (n || 1);
  const fgPct = (100 * predSum) / (n || 1);
  return { iou, dice, acc, fgPct };
}
