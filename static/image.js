(() => {
  "use strict";

  // Image preparation shared by the solver page and the OCR test page.
  const MAX_SIDE = 2048; // enough for small text, and keeps phone photos under provider size limits

  function makeCanvas(w, h) {
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(w));
    c.height = Math.max(1, Math.round(h));
    return c;
  }

  function sizeOf(source) {
    return { w: source.naturalWidth || source.width, h: source.naturalHeight || source.height };
  }

  // Evens out lighting: estimates the paper/board brightness around each pixel and divides by it.
  // Helps with shadows, dim projectors and mild glare. Text fully burnt out by glare is lost for good.
  function enhance(canvas) {
    const { width: w, height: h } = canvas;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const image = ctx.getImageData(0, 0, w, h);
    const px = image.data;
    const gray = new Float32Array(w * h);
    let sum = 0;
    for (let i = 0; i < gray.length; i++) {
      gray[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
      sum += gray[i];
    }
    // Light text on a dark background (blackboard, dark slide): invert so text is always dark
    if (sum / gray.length < 110) for (let i = 0; i < gray.length; i++) gray[i] = 255 - gray[i];

    const cell = Math.max(12, Math.round(Math.max(w, h) / 32));
    const cols = Math.ceil(w / cell);
    const rows = Math.ceil(h / cell);
    const raw = new Float32Array(cols * rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const hist = new Uint32Array(256);
        let n = 0;
        for (let y = r * cell; y < Math.min(h, (r + 1) * cell); y++) {
          for (let x = c * cell; x < Math.min(w, (c + 1) * cell); x++) {
            hist[gray[y * w + x] | 0]++;
            n++;
          }
        }
        // 85th percentile = background, because text covers only a small part of a cell
        let left = n * 0.15;
        let v = 255;
        while (v > 0 && (left -= hist[v]) > 0) v--;
        raw[r * cols + c] = v;
      }
    }
    const bg = new Float32Array(cols * rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let total = 0;
        let n = 0;
        for (let y = Math.max(0, r - 1); y <= Math.min(rows - 1, r + 1); y++) {
          for (let x = Math.max(0, c - 1); x <= Math.min(cols - 1, c + 1); x++) {
            total += raw[y * cols + x];
            n++;
          }
        }
        bg[r * cols + c] = Math.max(40, total / n);
      }
    }

    const hist = new Uint32Array(256);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(rows - 1, Math.max(0, (y + 0.5) / cell - 0.5));
      const r0 = fy | 0;
      const r1 = Math.min(rows - 1, r0 + 1);
      const ty = fy - r0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(cols - 1, Math.max(0, (x + 0.5) / cell - 0.5));
        const c0 = fx | 0;
        const c1 = Math.min(cols - 1, c0 + 1);
        const tx = fx - c0;
        const top = bg[r0 * cols + c0] * (1 - tx) + bg[r0 * cols + c1] * tx;
        const bottom = bg[r1 * cols + c0] * (1 - tx) + bg[r1 * cols + c1] * tx;
        const i = y * w + x;
        gray[i] = Math.min(255, (gray[i] / (top * (1 - ty) + bottom * ty)) * 255);
        hist[gray[i] | 0]++;
      }
    }

    // Stretch contrast so the darkest strokes become black
    let left = gray.length * 0.01;
    let low = 0;
    while (low < 180 && (left -= hist[low]) > 0) low++;
    const high = 242;
    for (let i = 0; i < gray.length; i++) {
      const v = Math.max(0, Math.min(255, ((gray[i] - low) / (high - low)) * 255));
      px[i * 4] = px[i * 4 + 1] = px[i * 4 + 2] = v;
      px[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    return canvas;
  }

  function toCanvas(source, { rect = null, maxSide = MAX_SIDE, enhanced = false } = {}) {
    const full = sizeOf(source);
    const { x, y, w, h } = rect || { x: 0, y: 0, w: full.w, h: full.h };
    const scale = Math.min(1, maxSide / Math.max(w, h));
    const canvas = makeCanvas(w * scale, h * scale);
    const ctx = canvas.getContext("2d", { willReadFrequently: enhanced });
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, x, y, w, h, 0, 0, canvas.width, canvas.height);
    return enhanced ? enhance(canvas) : canvas;
  }

  function toPayload(source, options) {
    const dataUrl = toCanvas(source, options).toDataURL("image/jpeg", 0.92);
    return { base64: dataUrl.split(",")[1], mimeType: "image/jpeg" };
  }

  window.ISearchImage = { toCanvas, toPayload };
})();
