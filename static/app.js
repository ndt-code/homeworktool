(() => {
  "use strict";

  const SOFT_TOKEN_LIMIT = 600;
  const HARD_TOKEN_LIMIT = 1000;
  const THEME_KEY = "imagesearch_solver_theme";
  const ENHANCE_KEY = "isearch_netlify_enhance_v1";
  const SESSION_KEY = "isearch_netlify_session_v1";
  const HISTORY_KEY = "isearch_netlify_history_v1";
  const MAX_HISTORY_ITEMS = 25;

  const $ = (id) => document.getElementById(id);

  // State
  let loadedImage = null;
  let loadedImageDataUrl = "";
  let enhancedPreview = null;
  let lastSolutionTruncated = false;
  let currentHistoryId = null;
  let imageScale = 1;
  let cropRect = null;
  let dragState = null;
  let webcamStream = null;
  let extractedKeywords = "";
  let lastSolutionMarkdown = "";
  let quotaState = { remaining: 20, limit: 20, resetInSeconds: 0 };
  let isExtracting = false;
  let isSolving = false;
  let ocrAbortController = null;
  let solveAbortController = null;
  let undoStack = [];
  let redoStack = [];
  let lastCommittedText = "";
  let unsureParts = [];

  // DOM Elements
  const btnThemeToggle = $("btnThemeToggle");

  const dropZone = $("dropZone");
  const fileInput = $("fileInput");
  const cameraInput = $("cameraInput");
  const btnUpload = $("btnUpload");
  const btnMobileCamera = $("btnMobileCamera");
  const btnWebcam = $("btnWebcam");
  const btnPasteClipboard = $("btnPasteClipboard");

  const cropperWrapper = $("cropperWrapper");
  const cropCanvas = $("cropCanvas");
  const ctx = cropCanvas.getContext("2d");
  const chkEnhance = $("chkEnhance");
  const btnClearCrop = $("btnClearCrop");
  const btnChangeImage = $("btnChangeImage");
  const btnRunOcr = $("btnRunOcr");

  const processBanner = $("processBanner");
  const processText = $("processText");

  const ocrLoading = $("ocrLoading");
  const btnStopOcr = $("btnStopOcr");
  const ocrPreview = $("ocrPreview");
  const unsurePanel = $("unsurePanel");
  const btnUndoText = $("btnUndoText");
  const btnRedoText = $("btnRedoText");
  const btnToggleEdit = $("btnToggleEdit");
  const ocrTextEditor = $("ocrTextEditor");
  const btnClearText = $("btnClearText");
  const tokenCountText = $("tokenCountText");
  const tokenBarFill = $("tokenBarFill");
  const tokenSoftWarning = $("tokenSoftWarning");
  const tokenHardWarning = $("tokenHardWarning");
  const chkAutoKeywords = $("chkAutoKeywords");
  const btnExtractKeywords = $("btnExtractKeywords");
  const keywordsBox = $("keywordsBox");
  const keywordsContent = $("keywordsContent");
  const btnClearKeywords = $("btnClearKeywords");

  const btnSolve = $("btnSolve");
  const chkSendImage = $("chkSendImage");
  const quotaBadge = $("quotaBadge");
  const solutionEmptyState = $("solutionEmptyState");
  const solutionLoading = $("solutionLoading");
  const btnStopSolve = $("btnStopSolve");
  const solutionSection = $("solutionSection");
  const solutionOutput = $("solutionOutput");
  const solutionTruncatedNotice = $("solutionTruncatedNotice");

  const webcamModal = $("webcamModal");
  const webcamVideo = $("webcamVideo");
  const btnCloseWebcam = $("btnCloseWebcam");
  const btnCaptureWebcam = $("btnCaptureWebcam");

  const btnOpenHistory = $("btnOpenHistory");
  const historyCountBadge = $("historyCountBadge");
  const historyModal = $("historyModal");
  const historyList = $("historyList");
  const btnCloseHistory = $("btnCloseHistory");
  const btnClearHistory = $("btnClearHistory");

  const ocrProgress = window.ISearchStream?.createProgress(ocrLoading) || null;
  const solveProgress = window.ISearchStream?.createProgress(solutionLoading) || null;

  function displayModelName(modelId) {
    if (!modelId) return "";
    let name = String(modelId).trim();
    if (name.includes("/")) name = name.split("/").pop();
    if (name.includes(":")) name = name.split(":")[0];
    return name
      .split(/[-_]+/)
      .filter(Boolean)
      .map((part) => {
        const lower = part.toLowerCase();
        if (["gpt", "vl", "glm", "ai", "api"].includes(lower)) return lower.toUpperCase();
        if (lower === "openai") return "OpenAI";
        if (lower === "openrouter") return "OpenRouter";
        if (lower === "deepseek") return "DeepSeek";
        if (/^o[134]$/.test(lower)) return lower;
        return part.charAt(0).toUpperCase() + part.slice(1);
      })
      .join(" ");
  }

  function formatModelNote(res) {
    const used = displayModelName(res?.model);
    if (!used) return "";
    if (res?.fellBack && res?.requestedModel && res.requestedModel !== res.model) {
      const req = displayModelName(res.requestedModel);
      return `${used}; fell back from ${req}`;
    }
    return used;
  }

  // ========================
  // Persistence & History
  // ========================
  function compressImageForStorage(img, maxWidth = 960, quality = 0.72) {
    try {
      const ratio = img.naturalWidth > maxWidth ? maxWidth / img.naturalWidth : 1;
      const w = Math.max(1, Math.round(img.naturalWidth * ratio));
      const h = Math.max(1, Math.round(img.naturalHeight * ratio));
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const cctx = c.getContext("2d");
      cctx.fillStyle = "#ffffff";
      cctx.fillRect(0, 0, w, h);
      cctx.drawImage(img, 0, 0, w, h);
      return c.toDataURL("image/jpeg", quality);
    } catch {
      return "";
    }
  }

  function safeSetStorage(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
      return true;
    } catch {
      return false;
    }
  }

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    const trimmed = items.slice(0, MAX_HISTORY_ITEMS);
    while (trimmed.length >= 0) {
      if (safeSetStorage(HISTORY_KEY, trimmed)) break;
      if (trimmed.length === 0) break;
      trimmed.pop();
    }
    updateHistoryBadge(trimmed.length);
  }

  function updateHistoryBadge(count) {
    if (!historyCountBadge) return;
    if (count > 0) {
      historyCountBadge.textContent = String(count);
      historyCountBadge.classList.remove("hidden");
    } else {
      historyCountBadge.classList.add("hidden");
    }
  }

  function createHistoryEntry(entry) {
    const items = loadHistory();
    const id = `h_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    items.unshift({
      id,
      timestamp: Date.now(),
      imageDataUrl: entry.imageDataUrl || "",
      ocrText: entry.ocrText || "",
      keywords: entry.keywords || "",
      solution: entry.solution || "",
      truncated: Boolean(entry.truncated),
    });
    saveHistory(items);
    return id;
  }

  function updateHistoryEntry(id, patch) {
    if (!id) return createHistoryEntry(patch);
    const items = loadHistory();
    const idx = items.findIndex((x) => x.id === id);
    if (idx === -1) return createHistoryEntry(patch);
    const updated = {
      ...items[idx],
      ...patch,
      timestamp: Date.now(),
    };
    items.splice(idx, 1);
    items.unshift(updated);
    saveHistory(items);
    return id;
  }

  function clearSolutionUI() {
    lastSolutionMarkdown = "";
    lastSolutionTruncated = false;
    solutionSection.classList.add("hidden");
    solutionLoading.classList.add("hidden");
    solutionTruncatedNotice.classList.add("hidden");
    solutionEmptyState.classList.remove("hidden");
  }

  function loadImageSilent(dataUrl, onDone) {
    if (!dataUrl) {
      loadedImage = null;
      loadedImageDataUrl = "";
      cropRect = null;
      cropperWrapper.classList.add("hidden");
      dropZone.classList.remove("hidden");
      if (onDone) onDone();
      return;
    }
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      loadedImageDataUrl = dataUrl;
      dropZone.classList.add("hidden");
      cropperWrapper.classList.remove("hidden");
      renderCanvasImage(true);
      if (onDone) onDone();
    };
    img.onerror = () => {
      loadedImage = null;
      loadedImageDataUrl = "";
      cropperWrapper.classList.add("hidden");
      dropZone.classList.remove("hidden");
      if (onDone) onDone();
    };
    img.src = dataUrl;
  }

  function restoreWorkspaceState(data, statusMsg = null) {
    if (!data) return;
    currentHistoryId = data.historyId || data.id || null;
    lastSolutionMarkdown = data.solution || "";
    lastSolutionTruncated = Boolean(data.truncated);
    extractedKeywords = data.keywords || "";

    if (extractedKeywords) {
      keywordsContent.textContent = extractedKeywords;
      keywordsBox.classList.remove("hidden");
    } else {
      keywordsBox.classList.add("hidden");
    }

    const ocrVal = data.ocrText || "";
    ocrTextEditor.value = ocrVal;
    lastCommittedText = ocrVal;
    undoStack = [];
    redoStack = [];
    syncUndoRedoButtons();
    updateTokenGuard();
    setOcrViewMode(ocrVal.trim() ? "preview" : "edit");

    if (lastSolutionMarkdown) {
      renderSolution(lastSolutionMarkdown);
      solutionEmptyState.classList.add("hidden");
      solutionLoading.classList.add("hidden");
      solutionSection.classList.remove("hidden");
      solutionTruncatedNotice.classList.toggle("hidden", !lastSolutionTruncated);
    } else {
      solutionSection.classList.add("hidden");
      solutionLoading.classList.add("hidden");
      solutionTruncatedNotice.classList.add("hidden");
      solutionEmptyState.classList.remove("hidden");
    }

    if (statusMsg) {
      setProcessStatus("done", statusMsg);
    } else if (data.statusText) {
      setProcessStatus(data.statusState || "idle", data.statusText);
    }

    loadImageSilent(data.imageDataUrl || "", () => {
      syncActionButtons();
    });
  }

  function formatHistoryTime(ts) {
    try {
      return new Date(ts).toLocaleString("en-GB", {
        day: "2-digit",
        month: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return "";
    }
  }

  function renderHistoryList() {
    const items = loadHistory();
    updateHistoryBadge(items.length);
    historyList.innerHTML = "";

    if (items.length === 0) {
      const empty = document.createElement("p");
      empty.className = "history-empty";
      empty.textContent = "No solved problems yet.";
      historyList.appendChild(empty);
      return;
    }

    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "history-item";

      if (item.imageDataUrl) {
        const img = document.createElement("img");
        img.className = "history-thumb";
        img.src = item.imageDataUrl;
        img.alt = "Question preview";
        row.appendChild(img);
      } else {
        const ph = document.createElement("div");
        ph.className = "history-thumb-placeholder";
        ph.textContent = "Text";
        row.appendChild(ph);
      }

      const info = document.createElement("div");
      info.className = "history-info";
      const title = document.createElement("div");
      title.className = "history-title";
      const previewSource = (item.ocrText || "Untitled problem").replace(/\r?\n+/g, " ").trim().slice(0, 180);
      if (window.ISearchRender) {
        window.ISearchRender.renderInline(title, previewSource);
      } else {
        title.textContent = previewSource;
      }
      const meta = document.createElement("div");
      meta.className = "history-meta";
      const statusTag = item.solution ? "Solved" : "OCR only";
      meta.textContent = [formatHistoryTime(item.timestamp), statusTag].filter(Boolean).join(" • ");
      info.appendChild(title);
      info.appendChild(meta);
      row.appendChild(info);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-xs btn-danger-ghost history-delete";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const next = loadHistory().filter((x) => x.id !== item.id);
        if (currentHistoryId === item.id) currentHistoryId = null;
        saveHistory(next);
        renderHistoryList();
      });
      row.appendChild(delBtn);

      row.addEventListener("click", () => {
        cancelActiveRequests();
        restoreWorkspaceState(item, "Loaded from history.");
        historyModal.classList.add("hidden");
      });

      historyList.appendChild(row);
    });
  }

  // ========================
  // Theme Management
  // ========================
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
  }

  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY) || "dark";
    applyTheme(saved);
    btnThemeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  // ========================
  // Process Status Helper
  // ========================
  function setProcessStatus(state, message) {
    processBanner.className = `process-banner ${state}`;
    processText.textContent = message;
  }

  // ========================
  // Image Loading & Cropper
  // ========================
  function loadImageFromFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setProcessStatus("error", "Selected file is not a valid image.");
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => loadImageFromDataUrl(e.target.result);
    reader.readAsDataURL(file);
  }

  function syncUndoRedoButtons() {
    btnUndoText.disabled = undoStack.length === 0;
    btnRedoText.disabled = redoStack.length === 0;
  }

  function recordTextChange(nextText) {
    if (nextText === lastCommittedText) return;
    undoStack.push(lastCommittedText);
    if (undoStack.length > 50) undoStack.shift();
    redoStack = [];
    lastCommittedText = nextText;
    syncUndoRedoButtons();
  }

  function applyTextValue(val, viewMode = null) {
    ocrTextEditor.value = val;
    lastCommittedText = val;
    extractedKeywords = "";
    keywordsBox.classList.add("hidden");
    updateTokenGuard();
    if (viewMode) {
      setOcrViewMode(viewMode);
    } else if (!ocrPreview.classList.contains("hidden")) {
      setOcrViewMode(val.trim() ? "preview" : "edit");
    }
    syncUndoRedoButtons();
  }

  function cancelActiveRequests() {
    if (ocrAbortController) {
      ocrAbortController.abort();
      ocrAbortController = null;
    }
    if (solveAbortController) {
      solveAbortController.abort();
      solveAbortController = null;
    }
    ocrProgress?.stop();
    solveProgress?.stop();
  }

  function loadImageFromDataUrl(dataUrl) {
    const img = new Image();
    img.onload = () => {
      cancelActiveRequests();
      loadedImage = img;
      loadedImageDataUrl = compressImageForStorage(img) || dataUrl;
      currentHistoryId = null;
      unsureParts = [];
      dropZone.classList.add("hidden");
      cropperWrapper.classList.remove("hidden");
      if (ocrTextEditor.value) recordTextChange("");
      applyTextValue("", "edit");
      ocrLoading.classList.add("hidden");
      clearSolutionUI();
      syncActionButtons();
      renderCanvasImage(true);
      setProcessStatus("idle", "Image loaded. Crop the question area (optional) and click Extract Text.");
    };
    img.onerror = () => {
      setProcessStatus("error", "Could not load this image.");
    };
    img.src = dataUrl;
  }

  function renderCanvasImage(resetCrop = false) {
    if (!loadedImage) return;
    const stageWidth = Math.max(300, cropperWrapper.clientWidth - 4);
    const maxStageHeight = 480;

    const scaleX = stageWidth / loadedImage.naturalWidth;
    const scaleY = maxStageHeight / loadedImage.naturalHeight;
    imageScale = Math.min(1, scaleX, scaleY);
    if (loadedImage.naturalWidth < stageWidth && loadedImage.naturalHeight < maxStageHeight) {
      imageScale = Math.min(stageWidth / loadedImage.naturalWidth, maxStageHeight / loadedImage.naturalHeight, 1.5);
    }

    const cw = Math.round(loadedImage.naturalWidth * imageScale);
    const ch = Math.round(loadedImage.naturalHeight * imageScale);
    cropCanvas.width = cw;
    cropCanvas.height = ch;

    enhancedPreview = chkEnhance?.checked && window.ISearchImage
      ? window.ISearchImage.toCanvas(loadedImage, { maxSide: Math.max(cw, ch), enhanced: true })
      : null;

    if (resetCrop) {
      cropRect = null;
    }
    drawCropOverlay();
  }

  function drawCropOverlay() {
    if (!loadedImage) return;
    const cw = cropCanvas.width;
    const ch = cropCanvas.height;

    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(enhancedPreview || loadedImage, 0, 0, cw, ch);

    if (!cropRect || cropRect.w < 8 || cropRect.h < 8) {
      return;
    }

    const { x, y, w, h } = cropRect;
    ctx.fillStyle = "rgba(8, 12, 24, 0.56)";
    ctx.fillRect(0, 0, cw, y);
    ctx.fillRect(0, y + h, cw, ch - (y + h));
    ctx.fillRect(0, y, x, h);
    ctx.fillRect(x + w, y, cw - (x + w), h);

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);

    const hs = 9;
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#6366f1";
    ctx.lineWidth = 2;
    [
      [x, y],
      [x + w, y],
      [x, y + h],
      [x + w, y + h],
    ].forEach(([cx, cy]) => {
      ctx.beginPath();
      ctx.rect(cx - hs / 2, cy - hs / 2, hs, hs);
      ctx.fill();
      ctx.stroke();
    });
  }

  function getCanvasCoords(evt) {
    const rect = cropCanvas.getBoundingClientRect();
    const scaleX = cropCanvas.width / rect.width;
    const scaleY = cropCanvas.height / rect.height;
    return {
      x: Math.max(0, Math.min(cropCanvas.width, (evt.clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.min(cropCanvas.height, (evt.clientY - rect.top) * scaleY)),
    };
  }

  function hitTestHandle(px, py) {
    if (!cropRect) return null;
    const { x, y, w, h } = cropRect;
    const tol = 14;
    if (Math.hypot(px - x, py - y) <= tol) return "nw";
    if (Math.hypot(px - (x + w), py - y) <= tol) return "ne";
    if (Math.hypot(px - x, py - (y + h)) <= tol) return "sw";
    if (Math.hypot(px - (x + w), py - (y + h)) <= tol) return "se";
    if (px >= x && px <= x + w && py >= y && py <= y + h) return "move";
    return null;
  }

  function initCropperEvents() {
    cropCanvas.addEventListener("pointerdown", (e) => {
      if (!loadedImage) return;
      cropCanvas.setPointerCapture(e.pointerId);
      const pos = getCanvasCoords(e);
      const hit = hitTestHandle(pos.x, pos.y);
      if (hit && cropRect) {
        dragState = { mode: hit, startX: pos.x, startY: pos.y, origRect: { ...cropRect } };
      } else {
        dragState = { mode: "draw", startX: pos.x, startY: pos.y };
        cropRect = { x: pos.x, y: pos.y, w: 0, h: 0 };
      }
      drawCropOverlay();
    });

    cropCanvas.addEventListener("pointermove", (e) => {
      if (!loadedImage) return;
      const pos = getCanvasCoords(e);
      if (!dragState) {
        const hit = hitTestHandle(pos.x, pos.y);
        cropCanvas.style.cursor =
          hit === "move" ? "move" : hit ? "nwse-resize" : "crosshair";
        return;
      }

      if (dragState.mode === "draw") {
        const x = Math.min(dragState.startX, pos.x);
        const y = Math.min(dragState.startY, pos.y);
        const w = Math.abs(pos.x - dragState.startX);
        const h = Math.abs(pos.y - dragState.startY);
        cropRect = { x, y, w, h };
      } else if (dragState.mode === "move") {
        const dx = pos.x - dragState.startX;
        const dy = pos.y - dragState.startY;
        const nx = Math.max(0, Math.min(cropCanvas.width - dragState.origRect.w, dragState.origRect.x + dx));
        const ny = Math.max(0, Math.min(cropCanvas.height - dragState.origRect.h, dragState.origRect.y + dy));
        cropRect = { ...dragState.origRect, x: nx, y: ny };
      } else {
        let { x, y, w, h } = dragState.origRect;
        const x2 = x + w;
        const y2 = y + h;
        if (dragState.mode.includes("w")) x = Math.min(pos.x, x2 - 12);
        if (dragState.mode.includes("n")) y = Math.min(pos.y, y2 - 12);
        if (dragState.mode.includes("e")) w = Math.max(12, pos.x - x);
        if (dragState.mode.includes("s")) h = Math.max(12, pos.y - y);
        if (dragState.mode.includes("w")) w = x2 - x;
        if (dragState.mode.includes("n")) h = y2 - y;
        cropRect = { x, y, w, h };
      }
      drawCropOverlay();
    });

    cropCanvas.addEventListener("pointerup", () => {
      if (cropRect && (cropRect.w < 10 || cropRect.h < 10)) {
        cropRect = null;
      }
      dragState = null;
      drawCropOverlay();
    });

    if (chkEnhance) {
      chkEnhance.checked = localStorage.getItem(ENHANCE_KEY) === "1";
      chkEnhance.addEventListener("change", () => {
        localStorage.setItem(ENHANCE_KEY, chkEnhance.checked ? "1" : "0");
        if (loadedImage) renderCanvasImage(false);
      });
    }

    btnClearCrop.addEventListener("click", () => {
      cropRect = null;
      drawCropOverlay();
    });

    btnChangeImage.addEventListener("click", () => {
      cancelActiveRequests();
      loadedImage = null;
      loadedImageDataUrl = "";
      enhancedPreview = null;
      cropRect = null;
      currentHistoryId = null;
      unsureParts = [];
      ocrLoading.classList.add("hidden");
      if (ocrTextEditor.value) recordTextChange("");
      applyTextValue("", "edit");
      clearSolutionUI();
      syncActionButtons();
      cropperWrapper.classList.add("hidden");
      dropZone.classList.remove("hidden");
      setProcessStatus("idle", "Ready. Add an image and click Extract Text.");
      dropZone.focus();
    });

    window.addEventListener("resize", () => {
      if (loadedImage) renderCanvasImage(false);
    });
  }

  function exportCroppedBase64(enhanced = false) {
    if (!loadedImage) return null;
    let sx = 0;
    let sy = 0;
    let sw = loadedImage.naturalWidth;
    let sh = loadedImage.naturalHeight;

    if (cropRect && cropRect.w >= 10 && cropRect.h >= 10) {
      sx = Math.max(0, Math.round(cropRect.x / imageScale));
      sy = Math.max(0, Math.round(cropRect.y / imageScale));
      sw = Math.min(loadedImage.naturalWidth - sx, Math.round(cropRect.w / imageScale));
      sh = Math.min(loadedImage.naturalHeight - sy, Math.round(cropRect.h / imageScale));
    }

    if (window.ISearchImage) {
      const rect = cropRect && cropRect.w >= 10 && cropRect.h >= 10 ? { x: sx, y: sy, w: sw, h: sh } : null;
      return window.ISearchImage.toPayload(loadedImage, { rect, enhanced });
    }

    const offscreen = document.createElement("canvas");
    offscreen.width = sw;
    offscreen.height = sh;
    offscreen.getContext("2d").drawImage(loadedImage, sx, sy, sw, sh, 0, 0, sw, sh);

    const dataUrl = offscreen.toDataURL("image/jpeg", 0.92);
    return { base64: dataUrl.split(",")[1], mimeType: "image/jpeg" };
  }

  // ========================
  // Upload, Camera, Webcam & Clipboard Paste
  // ========================
  function initImageInputs() {
    btnUpload.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    btnMobileCamera.addEventListener("click", (e) => {
      e.stopPropagation();
      cameraInput.click();
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files[0]) loadImageFromFile(fileInput.files[0]);
      fileInput.value = "";
    });
    cameraInput.addEventListener("change", () => {
      if (cameraInput.files[0]) loadImageFromFile(cameraInput.files[0]);
      cameraInput.value = "";
    });

    dropZone.addEventListener("click", () => dropZone.focus());

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("drag-over");
    });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      const file = e.dataTransfer?.files?.[0];
      if (file) loadImageFromFile(file);
    });

    document.addEventListener("paste", (e) => {
      const activeTag = document.activeElement?.tagName;
      if (activeTag === "TEXTAREA" || activeTag === "INPUT") {
        const items = e.clipboardData?.items || [];
        const hasImage = Array.from(items).some((it) => it.type.startsWith("image/"));
        if (!hasImage) return;
      }
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          e.preventDefault();
          const blob = item.getAsFile();
          if (blob) loadImageFromFile(blob);
          return;
        }
      }
    });

    btnPasteClipboard.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        if (!navigator.clipboard?.read) {
          dropZone.focus();
          setProcessStatus("idle", "Press Ctrl+V (or Cmd+V) to paste an image.");
          return;
        }
        const items = await navigator.clipboard.read();
        for (const item of items) {
          const imgType = item.types.find((t) => t.startsWith("image/"));
          if (imgType) {
            const blob = await item.getType(imgType);
            loadImageFromFile(blob);
            return;
          }
        }
        setProcessStatus("error", "No image found in clipboard.");
      } catch {
        dropZone.focus();
        setProcessStatus("idle", "Press Ctrl+V now to paste your image.");
      }
    });

    btnWebcam.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
          audio: false,
        });
        webcamVideo.srcObject = webcamStream;
        webcamModal.classList.remove("hidden");
      } catch (err) {
        setProcessStatus("error", `Camera error: ${err.message}`);
      }
    });

    const closeWebcam = () => {
      if (webcamStream) {
        webcamStream.getTracks().forEach((t) => t.stop());
        webcamStream = null;
      }
      webcamVideo.srcObject = null;
      webcamModal.classList.add("hidden");
    };

    btnCloseWebcam.addEventListener("click", closeWebcam);
    btnCaptureWebcam.addEventListener("click", () => {
      if (!webcamVideo.videoWidth) return;
      const cap = document.createElement("canvas");
      cap.width = webcamVideo.videoWidth;
      cap.height = webcamVideo.videoHeight;
      cap.getContext("2d").drawImage(webcamVideo, 0, 0);
      const dataUrl = cap.toDataURL("image/png");
      closeWebcam();
      loadImageFromDataUrl(dataUrl);
    });
  }

  // ========================
  // Token Estimator & Guard
  // ========================
  function estimateTokens(text) {
    if (!text) return 0;
    return Math.ceil(text.length / 3.8);
  }

  function formatDuration(sec) {
    if (sec >= 3600) {
      const h = Math.floor(sec / 3600);
      const m = Math.floor((sec % 3600) / 60);
      return m > 0 ? `${h}h ${m}m` : `${h}h`;
    }
    if (sec >= 60) return `${Math.ceil(sec / 60)}m`;
    return `${sec}s`;
  }

  function updateQuotaUI(q) {
    if (!q || typeof q.remaining !== "number") return;
    quotaState = q;
    quotaBadge.textContent = `${q.remaining} / ${q.limit} left`;
    if (q.remaining <= 0) {
      quotaBadge.classList.add("empty");
      quotaBadge.title = `Limit reached. Resets in ${formatDuration(q.resetInSeconds || 0)}`;
    } else {
      quotaBadge.classList.remove("empty");
      quotaBadge.title = "Remaining solves";
    }
    updateTokenGuard();
  }

  async function fetchQuota() {
    try {
      const res = await fetch("/api/quota");
      if (res.ok) {
        updateQuotaUI(await res.json());
      }
    } catch {
      // Ignore offline quota check
    }
  }

  function syncActionButtons() {
    const text = ocrTextEditor.value.trim();
    const count = estimateTokens(ocrTextEditor.value);
    const busy = isExtracting || isSolving;

    btnRunOcr.disabled = !loadedImage || busy;
    btnSolve.disabled = busy || quotaState.remaining <= 0 || !text || count > HARD_TOKEN_LIMIT;
  }

  function updateTokenGuard() {
    const text = ocrTextEditor.value;
    const count = estimateTokens(text);

    tokenCountText.textContent = `${count.toLocaleString()} / ${HARD_TOKEN_LIMIT.toLocaleString()}`;

    const pct = Math.min(100, Math.round((count / HARD_TOKEN_LIMIT) * 100));
    tokenBarFill.style.width = `${pct}%`;

    tokenBarFill.classList.remove("warn", "danger");
    tokenSoftWarning.classList.add("hidden");
    tokenHardWarning.classList.add("hidden");

    if (count > HARD_TOKEN_LIMIT) {
      tokenBarFill.classList.add("danger");
      tokenHardWarning.classList.remove("hidden");
    } else if (count > SOFT_TOKEN_LIMIT) {
      tokenBarFill.classList.add("warn");
      tokenSoftWarning.classList.remove("hidden");
    }
    syncActionButtons();
  }

  // ========================
  // Markdown + KaTeX Renderer (Math-Safe)
  // ========================
  function escapeHtmlForMath(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderFormattedMath(targetEl, markdownText, options) {
    if (window.ISearchRender) {
      window.ISearchRender.renderRich(targetEl, markdownText, options);
      return;
    }
    targetEl.textContent = String(markdownText || "");
    targetEl.style.whiteSpace = "pre-wrap";
  }

  // Parts the user has already edited away are no longer in the text
  const currentUnsure = () => unsureParts.filter((u) => ocrTextEditor.value.includes(u.part));

  function renderUnsurePanel() {
    if (!unsurePanel) return;
    const text = ocrTextEditor.value;
    const list = currentUnsure();
    const show = !ocrPreview.classList.contains("hidden") && (list.length > 0 || text.includes("[?]"));
    unsurePanel.classList.toggle("hidden", !show);
    if (!show) return;

    const renderInline = window.ISearchRender?.renderInline;
    const isInMath = window.ISearchRender?.isInMath;
    const draw = (target, value, at) => {
      if (!renderInline) {
        target.textContent = value;
        return;
      }
      const isMath = !value.includes("$") && isInMath ? isInMath(text, at) : false;
      renderInline(target, isMath ? `$${value}$` : value);
      // Half a formula cannot be drawn
      if (target.querySelector(".katex-error")) target.textContent = value;
    };
    const makeButton = (className, onClick) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `btn btn-xs ${className}`;
      button.addEventListener("click", onClick);
      return button;
    };
    const rows = list.map((u) => {
      const at = text.indexOf(u.part);
      const row = document.createElement("div");
      row.className = "unsure-row";
      const part = document.createElement("span");
      part.className = "unsure";
      draw(part, u.part, at);
      row.append(part);
      const settle = () => {
        unsureParts = unsureParts.filter((x) => x !== u);
      };
      // With several matches it is unknown which one is meant
      if (u.alt && at === text.lastIndexOf(u.part)) {
        const change = makeButton("btn-glass", () => {
          settle();
          const next = text.slice(0, at) + u.alt + text.slice(at + u.part.length);
          recordTextChange(next);
          applyTextValue(next, "preview");
        });
        const alt = document.createElement("span");
        draw(alt, u.alt, at);
        change.append("Change to ", alt);
        row.append(change);
      }
      const keep = makeButton("btn-ghost", () => {
        settle();
        setOcrViewMode("preview");
      });
      keep.textContent = "Keep";
      row.append(keep);
      return row;
    });
    const title = document.createElement("p");
    title.textContent = list.length
      ? "The model was not sure about these parts. Compare them with the image."
      : "";
    if (text.includes("[?]")) {
      title.textContent += `${list.length ? " " : ""}[?] marks text it could not read. Click Edit to type it.`;
    }
    unsurePanel.replaceChildren(title, ...rows);
  }

  function setOcrViewMode(mode) {
    const hasText = ocrTextEditor.value.trim().length > 0;
    if (mode === "preview" && hasText) {
      renderFormattedMath(ocrPreview, ocrTextEditor.value, { highlight: currentUnsure().map((u) => u.part) });
      ocrPreview.classList.remove("hidden");
      ocrTextEditor.classList.add("hidden");
      btnToggleEdit.classList.remove("hidden");
      btnToggleEdit.textContent = "Edit";
    } else {
      ocrPreview.classList.add("hidden");
      ocrTextEditor.classList.remove("hidden");
      if (hasText) {
        btnToggleEdit.classList.remove("hidden");
        btnToggleEdit.textContent = "Preview";
      } else {
        btnToggleEdit.classList.add("hidden");
      }
    }
    renderUnsurePanel();
  }

  function renderSolution(markdownText) {
    lastSolutionMarkdown = markdownText;
    renderFormattedMath(solutionOutput, markdownText);
  }

  // ========================
  // API Pipeline
  // ========================
  async function postJson(url, body, signal) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function handleRunOcr() {
    if (!loadedImage || isExtracting || isSolving) {
      if (!loadedImage) setProcessStatus("error", "Please add an image first.");
      return;
    }

    const controller = new AbortController();
    ocrAbortController = controller;
    isExtracting = true;
    syncActionButtons();
    unsureParts = [];
    unsurePanel?.classList.add("hidden");
    ocrPreview.classList.add("hidden");
    ocrTextEditor.classList.add("hidden");
    btnToggleEdit.classList.add("hidden");
    ocrLoading.classList.remove("hidden");
    ocrProgress?.start("Extracting text...");
    clearSolutionUI();
    setProcessStatus("working", "Cropping selection and extracting text...");

    try {
      const imgData = exportCroppedBase64(Boolean(chkEnhance?.checked));
      const res = await postJson(
        "/api/ocr",
        {
          imageBase64: imgData.base64,
          mimeType: imgData.mimeType,
        },
        controller.signal
      );

      if (controller.signal.aborted) return;
      ocrProgress?.stop();
      ocrLoading.classList.add("hidden");
      const nextText = res.text || "";
      unsureParts = Array.isArray(res.unsure) ? res.unsure : [];
      recordTextChange(nextText);
      applyTextValue(nextText, nextText ? "preview" : "edit");

      const modelNote = formatModelNote(res);
      const modelSuffix = modelNote ? ` (${modelNote})` : "";
      if (!nextText) {
        unsureParts = [];
        currentHistoryId = null;
        setProcessStatus("error", "No text detected. Try cropping a clearer region.");
      } else {
        currentHistoryId = createHistoryEntry({
          imageDataUrl: loadedImageDataUrl,
          ocrText: nextText,
          keywords: "",
          solution: "",
          truncated: false,
        });
        if (res.truncated) {
          setProcessStatus("idle", `Extracted text reached length limit${modelSuffix}. Crop smaller parts for remaining questions.`);
        } else {
          setProcessStatus("done", `Text extracted${modelSuffix}. Click Edit to modify, or click Solve.`);
        }
      }
    } catch (err) {
      ocrProgress?.stop();
      ocrLoading.classList.add("hidden");
      setOcrViewMode(ocrTextEditor.value.trim() ? "preview" : "edit");
      if (err.name === "AbortError" || controller.signal.aborted) {
        setProcessStatus("idle", "Extraction stopped.");
      } else {
        setProcessStatus("error", `OCR error: ${err.message}`);
      }
    } finally {
      if (ocrAbortController === controller) {
        ocrAbortController = null;
        isExtracting = false;
        syncActionButtons();
      }
    }
  }

  async function runKeywordExtraction(text, signal) {
    setProcessStatus("working", "Extracting keywords from long prompt...");
    const res = await postJson("/api/keywords", { text }, signal);
    extractedKeywords = res.keywords || "";
    if (extractedKeywords) {
      keywordsContent.textContent = extractedKeywords;
      keywordsBox.classList.remove("hidden");
    }
    return extractedKeywords;
  }

  async function handleSolve() {
    const text = ocrTextEditor.value.trim();
    if (!text) {
      setProcessStatus("error", "Question text is empty.");
      return;
    }
    const count = estimateTokens(text);
    if (count > HARD_TOKEN_LIMIT) {
      setProcessStatus("error", "Text limit exceeded (> 1,000). Please trim extra questions.");
      return;
    }

    if (isExtracting || isSolving) return;

    const controller = new AbortController();
    solveAbortController = controller;
    isSolving = true;
    syncActionButtons();
    // Immediately clear previous solution and show loading state
    solutionSection.classList.add("hidden");
    solutionEmptyState.classList.add("hidden");
    solutionTruncatedNotice.classList.add("hidden");
    solutionLoading.classList.remove("hidden");
    solveProgress?.start("Solving...");

    try {
      let kw = extractedKeywords;
      if (count > SOFT_TOKEN_LIMIT && chkAutoKeywords.checked && !kw) {
        kw = await runKeywordExtraction(text, controller.signal);
      }

      if (controller.signal.aborted) return;
      setProcessStatus("working", "Solving problem...");
      const solvePayload = { text, keywords: kw };
      if (chkSendImage?.checked && loadedImage) {
        const solverImg = exportCroppedBase64(false);
        if (solverImg) {
          solvePayload.imageBase64 = solverImg.base64;
          solvePayload.mimeType = solverImg.mimeType;
        }
      }
      const res = await postJson("/api/solve", solvePayload, controller.signal);

      if (controller.signal.aborted) return;
      solveProgress?.stop();
      lastSolutionTruncated = Boolean(res.truncated);
      renderSolution(res.solution || "No solution returned.");
      if (res.quota) updateQuotaUI(res.quota);
      solutionLoading.classList.add("hidden");
      solutionSection.classList.remove("hidden");
      const modelNote = formatModelNote(res);
      const modelSuffix = modelNote ? ` (${modelNote})` : "";
      if (res.truncated) {
        solutionTruncatedNotice.classList.remove("hidden");
        setProcessStatus("idle", `Reached output limit${modelSuffix}. Solve remaining questions separately.`);
      } else {
        setProcessStatus("done", `Solved${modelSuffix}!`);
      }
      if (res.solution) {
        currentHistoryId = updateHistoryEntry(currentHistoryId, {
          imageDataUrl: loadedImageDataUrl,
          ocrText: text,
          keywords: kw,
          solution: res.solution,
          truncated: Boolean(res.truncated),
        });
      }
    } catch (err) {
      solveProgress?.stop();
      solutionLoading.classList.add("hidden");
      solutionEmptyState.classList.remove("hidden");
      if (err.name === "AbortError" || controller.signal.aborted) {
        setProcessStatus("idle", "Solving stopped.");
      } else {
        setProcessStatus("error", `Solve error: ${err.message}`);
      }
    } finally {
      if (solveAbortController === controller) {
        solveAbortController = null;
        isSolving = false;
        updateTokenGuard();
      }
    }
  }

  // ========================
  // Boot
  // ========================
  function init() {
    initTheme();
    initCropperEvents();
    initImageInputs();

    ocrTextEditor.addEventListener("input", () => {
      recordTextChange(ocrTextEditor.value);
      extractedKeywords = "";
      updateTokenGuard();
      if (ocrTextEditor.value.trim()) {
        btnToggleEdit.classList.remove("hidden");
        btnToggleEdit.textContent = "Preview";
      } else {
        btnToggleEdit.classList.add("hidden");
      }
    });
    btnUndoText.addEventListener("click", () => {
      if (!undoStack.length) return;
      const prev = undoStack.pop();
      redoStack.push(lastCommittedText);
      applyTextValue(prev);
    });
    btnRedoText.addEventListener("click", () => {
      if (!redoStack.length) return;
      const next = redoStack.pop();
      undoStack.push(lastCommittedText);
      applyTextValue(next);
    });
    btnToggleEdit.addEventListener("click", () => {
      const isEditing = !ocrTextEditor.classList.contains("hidden");
      setOcrViewMode(isEditing ? "preview" : "edit");
    });
    btnClearText.addEventListener("click", () => {
      if (!ocrTextEditor.value) return;
      unsureParts = [];
      recordTextChange("");
      applyTextValue("", "edit");
    });
    btnClearKeywords.addEventListener("click", () => {
      keywordsBox.classList.add("hidden");
    });

    btnExtractKeywords.addEventListener("click", async () => {
      const text = ocrTextEditor.value.trim();
      if (!text) return;
      try {
        await runKeywordExtraction(text);
        setProcessStatus("done", "Keywords extracted. Click Solve to continue.");
      } catch (err) {
        setProcessStatus("error", `Keyword error: ${err.message}`);
      }
    });

    btnRunOcr.addEventListener("click", handleRunOcr);
    btnSolve.addEventListener("click", handleSolve);
    btnStopOcr.addEventListener("click", () => {
      const ctrl = ocrAbortController;
      ocrAbortController = null;
      isExtracting = false;
      ocrProgress?.stop();
      ocrLoading.classList.add("hidden");
      setOcrViewMode(ocrTextEditor.value.trim() ? "preview" : "edit");
      syncActionButtons();
      setProcessStatus("idle", "Extraction stopped.");
      try {
        if (ctrl) ctrl.abort();
      } catch {}
    });
    btnStopSolve.addEventListener("click", () => {
      const ctrl = solveAbortController;
      solveAbortController = null;
      isSolving = false;
      solveProgress?.stop();
      solutionLoading.classList.add("hidden");
      if (solutionSection.classList.contains("hidden")) {
        solutionEmptyState.classList.remove("hidden");
      }
      updateTokenGuard();
      setProcessStatus("idle", "Solving stopped.");
      try {
        if (ctrl) ctrl.abort();
      } catch {}
    });

    btnOpenHistory.addEventListener("click", () => {
      renderHistoryList();
      historyModal.classList.remove("hidden");
    });
    btnCloseHistory.addEventListener("click", () => {
      historyModal.classList.add("hidden");
    });
    historyModal.addEventListener("click", (e) => {
      if (e.target === historyModal) historyModal.classList.add("hidden");
    });
    btnClearHistory.addEventListener("click", () => {
      currentHistoryId = null;
      saveHistory([]);
      renderHistoryList();
    });

    syncUndoRedoButtons();
    updateTokenGuard();
    updateHistoryBadge(loadHistory().length);
    fetchQuota();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
