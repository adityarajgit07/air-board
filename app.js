/**
 * AirBoard – Air Gesture-Based Virtual Drawing Studio
 * Pure Vanilla ES Module Architecture using MediaPipe Tasks Vision & HTML5 Canvas
 * Made by Aditya
 */

const MEDIAPIPE_VERSION = "0.10.14";
const MEDIAPIPE_BUNDLE_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/vision_bundle.mjs`;
const MEDIAPIPE_WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// High-resolution offscreen backing artboard so window resizing NEVER degrades or loses strokes
const ARTBOARD_WIDTH = 1920;
const ARTBOARD_HEIGHT = 1080;
const TARGET_TRACKING_FPS = 30;
const TRACKING_INTERVAL_MS = 1000 / TARGET_TRACKING_FPS;
const MAX_HISTORY_STATES = 30;

// MediaPipe 21-point hand skeleton connections
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

/**
 * Adaptive One-Euro Filter for low-jitter, low-latency fingertip tracking
 */
class OneEuroFilter {
  constructor(minCutoff = 1.4, beta = 0.035, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  reset() {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  setProfile(level) {
    // 1 = ultra-responsive, 3 = balanced, 5 = extra smooth
    const profiles = {
      1: { minCutoff: 2.8, beta: 0.08 },
      2: { minCutoff: 2.0, beta: 0.055 },
      3: { minCutoff: 1.4, beta: 0.035 },
      4: { minCutoff: 0.95, beta: 0.02 },
      5: { minCutoff: 0.65, beta: 0.012 }
    };
    const cfg = profiles[level] || profiles[3];
    this.minCutoff = cfg.minCutoff;
    this.beta = cfg.beta;
  }

  alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }

  filter(x, timestampMs) {
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = timestampMs;
      return x;
    }

    const dt = Math.max((timestampMs - this.tPrev) / 1000, 1 / 240);
    this.tPrev = timestampMs;

    const dx = (x - this.xPrev) / dt;
    const aD = this.alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;

    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = this.alpha(cutoff, dt);
    const xHat = a * x + (1 - a) * this.xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    return xHat;
  }
}

/* ==========================================================================
   DOM Element References
   ========================================================================== */
const dom = {
  globalStatusPill: document.getElementById("globalStatusPill"),
  globalStatusText: document.getElementById("globalStatusText"),
  errorBanner: document.getElementById("errorBanner"),
  errorTitle: document.getElementById("errorTitle"),
  errorMessage: document.getElementById("errorMessage"),
  dismissErrorBtn: document.getElementById("dismissErrorBtn"),

  delegateBadge: document.getElementById("delegateBadge"),
  webcamVideo: document.getElementById("webcamVideo"),
  overlayCanvas: document.getElementById("overlayCanvas"),
  cameraPlaceholder: document.getElementById("cameraPlaceholder"),
  gestureBadge: document.getElementById("gestureBadge"),
  fpsCounter: document.getElementById("fpsCounter"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  stopCameraBtn: document.getElementById("stopCameraBtn"),
  cameraStatusMessage: document.getElementById("cameraStatusMessage"),
  trackingLatency: document.getElementById("trackingLatency"),

  smoothingSlider: document.getElementById("smoothingSlider"),
  smoothingValue: document.getElementById("smoothingValue"),

  activeModeLabel: document.getElementById("activeModeLabel"),
  brushModeBtn: document.getElementById("brushModeBtn"),
  eraserModeBtn: document.getElementById("eraserModeBtn"),
  brushSizeSlider: document.getElementById("brushSizeSlider"),
  brushSizeValue: document.getElementById("brushSizeValue"),
  brushSizePreview: document.getElementById("brushSizePreview"),
  activeColorHex: document.getElementById("activeColorHex"),
  colorSwatches: document.getElementById("colorSwatches"),
  customColorPicker: document.getElementById("customColorPicker"),

  undoBtn: document.getElementById("undoBtn"),
  redoBtn: document.getElementById("redoBtn"),
  clearBtn: document.getElementById("clearBtn"),
  savePngBtn: document.getElementById("savePngBtn"),
  canvasStage: document.getElementById("canvasStage"),
  drawingCanvas: document.getElementById("drawingCanvas"),
  cursorCanvas: document.getElementById("cursorCanvas")
};

/* ==========================================================================
   Application State
   ========================================================================== */
const state = {
  handLandmarker: null,
  activeDelegate: "Standby",
  mediaStream: null,
  isCameraRunning: false,
  isStartingCamera: false,
  rafId: null,
  lastVideoTime: -1,
  lastInferenceTimeMs: 0,
  lastMediaPipeTimestampMs: 0,

  // Rolling FPS telemetry
  fpsFrameCount: 0,
  fpsWindowStartMs: 0,
  currentFps: 0,

  // Gesture state & debouncing
  drawFramesCount: 0,
  pauseFramesCount: 0,
  isAirDrawing: false,
  pointerX: null,
  pointerY: null,
  prevStrokeX: null,
  prevStrokeY: null,
  prevMidX: null,
  prevMidY: null,

  // Manual mouse/touch fallback drawing
  isPointerDrawing: false,

  // Brush & tool settings
  toolMode: "brush", // "brush" | "eraser"
  brushColor: "#38bdf8",
  brushSize: 8,

  // Undo / Redo ImageData stack
  undoStack: [],
  redoStack: []
};

const filterX = new OneEuroFilter();
const filterY = new OneEuroFilter();

// Offscreen full-resolution artboard buffer (preserves strokes across all resizes)
const artboardCanvas = document.createElement("canvas");
artboardCanvas.width = ARTBOARD_WIDTH;
artboardCanvas.height = ARTBOARD_HEIGHT;
const artboardCtx = artboardCanvas.getContext("2d", { willReadFrequently: true });

const displayCtx = dom.drawingCanvas.getContext("2d");
const cursorCtx = dom.cursorCanvas.getContext("2d");
const overlayCtx = dom.overlayCanvas.getContext("2d");

/* ==========================================================================
   Status & Error Reporting Helpers
   ========================================================================== */
function setGlobalStatus(mode, text) {
  dom.globalStatusPill.className = `status-pill status-${mode}`;
  dom.globalStatusText.textContent = text;
}

function showError(title, message) {
  dom.errorTitle.textContent = title;
  dom.errorMessage.textContent = message;
  dom.errorBanner.classList.remove("hidden");
  setGlobalStatus("error", title);
}

function clearError() {
  dom.errorBanner.classList.add("hidden");
}

function updateGestureHUD(mode, label) {
  dom.gestureBadge.className = `gesture-badge gesture-${mode}`;
  dom.gestureBadge.textContent = label;
}

/* ==========================================================================
   Canvas Buffer, Resizing & Undo/Redo History
   ========================================================================== */
function configureStrokeContext(ctx) {
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = state.brushSize * (ARTBOARD_WIDTH / Math.max(dom.drawingCanvas.clientWidth || 960, 480));
  if (state.toolMode === "eraser") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.strokeStyle = "rgba(0,0,0,1)";
  } else {
    ctx.globalCompositeOperation = "source-over";
    ctx.strokeStyle = state.brushColor;
  }
}

function syncDisplayCanvas() {
  const w = dom.drawingCanvas.width;
  const h = dom.drawingCanvas.height;
  if (w === 0 || h === 0) return;
  displayCtx.clearRect(0, 0, w, h);
  displayCtx.drawImage(artboardCanvas, 0, 0, w, h);
}

function resizeCanvasesPreservingArt() {
  const rect = dom.canvasStage.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(1, Math.round(rect.width * dpr));
  const targetH = Math.max(1, Math.round(rect.height * dpr));

  if (dom.drawingCanvas.width !== targetW || dom.drawingCanvas.height !== targetH) {
    dom.drawingCanvas.width = targetW;
    dom.drawingCanvas.height = targetH;
    dom.cursorCanvas.width = targetW;
    dom.cursorCanvas.height = targetH;
    syncDisplayCanvas();
  }
}

function pushUndoSnapshot() {
  try {
    const snapshot = artboardCtx.getImageData(0, 0, ARTBOARD_WIDTH, ARTBOARD_HEIGHT);
    state.undoStack.push(snapshot);
    if (state.undoStack.length > MAX_HISTORY_STATES) {
      state.undoStack.shift();
    }
    state.redoStack.length = 0;
    updateHistoryButtons();
  } catch (err) {
    console.warn("Unable to capture undo snapshot:", err);
  }
}

function updateHistoryButtons() {
  dom.undoBtn.disabled = state.undoStack.length === 0;
  dom.redoBtn.disabled = state.redoStack.length === 0;
}

function undoLastAction() {
  if (state.undoStack.length === 0) return;
  const current = artboardCtx.getImageData(0, 0, ARTBOARD_WIDTH, ARTBOARD_HEIGHT);
  state.redoStack.push(current);
  const previous = state.undoStack.pop();
  artboardCtx.putImageData(previous, 0, 0);
  syncDisplayCanvas();
  updateHistoryButtons();
}

function redoLastAction() {
  if (state.redoStack.length === 0) return;
  const current = artboardCtx.getImageData(0, 0, ARTBOARD_WIDTH, ARTBOARD_HEIGHT);
  state.undoStack.push(current);
  const next = state.redoStack.pop();
  artboardCtx.putImageData(next, 0, 0);
  syncDisplayCanvas();
  updateHistoryButtons();
}

function clearArtboard() {
  pushUndoSnapshot();
  artboardCtx.clearRect(0, 0, ARTBOARD_WIDTH, ARTBOARD_HEIGHT);
  syncDisplayCanvas();
}

function exportDrawingAsPng() {
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = ARTBOARD_WIDTH;
  exportCanvas.height = ARTBOARD_HEIGHT;
  const exportCtx = exportCanvas.getContext("2d");

  // Solid studio navy background so transparent eraser strokes render cleanly
  exportCtx.fillStyle = "#090f1f";
  exportCtx.fillRect(0, 0, ARTBOARD_WIDTH, ARTBOARD_HEIGHT);
  exportCtx.drawImage(artboardCanvas, 0, 0);

  const link = document.createElement("a");
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  link.download = `AirBoard-${timestamp}.png`;
  link.href = exportCanvas.toDataURL("image/png");
  link.click();
}

/* ==========================================================================
   Smooth Stroke & Cursor Rendering
   ========================================================================== */
function beginStroke(normX, normY) {
  pushUndoSnapshot();
  const x = normX * ARTBOARD_WIDTH;
  const y = normY * ARTBOARD_HEIGHT;
  state.prevStrokeX = x;
  state.prevStrokeY = y;
  state.prevMidX = x;
  state.prevMidY = y;

  configureStrokeContext(artboardCtx);
  artboardCtx.beginPath();
  artboardCtx.arc(x, y, artboardCtx.lineWidth * 0.5, 0, Math.PI * 2);
  if (state.toolMode === "eraser") {
    artboardCtx.fillStyle = "rgba(0,0,0,1)";
  } else {
    artboardCtx.fillStyle = state.brushColor;
  }
  artboardCtx.fill();
  syncDisplayCanvas();
}

function continueStroke(normX, normY) {
  if (state.prevStrokeX === null || state.prevStrokeY === null) {
    beginStroke(normX, normY);
    return;
  }

  const x = normX * ARTBOARD_WIDTH;
  const y = normY * ARTBOARD_HEIGHT;
  const midX = (state.prevStrokeX + x) * 0.5;
  const midY = (state.prevStrokeY + y) * 0.5;

  configureStrokeContext(artboardCtx);
  artboardCtx.beginPath();
  artboardCtx.moveTo(state.prevMidX, state.prevMidY);
  artboardCtx.quadraticCurveTo(state.prevStrokeX, state.prevStrokeY, midX, midY);
  artboardCtx.stroke();

  state.prevStrokeX = x;
  state.prevStrokeY = y;
  state.prevMidX = midX;
  state.prevMidY = midY;

  syncDisplayCanvas();
}

function endStroke() {
  state.prevStrokeX = null;
  state.prevStrokeY = null;
  state.prevMidX = null;
  state.prevMidY = null;
}

function renderBoardCursor(normX, normY, isDrawingActive) {
  const w = dom.cursorCanvas.width;
  const h = dom.cursorCanvas.height;
  cursorCtx.clearRect(0, 0, w, h);

  if (normX === null || normY === null) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cx = normX * w;
  const cy = normY * h;
  const radius = Math.max(4, (state.brushSize * dpr) / 2);

  cursorCtx.save();
  cursorCtx.beginPath();
  cursorCtx.arc(cx, cy, radius, 0, Math.PI * 2);
  cursorCtx.lineWidth = isDrawingActive ? 2.5 * dpr : 1.8 * dpr;

  if (state.toolMode === "eraser") {
    cursorCtx.strokeStyle = "#f8fafc";
    cursorCtx.fillStyle = "rgba(248, 250, 252, 0.16)";
  } else {
    cursorCtx.strokeStyle = isDrawingActive ? "#10b981" : state.brushColor;
    cursorCtx.fillStyle = isDrawingActive ? "rgba(16, 185, 129, 0.25)" : "rgba(56, 189, 248, 0.15)";
  }

  cursorCtx.fill();
  cursorCtx.stroke();

  // Center precision dot
  cursorCtx.beginPath();
  cursorCtx.arc(cx, cy, 2.2 * dpr, 0, Math.PI * 2);
  cursorCtx.fillStyle = "#ffffff";
  cursorCtx.fill();
  cursorCtx.restore();
}

/* ==========================================================================
   MediaPipe Tasks Vision Initialization (GPU Delegate + CPU Fallback)
   ========================================================================== */
async function ensureHandLandmarker() {
  if (state.handLandmarker) return state.handLandmarker;

  setGlobalStatus("loading", "Loading MediaPipe Hand AI...");
  dom.cameraStatusMessage.textContent = "Downloading MediaPipe vision runtime and hand model...";

  let visionModule;
  try {
    visionModule = await import(MEDIAPIPE_BUNDLE_URL);
  } catch (err) {
    throw new Error(
      "MediaPipe library could not be loaded from CDN. Check your internet connection or firewall and retry."
    );
  }

  const { FilesetResolver, HandLandmarker } = visionModule;
  if (!FilesetResolver || !HandLandmarker) {
    throw new Error("MediaPipe Tasks Vision module loaded with missing exports.");
  }

  let visionFileset;
  try {
    visionFileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
  } catch (err) {
    throw new Error("Failed to load MediaPipe WebAssembly runtime files. Please refresh and check network access.");
  }

  const commonOptions = {
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.6
  };

  // Attempt hardware-accelerated GPU delegate first (ideal for RTX 4060 / modern iGPUs)
  try {
    state.handLandmarker = await HandLandmarker.createFromOptions(visionFileset, {
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate: "GPU"
      },
      ...commonOptions
    });
    state.activeDelegate = "GPU";
    dom.delegateBadge.textContent = "AI: GPU";
    return state.handLandmarker;
  } catch (gpuErr) {
    console.warn("GPU delegate unavailable, falling back to CPU delegate:", gpuErr);
  }

  // Reliable CPU fallback
  try {
    state.handLandmarker = await HandLandmarker.createFromOptions(visionFileset, {
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate: "CPU"
      },
      ...commonOptions
    });
    state.activeDelegate = "CPU";
    dom.delegateBadge.textContent = "AI: CPU";
    return state.handLandmarker;
  } catch (cpuErr) {
    throw new Error(
      "Hand tracking initialization failed (model download or WebAssembly error). Verify internet connectivity and reload."
    );
  }
}

/* ==========================================================================
   Gesture Recognition Logic (Index Finger Raised vs Lowered)
   ========================================================================== */
function dist2D(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

/**
 * Returns true ONLY when the index finger is clearly raised/extended
 * while middle, ring, and pinky fingers remain curled/lowered.
 */
function isIndexFingerDrawGesture(landmarks) {
  const wrist = landmarks[0];

  const indexMcp = landmarks[5];
  const indexPip = landmarks[6];
  const indexTip = landmarks[8];

  const middlePip = landmarks[10];
  const middleTip = landmarks[12];

  const ringPip = landmarks[14];
  const ringTip = landmarks[16];

  const pinkyPip = landmarks[18];
  const pinkyTip = landmarks[20];

  // 1. Index finger must be extended upward AND radially away from wrist
  const indexExtendedVertically = indexTip.y < indexPip.y - 0.025 && indexPip.y < indexMcp.y + 0.02;
  const indexExtendedRadially = dist2D(wrist, indexTip) > dist2D(wrist, indexPip) * 1.15;

  if (!indexExtendedVertically || !indexExtendedRadially) {
    return false;
  }

  // 2. Other three fingers should be lowered/curled so open-palm movements do not draw accidental strokes
  const middleCurled =
    middleTip.y > middlePip.y - 0.015 || dist2D(wrist, middleTip) < dist2D(wrist, middlePip) * 1.12;
  const ringCurled =
    ringTip.y > ringPip.y - 0.015 || dist2D(wrist, ringTip) < dist2D(wrist, ringPip) * 1.12;
  const pinkyCurled =
    pinkyTip.y > pinkyPip.y - 0.015 || dist2D(wrist, pinkyTip) < dist2D(wrist, pinkyPip) * 1.12;

  return middleCurled && ringCurled && pinkyCurled;
}

function drawHandSkeletonOverlay(landmarks, isDrawing) {
  const vw = dom.webcamVideo.videoWidth || 640;
  const vh = dom.webcamVideo.videoHeight || 480;

  if (dom.overlayCanvas.width !== vw || dom.overlayCanvas.height !== vh) {
    dom.overlayCanvas.width = vw;
    dom.overlayCanvas.height = vh;
  }

  overlayCtx.clearRect(0, 0, vw, vh);
  if (!landmarks) return;

  // Draw subtle skeleton lines
  overlayCtx.lineWidth = 2.2;
  overlayCtx.strokeStyle = isDrawing ? "rgba(16, 185, 129, 0.85)" : "rgba(56, 189, 248, 0.7)";
  overlayCtx.beginPath();
  for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
    const [aIdx, bIdx] = HAND_CONNECTIONS[i];
    const a = landmarks[aIdx];
    const b = landmarks[bIdx];
    overlayCtx.moveTo(a.x * vw, a.y * vh);
    overlayCtx.lineTo(b.x * vw, b.y * vh);
  }
  overlayCtx.stroke();

  // Draw landmark joints
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i];
    const isIndexTip = i === 8;
    overlayCtx.beginPath();
    overlayCtx.arc(pt.x * vw, pt.y * vh, isIndexTip ? 7 : 3, 0, Math.PI * 2);
    overlayCtx.fillStyle = isIndexTip ? (isDrawing ? "#10b981" : "#fbbf24") : "#e2e8f0";
    overlayCtx.fill();
  }
}

/* ==========================================================================
   Real-Time 30 FPS Tracking Loop
   ========================================================================== */
function trackingLoop(nowMs) {
  if (!state.isCameraRunning) {
    state.rafId = null;
    return;
  }

  state.rafId = requestAnimationFrame(trackingLoop);

  if (document.hidden) return;
  if (dom.webcamVideo.readyState < 2) return;

  // Pace inference cleanly to ~30 FPS so UI and GPU remain smooth without redundant work
  if (nowMs - state.lastInferenceTimeMs < TRACKING_INTERVAL_MS) {
    return;
  }

  const currentVideoTime = dom.webcamVideo.currentTime;
  if (currentVideoTime === state.lastVideoTime) {
    return; // Skip duplicate video frames gracefully
  }

  state.lastVideoTime = currentVideoTime;
  state.lastInferenceTimeMs = nowMs;
  const safeTimestampMs = Math.max(nowMs, state.lastMediaPipeTimestampMs + 1);
  state.lastMediaPipeTimestampMs = safeTimestampMs;

  const t0 = performance.now();
  let results;
  try {
    results = state.handLandmarker.detectForVideo(dom.webcamVideo, safeTimestampMs);
  } catch (err) {
    console.error("HandLandmarker inference error:", err);
    return;
  }
  const inferMs = performance.now() - t0;
  dom.trackingLatency.textContent = `${inferMs.toFixed(1)} ms`;

  // Rolling 1-second FPS calculation
  state.fpsFrameCount += 1;
  if (state.fpsWindowStartMs === 0) {
    state.fpsWindowStartMs = nowMs;
  } else if (nowMs - state.fpsWindowStartMs >= 1000) {
    state.currentFps = Math.round((state.fpsFrameCount * 1000) / (nowMs - state.fpsWindowStartMs));
    dom.fpsCounter.textContent = `${state.currentFps} FPS`;
    state.fpsFrameCount = 0;
    state.fpsWindowStartMs = nowMs;
  }

  const hasHand = results && results.landmarks && results.landmarks.length > 0;
  if (!hasHand) {
    state.drawFramesCount = 0;
    state.pauseFramesCount += 1;
    if (state.isAirDrawing && state.pauseFramesCount >= 3) {
      state.isAirDrawing = false;
      endStroke();
    }
    filterX.reset();
    filterY.reset();
    overlayCtx.clearRect(0, 0, dom.overlayCanvas.width, dom.overlayCanvas.height);
    renderBoardCursor(null, null, false);
    updateGestureHUD("none", "No Hand Detected");
    return;
  }

  const landmarks = results.landmarks[0];
  const indexTip = landmarks[8];

  // Mirror X horizontally so pointer moves naturally like a mirror
  const rawMirroredX = Math.min(1, Math.max(0, 1 - indexTip.x));
  const rawY = Math.min(1, Math.max(0, indexTip.y));

  const smoothX = filterX.filter(rawMirroredX, nowMs);
  const smoothY = filterY.filter(rawY, nowMs);

  state.pointerX = smoothX;
  state.pointerY = smoothY;

  const gestureWantsDraw = isIndexFingerDrawGesture(landmarks);

  if (gestureWantsDraw) {
    state.drawFramesCount += 1;
    state.pauseFramesCount = 0;

    if (!state.isAirDrawing && state.drawFramesCount >= 2) {
      state.isAirDrawing = true;
      beginStroke(smoothX, smoothY);
    } else if (state.isAirDrawing) {
      continueStroke(smoothX, smoothY);
    }
  } else {
    state.pauseFramesCount += 1;
    state.drawFramesCount = 0;

    if (state.isAirDrawing && state.pauseFramesCount >= 3) {
      state.isAirDrawing = false;
      endStroke();
    }
  }

  drawHandSkeletonOverlay(landmarks, state.isAirDrawing);
  renderBoardCursor(smoothX, smoothY, state.isAirDrawing);

  if (state.isAirDrawing) {
    updateGestureHUD("draw", "Index Raised — Drawing");
  } else {
    updateGestureHUD("hover", "Hand Ready — Hovering");
  }
}

/* ==========================================================================
   Webcam Lifecycle (Start / Stop / Cleanup / Error Handling)
   ========================================================================== */
async function startCamera() {
  if (state.isCameraRunning || state.isStartingCamera) return;

  clearError();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(
      "Browser Camera API Unsupported",
      "Your browser blocked or does not support getUserMedia. Open AirBoard over http://localhost or HTTPS in Google Chrome."
    );
    return;
  }

  state.isStartingCamera = true;
  dom.startCameraBtn.disabled = true;
  dom.stopCameraBtn.disabled = true;

  try {
    // 1. Initialize MediaPipe Hand Landmarker first (or reuse existing instance)
    await ensureHandLandmarker();

    // 2. Request webcam stream
    setGlobalStatus("loading", "Requesting Camera Permission...");
    dom.cameraStatusMessage.textContent = "Waiting for webcam permission in browser prompt...";

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
          frameRate: { ideal: 30, max: 60 }
        },
        audio: false
      });
    } catch (constraintErr) {
      if (constraintErr && constraintErr.name === "OverconstrainedError") {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw constraintErr;
      }
    }

    state.mediaStream = stream;
    dom.webcamVideo.srcObject = stream;

    // Wait for video metadata & ensure playback starts cleanly (prevents black frame)
    await new Promise((resolve, reject) => {
      const timeoutId = setTimeout(() => reject(new Error("Camera video stream timed out.")), 8000);
      dom.webcamVideo.onloadedmetadata = () => {
        clearTimeout(timeoutId);
        resolve();
      };
    });

    await dom.webcamVideo.play();

    // Handle external camera disconnect
    const videoTrack = stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.onended = () => {
        stopCamera();
        showError("Camera Disconnected", "The webcam video feed ended unexpectedly. Reconnect your camera and click Start Camera.");
      };
    }

    // Reset tracking telemetry & start single rAF loop
    state.isCameraRunning = true;
    state.lastVideoTime = -1;
    state.lastInferenceTimeMs = 0;
    state.fpsFrameCount = 0;
    state.fpsWindowStartMs = 0;
    state.drawFramesCount = 0;
    state.pauseFramesCount = 0;
    state.isAirDrawing = false;
    filterX.reset();
    filterY.reset();

    dom.cameraPlaceholder.classList.add("hidden");
    dom.stopCameraBtn.disabled = false;
    dom.cameraStatusMessage.textContent = `Live tracking active (${state.activeDelegate} backend). Raise your index finger to draw.`;
    setGlobalStatus("active", `Camera Live • ${state.activeDelegate}`);

    if (state.rafId === null) {
      state.rafId = requestAnimationFrame(trackingLoop);
    }
  } catch (err) {
    stopCameraTracksOnly();
    dom.startCameraBtn.disabled = false;
    dom.stopCameraBtn.disabled = true;
    handleCameraOrModelError(err);
  } finally {
    state.isStartingCamera = false;
  }
}

function stopCameraTracksOnly() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((track) => track.stop());
    state.mediaStream = null;
  }
  dom.webcamVideo.pause();
  dom.webcamVideo.srcObject = null;
}

function stopCamera() {
  stopCameraTracksOnly();

  state.isCameraRunning = false;
  state.isAirDrawing = false;
  endStroke();
  filterX.reset();
  filterY.reset();

  overlayCtx.clearRect(0, 0, dom.overlayCanvas.width, dom.overlayCanvas.height);
  renderBoardCursor(null, null, false);

  dom.cameraPlaceholder.classList.remove("hidden");
  dom.startCameraBtn.disabled = false;
  dom.stopCameraBtn.disabled = true;
  dom.fpsCounter.textContent = "0 FPS";
  dom.trackingLatency.textContent = "0.0 ms";
  dom.cameraStatusMessage.textContent = "Camera stopped. Click Start Camera to resume.";
  updateGestureHUD("none", "No Hand Detected");
  setGlobalStatus("idle", "Camera Stopped");
}

function handleCameraOrModelError(err) {
  const name = err?.name || "";
  const msg = err?.message || "Unknown error occurred.";

  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    showError(
      "Camera Permission Denied",
      "Chrome blocked webcam access. Click the camera icon in the address bar, select 'Always allow', and click Start Camera again."
    );
    dom.cameraStatusMessage.textContent = "Permission denied. Allow camera access in Chrome settings.";
  } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    showError(
      "Camera Not Found",
      "No webcam was detected on this device. Connect a camera or check Windows Privacy > Camera settings."
    );
    dom.cameraStatusMessage.textContent = "No camera device found.";
  } else if (name === "NotReadableError" || name === "TrackStartError") {
    showError(
      "Camera Busy or In Use",
      "Another application (Zoom, Teams, OBS, or another browser tab) is currently using your webcam. Close it and retry."
    );
    dom.cameraStatusMessage.textContent = "Camera is locked by another app.";
  } else if (name === "SecurityError") {
    showError(
      "Secure Context Required",
      "Webcam access requires HTTPS or http://localhost. Do not open index.html directly via file://."
    );
    dom.cameraStatusMessage.textContent = "Requires localhost or HTTPS.";
  } else {
    showError("Initialization Error", msg);
    dom.cameraStatusMessage.textContent = msg;
  }
}

/* ==========================================================================
   UI Control Bindings & Pointer Fallback
   ========================================================================== */
function setToolMode(mode) {
  state.toolMode = mode;
  const isBrush = mode === "brush";
  dom.brushModeBtn.classList.toggle("active", isBrush);
  dom.brushModeBtn.setAttribute("aria-pressed", String(isBrush));
  dom.eraserModeBtn.classList.toggle("active", !isBrush);
  dom.eraserModeBtn.setAttribute("aria-pressed", String(!isBrush));
  dom.activeModeLabel.textContent = isBrush ? "Mode: Brush" : "Mode: Eraser";
  updateBrushPreview();
}

function setBrushColor(hexColor) {
  state.brushColor = hexColor;
  dom.activeColorHex.textContent = hexColor.toUpperCase();
  dom.customColorPicker.value = hexColor;

  const swatches = dom.colorSwatches.querySelectorAll(".swatch");
  swatches.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.color.toLowerCase() === hexColor.toLowerCase());
  });

  if (state.toolMode === "eraser") {
    setToolMode("brush");
  } else {
    updateBrushPreview();
  }
}

function updateBrushPreview() {
  const scale = Math.max(0.28, Math.min(1, state.brushSize / 32));
  dom.brushSizePreview.style.transform = `scale(${scale.toFixed(2)})`;
  dom.brushSizePreview.style.backgroundColor =
    state.toolMode === "eraser" ? "#94a3b8" : state.brushColor;
}

function getNormalizedPointerCoords(evt) {
  const rect = dom.drawingCanvas.getBoundingClientRect();
  const normX = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
  const normY = Math.min(1, Math.max(0, (evt.clientY - rect.top) / rect.height));
  return { normX, normY };
}

function bindEvents() {
  dom.startCameraBtn.addEventListener("click", startCamera);
  dom.stopCameraBtn.addEventListener("click", stopCamera);
  dom.dismissErrorBtn.addEventListener("click", clearError);

  dom.brushModeBtn.addEventListener("click", () => setToolMode("brush"));
  dom.eraserModeBtn.addEventListener("click", () => setToolMode("eraser"));

  dom.brushSizeSlider.addEventListener("input", (e) => {
    state.brushSize = Number(e.target.value);
    dom.brushSizeValue.textContent = `${state.brushSize} px`;
    updateBrushPreview();
  });

  const smoothingLabels = {
    1: "Ultra Fast",
    2: "Responsive",
    3: "Balanced",
    4: "Smooth",
    5: "Max Stability"
  };

  dom.smoothingSlider.addEventListener("input", (e) => {
    const level = Number(e.target.value);
    filterX.setProfile(level);
    filterY.setProfile(level);
    dom.smoothingValue.textContent = smoothingLabels[level] || "Balanced";
  });

  dom.colorSwatches.addEventListener("click", (e) => {
    const swatch = e.target.closest(".swatch");
    if (swatch && swatch.dataset.color) {
      setBrushColor(swatch.dataset.color);
    }
  });

  dom.customColorPicker.addEventListener("input", (e) => {
    setBrushColor(e.target.value);
  });

  dom.undoBtn.addEventListener("click", undoLastAction);
  dom.redoBtn.addEventListener("click", redoLastAction);
  dom.clearBtn.addEventListener("click", clearArtboard);
  dom.savePngBtn.addEventListener("click", exportDrawingAsPng);

  // Mouse / Touch drawing support on canvas
  dom.drawingCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    dom.drawingCanvas.setPointerCapture(e.pointerId);
    state.isPointerDrawing = true;
    const { normX, normY } = getNormalizedPointerCoords(e);
    beginStroke(normX, normY);
    renderBoardCursor(normX, normY, true);
  });

  dom.drawingCanvas.addEventListener("pointermove", (e) => {
    const { normX, normY } = getNormalizedPointerCoords(e);
    if (state.isPointerDrawing) {
      continueStroke(normX, normY);
      renderBoardCursor(normX, normY, true);
    } else if (!state.isCameraRunning) {
      renderBoardCursor(normX, normY, false);
    }
  });

  const stopPointerStroke = () => {
    if (!state.isPointerDrawing) return;
    state.isPointerDrawing = false;
    endStroke();
  };

  dom.drawingCanvas.addEventListener("pointerup", stopPointerStroke);
  dom.drawingCanvas.addEventListener("pointercancel", stopPointerStroke);
  dom.drawingCanvas.addEventListener("pointerleave", () => {
    stopPointerStroke();
    if (!state.isCameraRunning) {
      renderBoardCursor(null, null, false);
    }
  });

  // Keyboard shortcuts (Ctrl+Z / Ctrl+Y)
  window.addEventListener("keydown", (e) => {
    const isMod = e.ctrlKey || e.metaKey;
    if (!isMod) return;
    if (e.key.toLowerCase() === "z" && !e.shiftKey) {
      e.preventDefault();
      undoLastAction();
    } else if (e.key.toLowerCase() === "y" || (e.key.toLowerCase() === "z" && e.shiftKey)) {
      e.preventDefault();
      redoLastAction();
    }
  });

  // Responsive non-destructive resize handling
  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(() => resizeCanvasesPreservingArt());
    observer.observe(dom.canvasStage);
  } else {
    window.addEventListener("resize", resizeCanvasesPreservingArt);
  }

  // Clean up camera hardware on page unload
  window.addEventListener("beforeunload", stopCameraTracksOnly);
}

/* ==========================================================================
   Bootstrap Application
   ========================================================================== */
function init() {
  resizeCanvasesPreservingArt();
  updateBrushPreview();
  updateHistoryButtons();
  bindEvents();
}

init();
