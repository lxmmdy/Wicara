import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

// Fallback class list matching your 47-class model (overridden by meta.json if present)
let CLASSES = [
  "A","B","C","D","E","F","G","H","I","J","K","L","M",
  "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
  "AWAK","BALIK","BERAPA","LAPAR","MAAF","MAHU","MAKAN",
  "MINUM","PERGI","PUKUL","SAKIT","SALAH","SAYA","SEKARANG",
  "SIHAT","SUDAH","TANDAS","TIDAK","TOLONG","WAKTU","YA"
];
let CONF_THRESHOLD = 0.70;
const BUFFER_SIZE = 5;
const HOLD_FRAMES_TO_APPEND = 12; // ~0.4s steady hold appends token to sentence

let handLandmarker = null;
let tfliteModel = null;
let running = false;
let probBuffer = [];
let lastStableClass = "";
let stableCounter = 0;
let lastAppendedClass = "";

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const statusBadge = document.getElementById("modelStatus");
const btnStartCam = document.getElementById("btnStartCam");
const btnStopCam = document.getElementById("btnStopCam");
const liveSignEl = document.getElementById("liveSign");
const liveConfEl = document.getElementById("liveConf");
const transcriptEl = document.getElementById("signTranscript");

// 1. Initialize Meta, TFLite Model, and MediaPipe HandLandmarker
async function init() {
  try {
    // Load meta.json
    try {
      const metaRes = await fetch("./meta.json");
      if (metaRes.ok) {
        const meta = await metaRes.json();
        if (Array.isArray(meta.labels)) CLASSES = meta.labels;
        else if (Array.isArray(meta.classes)) CLASSES = meta.classes;
        if (typeof meta.threshold === "number") CONF_THRESHOLD = meta.threshold;
      }
    } catch (_) {
      console.warn("Using default 47 classes & 0.70 threshold.");
    }

    // Load TFLite WASM (/wasm/ directory) & model.tflite
    tflite.setWasmPath("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/wasm/");
    tfliteModel = await tflite.loadTFLiteModel("./model.tflite");

    // Load MediaPipe HandLandmarker (num_hands = 2)
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5
    });

    statusBadge.textContent = "Ready (47 BIM Classes • Offline TFLite)";
    statusBadge.className = "badge ready";
    btnStartCam.disabled = false;
  } catch (err) {
    console.error(err);
    statusBadge.textContent = `Init Error: ${err?.message || err}`;
  }
}

// 2. Exact 129-Feature Geometric Normalization (43 tokens x 3)
function extract129Features(landmarksList) {
  // Sort hands left-to-right by wrist X (landmark 0)
  const hands = [...landmarksList].sort((a, b) => a[0].x - b[0].x);
  const feat = new Float32Array(129); // Zero-initialized

  const normalizeHand = (lm) => {
    const wx = lm[0].x, wy = lm[0].y, wz = lm[0].z;
    const mx = lm[9].x, my = lm[9].y;
    const scale = Math.max(Math.hypot(mx - wx, my - wy), 1e-6);
    const out = new Float32Array(63);
    for (let i = 0; i < 21; i++) {
      out[i * 3]     = (lm[i].x - wx) / scale;
      out[i * 3 + 1] = (lm[i].y - wy) / scale;
      out[i * 3 + 2] = (lm[i].z - wz) / scale;
    }
    return { out, wx, wy, scale };
  };

  const h1 = normalizeHand(hands[0]);
  feat.set(h1.out, 0); // Tokens 0..20 (indices 0..62)

  if (hands.length > 1) {
    const h2 = normalizeHand(hands[1]);
    feat.set(h2.out, 63); // Tokens 21..41 (indices 63..125)
    // Token 42: Inter-hand offset [dx/s1, dy/s1, s2/s1]
    feat[126] = (h2.wx - h1.wx) / h1.scale;
    feat[127] = (h2.wy - h1.wy) / h1.scale;
    feat[128] = h2.scale / h1.scale;
  }

  return feat;
}

// 3. Webcam Loop & TFLite Prediction
btnStartCam.addEventListener("click", async () => {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  running = true;
  btnStartCam.disabled = true;
  btnStopCam.disabled = false;
  predictLoop();
});

btnStopCam.addEventListener("click", () => {
  running = false;
  if (video.srcObject) {
    video.srcObject.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  probBuffer = [];
  btnStartCam.disabled = false;
  btnStopCam.disabled = true;
  liveSignEl.textContent = "Camera Stopped";
  liveConfEl.textContent = "0.0%";
});

function predictLoop() {
  if (!running) return;

  const nowMs = performance.now();
  const results = handLandmarker.detectForVideo(video, nowMs);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (results.landmarks && results.landmarks.length > 0) {
    // Draw hand skeletons
    const drawer = new DrawingUtils(ctx);
    for (const lm of results.landmarks) {
      drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "#34d399", lineWidth: 2 });
      drawer.drawLandmarks(lm, { color: "#60a5fa", radius: 3 });
    }

    // Build (1, 43, 3) tensor & run TFLite model
    const features = extract129Features(results.landmarks);
    const probs = tf.tidy(() => {
      const inputTensor = tf.tensor(features, [1, 43, 3], "float32");
      const outputTensor = tfliteModel.predict(inputTensor);
      return outputTensor.dataSync();
    });

    // 5-frame rolling probability smoothing
    probBuffer.push(Float32Array.from(probs));
    if (probBuffer.length > BUFFER_SIZE) probBuffer.shift();

    const avgProbs = new Float32Array(CLASSES.length);
    for (const p of probBuffer) {
      for (let i = 0; i < CLASSES.length; i++) avgProbs[i] += p[i] / probBuffer.length;
    }

    let bestIdx = 0;
    for (let i = 1; i < avgProbs.length; i++) {
      if (avgProbs[i] > avgProbs[bestIdx]) bestIdx = i;
    }

    const bestConf = avgProbs[bestIdx];
    const bestLabel = CLASSES[bestIdx];

    if (bestConf >= CONF_THRESHOLD) {
      liveSignEl.textContent = bestLabel;
      liveConfEl.textContent = `${(bestConf * 100).toFixed(1)}%`;

      // Append to transcript if held steady
      if (bestLabel === lastStableClass) {
        stableCounter++;
        if (stableCounter === HOLD_FRAMES_TO_APPEND && bestLabel !== lastAppendedClass) {
          appendToken(bestLabel);
          lastAppendedClass = bestLabel;
        }
      } else {
        lastStableClass = bestLabel;
        stableCounter = 1;
      }
    } else {
      liveSignEl.textContent = "Unknown sign";
      liveConfEl.textContent = `${(bestConf * 100).toFixed(1)}%`;
      stableCounter = 0;
    }
  } else {
    probBuffer = [];
    stableCounter = 0;
    lastAppendedClass = "";
    liveSignEl.textContent = "No hand detected";
    liveConfEl.textContent = "0.0%";
  }

  requestAnimationFrame(predictLoop);
}

function appendToken(token) {
  const cur = transcriptEl.value;
  if (token.length > 1) {
    // Word sign: add with spaces
    transcriptEl.value = (cur + (cur && !cur.endsWith(" ") ? " " : "") + token + " ");
  } else {
    // Single letter fingerspelling
    transcriptEl.value = cur + token;
  }
}

// 4. Transcript Controls & Text-to-Speech (TTS)
document.getElementById("btnSpace").onclick = () => (transcriptEl.value += " ");
document.getElementById("btnBackspace").onclick = () => (transcriptEl.value = transcriptEl.value.slice(0, -1));
document.getElementById("btnClear").onclick = () => {
  transcriptEl.value = "";
  lastAppendedClass = "";
};

document.getElementById("btnSpeak").onclick = () => {
  const text = transcriptEl.value.trim();
  if (!text) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = "ms-MY"; // Bahasa Melayu voice (falls back to default if unavailable)
  speechSynthesis.cancel();
  speechSynthesis.speak(utter);
};

// 5. Speech-to-Text (STT) & Speech-to-BIM Token Mapper
const speechInput = document.getElementById("speechInput");
const bimVisualGrid = document.getElementById("bimVisualGrid");
const btnMic = document.getElementById("btnMic");

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRecognition) {
  const rec = new SpeechRecognition();
  rec.lang = "ms-MY";
  rec.interimResults = false;

  btnMic.onclick = () => {
    rec.start();
    btnMic.textContent = "Listening...";
  };

  rec.onresult = (e) => {
    const spoken = e.results[0][0].transcript;
    speechInput.value = spoken;
    renderBimTokens(spoken);
  };

  rec.onend = () => (btnMic.textContent = "🎤 Start Listening");
} else {
  btnMic.disabled = true;
  btnMic.textContent = "Mic Unsupported in Browser";
}

document.getElementById("btnTranslateText").onclick = () => renderBimTokens(speechInput.value);

function renderBimTokens(rawText) {
  bimVisualGrid.innerHTML = "";
  const words = rawText.toUpperCase().replace(/[^A-Z\s]/g, "").trim().split(/\s+/).filter(Boolean);
  if (!words.length) return;

  const wordSet = new Set(CLASSES.filter((c) => c.length > 1));

  for (const w of words) {
    if (wordSet.has(w)) {
      const card = document.createElement("div");
      card.className = "token-card";
      card.innerHTML = `<div class="sign-label">${w}</div><div class="sign-type">BIM Word Sign</div>`;
      bimVisualGrid.appendChild(card);
    } else {
      for (const ch of w) {
        const card = document.createElement("div");
        card.className = "token-card spell";
        card.innerHTML = `<div class="sign-label">${ch}</div><div class="sign-type">Fingerspell</div>`;
        bimVisualGrid.appendChild(card);
      }
    }
  }
}

init();
