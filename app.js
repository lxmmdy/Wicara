import {
  HandLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";
import { loadLiteRt, loadAndCompile, Tensor } from "https://cdn.jsdelivr.net/npm/@litertjs/core/+esm";

// Constants matching app_logic.py & config.py
const HOLD_FRAMES = 4;
const WORD_GAP_S = 2.0;
const SMOOTH_N = 3;
const FLIP_CAMERA = true;
const PLACEHOLDER = "Signs and speech will appear here.";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]
];

let LABELS = [
  "A","B","C","D","E","F","G","H","I","J","K","L","M",
  "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
  "AWAK","BALIK","BERAPA","LAPAR","MAAF","MAHU","MAKAN",
  "MINUM","PERGI","PUKUL","SAKIT","SALAH","SAYA","SEKARANG",
  "SIHAT","SUDAH","TANDAS","TIDAK","TOLONG","WAKTU","YA"
];
let THRESHOLD = 0.70;
let modelKb = 24;

// Caption & Committer (exact port of app_logic.py)
class Caption {
  constructor() {
    this.lines = [""];
    this.undoStack = [];
    this.lastT = 0;
  }
  _push() {
    this.undoStack.push([...this.lines]);
    if (this.undoStack.length > 50) this.undoStack.shift();
  }
  addSign(label, nowSec) {
    this._push();
    let line = this.lines[this.lines.length - 1];
    if (label.length === 1) {
      if (line && !line.endsWith(" ") && (nowSec - this.lastT > WORD_GAP_S)) {
        line += " ";
      }
      line += label;
    } else {
      if (line && !line.endsWith(" ")) line += " ";
      const cap = label.charAt(0).toUpperCase() + label.slice(1).toLowerCase();
      line += cap + " ";
    }
    this.lines[this.lines.length - 1] = line;
    this.lastT = nowSec;
  }
  addSpeech(text) {
    const clean = text.trim();
    if (!clean) return;
    this._push();
    if (this.lines[this.lines.length - 1].trim()) {
      this.lines.push(clean);
    } else {
      this.lines[this.lines.length - 1] = clean;
    }
    this.lines.push("");
  }
  undo() {
    if (this.undoStack.length) this.lines = this.undoStack.pop();
  }
  clear() {
    this._push();
    this.lines = [""];
  }
  get full() {
    return this.lines.map(l => l.replace(/\s+$/, "")).filter(Boolean).join("\n");
  }
}

class Committer {
  constructor(hold = HOLD_FRAMES) {
    this.hold = hold;
    this.cand = null;
    this.n = 0;
    this.armed = true;
    this.last = null;
  }
  handLost() {
    this.cand = null;
    this.n = 0;
    this.armed = true;
  }
  unsure() {
    this.cand = null;
    this.n = 0;
  }
  update(label) {
    if (label !== this.cand) {
      this.cand = label;
      this.n = 0;
      if (label !== this.last) this.armed = true;
    }
    this.n += 1;
    if (this.n >= this.hold && this.armed) {
      this.armed = false;
      this.last = label;
      return [label, 1.0];
    }
    return [null, this.armed ? Math.min(this.n / this.hold, 1.0) : 0.0];
  }
}

// State
const caption = new Caption();
const committer = new Committer();
let capSize = 32;
let handLandmarker = null;
let tfliteModel = null;
let probBuf = [];
let flashUntil = 0;
let lastUiKey = "";
let fps = 0;
let lastStatTime = 0;
let running = false;
let busy = false;
let loadMsg = "loading model...";

// DOM Elements
const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const captionBox = document.getElementById("captionBox");
const bigSign = document.getElementById("bigSign");
const confFill = document.getElementById("confFill");
const thrMarker = document.getElementById("thrMarker");
const confText = document.getElementById("confText");
const holdFill = document.getElementById("holdFill");
const statusChip = document.getElementById("statusChip");
const micState = document.getElementById("micState");
const btnVoice = document.getElementById("btnVoice");
const chkFocus = document.getElementById("chkFocus");
const statText = document.getElementById("statText");

function refreshCaption() {
  const txt = caption.full;
  captionBox.textContent = txt || PLACEHOLDER;
  captionBox.classList.toggle("muted", !txt);
  captionBox.scrollTop = captionBox.scrollHeight;
}

// LiteRT wasm needs fixed shapes: turn the model's dynamic batch (-1) into 1 in memory.
function fixDynamicBatch(buf) {
  const b = new Uint8Array(buf.slice(0));
  const dv = new DataView(b.buffer);
  const u32 = (p) => dv.getUint32(p, true);
  const i32 = (p) => dv.getInt32(p, true);
  const u16 = (p) => dv.getUint16(p, true);
  const field = (tab, n) => {
    const vt = tab - i32(tab);
    if (4 + 2 * n >= u16(vt)) return null;
    const off = u16(vt + 4 + 2 * n);
    return off ? tab + off : null;
  };
  const vec = (tab, n) => {
    const f = field(tab, n);
    if (f === null) return [0, 0];
    const st = f + u32(f);
    return [st + 4, u32(st)];
  };
  const elem = (st, i) => { const p = st + 4 * i; return p + u32(p); };

  let patched = 0;
  const [sgS, nsg] = vec(u32(0), 2);
  for (let g = 0; g < nsg; g++) {
    const [tS, nt] = vec(elem(sgS, g), 0);
    for (let i = 0; i < nt; i++) {
      const [sS, sN] = vec(elem(tS, i), 7);
      for (let k = 0; k < sN; k++) {
        if (i32(sS + 4 * k) === -1) { dv.setInt32(sS + 4 * k, 1, true); patched++; }
      }
    }
  }
  return [b, patched];
}

// 1. Load Meta, MediaPipe (CPU + IMAGE mode) & LiteRT
async function initModels() {
  try {
    const metaRes = await fetch("./meta.json");
    if (metaRes.ok) {
      const meta = await metaRes.json();
      if (Array.isArray(meta.labels)) LABELS = meta.labels;
      if (typeof meta.threshold === "number") THRESHOLD = meta.threshold;
    }
  } catch (_) {}
  thrMarker.style.left = `${THRESHOLD * 100}%`;

  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "CPU"
      },
      runningMode: "IMAGE",
      numHands: 2,
      minHandDetectionConfidence: 0.25,
      minHandPresenceConfidence: 0.25,
      minTrackingConfidence: 0.25
    });
    statText.textContent = "Hand tracker ready, loading LiteRT...";

    const headRes = await fetch("./model.tflite", { method: "HEAD" });
    if (!headRes.ok) throw new Error("model.tflite not found in folder");
    const len = headRes.headers.get("content-length");
    modelKb = len ? Math.round(Number(len) / 1024) : 24;

    await loadLiteRt("https://cdn.jsdelivr.net/npm/@litertjs/core/wasm/");
    const modelBuf = await (await fetch("./model.tflite", { cache: "no-store" })).arrayBuffer();
    const [fixedModel, nPatched] = fixDynamicBatch(modelBuf);
    console.log("model bytes:", modelBuf.byteLength, "| dynamic dims patched in memory:", nPatched);
    tfliteModel = await loadAndCompile(fixedModel, { accelerator: "wasm" });

    loadMsg = "model OK";
    statText.textContent = `Ready | model ${modelKb} KB | threshold ${THRESHOLD.toFixed(2)}`;
  } catch (err) {
    loadMsg = `LOAD ERROR: ${err.message}`;
    statText.textContent = loadMsg;
    console.error(err);
  }
}

// 2. Exact 129-feature extraction (mirrors features.py)
function handsToFeature(hands) {
  if (!hands || hands.length === 0) return null;
  const sorted = [...hands].sort((a, b) => a[0].x - b[0].x).slice(0, 2);
  const feat = new Float32Array(129);

  const normHand = (lm) => {
    const wx = lm[0].x, wy = lm[0].y, wz = lm[0].z;
    const scale = Math.max(Math.hypot(lm[9].x - wx, lm[9].y - wy), 1e-6);
    const out = new Float32Array(63);
    for (let i = 0; i < 21; i++) {
      out[i * 3] = (lm[i].x - wx) / scale;
      out[i * 3 + 1] = (lm[i].y - wy) / scale;
      out[i * 3 + 2] = (lm[i].z - wz) / scale;
    }
    return { out, wx, wy, scale };
  };

  const h1 = normHand(sorted[0]);
  feat.set(h1.out, 0);

  if (sorted.length === 2) {
    const h2 = normHand(sorted[1]);
    feat.set(h2.out, 63);
    feat[126] = (h2.wx - h1.wx) / h1.scale;
    feat[127] = (h2.wy - h1.wy) / h1.scale;
    feat[128] = h2.scale / h1.scale;
  }
  return feat;
}

async function predict(feat) {
  const inputTensor = new Tensor(feat, [1, 43, 3]);
  const outputs = await tfliteModel.run(inputTensor);
  let outTensor;
  if (outputs instanceof Tensor) outTensor = outputs;
  else if (Array.isArray(outputs)) outTensor = outputs[0];
  else outTensor = Object.values(outputs)[0];

  if (!outTensor || typeof outTensor.toTypedArray !== "function") {
    console.error("Unexpected run() output:", outputs);
    throw new Error("Unexpected model output, see console");
  }
  const probs = Array.from(outTensor.toTypedArray());

  inputTensor.delete();
  outTensor.delete();

  probBuf.push(probs);
  if (probBuf.length > SMOOTH_N) probBuf.shift();

  const avg = new Float32Array(LABELS.length);
  for (const p of probBuf) {
    for (let i = 0; i < avg.length; i++) avg[i] += p[i] / probBuf.length;
  }

  let bestIdx = 0;
  for (let i = 1; i < avg.length; i++) {
    if (avg[i] > avg[bestIdx]) bestIdx = i;
  }
  return [LABELS[bestIdx], avg[bestIdx]];
}

function updateSignCard(label, conf, prog, state) {
  const key = `${label}|${conf.toFixed(2)}|${prog.toFixed(2)}|${state}`;
  if (key === lastUiKey) return;
  lastUiKey = key;

  bigSign.textContent = label;
  bigSign.classList.toggle("word", label.length > 4);

  confFill.style.width = `${conf * 100}%`;
  confFill.className = `meter-fill ${conf >= THRESHOLD ? "ok" : "warn"}`;
  confText.textContent = conf > 0 ? `${Math.round(conf * 100)}% sure` : "\u00A0";

  holdFill.style.width = `${prog * 100}%`;

  const stateMap = {
    idle: ["Show your hand to the camera", "idle"],
    ok: ["Hold the sign still", "ok"],
    added: ["Added to caption", "added"],
    unsure: ["Not sure - try again", "unsure"]
  };
  const [msg, cls] = stateMap[state];
  statusChip.textContent = msg;
  statusChip.className = `status-chip ${cls}`;
}

async function processSign(hands) {
  const nowSec = performance.now() / 1000;
  const feat = handsToFeature(hands);
  if (!feat) {
    probBuf = [];
    committer.handLost();
    updateSignCard("-", 0, 0, "idle");
    return;
  }

  const [label, conf] = await predict(feat);
  if (conf >= THRESHOLD) {
    const [add, prog] = committer.update(label);
    if (add) {
      caption.addSign(add, nowSec);
      flashUntil = nowSec + 0.8;
      refreshCaption();
    }
    updateSignCard(label, conf, prog, nowSec < flashUntil ? "added" : "ok");
  } else {
    committer.unsure();
    updateSignCard("?", conf, 0, "unsure");
  }
}

// 3. Render mirrored frame, detect via CPU ImageData, draw skeleton
function tick() {
  if (!running) return;
  const t0 = performance.now();

  try {
    if (video.readyState >= 2 && video.videoWidth > 0) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const w = canvas.width;
      const h = canvas.height;

      // Draw mirrored frame onto canvas
      ctx.save();
      if (FLIP_CAMERA) {
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, 0, 0, w, h);
      ctx.restore();

      // Extract raw CPU pixels so MediaPipe never sees a blank WebGL texture
      const imgData = ctx.getImageData(0, 0, w, h);

      let hands = [];
      if (handLandmarker) {
        const res = handLandmarker.detect(imgData);
        hands = res.landmarks || [];
      }

      // Privacy Spotlight ("Focus on hands")
      if (chkFocus.checked) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
        ctx.fillRect(0, 0, w, h);

        if (hands.length > 0) {
          const temp = document.createElement("canvas");
          temp.width = w;
          temp.height = h;
          temp.getContext("2d").putImageData(imgData, 0, 0);

          ctx.save();
          ctx.beginPath();
          for (const lm of hands) {
            let minX = w, minY = h, maxX = 0, maxY = 0;
            for (const p of lm) {
              const px = p.x * w, py = p.y * h;
              if (px < minX) minX = px;
              if (py < minY) minY = py;
              if (px > maxX) maxX = px;
              if (py > maxY) maxY = py;
            }
            ctx.roundRect(
              Math.max(minX - 28, 0),
              Math.max(minY - 28, 0),
              Math.min(maxX - minX + 56, w),
              Math.min(maxY - minY + 56, h),
              16
            );
          }
          ctx.clip();
          ctx.drawImage(temp, 0, 0);
          ctx.restore();
        }
      }

      // Draw green skeleton & red dots
      for (const lm of hands) {
        ctx.strokeStyle = "#00ff00";
        ctx.lineWidth = 2;
        for (const [a, b] of HAND_CONNECTIONS) {
          ctx.beginPath();
          ctx.moveTo(lm[a].x * w, lm[a].y * h);
          ctx.lineTo(lm[b].x * w, lm[b].y * h);
          ctx.stroke();
        }
        ctx.fillStyle = "#ff0000";
        for (const p of lm) {
          ctx.beginPath();
          ctx.arc(p.x * w, p.y * h, 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (tfliteModel && !busy) {
        busy = true;
        processSign(hands)
          .catch((err) => {
            statText.textContent = `Predict error: ${err.message}`;
            console.error(err);
          })
          .finally(() => { busy = false; });
      }

      const dt = (performance.now() - t0) / 1000;
      fps = fps ? 0.9 * fps + 0.1 / Math.max(dt, 1e-4) : 1 / Math.max(dt, 1e-4);
      if (t0 - lastStatTime > 500) {
        lastStatTime = t0;
        statText.textContent = `${Math.round(fps)} FPS | ${tfliteModel ? "model " + modelKb + " KB" : loadMsg} | threshold ${THRESHOLD.toFixed(2)}`;
      }
    }
  } catch (err) {
    statText.textContent = `Error: ${err.message}`;
    console.error(err);
  }

  requestAnimationFrame(tick);
}

// 4. Simultaneous Voice-to-Text (BM + EN via Web Speech API)
let voiceActive = false;
let langKey = "AUTO";
let recognition = null;
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;

function getSpeechLang() {
  if (langKey === "MS") return "ms-MY";
  if (langKey === "EN") return "en-MY";
  return "ms-MY";
}

function startVoice() {
  if (!SpeechRec) {
    micState.textContent = "Speech API unsupported (use Chrome/Edge)";
    micState.className = "mic-state error";
    return;
  }
  stopVoice();
  voiceActive = true;
  btnVoice.classList.add("active");
  micState.textContent = "Listening (BM / EN)...";
  micState.className = "mic-state active";

  recognition = new SpeechRec();
  recognition.lang = getSpeechLang();
  recognition.continuous = true;
  recognition.interimResults = false;

  recognition.onresult = (event) => {
    const last = event.results[event.results.length - 1];
    if (last.isFinal) {
      const text = last[0].transcript.trim();
      if (text) {
        caption.addSpeech(text);
        refreshCaption();
        micState.textContent = `Heard: "${text}"`;
        micState.className = "mic-state heard";
      }
    }
  };

  recognition.onerror = (event) => {
    if (event.error === "no-speech") return;
    micState.textContent = `Mic error: ${event.error}`;
    micState.className = "mic-state error";
  };

  recognition.onend = () => {
    if (voiceActive) {
      try { recognition.start(); } catch (_) {}
    }
  };

  recognition.start();
}

function stopVoice() {
  voiceActive = false;
  btnVoice.classList.remove("active");
  if (recognition) {
    recognition.onend = null;
    try { recognition.stop(); } catch (_) {}
    recognition = null;
  }
  micState.textContent = "Mic Off (Press V or click Mic)";
  micState.className = "mic-state";
}

// 5. Event Listeners & Keyboard Shortcuts
document.getElementById("btnStartCam").addEventListener("click", async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    video.srcObject = stream;
    await new Promise((resolve) => {
      if (video.readyState >= 2) return resolve();
      video.onloadedmetadata = () => resolve();
    });
    await video.play();
    document.getElementById("camPrompt").classList.add("hidden");
    running = true;
    tick();
  } catch (err) {
    alert("Could not access webcam: " + err.message);
  }
});

btnVoice.addEventListener("click", () => (voiceActive ? stopVoice() : startVoice()));

document.querySelectorAll(".lang-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".lang-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    langKey = btn.dataset.lang;
    if (voiceActive) startVoice();
  });
});

document.getElementById("btnClear").addEventListener("click", () => {
  caption.clear();
  refreshCaption();
});

document.getElementById("btnUndo").addEventListener("click", () => {
  caption.undo();
  refreshCaption();
});

document.getElementById("btnFontUp").addEventListener("click", () => {
  capSize = Math.min(capSize + 4, 60);
  captionBox.style.fontSize = `${capSize}px`;
});

document.getElementById("btnFontDown").addEventListener("click", () => {
  capSize = Math.max(capSize - 4, 20);
  captionBox.style.fontSize = `${capSize}px`;
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key.toLowerCase() === "v") {
    voiceActive ? stopVoice() : startVoice();
  } else if (e.key.toLowerCase() === "c") {
    caption.clear();
    refreshCaption();
  } else if (e.key === "Backspace") {
    e.preventDefault();
    caption.undo();
    refreshCaption();
  }
});

initModels();
