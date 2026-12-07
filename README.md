# Wicara Web: MSL Bidirectional Translator

A browser-based translator for **Malaysian Sign Language (MSL)**. It turns signs into live captions and speech into text, so a Deaf and a hearing person can hold a conversation on one screen.

Everything runs in the browser. There is no backend server, and no video leaves your device.

## Features

- **Sign to text:** hand tracking and sign recognition from the webcam in real time
- **47 signs:** 26 letters (A–Z) and 21 common words
- **Live conversation caption** with Undo, Clear and font size (A- / A+) controls
- **Voice to text:** speech recognition for Bahasa Malaysia and English (AUTO / MS / EN)
- **Hold-to-confirm:** a sign is added to the caption only after you hold it steady, which avoids accidental letters
- **Focus on hands:** optional privacy spotlight that hides everything except your hands
- **Keyboard shortcuts** for hands-free control

### Supported signs

| Type | Signs |
|------|-------|
| Letters | A B C D E F G H I J K L M N O P Q R S T U V W X Y Z |
| Words | AWAK, BALIK, BERAPA, LAPAR, MAAF, MAHU, MAKAN, MINUM, PERGI, PUKUL, SAKIT, SALAH, SAYA, SEKARANG, SIHAT, SUDAH, TANDAS, TIDAK, TOLONG, WAKTU, YA |

## How it works

```
Webcam frame
   -> MediaPipe HandLandmarker   (21 landmarks per hand, up to 2 hands)
   -> feature extraction         (129 numbers, same logic as features.py)
   -> LiteRT.js + model.tflite   (small CNN, about 24 KB)
   -> smoothing + hold-to-confirm
   -> caption
```

1. Hand landmarks are detected with [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
2. The landmarks become a `[43, 3]` feature input: wrist-relative, scale-normalised coordinates for each hand (21 points each), plus one row holding the offset and size ratio between the two hands.
3. A small CNN (`model.tflite`) runs in the browser with [LiteRT.js](https://ai.google.dev/edge/litert) (WebAssembly).
4. Probabilities are averaged over the last few frames. A sign is added to the caption only when it stays above the confidence threshold for several frames.

## Project structure

```
wicara-web/
├── index.html      # UI layout
├── style.css       # styling
├── app.js          # camera, hand tracking, recognition, voice, caption logic
├── model.tflite    # trained sign classifier
└── meta.json       # labels, input shape, confidence threshold
```

## Getting started

### Requirements

- A modern browser. **Chrome or Edge is recommended** because voice recognition depends on the browser's Web Speech API (not available in Firefox)
- A webcam
- An internet connection on first load (MediaPipe, LiteRT and the hand model are loaded from CDNs)

### Run locally

The page must be served over `http://localhost` or `https`. Opening `index.html` directly (`file://`) will not work, because ES modules, `fetch()` and camera access are blocked.

```bash
cd wicara-web
python -m http.server 8000
```

Then open <http://localhost:8000>, click **Start Camera** and allow camera access.

### Deploy

It is a static site, so it works on GitHub Pages, Netlify, Vercel and similar hosts. It must be served over HTTPS.

## Usage

1. Click **Start Camera**.
2. Show a sign clearly in view of the camera. The big letter or word on the right is the live recognition.
3. **Hold the sign still** until the progress bar fills. It is then added to the caption.
4. Use **Undo** or **Clear** to fix mistakes.
5. Click the mic (or press `V`) to turn on voice-to-text for the other person. Choose **AUTO**, **MS** or **EN** for the spoken language.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `V` | Toggle microphone |
| `C` | Clear caption |
| `Backspace` | Undo last sign |
| `Esc` | Quit |

## Updating the model

The page reads its labels and settings from `meta.json`, so new data does not need any code changes.

1. Record new samples with `02_record_gestures.py`.
2. Retrain with `03_train.py`.
3. Copy the new **`model.tflite` and `meta.json` together** into this folder, overwriting the old files. The model has one output per label, so the two files must always match.
4. Hard-refresh the page (`Ctrl + Shift + R`).

> **Important:** the feature extraction in `app.js` (`handsToFeature`) must produce the same numbers as `features.py` in the training project. If you change one, change the other and retrain.

Notes:

- The exported model has a dynamic batch dimension (`[-1, 43, 3]`), which LiteRT.js on WebAssembly rejects. `app.js` fixes this in memory when the model is loaded (it sets the batch to 1), so you do not need to re-export the file.
- The current model classifies a **single frame (a pose)**. It cannot recognise signs that depend on movement. Motion signs need a sequence model and a rolling frame buffer in `app.js`.

## Configuration

Settings at the top of `app.js` and in `meta.json`:

| Setting | Where | Effect |
|---------|-------|--------|
| `threshold` | `meta.json` | Minimum confidence (0–1) to accept a sign. Default `0.70` |
| `HOLD_FRAMES` | `app.js` | Frames a sign must be held before it is added |
| `SMOOTH_N` | `app.js` | Number of frames averaged to smooth predictions |

## Performance tips

If the page is laggy:

- Lower the camera resolution in the `getUserMedia` call (for example 480×360).
- Run hand detection on every second frame and draw every frame.
- Untick **Focus on hands** if you do not need it.
- Use Chrome or Edge with hardware acceleration enabled.

## Troubleshooting

| Problem | Likely cause and fix |
|---------|----------------------|
| Buttons do nothing, footer stays on "Loading model..." | `app.js` failed to load. Open the browser console (F12) and check the first error. Make sure you are using `http://localhost`, not `file://` |
| Camera does not start | Allow camera permission, close other apps using the camera, and use `localhost` or HTTPS |
| Skeleton does not appear | The result field is `res.landmarks` (not `handLandmarks`). Check the console for model download errors |
| Skeleton appears but no letters | Check the footer or console for a `LOAD ERROR` or `Predict error` message |
| `TensorBuffer ranked tensor type ... does not match` | Dynamic batch size in the model. The current `app.js` patches it in memory. Make sure you are running the latest `app.js` and hard-refresh |
| Old model keeps loading | Browser cache. Hard-refresh, or tick "Disable cache" in DevTools. The model is fetched with `cache: "no-store"` |
| Voice-to-text not working | Use Chrome or Edge and allow microphone permission |

## Privacy

- Camera frames are processed locally in your browser and are never uploaded.
- Voice-to-text uses the browser's built-in Web Speech API. In Chrome and Edge, the browser may send audio to its speech service to transcribe it. Turn the mic off when you do not need it.

## Tech stack

- [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) for hand landmarks
- [LiteRT.js](https://ai.google.dev/edge/litert) for running the TFLite model in the browser
- Web Speech API for voice recognition
- Plain HTML, CSS and JavaScript, with no build step

## License

Add your license here (for example MIT).

## Acknowledgements

Add your name, team, dataset sources and anyone who helped record or review MSL signs.
