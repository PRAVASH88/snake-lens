const DEFAULT_CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"];
const VENOMOUS = new Set(["Indian Cobra", "Russell's Viper"]);

const imageInput = document.querySelector("#imageInput");
const previewImage = document.querySelector("#previewImage");
const emptyState = document.querySelector("#emptyState");
const prediction = document.querySelector("#prediction");
const confidenceText = document.querySelector("#confidenceText");
const confidenceBar = document.querySelector("#confidenceBar");
const classScores = document.querySelector("#classScores");
const dropZone = document.querySelector("#dropZone");
const cameraButton = document.querySelector("#cameraButton");
const captureButton = document.querySelector("#captureButton");
const cameraSelect = document.querySelector("#cameraSelect");
const cameraFeed = document.querySelector("#cameraFeed");
const captureCanvas = document.querySelector("#captureCanvas");
const modelStatus = document.querySelector("#modelStatus");
const connectionHint = document.querySelector("#connectionHint");
const analysisState = document.querySelector("#analysisState");
const resultHero = document.querySelector("#resultHero");
const riskNote = document.querySelector("#riskNote");
const installBtn = document.querySelector("#installBtn");

let stream = null;
let onnxSession = null;
let metadata = {
  classes: DEFAULT_CLASSES,
  image_size: 224,
  unknown_threshold: 0.55,
  preprocessing: "pixel_0_255",
  onnx_model_url: "model/snake_lens.onnx",
};
let deferredInstallPrompt = null;
let cameraStartId = 0;

const isSecureContext =
  window.isSecureContext || window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
const isFileProtocol = window.location.protocol === "file:";

boot();

async function boot() {
  renderScores(DEFAULT_CLASSES.map((name) => ({ name, score: 0 })));
  registerServiceWorker();
  registerInstallPrompt();
  if (isFileProtocol) {
    setModelStatus("Start server", true);
    connectionHint.textContent = "Open with start_site.bat or python serve.py. Camera and results are limited from file://.";
  } else if (!isSecureContext) {
    connectionHint.textContent = "Upload works here. Camera needs HTTPS or localhost.";
  }
  await loadMetadata();
  await loadOnnxModel();
}

async function loadMetadata() {
  try {
    const response = await fetch("model/metadata.json", { cache: "no-store" });
    if (response.ok) {
      metadata = { ...metadata, ...(await response.json()) };
    }
  } catch {
    // Keep defaults when opened offline without metadata.
  }
}

async function loadOnnxModel() {
  if (isFileProtocol) {
    setModelStatus("Server needed", true);
    return;
  }

  if (!window.ort) {
    setModelStatus("Server mode only", true);
    connectionHint.textContent = "Browser model runtime unavailable. Predictions will use the Python server.";
    return;
  }

  try {
    onnxSession = await ort.InferenceSession.create(metadata.onnx_model_url, {
      executionProviders: ["wasm"],
    });
    setModelStatus("On-device model ready");
    connectionHint.textContent = isSecureContext
      ? "Classifier loaded in your browser. Upload and camera are ready."
      : "Classifier loaded. Upload is ready; camera needs HTTPS or localhost.";
  } catch {
    setModelStatus("Server mode", true);
    connectionHint.textContent = "Browser model not found. Start python serve.py for full accuracy.";
  }
}

function setModelStatus(text, warning = false) {
  modelStatus.textContent = text;
  modelStatus.classList.toggle("is-ready", !warning);
  modelStatus.classList.toggle("is-warning", warning);
}

function registerServiceWorker() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }
}

function registerInstallPrompt() {
  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    deferredInstallPrompt = event;
    installBtn.hidden = false;
  });

  installBtn.addEventListener("click", async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null;
    installBtn.hidden = true;
  });
}

imageInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) handleFile(file);
  event.target.value = "";
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  const file = event.dataTransfer.files?.[0];
  if (file) handleFile(file);
});

cameraButton.addEventListener("click", openCamera);
cameraSelect.addEventListener("change", () => {
  if (stream) {
    stopCamera();
    openCamera();
  }
});

async function openCamera() {
  if (!isSecureContext) {
    showMessage("Camera unavailable", "Camera access needs the app opened from localhost or HTTPS. Use Open Snake Lens.bat, then allow camera permission.");
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage("Camera unavailable", "This browser does not expose camera access. Try Chrome or Edge and allow camera permission.");
    return;
  }

  if (stream) {
    stopCamera();
    return;
  }

  try {
    cameraStartId += 1;
    const startId = cameraStartId;
    resetResultPanel("Opening camera", "Waiting for the browser camera stream...");
    analysisState.textContent = "Opening camera...";
    cameraButton.disabled = true;
    captureButton.disabled = true;
    emptyState.hidden = true;
    previewImage.hidden = true;
    cameraFeed.hidden = false;
    stream = await getCameraStream();
    if (startId !== cameraStartId) return;
    cameraFeed.srcObject = stream;
    await cameraFeed.play();
    await waitForCameraFrame();
    if (startId !== cameraStartId) return;
    await refreshCameraDevices();
    cameraFeed.hidden = false;
    previewImage.hidden = true;
    emptyState.hidden = true;
    captureButton.disabled = false;
    cameraButton.disabled = false;
    cameraButton.textContent = "Close camera";
    analysisState.textContent = "Camera ready";
    resetResultPanel("Camera ready", "Point the camera at the snake, then press Capture.");
  } catch (error) {
    stopCamera();
    cameraButton.disabled = false;
    const detail = getCameraErrorMessage(error);
    showMessage("Camera unavailable", detail);
    analysisState.textContent = "Camera unavailable";
  }
}

async function getCameraStream() {
  const deviceId = cameraSelect.value;
  if (deviceId) {
    return navigator.mediaDevices.getUserMedia({
      video: { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  }

  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (firstError) {
    if (firstError?.name === "NotAllowedError") throw firstError;
    return navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
  }
}

async function refreshCameraDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === "videoinput");
  if (!devices.length) return;

  const currentValue = cameraSelect.value;
  cameraSelect.innerHTML = "";
  devices.forEach((device, index) => {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label || `Camera ${index + 1}`;
    cameraSelect.appendChild(option);
  });
  if (currentValue && devices.some((device) => device.deviceId === currentValue)) {
    cameraSelect.value = currentValue;
  }
  cameraSelect.hidden = devices.length < 2;
}

function waitForCameraFrame() {
  if (cameraFeed.videoWidth && cameraFeed.videoHeight) return Promise.resolve();

  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error("Camera opened but did not send a video frame."));
    }, 8000);

    const cleanup = () => {
      window.clearTimeout(timeout);
      cameraFeed.removeEventListener("loadedmetadata", onReady);
      cameraFeed.removeEventListener("canplay", onReady);
      cameraFeed.removeEventListener("playing", onReady);
    };

    const onReady = () => {
      if (!cameraFeed.videoWidth || !cameraFeed.videoHeight) return;
      cleanup();
      resolve();
    };

    cameraFeed.addEventListener("loadedmetadata", onReady);
    cameraFeed.addEventListener("canplay", onReady);
    cameraFeed.addEventListener("playing", onReady);
    onReady();
  });
}

function getCameraErrorMessage(error) {
  if (error?.name === "NotAllowedError" || error?.name === "SecurityError") {
    return "Camera permission is blocked for this site or browser. Allow camera permission, then press Open camera again.";
  }
  if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
    return "No camera device was found. Connect or enable a camera, then press Open camera again.";
  }
  if (error?.name === "NotReadableError" || error?.name === "TrackStartError") {
    return "The camera is allowed, but the browser cannot read it. Close other apps or browser tabs using the camera, then try again.";
  }
  if (error?.name === "OverconstrainedError" || error?.name === "ConstraintNotSatisfiedError") {
    return "The selected camera mode is not supported. Try again with the default camera.";
  }
  return error?.message || "Camera could not be opened. Close other apps using the camera, then try again.";
}

captureButton.addEventListener("click", () => {
  const width = cameraFeed.videoWidth;
  const height = cameraFeed.videoHeight;
  if (!width || !height) {
    showMessage("Camera warming up", "Wait until the preview appears, then capture again.");
    return;
  }
  captureCanvas.width = width;
  captureCanvas.height = height;
  captureCanvas.getContext("2d").drawImage(cameraFeed, 0, 0, width, height);
  previewImage.src = captureCanvas.toDataURL("image/jpeg", 0.92);
  previewImage.onload = () => classifyImage(previewImage);
  previewImage.hidden = false;
  cameraFeed.hidden = true;
  emptyState.hidden = true;
  stopCamera();
});

function handleFile(file) {
  if (!file.type.startsWith("image/")) return;
  stopCamera();
  const reader = new FileReader();
  reader.onload = () => {
    previewImage.src = reader.result;
    previewImage.onload = () => classifyImage(previewImage);
    previewImage.hidden = false;
    cameraFeed.hidden = true;
    emptyState.hidden = true;
  };
  reader.readAsDataURL(file);
}

async function classifyImage(image) {
  analysisState.textContent = "Analyzing image...";
  prediction.textContent = "...";

  let result = await classifyWithServer(image);
  if (!result && onnxSession) {
    try {
      result = await classifyWithOnnx(image);
    } catch {
      result = null;
    }
  }

  if (!result) {
    const detail = isFileProtocol
      ? "You opened index.html directly. Start the app with start_site.bat, then open http://127.0.0.1:8000/."
      : "Run python serve.py or check that model/snake_lens.onnx exists.";
    showMessage("Model unavailable", detail);
    analysisState.textContent = "Classifier unavailable";
    return;
  }
  const best = result.reduce((top, item) => (item.score > top.score ? item : top), result[0]);
  const threshold = Number(metadata.unknown_threshold) || 0.55;
  const finalClass = best.score >= threshold ? best.name : "Others";
  const finalScore =
    finalClass === "Others"
      ? Math.max(1 - best.score, result.find((item) => item.name === "Others")?.score || 0.2)
      : best.score;

  prediction.textContent = finalClass;
  confidenceText.textContent = `${Math.round(finalScore * 100)}%`;
  confidenceBar.style.width = `${Math.round(finalScore * 100)}%`;
  renderScores(result, best.name);

  resultHero.classList.toggle("is-danger", VENOMOUS.has(finalClass));
  resultHero.classList.toggle("is-safe", finalClass === "Indian Python");
  riskNote.textContent = buildRiskNote(finalClass, finalScore);
  analysisState.textContent = finalScore >= threshold ? "Analysis complete" : "Low confidence - treated as uncertain";
}

async function classifyWithServer(image) {
  if (window.location.protocol === "file:") return null;

  try {
    const blob = await imageToBlob(image);
    const formData = new FormData();
    formData.append("image", blob, "snake.jpg");
    const response = await fetch("/predict", { method: "POST", body: formData });
    if (!response.ok) return null;
    const payload = await response.json();
    if (payload?.metadata) metadata = { ...metadata, ...payload.metadata };
    return payload.scores;
  } catch {
    return null;
  }
}

async function classifyWithOnnx(image) {
  const size = Number(metadata.image_size) || 160;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, size, size);
  const pixels = ctx.getImageData(0, 0, size, size).data;
  const input = new Float32Array(size * size * 3);

  for (let index = 0, offset = 0; index < pixels.length; index += 4, offset += 3) {
    let r = pixels[index];
    let g = pixels[index + 1];
    let b = pixels[index + 2];
    if (metadata.preprocessing === "mobilenet_preprocess") {
      r = r * 2 / 255 - 1;
      g = g * 2 / 255 - 1;
      b = b * 2 / 255 - 1;
    }
    input[offset] = r;
    input[offset + 1] = g;
    input[offset + 2] = b;
  }

  const tensor = new ort.Tensor("float32", input, [1, size, size, 3]);
  const outputs = await onnxSession.run({ [onnxSession.inputNames[0]]: tensor });
  const scores = Array.from(outputs[onnxSession.outputNames[0]].data);
  return metadata.classes.map((name, index) => ({ name, score: scores[index] || 0 })).sort((a, b) => b.score - a.score);
}

function imageToBlob(image) {
  return new Promise((resolve) => {
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth || image.videoWidth || 640;
    canvas.height = image.naturalHeight || image.videoHeight || 480;
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.92);
  });
}

function renderScores(scores, topName = "") {
  classScores.innerHTML = "";
  scores.forEach((item) => {
    const row = document.createElement("div");
    row.className = `score-row${item.name === topName ? " is-top" : ""}`;
    row.innerHTML = `<span>${item.name}</span><strong>${Math.round(item.score * 100)}%</strong>`;
    classScores.appendChild(row);
  });
}

function buildRiskNote(className, score) {
  if (score < (Number(metadata.unknown_threshold) || 0.55)) {
    return "Confidence is low. Treat this as uncertain and avoid handling the snake.";
  }
  if (VENOMOUS.has(className)) {
    return "Potentially venomous species detected. Keep distance and contact local wildlife authorities.";
  }
  if (className === "Indian Python") {
    return "Likely a non-venomous python, but always confirm with an expert before handling.";
  }
  return "Not a target species. The image may not show a supported snake class.";
}

function showMessage(title, detail) {
  prediction.textContent = title;
  confidenceText.textContent = "0%";
  confidenceBar.style.width = "0%";
  riskNote.textContent = detail;
  resultHero.classList.remove("is-danger", "is-safe");
}

function resetResultPanel(title, detail) {
  prediction.textContent = title;
  confidenceText.textContent = "0%";
  confidenceBar.style.width = "0%";
  riskNote.textContent = detail;
  resultHero.classList.remove("is-danger", "is-safe");
}

function stopCamera() {
  cameraStartId += 1;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  stream = null;
  cameraFeed.srcObject = null;
  cameraFeed.hidden = true;
  captureButton.disabled = true;
  cameraButton.disabled = false;
  cameraButton.textContent = "Open camera";
}
