const uploadInput = document.querySelector("#upload-input");
const photoPicker = document.querySelector("#photo-picker");
const cameraButton = document.querySelector("#camera-button");
const cameraPanel = document.querySelector("#camera-panel");
const cameraVideo = document.querySelector("#camera-video");
const captureButton = document.querySelector("#capture-button");
const closeCameraButton = document.querySelector("#close-camera-button");
const cameraCanvas = document.querySelector("#camera-canvas");
const cameraMessage = document.querySelector("#camera-message");
const previewPanel = document.querySelector("#preview-panel");
const previewImage = document.querySelector("#preview-image");
const analyzeButton = document.querySelector("#analyze-button");
const statusMessage = document.querySelector("#status-message");
const resultPanel = document.querySelector("#result-panel");
const resultImage = document.querySelector("#result-image");
const downloadLink = document.querySelector("#download-link");

const geminiEnabled = document.querySelector("#gemini-enabled");
const geminiKey = document.querySelector("#gemini-key");
const geminiKeyToggle = document.querySelector("#gemini-key-toggle");
const geminiRemember = document.querySelector("#gemini-remember");
const geminiServerKey = document.querySelector("#gemini-server-key");
const geminiModel = document.querySelector("#gemini-model");
const geminiSummary = document.querySelector("#gemini-summary");

const KEY_STORAGE = "parking.geminiApiKey";
const ENABLED_STORAGE = "parking.geminiEnabled";

let selectedFile = null;
let previewUrl = null;
let cameraStream = null;
let serverHasKey = false;

// ---------- Gemini settings ----------

const savedKey = localStorage.getItem(KEY_STORAGE);
if (savedKey) {
  geminiKey.value = savedKey;
  geminiRemember.checked = true;
}
const savedEnabled = localStorage.getItem(ENABLED_STORAGE);
geminiEnabled.checked = savedEnabled === null ? Boolean(savedKey) : savedEnabled === "1";

fetch("/api/config")
  .then((response) => (response.ok ? response.json() : null))
  .then((config) => {
    if (!config) return;
    geminiModel.textContent = config.gemini_model;
    serverHasKey = config.gemini_server_key;
    geminiServerKey.hidden = !serverHasKey;
    if (serverHasKey && localStorage.getItem(ENABLED_STORAGE) === null) geminiEnabled.checked = true;
  })
  .catch(() => {});

geminiEnabled.addEventListener("change", () => {
  localStorage.setItem(ENABLED_STORAGE, geminiEnabled.checked ? "1" : "0");
});

geminiKeyToggle.addEventListener("click", () => {
  const show = geminiKey.type === "password";
  geminiKey.type = show ? "text" : "password";
  geminiKeyToggle.textContent = show ? "Hide" : "Show";
});

function saveKeyPreference() {
  const key = geminiKey.value.trim();
  if (geminiRemember.checked && key) localStorage.setItem(KEY_STORAGE, key);
  else localStorage.removeItem(KEY_STORAGE);
}
geminiRemember.addEventListener("change", saveKeyPreference);
geminiKey.addEventListener("input", () => {
  // Typing a key turns Gemini verification on.
  if (geminiKey.value.trim() && !geminiEnabled.checked) {
    geminiEnabled.checked = true;
    localStorage.setItem(ENABLED_STORAGE, "1");
  }
  saveKeyPreference();
});

// ---------- Photo selection ----------

uploadInput.addEventListener("change", () => {
  const file = uploadInput.files[0];
  if (file) selectPhoto(file);
  uploadInput.value = ""; // allow choosing the same file again
});

["dragenter", "dragover"].forEach((type) =>
  photoPicker.addEventListener(type, (event) => {
    event.preventDefault();
    photoPicker.classList.add("dragging");
  })
);
["dragleave", "drop"].forEach((type) =>
  photoPicker.addEventListener(type, (event) => {
    event.preventDefault();
    photoPicker.classList.remove("dragging");
  })
);
photoPicker.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (file) selectPhoto(file);
});
// A file dropped outside the picker must not replace the page.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

cameraButton.addEventListener("click", async () => {
  cameraMessage.hidden = true;
  if (!navigator.mediaDevices?.getUserMedia) {
    showCameraError("Camera access is not available in this browser. You can still upload a photo.");
    return;
  }

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    cameraVideo.srcObject = cameraStream;
    cameraPanel.hidden = false;
  } catch (_error) {
    showCameraError("Camera permission was not granted. You can still upload a photo.");
  }
});

captureButton.addEventListener("click", () => {
  if (!cameraVideo.videoWidth) {
    showCameraError("The camera is not ready yet. Please wait a moment and try again.");
    return;
  }
  cameraCanvas.width = cameraVideo.videoWidth;
  cameraCanvas.height = cameraVideo.videoHeight;
  cameraCanvas.getContext("2d").drawImage(cameraVideo, 0, 0);
  cameraCanvas.toBlob((blob) => {
    if (!blob) return;
    selectPhoto(new File([blob], "camera-photo.jpg", { type: "image/jpeg" }));
    closeCamera();
  }, "image/jpeg", 0.92);
});

closeCameraButton.addEventListener("click", closeCamera);

// ---------- Analysis ----------

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) return;

  const useGemini = geminiEnabled.checked;
  const key = geminiKey.value.trim();
  if (useGemini && !key && !serverHasKey) {
    setStatus("Enter a Gemini API key, or turn off Gemini verification.", true);
    geminiKey.focus();
    return;
  }

  analyzeButton.disabled = true;
  resultPanel.hidden = true;
  setStatus(useGemini ? "Analyzing photo with YOLO and Gemini…" : "Analyzing photo…", false);

  const data = new FormData();
  data.append("photo", selectedFile, selectedFile.name);
  if (useGemini) {
    data.append("use_gemini", "1");
    if (key) data.append("gemini_api_key", key);
  }

  try {
    const response = await fetch("/api/analyze", { method: "POST", body: data });
    let payload;
    try {
      payload = await response.json();
    } catch (_error) {
      throw new Error(`The server returned an unexpected response (HTTP ${response.status}).`);
    }
    if (!response.ok) throw new Error(payload.error || "The photo could not be analyzed.");

    document.querySelector("#free-count").textContent = payload.free;
    document.querySelector("#occupied-count").textContent = payload.occupied;
    document.querySelector("#total-count").textContent = payload.total;
    showGeminiSummary(payload);
    resultImage.src = payload.image;
    downloadLink.href = payload.image;
    resultPanel.hidden = false;
    setStatus("Analysis complete.", false);
    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    setStatus(error.message || "The photo could not be analyzed.", true);
  } finally {
    analyzeButton.disabled = false;
  }
});

function showGeminiSummary(payload) {
  const gemini = payload.gemini || {};
  const yolo = payload.yolo || {};
  geminiSummary.className = "gemini-summary";

  if (gemini.error) {
    geminiSummary.textContent = `Gemini verification did not run: ${gemini.error} The counts above are from YOLO only.`;
    geminiSummary.classList.add("error");
    geminiSummary.hidden = false;
  } else if (gemini.used) {
    geminiSummary.textContent =
      `YOLO alone: ${yolo.free} free, ${yolo.occupied} occupied. ` +
      `Gemini saw ${gemini.vehicles_seen} parked vehicle(s) and ${gemini.empty_bays_seen} empty bay(s); ` +
      `it fixed ${gemini.corrected} label(s) and added ${gemini.added} missed space(s).`;
    geminiSummary.hidden = false;
  } else {
    geminiSummary.hidden = true;
  }
}

function selectPhoto(file) {
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    setStatus("Please choose a JPG, PNG, or WebP image.", true);
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewPanel.hidden = false;
  resultPanel.hidden = true;
  setStatus("", false);
}

function closeCamera() {
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  cameraVideo.srcObject = null;
  cameraPanel.hidden = true;
}

function showCameraError(message) {
  cameraMessage.textContent = message;
  cameraMessage.className = "message error";
  cameraMessage.hidden = false;
}

function setStatus(message, isError) {
  statusMessage.textContent = message;
  statusMessage.className = isError ? "status error" : "status";
}
