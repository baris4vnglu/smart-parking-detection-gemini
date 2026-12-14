const uploadInput = document.querySelector("#upload-input");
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

let selectedFile = null;
let cameraStream = null;

uploadInput.addEventListener("change", () => {
  const file = uploadInput.files[0];
  if (file) selectPhoto(file);
});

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

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) return;

  analyzeButton.disabled = true;
  resultPanel.hidden = true;
  setStatus("Analyzing photo…", false);

  const data = new FormData();
  data.append("photo", selectedFile, selectedFile.name);

  try {
    const response = await fetch("/api/analyze", { method: "POST", body: data });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "The photo could not be analyzed.");

    document.querySelector("#free-count").textContent = payload.free;
    document.querySelector("#occupied-count").textContent = payload.occupied;
    document.querySelector("#total-count").textContent = payload.total;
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

function selectPhoto(file) {
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    setStatus("Please choose a JPG, PNG, or WebP image.", true);
    return;
  }
  selectedFile = file;
  previewImage.src = URL.createObjectURL(file);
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
