const tabUpload = document.getElementById("tab-upload");
const tabScan = document.getElementById("tab-scan");
const panelUpload = document.getElementById("panel-upload");
const panelScan = document.getElementById("panel-scan");

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview-img");

const btnStartScan = document.getElementById("btn-start-scan");
const btnStopScan = document.getElementById("btn-stop-scan");
const scanStatus = document.getElementById("scan-status");
const video = document.getElementById("video");
const captureCanvas = document.getElementById("capture-canvas");

const resultCard = document.getElementById("result-card");
const resultText = document.getElementById("result-text");
const resultLink = document.getElementById("result-link");
const resultMeta = document.getElementById("result-meta");
const btnCopy = document.getElementById("btn-copy");
const errorBox = document.getElementById("error-box");

let mediaStream = null;
let scanTimer = null;
let inFlight = false;

function showResult(data) {
  errorBox.classList.add("hidden");
  resultCard.classList.remove("hidden");
  resultText.textContent = data.text;

  if (/^https?:\/\//i.test(data.text.trim())) {
    resultLink.href = data.text.trim();
    resultLink.classList.remove("hidden");
  } else {
    resultLink.classList.add("hidden");
  }

  resultMeta.innerHTML = [
    `Version ${data.version}`,
    `EC ${data.ec_level}`,
    `Mask ${data.mask_id}`,
    `Modes: ${data.modes.join(", ")}`,
    `${data.decode_ms} ms`,
  ]
    .map((label) => `<span class="meta-pill">${label}</span>`)
    .join("");
}

function showError(message) {
  resultCard.classList.add("hidden");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

async function decodeBlob(blob, filename = "frame.png") {
  const form = new FormData();
  form.append("file", blob, filename);
  const resp = await fetch("/api/decode", { method: "POST", body: form });
  return resp.json();
}

// Tabs
tabUpload.addEventListener("click", () => {
  stopCamera();
  tabUpload.classList.add("active");
  tabScan.classList.remove("active");
  panelUpload.classList.remove("hidden");
  panelScan.classList.add("hidden");
});

tabScan.addEventListener("click", () => {
  tabScan.classList.add("active");
  tabUpload.classList.remove("active");
  panelScan.classList.remove("hidden");
  panelUpload.classList.add("hidden");
});

// Upload Mode
async function handleFile(file) {
  if (!file) return;
  previewImg.src = URL.createObjectURL(file);
  previewWrap.classList.remove("hidden");
  try {
    const data = await decodeBlob(file, file.name);
    if (data.ok) {
      showResult(data);
    } else {
      showError(data.error || "Could not decode QR code.");
    }
  } catch (err) {
    showError(`Request failed: ${err.message}`);
  }
}

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  handleFile(e.dataTransfer.files[0]);
});

// Live Scanner Mode
async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Live camera requires HTTPS (or localhost). You can still use Upload Image.");
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    video.srcObject = mediaStream;
    btnStartScan.disabled = true;
    btnStopScan.disabled = false;
    scanStatus.textContent = "Scanning...";
    errorBox.classList.add("hidden");

    scanTimer = setInterval(async () => {
      if (inFlight || video.readyState < 2) return;
      inFlight = true;
      try {
        captureCanvas.width = video.videoWidth;
        captureCanvas.height = video.videoHeight;
        captureCanvas.getContext("2d").drawImage(video, 0, 0);
        const blob = await new Promise((resolve) =>
          captureCanvas.toBlob(resolve, "image/png")
        );
        if (blob) {
          const data = await decodeBlob(blob, "camera.png");
          if (data.ok) {
            showResult(data);
            scanStatus.textContent = "QR detected!";
            stopCamera(true);
          }
        }
      } catch (_) {
        // Ignore transient frame errors while scanning
      } finally {
        inFlight = false;
      }
    }, 300);
  } catch (err) {
    showError(`Camera access failed: ${err.message}`);
  }
}

function stopCamera(keepStatus = false) {
  if (scanTimer) {
    clearInterval(scanTimer);
    scanTimer = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  video.srcObject = null;
  btnStartScan.disabled = false;
  btnStopScan.disabled = true;
  if (!keepStatus) {
    scanStatus.textContent = "Camera idle";
  }
}

btnStartScan.addEventListener("click", startCamera);
btnStopScan.addEventListener("click", () => stopCamera(false));

// Copy button
btnCopy.addEventListener("click", async () => {
  if (!resultText.textContent) return;
  await navigator.clipboard.writeText(resultText.textContent);
  btnCopy.textContent = "Copied!";
  setTimeout(() => (btnCopy.textContent = "Copy"), 1200);
});
