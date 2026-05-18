const API_URL = "http://127.0.0.1:5001/predict";

const form = document.getElementById("predictionForm");
const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const previewPlaceholder = document.getElementById("previewPlaceholder");
const submitButton = document.getElementById("submitButton");
const resultPanel = document.getElementById("resultPanel");
const resultText = document.getElementById("resultText");
const messageText = document.getElementById("messageText");
const metricsBox = document.getElementById("metricsBox");
const tumorProbability = document.getElementById("tumorProbability");
const noTumorProbability = document.getElementById("noTumorProbability");
const confidenceText = document.getElementById("confidenceText");

let previewUrl = null;

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function setResult(state, title, message) {
  resultPanel.dataset.state = state;
  resultText.innerText = title;
  messageText.innerText = message;
}

function hideMetrics() {
  metricsBox.classList.add("hidden");
  tumorProbability.innerText = "-";
  noTumorProbability.innerText = "-";
  confidenceText.innerText = "-";
}

imageInput.addEventListener("change", function () {
  const file = imageInput.files[0];
  hideMetrics();
  setResult("", "Menunggu prediksi", "Gambar sudah dipilih. Jalankan prediksi untuk melihat hasil.");

  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }

  if (!file) {
    previewImage.classList.add("hidden");
    previewPlaceholder.classList.remove("hidden");
    setResult("", "Menunggu gambar", "Pilih gambar MRI lalu jalankan prediksi.");
    return;
  }

  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewImage.classList.remove("hidden");
  previewPlaceholder.classList.add("hidden");
});

form.addEventListener("submit", async function (event) {
  event.preventDefault();

  const file = imageInput.files[0];
  if (!file) {
    setResult("error", "Gambar belum dipilih", "Pilih file MRI berformat JPG, JPEG, atau PNG.");
    hideMetrics();
    return;
  }

  const formData = new FormData();
  formData.append("image", file);

  submitButton.disabled = true;
  submitButton.innerText = "Memproses...";
  hideMetrics();
  setResult("", "Memproses gambar", "API sedang membaca citra MRI dan menjalankan model.");

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (result.status !== "success") {
      setResult("error", "Prediksi gagal", result.message || "Terjadi kesalahan saat memproses gambar.");
      hideMetrics();
      return;
    }

    const state = result.prediction === 1 ? "tumor" : "clear";
    setResult(state, result.result, `File: ${result.filename}`);

    tumorProbability.innerText = formatPercent(result.tumor_probability);
    noTumorProbability.innerText = formatPercent(result.no_tumor_probability);
    confidenceText.innerText = `${formatPercent(result.confidence)} (${result.confidence_level})`;
    metricsBox.classList.remove("hidden");
  } catch (error) {
    setResult("error", "API belum berjalan", "Jalankan Flask API pada port 5001 lalu coba kembali.");
    hideMetrics();
  } finally {
    submitButton.disabled = false;
    submitButton.innerText = "Prediksi Gambar";
  }
});
