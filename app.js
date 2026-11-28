'use strict';

// Urutan kelas harus sama dengan urutan output model saat training.
const CLASS_NAMES = ['anjing', 'kucing', 'kelinci'];
const MODEL_URL = './models/model.json';
const IMAGE_SIZE = 224;
const MAX_FILE_SIZE = 8 * 1024 * 1024;
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];

const elements = {
  status: document.getElementById('model-status'),
  fileInput: document.getElementById('image-input'),
  dropzone: document.getElementById('dropzone'),
  error: document.getElementById('error-message'),
  previewSection: document.getElementById('preview-section'),
  preview: document.getElementById('image-preview'),
  fileName: document.getElementById('file-name'),
  removeButton: document.getElementById('remove-button'),
  predictButton: document.getElementById('predict-button'),
  predictButtonLabel: document.getElementById('predict-button-label'),
  buttonSpinner: document.getElementById('button-spinner'),
  resultSection: document.getElementById('result-section'),
  predictedClass: document.getElementById('predicted-class'),
  confidence: document.getElementById('confidence-value'),
  scores: document.getElementById('class-scores')
};

let model = null;
let selectedFile = null;
let previewUrl = null;
let isPredicting = false;

function setStatus(message, state) {
  elements.status.className = `status status-${state}`;
  elements.status.innerHTML = '<span class="status-dot"></span>';
  elements.status.append(document.createTextNode(message));
}

function showError(message) {
  elements.error.textContent = message;
  elements.error.hidden = false;
}

function clearError() {
  elements.error.textContent = '';
  elements.error.hidden = true;
}

function refreshPredictButton() {
  elements.predictButton.disabled = !model || !selectedFile || isPredicting;
}

function resetResult() {
  elements.resultSection.hidden = true;
  elements.predictedClass.textContent = '-';
  elements.confidence.textContent = '-';
  elements.scores.replaceChildren();
}

function clearSelectedImage() {
  selectedFile = null;
  elements.fileInput.value = '';
  elements.preview.removeAttribute('src');
  elements.previewSection.hidden = true;
  elements.fileName.textContent = '';
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  resetResult();
  clearError();
  refreshPredictButton();
}

function validateFile(file) {
  if (!file) return 'Pilih file gambar terlebih dahulu.';
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return 'Format file tidak didukung. Gunakan gambar JPG, PNG, atau WEBP.';
  }
  if (file.size > MAX_FILE_SIZE) {
    return 'Ukuran gambar melebihi batas 8 MB. Pilih file yang lebih kecil.';
  }
  if (file.size === 0) return 'File gambar kosong atau tidak dapat dibaca.';
  return null;
}

function handleSelectedFile(file) {
  clearError();
  resetResult();
  const validationMessage = validateFile(file);
  if (validationMessage) {
    clearSelectedImage();
    showError(validationMessage);
    return;
  }

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  elements.previewSection.hidden = false;
  elements.fileName.textContent = `${file.name} · ${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  elements.preview.onload = () => refreshPredictButton();
  elements.preview.onerror = () => {
    clearSelectedImage();
    showError('Gambar tidak dapat dibaca. Coba gunakan file gambar lain.');
  };
  elements.preview.src = previewUrl;
  refreshPredictButton();
}

function getPredictionTensorOutput(prediction) {
  if (Array.isArray(prediction)) return prediction[0] || null;
  if (prediction && typeof prediction.data === 'function') return prediction;
  if (prediction && typeof prediction === 'object') {
    if (prediction.predictions && typeof prediction.predictions.data === 'function') {
      return prediction.predictions;
    }
    const firstTensor = Object.values(prediction).find(value => value && typeof value.data === 'function');
    return firstTensor || null;
  }
  return null;
}

function renderScores(scores, bestIndex) {
  elements.scores.replaceChildren();
  CLASS_NAMES.forEach((className, index) => {
    const value = scores[index] * 100;
    const row = document.createElement('div');
    row.className = 'score-row';

    const labelLine = document.createElement('div');
    labelLine.className = 'score-label-line';
    const label = document.createElement('strong');
    label.textContent = className;
    const valueLabel = document.createElement('span');
    valueLabel.textContent = `${value.toFixed(2)}%`;
    labelLine.append(label, valueLabel);

    const track = document.createElement('div');
    track.className = 'score-track';
    track.setAttribute('role', 'progressbar');
    track.setAttribute('aria-label', `Skor ${className}`);
    track.setAttribute('aria-valuemin', '0');
    track.setAttribute('aria-valuemax', '100');
    track.setAttribute('aria-valuenow', value.toFixed(2));

    const fill = document.createElement('div');
    fill.className = index === bestIndex ? 'score-fill top-score' : 'score-fill';
    fill.style.width = `${Math.max(0, Math.min(100, value))}%`;
    track.append(fill);
    row.append(labelLine, track);
    elements.scores.append(row);
  });
}

async function loadModel() {
  try {
    if (!window.tf) throw new Error('Library TensorFlow.js tidak berhasil dimuat. Periksa koneksi internet atau CDN.');
    await tf.ready();
    model = await tf.loadGraphModel(MODEL_URL);
    setStatus(`Model berhasil dimuat. Backend: ${tf.getBackend()}`, 'ready');
    refreshPredictButton();
  } catch (error) {
    console.error('Gagal memuat model:', error);
    setStatus('Model gagal dimuat.', 'error');
    showError(`Model tidak dapat dimuat. Periksa file ${MODEL_URL} beserta ketiga file weights di folder models. Detail: ${error.message}`);
  }
}

async function predictImage() {
  if (!model || !selectedFile || isPredicting) return;
  if (!elements.preview.complete || elements.preview.naturalWidth === 0) {
    showError('Preview gambar belum siap. Pilih kembali gambar yang akan diuji.');
    return;
  }

  clearError();
  resetResult();
  isPredicting = true;
  refreshPredictButton();
  elements.predictButtonLabel.textContent = 'Sedang menganalisis...';
  elements.buttonSpinner.hidden = false;

  let inputTensor = null;
  let outputTensor = null;
  try {
    // Model hasil konversi sudah memuat preprocess_input MobileNetV2.
    // Karena itu, input diberikan sebagai RGB float32 berskala 0-255.
    inputTensor = tf.tidy(() => {
      const pixels = tf.browser.fromPixels(elements.preview, 3);
      const resized = tf.image.resizeBilinear(pixels.toFloat(), [IMAGE_SIZE, IMAGE_SIZE], false);
      return resized.expandDims(0);
    });

    const prediction = model.predict(inputTensor);
    outputTensor = getPredictionTensorOutput(prediction);
    if (!outputTensor) throw new Error('Tensor output prediksi tidak ditemukan.');

    const values = Array.from(await outputTensor.data());
    if (values.length !== CLASS_NAMES.length || values.some(value => !Number.isFinite(value))) {
      throw new Error(`Output model tidak sesuai. Diharapkan ${CLASS_NAMES.length} skor numerik.`);
    }

    let bestIndex = 0;
    for (let index = 1; index < values.length; index += 1) {
      if (values[index] > values[bestIndex]) bestIndex = index;
    }

    elements.predictedClass.textContent = CLASS_NAMES[bestIndex];
    elements.confidence.textContent = `${(values[bestIndex] * 100).toFixed(2)}%`;
    renderScores(values, bestIndex);
    elements.resultSection.hidden = false;
  } catch (error) {
    console.error('Prediksi gagal:', error);
    showError(`Prediksi gagal dijalankan. Detail: ${error.message}`);
  } finally {
    if (outputTensor) outputTensor.dispose();
    if (inputTensor) inputTensor.dispose();
    isPredicting = false;
    elements.predictButtonLabel.textContent = 'Prediksi Gambar';
    elements.buttonSpinner.hidden = true;
    refreshPredictButton();
  }
}

elements.fileInput.addEventListener('change', event => {
  handleSelectedFile(event.target.files && event.target.files[0]);
});

elements.predictButton.addEventListener('click', predictImage);
elements.removeButton.addEventListener('click', clearSelectedImage);

elements.dropzone.addEventListener('keydown', event => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    elements.fileInput.click();
  }
});

['dragenter', 'dragover'].forEach(eventName => {
  elements.dropzone.addEventListener(eventName, event => {
    event.preventDefault();
    elements.dropzone.classList.add('is-dragging');
  });
});
['dragleave', 'drop'].forEach(eventName => {
  elements.dropzone.addEventListener(eventName, event => {
    event.preventDefault();
    elements.dropzone.classList.remove('is-dragging');
  });
});
elements.dropzone.addEventListener('drop', event => {
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) handleSelectedFile(file);
});

window.addEventListener('beforeunload', () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});

loadModel();
