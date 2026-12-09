/**
 * Visual Search page: reverse image lookup (with optional client-side Canvas
 * crop & rotate) + visual description (text-to-image) search.
 *
 * Configures itself entirely from data/manifest.json (written by the build):
 * which model to load, which preprocessing profile to apply, quantization
 * parameters, score calibration, and whether text search is available.
 * Rebuilding with different settings in embeddings/config-embeddings.yml
 * updates this page with no code edits.
 *
 * The two model towers load independently so a visitor only downloads what
 * they use: the vision tower for image queries, the text tower for description
 * queries. The intro card offers a start button per mode, and the mode toggle
 * lazy-loads the other tower on request.
 */

import * as transformers from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6";
import {
  getModelSpec,
  loadEmbedder,
  embedImage,
  loadTextEmbedder,
  embedText,
  syntheticProbeImage,
  scoreAll,
  topKGrouped,
  calibratedPercent,
  QUANT_SCALE,
} from "./embedding-core.mjs";
import { CropEditor } from "./crop-editor.mjs";

const appRoot = document.getElementById("reverse-lookup-app");
const DATA_BASE = normalizeBase(appRoot?.dataset.dataBase || "assets/embeddings/data/");
const SITE_ROOT = normalizeSiteRoot(appRoot?.dataset.siteRoot || "/");

const introCard = document.getElementById("rl-intro");
const introStatus = document.getElementById("rl-intro-status");
const downloadNote = document.getElementById("rl-download-note");
const startButton = document.getElementById("rl-start-button");
const startTextButton = document.getElementById("rl-start-text-button");
const searchUi = document.getElementById("rl-search-ui");
const modeNav = document.getElementById("rl-mode-nav");
const resultsSection = document.getElementById("rl-results-section");
const modeImageButton = document.getElementById("rl-mode-image");
const modeTextButton = document.getElementById("rl-mode-text");
const imagePanel = document.getElementById("rl-image-panel");
const imageEnable = document.getElementById("rl-image-enable");
const imageEnableNote = document.getElementById("rl-image-enable-note");
const imageEnableButton = document.getElementById("rl-image-enable-button");
const imageControls = document.getElementById("rl-image-controls");
const textPanel = document.getElementById("rl-text-panel");
const textEnable = document.getElementById("rl-text-enable");
const textEnableNote = document.getElementById("rl-text-enable-note");
const textEnableButton = document.getElementById("rl-text-enable-button");
const textControls = document.getElementById("rl-text-controls");

const dropzone = document.getElementById("rl-dropzone");
const imageInput = document.getElementById("rl-image-input");
const editorWrap = document.getElementById("rl-editor-wrap");
const imageNameLabel = document.getElementById("rl-image-name");
const cropBadge = document.getElementById("rl-crop-badge");
const cropCanvas = document.getElementById("rl-crop-canvas");
const cropPreviewCanvas = document.getElementById("rl-crop-preview-canvas");
const cropHint = document.getElementById("rl-crop-hint");
const rotateLeftButton = document.getElementById("rl-rotate-left");
const rotateRightButton = document.getElementById("rl-rotate-right");
const resetCropButton = document.getElementById("rl-reset-crop");
const searchButton = document.getElementById("rl-search-button");
const sampleButtons = Array.from(document.querySelectorAll(".rl-sample-btn"));

const textInput = document.getElementById("rl-text-input");
const textSearchButton = document.getElementById("rl-text-search-button");
const textChips = Array.from(document.querySelectorAll(".rl-text-chip"));

const statusBox = document.getElementById("rl-status");
const progressWrap = document.getElementById("rl-progress-wrap");
const progressBar = document.getElementById("rl-progress");
const resultsMeta = document.getElementById("rl-results-meta");
const resultsGrid = document.getElementById("rl-results");
const showMoreWrap = document.getElementById("rl-show-more-wrap");
const showMoreButton = document.getElementById("rl-show-more");
const notFoundNote = document.getElementById("rl-not-found-note");
const switchToTextLink = document.getElementById("rl-switch-to-text-link");

let manifest = null;
let modelSpec = null;
let blob = null;
let indexByKey = new Map();
let rowKeys = [];
let rowRecordIds = [];
let variantCountByRecord = new Map();
let distinctRecordCount = 0;
let artifactsLoaded = false;
let imageEmbedder = null;
let textEmbedder = null;
let imageDevice = null;
let textDevice = null;
let currentMode = "image";

// Cached state for instant "Show more results" expansion without re-inference.
let lastSearchState = null;

// Minimum acceptable similarity for the backend self-checks.
const SELF_CHECK_MIN_SCORE = 0.95;

// Per-query calibration floor percentile for text-to-image relative match badges.
const TEXT_CALIBRATION_FLOOR_PERCENTILE = 0.05;

const cropEditor = new CropEditor({
  canvas: cropCanvas,
  cropPreviewCanvas,
  onChange: updateEditorStatus,
});

function normalizeBase(value) {
  return value.endsWith("/") ? value : `${value}/`;
}

function normalizeSiteRoot(value) {
  if (!value) {
    return "/";
  }
  return value.endsWith("/") ? value : `${value}/`;
}

function isExternalUrl(value) {
  return /^[a-z]+:\/\//i.test(value || "");
}

function resolveAssetUrl(path) {
  const value = (path || "").trim();
  if (!value) {
    return "";
  }
  if (isExternalUrl(value)) {
    return value;
  }
  return `${SITE_ROOT}${value.replace(/^\/+/, "")}`;
}

function resolveItemUrl(item) {
  const path = (item?.item_url || "").trim();
  if (!path) {
    return "";
  }
  if (isExternalUrl(path)) {
    return path;
  }
  if (path.startsWith("/")) {
    const siteRoot = SITE_ROOT.replace(/\/$/, "");
    return `${siteRoot}${path}`;
  }
  return `${SITE_ROOT}${path}`;
}

function textSearchAvailable() {
  return Boolean(manifest?.text_search?.available);
}

function yieldToPaint() {
  return new Promise((resolve) => {
    requestAnimationFrame(() => setTimeout(resolve, 0));
  });
}

function setStatus(message, tone = "secondary") {
  statusBox.textContent = message;
  statusBox.className = `alert alert-${tone} mt-3 mb-0 py-2`;
}

function showProgress(fraction) {
  progressWrap.hidden = false;
  progressBar.style.width = `${Math.round(fraction * 100)}%`;
}

function hideProgress() {
  progressWrap.hidden = true;
}

function makeProgressCallback() {
  const perFile = new Map();
  return (report) => {
    if (report.status === "progress" && report.total) {
      perFile.set(report.file, report.loaded / report.total);
      let sum = 0;
      perFile.forEach((value) => {
        sum += value;
      });
      showProgress(sum / perFile.size);
    }
  };
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`failed to load ${url} (${response.status})`);
  }
  return response.json();
}

async function loadManifest() {
  manifest = await fetchJson(`${DATA_BASE}manifest.json`);
  if (manifest.version !== 2) {
    throw new Error(`unsupported manifest version ${manifest.version}; rebuild with \`rake build_embeddings\``);
  }

  const spec = getModelSpec(manifest.model.key);
  if (spec.hf_id !== manifest.model.hf_id || spec.dim !== manifest.model.dim) {
    throw new Error(
      `collection was built with ${manifest.model.hf_id} (${manifest.model.dim}-dim) but this page expects ` +
        `${spec.hf_id} (${spec.dim}-dim) — rebuild with \`rake build_embeddings\``,
    );
  }
  modelSpec = spec;
  return spec;
}

async function loadArtifacts() {
  if (artifactsLoaded) {
    return;
  }
  const indexJson = await fetchJson(`${DATA_BASE}index.json`);
  const useObjectIds =
    Array.isArray(manifest.objectids) && manifest.objectids.length === manifest.embeddings.count;
  rowKeys = useObjectIds ? manifest.objectids : manifest.filenames;
  indexByKey = new Map(
    indexJson.items.map((item) => [useObjectIds ? item.objectid : item.filename, item]),
  );

  variantCountByRecord = new Map();
  rowRecordIds = rowKeys.map((key) => {
    const item = indexByKey.get(key);
    const recordId = item?.parentid || item?.objectid || key;
    variantCountByRecord.set(recordId, (variantCountByRecord.get(recordId) || 0) + 1);
    return recordId;
  });
  distinctRecordCount = variantCountByRecord.size;

  const binResponse = await fetch(`${DATA_BASE}${manifest.embeddings.file}`);
  if (!binResponse.ok) {
    throw new Error(`failed to load ${manifest.embeddings.file} (${binResponse.status})`);
  }
  blob = new Int8Array(await binResponse.arrayBuffer());

  const expected = manifest.embeddings.count * manifest.model.dim;
  if (blob.length !== expected) {
    throw new Error(`embeddings.bin has ${blob.length} values, expected ${expected} — rebuild the data`);
  }
  artifactsLoaded = true;
}

async function resolveDevice(preference) {
  if (preference === "webgpu" && navigator.gpu) {
    const adapter = await navigator.gpu.requestAdapter().catch(() => null);
    if (adapter) {
      return "webgpu";
    }
  }
  return "wasm";
}

async function loadImageModel(devicePreference) {
  const device = await resolveDevice(devicePreference);
  imageEmbedder = await loadEmbedder(transformers, manifest.model.key, {
    progress_callback: makeProgressCallback(),
    device,
  });
  imageDevice = device;
}

async function loadTextModel(devicePreference) {
  const device = await resolveDevice(devicePreference);
  textEmbedder = await loadTextEmbedder(transformers, manifest.model.key, {
    progress_callback: makeProgressCallback(),
    device,
  });
  textDevice = device;
}

function computeScores(queryVector) {
  return scoreAll(queryVector, blob, manifest.embeddings.count, manifest.model.dim);
}

function rankMatches(scores, calibration, limit) {
  return topKGrouped(scores, rowRecordIds, limit).map((row) => {
    const key = rowKeys[row];
    const recordId = rowRecordIds[row];
    return {
      key,
      recordId,
      variantCount: variantCountByRecord.get(recordId) || 1,
      score: scores[row],
      percent: calibratedPercent(scores[row], calibration),
    };
  });
}

function perQueryCalibration(scores) {
  const sorted = Float32Array.from(scores).sort();
  const floor = sorted[Math.floor(sorted.length * TEXT_CALIBRATION_FLOOR_PERCENTILE)];
  const ceiling = sorted[sorted.length - 1];
  return { floor, ceiling };
}

function referenceSimilarity(queryVector, referenceVector) {
  const scale = manifest.embeddings.scale || QUANT_SCALE;
  let dot = 0;
  for (let i = 0; i < queryVector.length; i += 1) {
    dot += queryVector[i] * (referenceVector[i] / scale);
  }
  return dot;
}

async function verifyImageBackend() {
  const reference = manifest.self_check?.image_vector;
  if (!reference || reference.length !== manifest.model.dim) {
    return true;
  }

  try {
    const probe = syntheticProbeImage(transformers.RawImage);
    const queryVector = await embedImage(imageEmbedder, probe, manifest.preprocessing);
    const score = referenceSimilarity(queryVector, reference);
    return Number.isFinite(score) && score >= SELF_CHECK_MIN_SCORE;
  } catch {
    return false;
  }
}

async function verifyTextBackend() {
  const reference = manifest.text_search?.reference;
  if (!reference?.vector || reference.vector.length !== manifest.model.dim) {
    return true;
  }

  try {
    const queryVector = await embedText(textEmbedder, reference.text);
    const score = referenceSimilarity(queryVector, reference.vector);
    return Number.isFinite(score) && score >= SELF_CHECK_MIN_SCORE;
  } catch {
    return false;
  }
}

async function disposeImageEmbedder() {
  try {
    await imageEmbedder?.model?.dispose();
  } catch {
    // Best-effort cleanup
  }
  imageEmbedder = null;
  imageDevice = null;
}

async function disposeTextEmbedder() {
  try {
    await textEmbedder?.textModel?.dispose();
  } catch {
    // Best-effort cleanup
  }
  textEmbedder = null;
  textDevice = null;
}

async function ensureImageBackend() {
  if (imageEmbedder) {
    return;
  }
  const preference = textDevice === "wasm" ? "wasm" : "webgpu";
  let ok = false;
  try {
    await loadImageModel(preference);
    ok = await verifyImageBackend();
  } catch {
    ok = false;
  }
  if (ok) {
    return;
  }

  setStatus("The compute backend produced unstable results, switching to WASM ...", "warning");
  await disposeImageEmbedder();
  await loadImageModel("wasm");
  const wasmOk = await verifyImageBackend();
  if (!wasmOk) {
    await disposeImageEmbedder();
    throw new Error("image model backend self-check failed; search results may be unreliable");
  }
}

async function ensureTextBackend() {
  if (textEmbedder) {
    return;
  }
  const preference = imageDevice === "wasm" ? "wasm" : "webgpu";
  let ok = false;
  try {
    await loadTextModel(preference);
    ok = await verifyTextBackend();
  } catch {
    ok = false;
  }
  if (ok) {
    return;
  }

  setStatus("The compute backend produced unstable results, switching to WASM ...", "warning");
  await disposeTextEmbedder();
  await loadTextModel("wasm");
  const wasmOk = await verifyTextBackend();
  if (!wasmOk) {
    await disposeTextEmbedder();
    throw new Error("text model backend self-check failed; search results may be unreliable");
  }
}

function updateEditorStatus({ hasImage, hasCrop, rotation, suggestCrop }) {
  editorWrap.hidden = !hasImage;
  searchButton.disabled = !hasImage || !imageEmbedder;
  resetCropButton.disabled = !hasCrop;

  if (!hasImage) return;

  if (hasCrop) {
    cropBadge.textContent = rotation ? `Cropped region (${rotation}°)` : "Cropped region active";
    cropBadge.className = "badge text-bg-primary";
    cropHint.className = "small text-body-secondary mb-2";
    cropHint.innerHTML =
      "Drag inside the box to move it onto another mark, drag corners to resize, or click <strong>Search Similar Marks</strong>.";
  } else {
    cropBadge.textContent = rotation ? `Full image (${rotation}°)` : "Using full image";
    cropBadge.className = "badge text-bg-secondary";
    if (suggestCrop) {
      cropHint.className = "small text-primary mb-2";
      cropHint.innerHTML =
        "<strong>Tip:</strong> This photo looks large or wide — drag a box tightly around just the print mark for much better matches.";
    } else {
      cropHint.className = "small text-body-secondary mb-2";
      cropHint.innerHTML =
        "<strong>Optional:</strong> Drag directly on the image to select a single mark, or click <strong>Search Similar Marks</strong> to use the full image.";
    }
  }
}

function updateModeUi() {
  modeImageButton.classList.toggle("active", currentMode === "image");
  modeTextButton.classList.toggle("active", currentMode === "text");
  imagePanel.hidden = currentMode !== "image";
  textPanel.hidden = currentMode !== "text";
  imageEnable.hidden = Boolean(imageEmbedder);
  imageControls.hidden = !imageEmbedder;
  textEnable.hidden = Boolean(textEmbedder);
  textControls.hidden = !textEmbedder;
}

function setReadyStatus() {
  const count = manifest.embeddings.count;
  const scope =
    distinctRecordCount > 0 && distinctRecordCount < count
      ? `${distinctRecordCount} marks (${count} images)`
      : `${count} marks`;
  if (currentMode === "text") {
    setStatus(
      `Ready for description search. ${scope} indexed with ${modelSpec.label} (backend: ${textDevice}).`,
      "success",
    );
  } else {
    setStatus(
      `Ready for image search. ${scope} indexed with ${modelSpec.label}, "${manifest.preprocessing}" preprocessing (backend: ${imageDevice}).`,
      "success",
    );
  }
}

function setMode(mode) {
  currentMode = mode;
  updateModeUi();
  const loaded = mode === "text" ? Boolean(textEmbedder) : Boolean(imageEmbedder);
  if (loaded) {
    setReadyStatus();
  }
}

function renderResults(matches, elapsedMs, badgeLabel = "match") {
  resultsGrid.replaceChildren();
  const imageCount = manifest.embeddings.count;
  const scopeLabel =
    distinctRecordCount > 0 && distinctRecordCount < imageCount
      ? `${distinctRecordCount} records (${imageCount} images)`
      : `${imageCount} images`;
  resultsMeta.textContent = `Showing top ${matches.length} of ${scopeLabel} in ${elapsedMs.toFixed(0)} ms.`;

  for (const match of matches) {
    const item = indexByKey.get(match.key) || {
      objectid: match.key,
      filename: match.key,
      image_path: `objects/${match.key}`,
    };
    const itemUrl = resolveItemUrl(item);
    const displayTitle = item.title || item.filename || item.objectid;

    const col = document.createElement("div");
    col.className = "col";

    const card = document.createElement("article");
    card.className = "card h-100";

    const img = document.createElement("img");
    img.src = resolveAssetUrl(item.thumb_path || item.image_path);
    img.alt = displayTitle;
    img.loading = "lazy";
    img.className = "card-img-top object-fit-contain bg-body-tertiary rl-result-card-img";
    img.addEventListener("error", () => {
      const placeholder = document.createElement("div");
      placeholder.className =
        "card-img-top bg-body-tertiary d-flex align-items-center justify-content-center text-body-secondary small rl-result-card-img";
      placeholder.textContent = "Preview unavailable";
      img.replaceWith(placeholder);
    });

    let mediaEl = img;
    if (itemUrl) {
      const imgLink = document.createElement("a");
      imgLink.href = itemUrl;
      imgLink.appendChild(img);
      mediaEl = imgLink;
    }

    const body = document.createElement("div");
    body.className = "card-body p-2 d-flex flex-column";

    const badges = document.createElement("div");
    badges.className = "d-flex flex-wrap align-items-center gap-1 mb-1";

    const badge = document.createElement("span");
    badge.className = "badge text-bg-primary";
    badge.textContent = `${match.percent.toFixed(0)}% ${badgeLabel}`;
    badges.appendChild(badge);

    if (match.variantCount > 1) {
      const variantBadge = document.createElement("span");
      variantBadge.className = "badge text-bg-light border text-body-secondary";
      variantBadge.textContent = `${match.variantCount} views`;
      variantBadge.title = "Matched the closest image view on this multi-image record";
      badges.appendChild(variantBadge);
    }

    const title = document.createElement("h3");
    title.className = "card-title fs-6 mb-1";
    if (itemUrl) {
      const titleLink = document.createElement("a");
      titleLink.href = itemUrl;
      titleLink.className = "link-dark text-decoration-none";
      titleLink.textContent = displayTitle;
      title.appendChild(titleLink);
    } else {
      title.textContent = displayTitle;
    }

    body.append(badges, title);

    if (itemUrl) {
      const links = document.createElement("div");
      links.className = "mt-auto pt-1 small";
      const itemLink = document.createElement("a");
      itemLink.href = itemUrl;
      itemLink.className = "link-primary";
      itemLink.textContent = "View record";
      links.appendChild(itemLink);
      body.appendChild(links);
    }

    card.append(mediaEl, body);
    col.appendChild(card);
    resultsGrid.appendChild(col);
  }

  const totalAvailable = distinctRecordCount || manifest.embeddings.count;
  const remaining = Math.max(0, totalAvailable - matches.length);
  if (lastSearchState && remaining > 0) {
    const nextBatch = Math.min(manifest.top_k, remaining);
    showMoreButton.textContent = `Show ${nextBatch} more results (${remaining} remaining)`;
    showMoreWrap.hidden = false;
  } else {
    showMoreWrap.hidden = true;
  }

  notFoundNote.hidden = matches.length === 0;
  if (switchToTextLink) {
    switchToTextLink.hidden = !textSearchAvailable() || currentMode === "text";
  }
}

function clearResults(metaMessage = "Waiting for your search.") {
  lastSearchState = null;
  resultsGrid.replaceChildren();
  resultsMeta.textContent = metaMessage;
  showMoreWrap.hidden = true;
  notFoundNote.hidden = true;
}

async function loadImageIntoEditor(fileOrBlob, label, { autoSearch = false } = {}) {
  try {
    setStatus("Loading image preview ...", "secondary");
    await cropEditor.loadBlob(fileOrBlob);
    imageNameLabel.textContent = label || "Uploaded image";
    clearResults("Image ready — click Search Similar Marks (or drag to crop first).");
    setStatus("Image ready. Optionally drag a box around the mark, then click Search Similar Marks.", "secondary");
    if (autoSearch && imageEmbedder) {
      await runImageSearch();
    }
  } catch (error) {
    setStatus(`Could not load image: ${error.message}`, "danger");
  }
}

async function runImageSearch() {
  if (!cropEditor.hasImage()) {
    setStatus("Choose or drop an image before searching.", "warning");
    return;
  }

  searchButton.disabled = true;
  setStatus(cropEditor.hasCrop() ? "Analyzing selected region ..." : "Analyzing image ...", "info");
  await yieldToPaint();
  const start = performance.now();

  try {
    const queryBlob = await cropEditor.exportBlob();
    const image = await transformers.RawImage.fromBlob(queryBlob);
    const queryVector = await embedImage(imageEmbedder, image, manifest.preprocessing);
    const scores = computeScores(queryVector);
    const elapsedMs = performance.now() - start;

    lastSearchState = {
      scores,
      calibration: manifest.score_calibration,
      badgeLabel: "match",
      elapsedMs,
      limit: manifest.top_k,
    };

    const matches = rankMatches(scores, manifest.score_calibration, lastSearchState.limit);
    renderResults(matches, elapsedMs, "match");
    setStatus(
      cropEditor.hasCrop()
        ? "Done. Move or resize the crop box to search another mark, or upload a new photo."
        : "Done. Drag a box around the mark to refine your search, or upload another image.",
      "success",
    );
  } catch (error) {
    setStatus(`Search failed: ${error.message}`, "danger");
    clearResults("Unable to compute results.");
  } finally {
    searchButton.disabled = !cropEditor.hasImage();
  }
}

async function runTextSearch() {
  const query = textInput.value.trim();
  if (!query) {
    setStatus("Type a few words describing the mark you are looking for.", "warning");
    return;
  }

  textSearchButton.disabled = true;
  setStatus("Analyzing description ...", "info");
  await yieldToPaint();
  const start = performance.now();

  try {
    const queryVector = await embedText(textEmbedder, query);
    const scores = computeScores(queryVector);
    const calibration = perQueryCalibration(scores);
    const elapsedMs = performance.now() - start;

    lastSearchState = {
      scores,
      calibration,
      badgeLabel: "relative match",
      elapsedMs,
      limit: manifest.top_k,
    };

    const matches = rankMatches(scores, calibration, lastSearchState.limit);
    renderResults(matches, elapsedMs, "relative match");
    setStatus(`Done. Results for "${query}" — edit the description to search again.`, "success");
  } catch (error) {
    setStatus(`Search failed: ${error.message}`, "danger");
    clearResults("Unable to compute results.");
  } finally {
    textSearchButton.disabled = false;
  }
}

function handleShowMore() {
  if (!lastSearchState) return;
  lastSearchState.limit += manifest.top_k;
  const matches = rankMatches(
    lastSearchState.scores,
    lastSearchState.calibration,
    lastSearchState.limit,
  );
  renderResults(matches, lastSearchState.elapsedMs, lastSearchState.badgeLabel);
}

function handleFileSelection(event) {
  const [file] = event.target.files || [];
  if (!file) return;
  loadImageIntoEditor(file, file.name);
}

function wireDropzoneAndPaste() {
  dropzone.addEventListener("click", (event) => {
    if (event.target !== imageInput && !imageInput.disabled) {
      imageInput.click();
    }
  });
  dropzone.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && !imageInput.disabled) {
      event.preventDefault();
      imageInput.click();
    }
  });

  for (const eventName of ["dragenter", "dragover"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (!imageInput.disabled) {
        dropzone.classList.add("rl-dropzone-active");
      }
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("rl-dropzone-active");
    });
  }
  dropzone.addEventListener("drop", (event) => {
    if (imageInput.disabled) return;
    const files = event.dataTransfer?.files;
    const imageFile = files && Array.from(files).find((f) => f.type.startsWith("image/"));
    if (imageFile) {
      loadImageIntoEditor(imageFile, imageFile.name);
    } else {
      setStatus("Please drop an image file (JPG, PNG, WebP).", "warning");
    }
  });

  document.addEventListener("paste", (event) => {
    if (currentMode !== "image" || !imageEmbedder || imageInput.disabled) return;
    const items = event.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          loadImageIntoEditor(file, "Pasted image");
          return;
        }
      }
    }
  });
}

function wireSampleButtons() {
  for (const button of sampleButtons) {
    button.addEventListener("click", async () => {
      const url = button.dataset.sampleUrl;
      const label = button.dataset.sampleLabel || "Sample mark";
      if (!url || !imageEmbedder) return;
      try {
        setStatus(`Loading example (${label}) ...`, "secondary");
        const response = await fetch(url);
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const sampleBlob = await response.blob();
        await loadImageIntoEditor(sampleBlob, `Example: ${label}`, { autoSearch: true });
      } catch (error) {
        setStatus(`Could not load example image: ${error.message}`, "warning");
      }
    });
  }
}

function wireTextChips() {
  for (const chip of textChips) {
    chip.addEventListener("click", () => {
      if (textInput.disabled || textSearchButton.disabled) return;
      textInput.value = chip.textContent.trim();
      runTextSearch();
    });
  }
}

async function startMode(mode) {
  startButton.disabled = true;
  startTextButton.disabled = true;
  introCard.hidden = true;
  searchUi.hidden = false;
  resultsSection.hidden = false;
  currentMode = mode;
  updateModeUi();

  try {
    setStatus("Loading collection data ...", "secondary");
    await loadArtifacts();

    if (mode === "text") {
      setStatus(`Loading ${modelSpec.label} text model (cached by your browser after the first visit) ...`, "secondary");
      await ensureTextBackend();
      textInput.disabled = false;
      textSearchButton.disabled = false;
    } else {
      setStatus(`Loading ${modelSpec.label} image model (cached by your browser after the first visit) ...`, "secondary");
      await ensureImageBackend();
      imageInput.disabled = false;
    }
    hideProgress();
    updateModeUi();
    setReadyStatus();
  } catch (error) {
    hideProgress();
    searchUi.hidden = true;
    resultsSection.hidden = true;
    introCard.hidden = false;
    introStatus.textContent = `Startup failed: ${error.message} — you can try again.`;
    introStatus.hidden = false;
    startButton.disabled = false;
    startTextButton.disabled = !textSearchAvailable();
  }
}

async function enableImageMode() {
  imageEnableButton.disabled = true;
  try {
    setStatus(`Loading ${modelSpec.label} image model (cached by your browser after the first visit) ...`, "secondary");
    await ensureImageBackend();
    hideProgress();
    imageInput.disabled = false;
    updateModeUi();
    setReadyStatus();
  } catch (error) {
    hideProgress();
    setStatus(`Could not enable image search: ${error.message} — you can try again.`, "danger");
    imageEnableButton.disabled = false;
  }
}

async function enableTextMode() {
  textEnableButton.disabled = true;
  try {
    setStatus(`Loading ${modelSpec.label} text model (cached by your browser after the first visit) ...`, "secondary");
    await ensureTextBackend();
    hideProgress();
    textInput.disabled = false;
    textSearchButton.disabled = false;
    updateModeUi();
    setReadyStatus();
  } catch (error) {
    hideProgress();
    setStatus(`Could not enable description search: ${error.message} — you can try again.`, "danger");
    textEnableButton.disabled = false;
  }
}

async function init() {
  try {
    const spec = await loadManifest();

    const pageLibraryVersion = transformers.env?.version;
    const buildLibraryVersion = manifest.library?.version;
    if (pageLibraryVersion && buildLibraryVersion && pageLibraryVersion !== buildLibraryVersion) {
      console.warn(
        `embeddings: data was built with @huggingface/transformers ${buildLibraryVersion} but this page loads ` +
          `${pageLibraryVersion} — update the CDN pin in app.js or re-run \`rake build_embeddings\` to keep ` +
          `build and query preprocessing identical`,
      );
    }

    const textAvailable = textSearchAvailable();
    const textMb = manifest.text_search?.approx_download_mb;

    let note =
      `One-time download: Reverse image search downloads the ${spec.label} visual model ` +
      `(~${spec.approx_download_mb} MB) and index for ${manifest.embeddings.count} mark images.`;
    if (textAvailable) {
      note +=
        ` Description search downloads a separate language model (~${textMb} MB) — only the mode you choose is downloaded.`;
    }
    note += ` Your browser caches these files for future visits.`;
    downloadNote.textContent = note;

    imageEnableNote.textContent =
      `Reverse image search needs the ${spec.label} visual model ` +
      `(~${spec.approx_download_mb} MB, downloaded once and cached by your browser).`;
    textEnableNote.textContent =
      `Description search needs the ${spec.label} language model ` +
      `(~${textMb} MB, downloaded once and cached by your browser).`;

    if (textAvailable) {
      startTextButton.hidden = false;
      startTextButton.disabled = false;
      modeNav.hidden = false;
      modeTextButton.hidden = false;
    }

    startButton.disabled = false;
    startButton.addEventListener("click", () => startMode("image"));
    startTextButton.addEventListener("click", () => startMode("text"));
    modeImageButton.addEventListener("click", () => setMode("image"));
    modeTextButton.addEventListener("click", () => setMode("text"));
    imageEnableButton.addEventListener("click", enableImageMode);
    textEnableButton.addEventListener("click", enableTextMode);

    imageInput.addEventListener("change", handleFileSelection);
    rotateLeftButton.addEventListener("click", () => cropEditor.rotate(-90));
    rotateRightButton.addEventListener("click", () => cropEditor.rotate(90));
    resetCropButton.addEventListener("click", () => cropEditor.resetCrop());
    searchButton.addEventListener("click", runImageSearch);
    showMoreButton.addEventListener("click", handleShowMore);

    if (switchToTextLink) {
      switchToTextLink.addEventListener("click", (event) => {
        event.preventDefault();
        if (textSearchAvailable()) {
          setMode("text");
          searchUi.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    }

    textSearchButton.addEventListener("click", runTextSearch);
    textInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !textSearchButton.disabled) {
        runTextSearch();
      }
    });

    wireDropzoneAndPaste();
    wireSampleButtons();
    wireTextChips();
  } catch (error) {
    introStatus.textContent = `This search is unavailable: ${error.message}`;
    introStatus.hidden = false;
  }
}

init();
