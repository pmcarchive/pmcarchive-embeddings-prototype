#!/usr/bin/env node
/**
 * Retrieval evaluation harness for PMC Archive (and general CollectionBuilder
 * collections).
 *
 * Uses the shared metadata + remote image cache loader (`lib/object_loader.mjs`)
 * and parent-grouped ranking (`topKGrouped`) so evaluation mirrors production
 * behavior exactly.
 *
 * Modes:
 *   --mode test     (default) evaluate real queries from objects/test/test_chops.csv
 *                   and tight-cropped variants from objects/test/test_crops.json
 *   --mode perturb  synthetic self-retrieval perturbations (crop10, rotate5, photo)
 *   --mode both     run both real-query and synthetic evaluations
 *
 * Usage:
 *   node eval_retrieval.mjs
 *   node eval_retrieval.mjs --models clip,clip-b16,dinov2,dinov2-mean,dinov2-base,siglip,mobilenet \
 *                           --profiles standard,lineart,binary,binary_nopad,edge,adaptive
 *   node eval_retrieval.mjs --models clip,clip-b16 --profiles standard,lineart --rotations --verbose
 *   node eval_retrieval.mjs --json /tmp/eval.json
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

import * as transformers from "@huggingface/transformers";
import { parse as parseCsv } from "csv-parse/sync";

import {
  applyProfile,
  l2Normalize,
  quantize,
  scoreAll,
  topKGrouped,
} from "../../assets/embeddings/embedding-core.mjs";
import {
  REPO_ROOT,
  loadConfig,
  loadMetadata,
  resolveObjectFiles,
} from "./lib/object_loader.mjs";

const MAX_PREPROCESS_DIM = 512;

const EVAL_MODELS = {
  clip: {
    hf_id: "Xenova/clip-vit-base-patch32",
    dim: 512,
    dtype: "q8",
    loader: "clip",
    pooling: "image_embeds",
    approx_mb: 89,
    supports_text: true,
  },
  "clip-b16": {
    hf_id: "Xenova/clip-vit-base-patch16",
    dim: 512,
    dtype: "q8",
    loader: "clip",
    pooling: "image_embeds",
    approx_mb: 88,
    supports_text: true,
  },
  dinov2: {
    hf_id: "Xenova/dinov2-small",
    dim: 384,
    dtype: "q8",
    loader: "auto",
    pooling: "cls",
    approx_mb: 24,
    supports_text: false,
  },
  "dinov2-mean": {
    hf_id: "Xenova/dinov2-small",
    dim: 384,
    dtype: "q8",
    loader: "auto",
    pooling: "mean",
    approx_mb: 24,
    supports_text: false,
  },
  "dinov2-base": {
    hf_id: "Xenova/dinov2-base",
    dim: 768,
    dtype: "q8",
    loader: "auto",
    pooling: "cls",
    approx_mb: 91,
    supports_text: false,
  },
  "dinov2-base-mean": {
    hf_id: "Xenova/dinov2-base",
    dim: 768,
    dtype: "q8",
    loader: "auto",
    pooling: "mean",
    approx_mb: 91,
    supports_text: false,
  },
  siglip: {
    hf_id: "Xenova/siglip-base-patch16-224",
    dim: 768,
    dtype: "q8",
    loader: "siglip",
    pooling: "pooler",
    approx_mb: 100,
    supports_text: true,
  },
  mobilenet: {
    hf_id: "Xenova/mobileclip_s0",
    dim: 512,
    dtype: "q8",
    loader: "clip",
    pooling: "image_embeds",
    approx_mb: 12,
    supports_text: true,
  },
};

const CLEAN_GRAPHICS = new Set(["TestF.png", "TestG.png", "TestJ.png"]);

function parseArgs() {
  const args = {
    mode: "test",
    models: ["clip", "dinov2", "mobilenet"],
    profiles: ["standard", "lineart", "binary"],
    sample: 65,
    rotations: false,
    verbose: false,
    jsonOut: null,
    testDir: join(REPO_ROOT, "objects", "test"),
  };
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    if (flag === "--mode") args.mode = argv[++i];
    else if (flag === "--models") args.models = argv[++i].split(",").filter(Boolean);
    else if (flag === "--profiles") args.profiles = argv[++i].split(",").filter(Boolean);
    else if (flag === "--sample") args.sample = Number(argv[++i]);
    else if (flag === "--rotations") args.rotations = true;
    else if (flag === "--verbose") args.verbose = true;
    else if (flag === "--json") args.jsonOut = argv[++i];
    else if (flag === "--test-dir") args.testDir = argv[++i];
  }
  return args;
}

// --- image helpers ----------------------------------------------------------

function newImageLike(rawImage, data, width, height, channels = 3) {
  const ImageClass = rawImage.constructor;
  return new ImageClass(data, width, height, channels);
}

/**
 * Cap longest edge to `maxDim` using simple deterministic bilinear downscale
 * so 12-16 MP smartphone photos don't stall JS preprocessing loops.
 */
function downscaleMax(rawImage, maxDim = MAX_PREPROCESS_DIM) {
  const { width, height, channels, data } = rawImage;
  const longest = Math.max(width, height);
  if (longest <= maxDim) {
    return rawImage;
  }
  const scale = maxDim / longest;
  const newW = Math.max(1, Math.round(width * scale));
  const newH = Math.max(1, Math.round(height * scale));
  const out = new Uint8ClampedArray(newW * newH * channels);

  const xRatio = width / newW;
  const yRatio = height / newH;
  for (let y = 0; y < newH; y += 1) {
    const sy = Math.min(height - 1, (y + 0.5) * yRatio - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(height - 1, y0 + 1);
    const wy = Math.max(0, sy - y0);

    for (let x = 0; x < newW; x += 1) {
      const sx = Math.min(width - 1, (x + 0.5) * xRatio - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(width - 1, x0 + 1);
      const wx = Math.max(0, sx - x0);

      const dst = (y * newW + x) * channels;
      const i00 = (y0 * width + x0) * channels;
      const i10 = (y0 * width + x1) * channels;
      const i01 = (y1 * width + x0) * channels;
      const i11 = (y1 * width + x1) * channels;

      for (let c = 0; c < channels; c += 1) {
        const top = data[i00 + c] * (1 - wx) + data[i10 + c] * wx;
        const bot = data[i01 + c] * (1 - wx) + data[i11 + c] * wx;
        out[dst + c] = Math.round(top * (1 - wy) + bot * wy);
      }
    }
  }
  return newImageLike(rawImage, out, newW, newH, channels);
}

function flattenRgb(rawImage) {
  const { width, height, channels, data } = rawImage;
  const pixels = width * height;
  const out = new Uint8ClampedArray(pixels * 3);
  for (let i = 0; i < pixels; i += 1) {
    const s = i * channels;
    const d = i * 3;
    if (channels === 4) {
      const a = data[s + 3] / 255;
      out[d] = data[s] * a + 255 * (1 - a);
      out[d + 1] = data[s + 1] * a + 255 * (1 - a);
      out[d + 2] = data[s + 2] * a + 255 * (1 - a);
    } else if (channels === 1) {
      out[d] = out[d + 1] = out[d + 2] = data[s];
    } else if (channels === 2) {
      const a = data[s + 1] / 255;
      out[d] = out[d + 1] = out[d + 2] = data[s] * a + 255 * (1 - a);
    } else {
      out[d] = data[s];
      out[d + 1] = data[s + 1];
      out[d + 2] = data[s + 2];
    }
  }
  return newImageLike(rawImage, out, width, height, 3);
}

function rgbToGray(rgbImage) {
  const { width, height, data } = rgbImage;
  const gray = new Uint8ClampedArray(width * height);
  for (let i = 0; i < width * height; i += 1) {
    const s = i * 3;
    gray[i] = Math.round(0.299 * data[s] + 0.587 * data[s + 1] + 0.114 * data[s + 2]);
  }
  return gray;
}

function grayToRgb(rawImage, gray, width, height) {
  const out = new Uint8ClampedArray(width * height * 3);
  for (let i = 0; i < width * height; i += 1) {
    const d = i * 3;
    out[d] = out[d + 1] = out[d + 2] = gray[i];
  }
  return newImageLike(rawImage, out, width, height, 3);
}

function contrastStretchArray(gray) {
  const pixels = gray.length;
  const hist = new Uint32Array(256);
  for (let i = 0; i < pixels; i += 1) hist[gray[i]] += 1;
  const lowTarget = pixels * 0.02;
  const highTarget = pixels * 0.98;
  let low = 0;
  let high = 255;
  let cum = 0;
  for (let v = 0; v < 256; v += 1) {
    cum += hist[v];
    if (cum >= lowTarget) { low = v; break; }
  }
  cum = 0;
  for (let v = 0; v < 256; v += 1) {
    cum += hist[v];
    if (cum >= highTarget) { high = v; break; }
  }
  const range = Math.max(1, high - low);
  const out = new Uint8ClampedArray(pixels);
  for (let i = 0; i < pixels; i += 1) {
    out[i] = ((gray[i] - low) * 255) / range;
  }
  return out;
}

function padToSquareWhite(rgbImage) {
  const { width, height, data } = rgbImage;
  if (width === height) return rgbImage;
  const size = Math.max(width, height);
  const out = new Uint8ClampedArray(size * size * 3).fill(255);
  const ox = Math.floor((size - width) / 2);
  const oy = Math.floor((size - height) / 2);
  for (let y = 0; y < height; y += 1) {
    const srcRow = y * width * 3;
    const dstRow = ((y + oy) * size + ox) * 3;
    out.set(data.subarray(srcRow, srcRow + width * 3), dstRow);
  }
  return newImageLike(rgbImage, out, size, size, 3);
}

/** Otsu binarize BEFORE square padding so white padding doesn't skew threshold. */
function profileBinaryNoPad(rawImage) {
  const rgb = flattenRgb(downscaleMax(rawImage));
  const stretched = contrastStretchArray(rgbToGray(rgb));
  const pixels = stretched.length;
  const hist = new Uint32Array(256);
  for (let i = 0; i < pixels; i += 1) hist[stretched[i]] += 1;

  let totalSum = 0;
  for (let v = 0; v < 256; v += 1) totalSum += v * hist[v];
  let sumB = 0;
  let wB = 0;
  let best = 0;
  let threshold = 127;
  for (let v = 0; v < 256; v += 1) {
    wB += hist[v];
    if (!wB) continue;
    const wF = pixels - wB;
    if (!wF) break;
    sumB += v * hist[v];
    const mB = sumB / wB;
    const mF = (totalSum - sumB) / wF;
    const between = wB * wF * (mB - mF) ** 2;
    if (between > best) { best = between; threshold = v; }
  }

  let dark = 0;
  for (let i = 0; i < pixels; i += 1) if (stretched[i] <= threshold) dark += 1;
  const markIsDark = dark <= pixels - dark;
  const bin = new Uint8ClampedArray(pixels);
  for (let i = 0; i < pixels; i += 1) {
    const isMark = markIsDark ? stretched[i] <= threshold : stretched[i] > threshold;
    bin[i] = isMark ? 0 : 255;
  }
  return padToSquareWhite(grayToRgb(rgb, bin, rgb.width, rgb.height));
}

/** Sobel gradient magnitude (dark edges on white) — polarity-agnostic for blind embosses. */
function profileEdge(rawImage) {
  const rgb = flattenRgb(downscaleMax(rawImage));
  const { width, height } = rgb;
  const gray = contrastStretchArray(rgbToGray(rgb));
  const mag = new Float32Array(width * height);
  let maxMag = 1;
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const i = y * width + x;
      const gx =
        -gray[i - width - 1] - 2 * gray[i - 1] - gray[i + width - 1] +
        gray[i - width + 1] + 2 * gray[i + 1] + gray[i + width + 1];
      const gy =
        -gray[i - width - 1] - 2 * gray[i - width] - gray[i - width + 1] +
        gray[i + width - 1] + 2 * gray[i + width] + gray[i + width + 1];
      const m = Math.hypot(gx, gy);
      mag[i] = m;
      if (m > maxMag) maxMag = m;
    }
  }
  const inverted = new Uint8ClampedArray(width * height);
  for (let i = 0; i < mag.length; i += 1) {
    inverted[i] = Math.round(255 - (mag[i] / maxMag) * 255);
  }
  const stretched = contrastStretchArray(inverted);
  return padToSquareWhite(grayToRgb(rgb, stretched, width, height));
}

/** Separable box blur for fast local background estimation. */
function boxBlur(gray, width, height, radius) {
  const tmp = new Float32Array(width * height);
  const out = new Float32Array(width * height);
  const r = Math.max(1, radius);

  // Horizontal pass
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    let sum = 0;
    let count = 0;
    for (let x = 0; x <= Math.min(r, width - 1); x += 1) {
      sum += gray[row + x];
      count += 1;
    }
    for (let x = 0; x < width; x += 1) {
      tmp[row + x] = sum / count;
      const addX = x + r + 1;
      if (addX < width) { sum += gray[row + addX]; count += 1; }
      const remX = x - r;
      if (remX >= 0) { sum -= gray[row + remX]; count -= 1; }
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x += 1) {
    let sum = 0;
    let count = 0;
    for (let y = 0; y <= Math.min(r, height - 1); y += 1) {
      sum += tmp[y * width + x];
      count += 1;
    }
    for (let y = 0; y < height; y += 1) {
      out[y * width + x] = sum / count;
      const addY = y + r + 1;
      if (addY < height) { sum += tmp[addY * width + x]; count += 1; }
      const remY = y - r;
      if (remY >= 0) { sum -= tmp[remY * width + x]; count -= 1; }
    }
  }

  return out;
}

/**
 * Local illumination flattening (high-pass background removal) + contrast stretch.
 * Removes uneven raking-light illumination gradients across textured paper while
 * preserving local emboss relief and crisp vector shapes.
 */
function profileAdaptive(rawImage) {
  const rgb = flattenRgb(downscaleMax(rawImage));
  const { width, height } = rgb;
  const gray = rgbToGray(rgb);
  const radius = Math.max(8, Math.round(Math.min(width, height) * 0.12));
  const bg = boxBlur(gray, width, height, radius);

  // Center local deviations around neutral 200 (light paper), then contrast-stretch.
  const flattened = new Uint8ClampedArray(width * height);
  for (let i = 0; i < gray.length; i += 1) {
    flattened[i] = Math.max(0, Math.min(255, Math.round(gray[i] - bg[i] + 200)));
  }
  const stretched = contrastStretchArray(flattened);
  return padToSquareWhite(grayToRgb(rgb, stretched, width, height));
}

const EVAL_PROFILES = {
  standard: (img) => applyProfile(downscaleMax(img), "standard"),
  lineart: (img) => applyProfile(downscaleMax(img), "lineart"),
  binary: (img) => applyProfile(downscaleMax(img), "binary"),
  binary_nopad: profileBinaryNoPad,
  edge: profileEdge,
  adaptive: profileAdaptive,
};

// --- crop & rotate helpers --------------------------------------------------

function cropBox(rawImage, box) {
  const { width, height, channels, data } = rawImage;
  const x0 = Math.max(0, Math.min(width - 1, Math.round(box.x * width)));
  const y0 = Math.max(0, Math.min(height - 1, Math.round(box.y * height)));
  const w = Math.max(1, Math.min(width - x0, Math.round(box.w * width)));
  const h = Math.max(1, Math.min(height - y0, Math.round(box.h * height)));
  const out = new Uint8ClampedArray(w * h * channels);
  for (let y = 0; y < h; y += 1) {
    const srcStart = ((y + y0) * width + x0) * channels;
    out.set(data.subarray(srcStart, srcStart + w * channels), y * w * channels);
  }
  return newImageLike(rawImage, out, w, h, channels);
}

/** Exact 90° clockwise rotations (times = 0, 1, 2, 3). */
function rotate90(rawImage, times) {
  const k = ((times % 4) + 4) % 4;
  if (k === 0) return rawImage;
  const { width, height, channels, data } = rawImage;
  const newW = k % 2 === 1 ? height : width;
  const newH = k % 2 === 1 ? width : height;
  const out = new Uint8ClampedArray(newW * newH * channels);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let nx;
      let ny;
      if (k === 1) { nx = height - 1 - y; ny = x; }
      else if (k === 2) { nx = width - 1 - x; ny = height - 1 - y; }
      else { nx = y; ny = width - 1 - x; }
      const s = (y * width + x) * channels;
      const d = (ny * newW + nx) * channels;
      for (let c = 0; c < channels; c += 1) out[d + c] = data[s + c];
    }
  }
  return newImageLike(rawImage, out, newW, newH, channels);
}

// --- synthetic perturbations (for --mode perturb|both) ----------------------

function cropBorder(image, fraction = 0.1) {
  return cropBox(image, { x: fraction, y: fraction, w: 1 - 2 * fraction, h: 1 - 2 * fraction });
}

function rotateSmall(image, degrees = 5) {
  const src = flattenRgb(downscaleMax(image));
  const { width, height, data } = src;
  const rad = (degrees * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const cx = width / 2;
  const cy = height / 2;
  const out = new Uint8ClampedArray(width * height * 3).fill(255);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const dx = x - cx;
      const dy = y - cy;
      const sx = Math.round(cx + dx * cos + dy * sin);
      const sy = Math.round(cy - dx * sin + dy * cos);
      if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
        const s = (sy * width + sx) * 3;
        const d = (y * width + x) * 3;
        out[d] = data[s];
        out[d + 1] = data[s + 1];
        out[d + 2] = data[s + 2];
      }
    }
  }
  return newImageLike(src, out, width, height, 3);
}

function photoDegrade(image) {
  const src = flattenRgb(downscaleMax(image));
  const out = new Uint8ClampedArray(src.data.length);
  let seed = 12345;
  const rand = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  for (let i = 0; i < src.data.length; i += 1) {
    const dimmed = src.data[i] * 0.9;
    const flat = (dimmed - 128) * 0.85 + 140;
    out[i] = flat + (rand() - 0.5) * 24;
  }
  return newImageLike(src, out, src.width, src.height, 3);
}

const PERTURBATIONS = { crop10: cropBorder, rotate5: rotateSmall, photo: photoDegrade };

// --- model loading & embedding ----------------------------------------------

async function loadEvalModel(modelKey) {
  const spec = EVAL_MODELS[modelKey];
  if (!spec) {
    throw new Error(`Unknown eval model "${modelKey}". Supported: ${Object.keys(EVAL_MODELS).join(", ")}`);
  }
  const processor = await transformers.AutoProcessor.from_pretrained(spec.hf_id);
  let ModelClass;
  if (spec.loader === "clip") ModelClass = transformers.CLIPVisionModelWithProjection;
  else if (spec.loader === "siglip") ModelClass = transformers.SiglipVisionModel;
  else ModelClass = transformers.AutoModel;

  const model = await ModelClass.from_pretrained(spec.hf_id, { dtype: spec.dtype });
  return { key: modelKey, spec, processor, model };
}

async function embedRaw(embedder, processedImage) {
  const { processor, model, spec } = embedder;
  const inputs = await processor(processedImage);
  const outputs = await model(inputs);

  let vector;
  if (spec.pooling === "image_embeds") {
    vector = Float32Array.from(outputs.image_embeds.data);
  } else if (spec.pooling === "pooler") {
    vector = Float32Array.from(outputs.pooler_output.data);
  } else if (spec.pooling === "mean") {
    const { data, dims } = outputs.last_hidden_state;
    const [, tokens, dim] = dims;
    vector = new Float32Array(dim);
    for (let tok = 1; tok < tokens; tok += 1) {
      for (let d = 0; d < dim; d += 1) vector[d] += data[tok * dim + d];
    }
    for (let d = 0; d < dim; d += 1) vector[d] /= tokens - 1;
  } else {
    vector = Float32Array.from(outputs.last_hidden_state.data.slice(0, spec.dim));
  }

  return l2Normalize(vector);
}

// --- test set loading -------------------------------------------------------

async function loadTestQueries(testDir) {
  const csvPath = join(testDir, "test_chops.csv");
  const cropsPath = join(testDir, "test_crops.json");
  if (!existsSync(csvPath)) {
    throw new Error(`missing test labels CSV: ${csvPath}`);
  }

  const rows = parseCsv(readFileSync(csvPath, "utf8"), {
    bom: true,
    columns: true,
    skip_empty_lines: true,
    trim: true,
  });

  const cropsSpec = existsSync(cropsPath) ? JSON.parse(readFileSync(cropsPath, "utf8")).crops : [];
  const cropsByFile = new Map();
  for (const crop of cropsSpec) {
    if (!cropsByFile.has(crop.filename)) cropsByFile.set(crop.filename, []);
    cropsByFile.get(crop.filename).push(crop);
  }

  const rawImagesByFile = new Map();
  const rawQueries = [];
  const croppedQueries = [];

  async function readImageSafe(filePath) {
    try {
      return await transformers.RawImage.read(filePath);
    } catch (error) {
      // Transformers.js RawImage.read in Node fails on 2-channel grayscale+alpha
      // PNGs (e.g. TestF.png, mode LA) when converting channels. Decode to RGBA via
      // sharp (resolved from @huggingface/transformers' own dependency tree) so it
      // matches browser Canvas RGBA output.
      const tfRequire = createRequire(import.meta.resolve("@huggingface/transformers"));
      const sharp = tfRequire("sharp");
      const { data, info } = await sharp(filePath)
        .rotate()
        .toColorspace("srgb")
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });
      return new transformers.RawImage(new Uint8ClampedArray(data), info.width, info.height, info.channels);
    }
  }

  for (const row of rows) {
    const filename = row.filename.trim();
    const targets = row.objectid
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!filename || !targets.length) continue;

    const fullPath = join(testDir, filename);
    if (!existsSync(fullPath)) {
      console.warn(`Warning: test image missing: ${fullPath}`);
      continue;
    }

    if (!rawImagesByFile.has(filename)) {
      rawImagesByFile.set(filename, await readImageSafe(fullPath));
    }
    const rawImg = rawImagesByFile.get(filename);
    const hasCrops = cropsByFile.has(filename);
    const category = CLEAN_GRAPHICS.has(filename) ? "clean" : hasCrops ? "context" : "tight";

    for (const target of targets) {
      rawQueries.push({
        id: targets.length > 1 ? `${filename}->${target}` : filename,
        filename,
        target,
        category,
        image: rawImg,
      });
    }

    if (hasCrops) {
      for (const crop of cropsByFile.get(filename)) {
        croppedQueries.push({
          id: crop.id,
          filename: crop.filename,
          target: crop.objectid,
          category: "context",
          image: cropBox(rawImg, crop.box),
        });
      }
    } else {
      for (const target of targets) {
        croppedQueries.push({
          id: targets.length > 1 ? `${filename}->${target}` : filename,
          filename,
          target,
          category,
          image: rawImg,
        });
      }
    }
  }

  return { rawQueries, croppedQueries };
}

function summarizeRanks(entries) {
  const n = entries.length;
  if (!n) return { n: 0, top1: 0, top5: 0, top12: 0, mrr: 0 };
  let top1 = 0;
  let top5 = 0;
  let top12 = 0;
  let rrSum = 0;
  for (const e of entries) {
    if (e.rank === 1) top1 += 1;
    if (e.rank <= 5) top5 += 1;
    if (e.rank <= 12) top12 += 1;
    rrSum += 1 / e.rank;
  }
  return {
    n,
    top1: top1 / n,
    top5: top5 / n,
    top12: top12 / n,
    mrr: rrSum / n,
  };
}

function fmtPct(v) {
  return `${(v * 100).toFixed(0)}%`;
}

// --- evaluation runner ------------------------------------------------------

async function evaluateQuerySet(embedder, profileFn, queries, blob, recordIds, useRotations) {
  const count = recordIds.length;
  const dim = embedder.spec.dim;
  const distinctCount = new Set(recordIds).size;
  const details = [];
  let totalMs = 0;

  for (const q of queries) {
    const t0 = performance.now();
    let bestScores;
    if (useRotations) {
      bestScores = new Float32Array(count).fill(-Infinity);
      for (let r = 0; r < 4; r += 1) {
        const rotated = rotate90(q.image, r);
        const vec = await embedRaw(embedder, profileFn(rotated));
        const sc = scoreAll(vec, blob, count, dim);
        for (let i = 0; i < count; i += 1) {
          if (sc[i] > bestScores[i]) bestScores[i] = sc[i];
        }
      }
    } else {
      const vec = await embedRaw(embedder, profileFn(q.image));
      bestScores = scoreAll(vec, blob, count, dim);
    }
    const elapsedMs = performance.now() - t0;
    totalMs += elapsedMs;

    const groupedRows = topKGrouped(bestScores, recordIds, distinctCount);
    const rankedRecordIds = groupedRows.map((r) => recordIds[r]);
    const rankIdx = rankedRecordIds.indexOf(q.target);
    const rank = rankIdx === -1 ? distinctCount + 1 : rankIdx + 1;
    const targetScore = rankIdx === -1 ? -1 : bestScores[groupedRows[rankIdx]];
    const top1Id = rankedRecordIds[0];
    const top1Score = bestScores[groupedRows[0]];

    details.push({
      id: q.id,
      target: q.target,
      category: q.category,
      rank,
      targetScore: Number(targetScore.toFixed(4)),
      top1Id,
      top1Score: Number(top1Score.toFixed(4)),
      ms: Number(elapsedMs.toFixed(1)),
    });
  }

  return {
    overall: summarizeRanks(details),
    byCategory: {
      clean: summarizeRanks(details.filter((d) => d.category === "clean")),
      tight: summarizeRanks(details.filter((d) => d.category === "tight")),
      context: summarizeRanks(details.filter((d) => d.category === "context")),
    },
    avgMs: Number((totalMs / Math.max(1, queries.length)).toFixed(1)),
    details,
  };
}

async function main() {
  const args = parseArgs();
  const config = loadConfig();
  const { imageRows } = loadMetadata(config.metadataCsv, config.filenameField, config.objectsCacheDir);
  const { resolvedRows, failed } = await resolveObjectFiles(imageRows, {
    cacheDir: config.objectsCacheDir,
    concurrency: config.fetchConcurrency,
  });
  if (failed.length) {
    console.warn(`Warning: ${failed.length} collection image(s) could not be resolved.`);
  }

  const recordIds = resolvedRows.map((r) => r.recordId);
  const objectids = resolvedRows.map((r) => r.objectid);
  const distinctRecords = new Set(recordIds).size;

  console.log(`Loading ${resolvedRows.length} collection images (${distinctRecords} distinct records) ...`);
  const collectionImages = [];
  for (const entry of resolvedRows) {
    collectionImages.push(await transformers.RawImage.read(entry.objectPath));
  }

  let testSets = null;
  if (args.mode === "test" || args.mode === "both") {
    testSets = await loadTestQueries(args.testDir);
    console.log(
      `Loaded test queries: ${testSets.rawQueries.length} raw target pairs, ${testSets.croppedQueries.length} cropped queries` +
        (args.rotations ? " (4×90° rotation max-scoring ON)" : ""),
    );
  }

  let perturbIndices = [];
  if (args.mode === "perturb" || args.mode === "both") {
    const step = Math.max(1, Math.floor(resolvedRows.length / args.sample));
    perturbIndices = resolvedRows.map((_, i) => i).filter((i) => i % step === 0).slice(0, args.sample);
    console.log(`Synthetic perturbation sample: ${perturbIndices.length} images`);
  }

  const allResults = [];
  const profileNames = args.profiles;
  for (const name of profileNames) {
    if (!EVAL_PROFILES[name]) {
      throw new Error(`Unknown profile "${name}". Supported: ${Object.keys(EVAL_PROFILES).join(", ")}`);
    }
  }

  console.log("");
  for (const modelKey of args.models) {
    console.log(`=== Loading model: ${modelKey} (${EVAL_MODELS[modelKey]?.hf_id}) ===`);
    const embedder = await loadEvalModel(modelKey);
    const dim = embedder.spec.dim;

    for (const profileName of profileNames) {
      const profileFn = EVAL_PROFILES[profileName];
      const tBuild = performance.now();
      const blob = new Int8Array(resolvedRows.length * dim);
      for (let i = 0; i < resolvedRows.length; i += 1) {
        const vec = await embedRaw(embedder, profileFn(collectionImages[i]));
        blob.set(quantize(vec), i * dim);
      }
      const buildSec = ((performance.now() - tBuild) / 1000).toFixed(1);

      const entry = {
        model: modelKey,
        hf_id: embedder.spec.hf_id,
        approx_mb: embedder.spec.approx_mb,
        supports_text: embedder.spec.supports_text,
        profile: profileName,
        rotations: args.rotations,
        build_sec: Number(buildSec),
      };

      if (testSets) {
        entry.raw = await evaluateQuerySet(embedder, profileFn, testSets.rawQueries, blob, recordIds, args.rotations);
        entry.cropped = await evaluateQuerySet(embedder, profileFn, testSets.croppedQueries, blob, recordIds, args.rotations);

        const r = entry.raw.overall;
        const c = entry.cropped.overall;
        const ctxRaw = entry.raw.byCategory.context;
        const ctxCrop = entry.cropped.byCategory.context;
        console.log(
          `${modelKey.padEnd(16)} ${profileName.padEnd(13)} ` +
            `RAW t1=${fmtPct(r.top1).padStart(4)} t5=${fmtPct(r.top5).padStart(4)} t12=${fmtPct(r.top12).padStart(4)} MRR=${r.mrr.toFixed(3)} | ` +
            `CROP t1=${fmtPct(c.top1).padStart(4)} t5=${fmtPct(c.top5).padStart(4)} t12=${fmtPct(c.top12).padStart(4)} MRR=${c.mrr.toFixed(3)} | ` +
            `ctx t5: ${fmtPct(ctxRaw.top5)}->${fmtPct(ctxCrop.top5)} (${entry.cropped.avgMs}ms/q, build ${buildSec}s)`,
        );

        if (args.verbose) {
          console.log("  Cropped per-query ranks:");
          for (const d of entry.cropped.details) {
            console.log(
              `    ${d.id.padEnd(20)} [${d.category.padEnd(7)}] target=${d.target.padEnd(6)} rank=${String(d.rank).padStart(3)} score=${d.targetScore.toFixed(3)} (top1=${d.top1Id}:${d.top1Score.toFixed(3)})`,
            );
          }
        }
      }

      if (perturbIndices.length) {
        entry.perturb = {};
        for (const [pName, perturbFn] of Object.entries(PERTURBATIONS)) {
          let t1 = 0;
          let t5 = 0;
          for (const idx of perturbIndices) {
            const vec = await embedRaw(embedder, profileFn(perturbFn(collectionImages[idx])));
            const sc = scoreAll(vec, blob, resolvedRows.length, dim);
            const ranked = topKGrouped(sc, recordIds, 5).map((r) => recordIds[r]);
            if (ranked[0] === recordIds[idx]) t1 += 1;
            if (ranked.includes(recordIds[idx])) t5 += 1;
          }
          entry.perturb[pName] = { top1: t1 / perturbIndices.length, top5: t5 / perturbIndices.length };
        }
        const pLine = Object.entries(entry.perturb)
          .map(([k, v]) => `${k}=${fmtPct(v.top1)}/${fmtPct(v.top5)}`)
          .join(" ");
        console.log(`  perturb (${modelKey}/${profileName}): ${pLine}`);
      }

      allResults.push(entry);
    }

    await embedder.model.dispose();
  }

  if (testSets && allResults.length) {
    console.log("\n=== Summary Table (sorted by Cropped MRR, descending) ===");
    const sorted = [...allResults].sort((a, b) => b.cropped.overall.mrr - a.cropped.overall.mrr);
    console.log("| model | size | profile | Raw T1/T5/T12 (MRR) | Cropped T1/T5/T12 (MRR) | Clean T5 | Tight T5 | Context Raw→Crop T5 | ms/q |");
    console.log("|---|---|---|---|---|---|---|---|---|");
    for (const e of sorted) {
      const r = e.raw.overall;
      const c = e.cropped.overall;
      const bc = e.cropped.byCategory;
      const br = e.raw.byCategory;
      console.log(
        `| ${e.model} | ${e.approx_mb}MB | ${e.profile} | ` +
          `${fmtPct(r.top1)}/${fmtPct(r.top5)}/${fmtPct(r.top12)} (${r.mrr.toFixed(3)}) | ` +
          `${fmtPct(c.top1)}/${fmtPct(c.top5)}/${fmtPct(c.top12)} (${c.mrr.toFixed(3)}) | ` +
          `${fmtPct(bc.clean.top5)} | ${fmtPct(bc.tight.top5)} | ` +
          `${fmtPct(br.context.top5)}→${fmtPct(bc.context.top5)} | ${e.cropped.avgMs} |`,
      );
    }
  }

  if (args.jsonOut) {
    writeFileSync(args.jsonOut, `${JSON.stringify(allResults, null, 2)}\n`, "utf8");
    console.log(`\nWrote JSON results to ${args.jsonOut}`);
  }
}

main().catch((error) => {
  console.error(`Eval failed: ${error.message}`);
  console.error(error.stack);
  process.exit(1);
});
