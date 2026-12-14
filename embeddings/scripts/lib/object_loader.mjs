/**
 * Shared configuration, metadata CSV ingestion, and local/remote image
 * resolution + caching for the embeddings pipeline (build, fetch, eval).
 *
 * Uses Node 18+ built-in fetch (cross-platform, zero external dependencies).
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { parse as parseCsv } from "csv-parse/sync";
import { parse as parseYaml } from "yaml";

import {
  MODEL_REGISTRY,
  PREPROCESSING_PROFILES,
} from "../../../assets/embeddings/embedding-core.mjs";

export const SUPPORTED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"]);
export const EMBEDDINGS_CONFIG_FILE = "config-embeddings.yml";
export const COLLECTION_CONFIG_FILE = "_config.yml";
export const DEFAULT_CACHE_DIR = "embeddings/scripts/.cache/images";

const LIB_DIR = dirname(fileURLToPath(import.meta.url));
export const SCRIPTS_DIR = resolve(LIB_DIR, "..");
export const EMBEDDINGS_ROOT = resolve(SCRIPTS_DIR, "..");
export const REPO_ROOT = resolve(EMBEDDINGS_ROOT, "..");
export const SCHEMAS_DIR = join(SCRIPTS_DIR, "schemas");
export const EMBEDDINGS_CONFIG_PATH = join(EMBEDDINGS_ROOT, EMBEDDINGS_CONFIG_FILE);
export const COLLECTION_CONFIG_PATH = join(REPO_ROOT, COLLECTION_CONFIG_FILE);

const DEFAULT_FETCH_CONCURRENCY = 6;
const DEFAULT_FETCH_TIMEOUT_MS = 20_000;
const DEFAULT_FETCH_RETRIES = 2;

export function fail(message) {
  console.error(`Error: ${message}`);
  process.exit(1);
}

export function normalizeText(value) {
  return (value ?? "").toString().trim();
}

export function normalizeLower(value) {
  return normalizeText(value).toLowerCase();
}

export function isRemoteUrl(value) {
  return /^https?:\/\//i.test(normalizeText(value));
}

export function hasUrlScheme(value) {
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(normalizeText(value));
}

export function extensionOf(name) {
  const clean = normalizeText(name);
  const dot = clean.lastIndexOf(".");
  return dot === -1 ? "" : clean.slice(dot).toLowerCase();
}

export function resolveFromRepo(pathValue) {
  return resolve(REPO_ROOT, pathValue);
}

function loadYaml(path, label) {
  if (!existsSync(path)) {
    fail(`missing ${label}: ${path}`);
  }
  return parseYaml(readFileSync(path, "utf8"));
}

export function loadConfig() {
  const embeddingConfig = loadYaml(EMBEDDINGS_CONFIG_PATH, EMBEDDINGS_CONFIG_FILE);
  const collectionConfig = loadYaml(COLLECTION_CONFIG_PATH, COLLECTION_CONFIG_FILE);

  const metadataKey = normalizeText(collectionConfig.metadata);
  if (!metadataKey) {
    fail(`${COLLECTION_CONFIG_FILE} is missing required "metadata" key`);
  }

  const modelKey = embeddingConfig.model ?? "dinov2";
  if (!MODEL_REGISTRY[modelKey]) {
    fail(`${EMBEDDINGS_CONFIG_FILE} model "${modelKey}" is not one of: ${Object.keys(MODEL_REGISTRY).join(", ")}`);
  }

  const preprocessing = embeddingConfig.preprocessing ?? "standard";
  if (!PREPROCESSING_PROFILES.includes(preprocessing)) {
    fail(`${EMBEDDINGS_CONFIG_FILE} preprocessing "${preprocessing}" is not one of: ${PREPROCESSING_PROFILES.join(", ")}`);
  }

  const topK = Number(embeddingConfig.top_k ?? 12);
  if (!Number.isInteger(topK) || topK < 1) {
    fail(`${EMBEDDINGS_CONFIG_FILE} top_k must be a positive integer`);
  }

  const fetchConcurrency = Number(embeddingConfig.fetch_concurrency ?? DEFAULT_FETCH_CONCURRENCY);
  if (!Number.isFinite(fetchConcurrency) || fetchConcurrency < 1) {
    fail(`${EMBEDDINGS_CONFIG_FILE} fetch_concurrency must be a positive number`);
  }

  return {
    modelKey,
    preprocessing,
    objectsCacheDir: resolveFromRepo(embeddingConfig.objects_cache_dir ?? DEFAULT_CACHE_DIR),
    metadataCsv: resolveFromRepo(join("_data", `${metadataKey}.csv`)),
    filenameField: embeddingConfig.filename_field ?? "filename",
    outputDir: resolveFromRepo(embeddingConfig.output_dir ?? "assets/embeddings/data"),
    topK,
    textSearch: embeddingConfig.text_search !== false,
    fetchConcurrency: Math.floor(fetchConcurrency),
  };
}

/**
 * Deterministic, collision-free cache file path keyed by the full remote URL.
 * Preserves a readable filename stem and extension while ensuring URL changes
 * never reuse stale cached bytes.
 */
export function cachePathForUrl(cacheDir, urlString, fallbackExt = "") {
  const parsed = new URL(urlString);
  const rawBase = basename(parsed.pathname) || "image";
  const urlExt = extensionOf(rawBase);
  const ext = SUPPORTED_EXTENSIONS.has(urlExt) ? urlExt : fallbackExt;
  const stemRaw = urlExt ? rawBase.slice(0, -urlExt.length) : rawBase;
  const safeStem = stemRaw.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 48) || "image";
  const hash = createHash("sha256").update(urlString).digest("hex").slice(0, 12);
  return join(cacheDir, `${safeStem}-${hash}${ext}`);
}

/**
 * Parse collection metadata CSV and select embeddable image rows.
 *
 * Contract:
 *  - Only rows with display_template == "image" are selected; all other
 *    templates (e.g. "multiple", "compound_object", "pdf", blank) are skipped
 *    cleanly as non-image rows.
 *  - Only rows with a non-empty object_location are processed; an "image" row
 *    without object_location is logged in skippedRows rather than aborting.
 *  - objectid is unique across all rows and is the canonical record key.
 *  - Local object_location values are project-root paths (typically
 *    /objects/...), and external http(s):// URLs are supported.
 */
export function loadMetadata(csvPath, filenameField, cacheDir) {
  if (!existsSync(csvPath)) {
    fail(`missing metadata CSV: ${csvPath}`);
  }

  const rows = parseCsv(readFileSync(csvPath, "utf8"), {
    bom: true,
    columns: true,
    skip_empty_lines: true,
    trim: true,
  });

  if (!rows.length) {
    fail(`metadata CSV has no rows: ${csvPath}`);
  }

  const requiredColumns = ["objectid", "display_template", "object_location"];
  const header = rows[0];
  const missingColumns = requiredColumns.filter((key) => !Object.prototype.hasOwnProperty.call(header, key));
  if (missingColumns.length) {
    fail(`metadata CSV is missing required column(s): ${missingColumns.join(", ")}`);
  }

  // Validate unique objectids and collect top-level parent records as a
  // defensive metadata fallback (e.g. if a child row ever omits title).
  const seenObjectIds = new Set();
  const parentById = new Map();
  for (let index = 0; index < rows.length; index += 1) {
    const row = rows[index];
    const rowNumber = index + 2;
    const objectid = normalizeText(row.objectid);
    if (!objectid) {
      fail(`metadata row ${rowNumber} is missing required value "objectid"`);
    }
    if (seenObjectIds.has(objectid)) {
      fail(`metadata row ${rowNumber} has duplicate objectid "${objectid}"; objectid values must be unique`);
    }
    seenObjectIds.add(objectid);
    if (!normalizeText(row.parentid)) {
      parentById.set(objectid, row);
    }
  }

  const imageRows = [];
  const skippedRows = [];
  let nonImageRows = 0;

  for (let index = 0; index < rows.length; index += 1) {
    const row = rows[index];
    const objectid = normalizeText(row.objectid);
    const parentid = normalizeText(row.parentid);
    const parentRow = parentid ? parentById.get(parentid) ?? null : null;

    const displayTemplate = normalizeLower(row.display_template);
    if (displayTemplate !== "image") {
      nonImageRows += 1;
      continue;
    }

    const objectLocation = normalizeText(row.object_location);
    if (!objectLocation) {
      skippedRows.push({ filename: objectid, reason: `missing object_location for image row "${objectid}"` });
      continue;
    }

    const filetypeExt = normalizeLower(row.filetype);
    const configuredFilename = normalizeText(row[filenameField]);

    if (isRemoteUrl(objectLocation)) {
      let parsedUrl;
      try {
        parsedUrl = new URL(objectLocation);
      } catch {
        skippedRows.push({ filename: objectid, reason: `invalid remote object_location URL (${objectLocation})` });
        continue;
      }

      const urlBase = basename(parsedUrl.pathname);
      const urlExt = extensionOf(urlBase);
      const ext = SUPPORTED_EXTENSIONS.has(urlExt)
        ? urlExt
        : SUPPORTED_EXTENSIONS.has(extensionOf(configuredFilename))
          ? extensionOf(configuredFilename)
          : SUPPORTED_EXTENSIONS.has(filetypeExt)
            ? filetypeExt
            : "";

      if (!ext) {
        skippedRows.push({ filename: objectid, reason: `unsupported image extension for "${objectLocation}"` });
        continue;
      }

      const filename = configuredFilename || urlBase || `${objectid}${ext}`;
      imageRows.push({
        row,
        parentRow,
        objectid,
        parentid,
        recordId: parentid || objectid,
        filename,
        objectLocation,
        isRemote: true,
        extension: ext,
        objectPath: cachePathForUrl(cacheDir, objectLocation, ext),
      });
      continue;
    }

    if (hasUrlScheme(objectLocation)) {
      skippedRows.push({ filename: objectid, reason: `unsupported URL scheme in object_location (${objectLocation})` });
      continue;
    }

    if (!objectLocation.startsWith("/")) {
      skippedRows.push({
        filename: objectid,
        reason: `local object_location must be a project-root path starting with "/": ${objectLocation}`,
      });
      continue;
    }

    const objectRelative = objectLocation.replace(/^\/+/, "");
    const objectPath = resolveFromRepo(objectRelative);
    if (!existsSync(objectPath)) {
      skippedRows.push({ filename: objectid, reason: `missing object file: ${objectRelative} (checked ${objectPath})` });
      continue;
    }

    const ext = SUPPORTED_EXTENSIONS.has(extensionOf(objectRelative))
      ? extensionOf(objectRelative)
      : extensionOf(configuredFilename);
    if (!SUPPORTED_EXTENSIONS.has(ext)) {
      skippedRows.push({ filename: objectid, reason: `unsupported image extension for "${objectRelative}"` });
      continue;
    }

    const filename = configuredFilename || basename(objectRelative) || `${objectid}${ext}`;
    imageRows.push({
      row,
      parentRow,
      objectid,
      parentid,
      recordId: parentid || objectid,
      filename,
      objectLocation,
      isRemote: false,
      extension: ext,
      objectPath,
    });
  }

  return { rows, imageRows, skippedRows, nonImageRows, parentById };
}

function isNonEmptyFile(filePath) {
  try {
    return statSync(filePath).size > 0;
  } catch {
    return false;
  }
}

function isRetryableStatus(status) {
  return status === 408 || status === 429 || (status >= 500 && status <= 599);
}

function sleep(ms) {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
}

async function downloadToFile(urlString, destPath, { timeoutMs, maxRetries }) {
  let lastError = null;

  for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
    if (attempt > 0) {
      await sleep(400 * 2 ** (attempt - 1));
    }

    try {
      const response = await fetch(urlString, {
        signal: AbortSignal.timeout(timeoutMs),
        redirect: "follow",
        headers: {
          "User-Agent": "pmcarchive-embeddings-pipeline/2.0",
        },
      });

      if (!response.ok) {
        const message = `HTTP ${response.status} ${response.statusText}`.trim();
        if (isRetryableStatus(response.status) && attempt < maxRetries) {
          lastError = new Error(message);
          continue;
        }
        throw new Error(message);
      }

      const contentType = (response.headers.get("content-type") || "").toLowerCase();
      if (contentType.includes("text/html") || contentType.includes("application/xhtml")) {
        throw new Error(`unexpected content-type "${contentType.split(";")[0]}" (expected an image)`);
      }

      const bytes = Buffer.from(await response.arrayBuffer());
      if (bytes.length === 0) {
        throw new Error("empty response body");
      }

      const tmpPath = `${destPath}.${process.pid}.${Date.now()}.tmp`;
      try {
        writeFileSync(tmpPath, bytes);
        renameSync(tmpPath, destPath);
      } catch (writeError) {
        try {
          if (existsSync(tmpPath)) unlinkSync(tmpPath);
        } catch {
          // Ignore cleanup failure
        }
        throw writeError;
      }

      return bytes.length;
    } catch (error) {
      lastError = error;
      const retryable =
        error?.name === "TimeoutError" ||
        error?.name === "AbortError" ||
        error?.cause?.code !== undefined ||
        /^fetch failed/i.test(error?.message || "");
      if (!retryable || attempt >= maxRetries) {
        break;
      }
    }
  }

  throw lastError ?? new Error("download failed");
}

/**
 * Ensure all selected image rows have readable local files on disk.
 * Local rows pass through; remote http(s):// rows are fetched into cacheDir
 * (skipping existing non-empty cache entries unless `force: true`).
 *
 * Returns { resolvedRows, failed, stats } without aborting on individual
 * download failures so the caller can log them in build-info.json / skipped.
 */
export async function resolveObjectFiles(imageRows, options = {}) {
  const {
    cacheDir,
    force = false,
    concurrency = DEFAULT_FETCH_CONCURRENCY,
    timeoutMs = DEFAULT_FETCH_TIMEOUT_MS,
    maxRetries = DEFAULT_FETCH_RETRIES,
    onProgress = null,
  } = options;

  const remoteRows = imageRows.filter((entry) => entry.isRemote);
  if (remoteRows.length > 0) {
    mkdirSync(cacheDir, { recursive: true });
  }

  // Deduplicate downloads by URL while keeping per-row results intact.
  const urlToTarget = new Map();
  for (const entry of remoteRows) {
    if (!urlToTarget.has(entry.objectLocation)) {
      urlToTarget.set(entry.objectLocation, entry.objectPath);
    }
  }

  const urlsToFetch = [];
  let cached = 0;
  for (const [urlString, destPath] of urlToTarget.entries()) {
    if (!force && isNonEmptyFile(destPath)) {
      cached += 1;
    } else {
      urlsToFetch.push([urlString, destPath]);
    }
  }

  const urlErrors = new Map();
  let downloaded = 0;
  let completed = 0;
  const totalRemoteUrls = urlToTarget.size;

  if (urlsToFetch.length > 0) {
    let cursor = 0;
    const workerCount = Math.min(concurrency, urlsToFetch.length);

    async function worker() {
      while (cursor < urlsToFetch.length) {
        const current = cursor;
        cursor += 1;
        const [urlString, destPath] = urlsToFetch[current];
        try {
          await downloadToFile(urlString, destPath, { timeoutMs, maxRetries });
          downloaded += 1;
        } catch (error) {
          urlErrors.set(urlString, error.message || String(error));
        }
        completed += 1;
        if (onProgress) {
          onProgress({
            completed: cached + completed,
            total: totalRemoteUrls,
            downloaded,
            cached,
            failed: urlErrors.size,
          });
        }
      }
    }

    await Promise.all(Array.from({ length: workerCount }, () => worker()));
  }

  const resolvedRows = [];
  const failed = [];
  let local = 0;

  for (const entry of imageRows) {
    if (!entry.isRemote) {
      local += 1;
      resolvedRows.push(entry);
      continue;
    }

    const fetchError = urlErrors.get(entry.objectLocation);
    if (fetchError) {
      failed.push({
        filename: entry.filename,
        objectid: entry.objectid,
        url: entry.objectLocation,
        reason: `remote fetch failed (${entry.objectLocation}): ${fetchError}`,
      });
      continue;
    }

    if (!isNonEmptyFile(entry.objectPath)) {
      failed.push({
        filename: entry.filename,
        objectid: entry.objectid,
        url: entry.objectLocation,
        reason: `cached file missing after fetch (${entry.objectLocation})`,
      });
      continue;
    }

    resolvedRows.push(entry);
  }

  return {
    resolvedRows,
    failed,
    stats: {
      local,
      cached,
      downloaded,
      failed: failed.length,
    },
  };
}

let cachedSharp = null;

/**
 * Read an image file into a Transformers.js RawImage with EXIF orientation
 * applied. Falls back to decoding RGBA via sharp (resolved from
 * @huggingface/transformers) when RawImage.read() fails on 2-channel
 * grayscale+alpha (LA) PNGs, matching browser Canvas RGBA decoding.
 */
export async function readImageSafe(transformers, filePath) {
  try {
    return await transformers.RawImage.read(filePath);
  } catch (error) {
    if (!cachedSharp) {
      const tfRequire = createRequire(import.meta.resolve("@huggingface/transformers"));
      cachedSharp = tfRequire("sharp");
    }
    const { data, info } = await cachedSharp(filePath)
      .rotate()
      .toColorspace("srgb")
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
    return new transformers.RawImage(new Uint8ClampedArray(data), info.width, info.height, info.channels);
  }
}
