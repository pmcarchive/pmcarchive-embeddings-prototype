#!/usr/bin/env node
/**
 * Build browser-ready image embedding artifacts for the reverse lookup app.
 *
 * Reads embeddings/config-embeddings.yml for embedding settings plus
 * _config.yml metadata pointer, embeds every collection image with the
 * configured model + preprocessing profile (via the same shared module the
 * browser uses), and writes to the configured output dir:
 *   - manifest.json    build configuration export read by the search page
 *   - embeddings.bin   count × dim int8 L2-normalized vectors, row-major
 *   - index.json       trimmed metadata records for result cards
 *   - build-info.json  counts, skips, unmatched metadata rows
 *   - preprocess.log   plain-text build summary
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

import * as transformers from "@huggingface/transformers";
import Ajv2020 from "ajv/dist/2020.js";

import {
  QUANT_SCALE,
  getModelSpec,
  loadEmbedder,
  embedImage,
  loadTextEmbedder,
  embedText,
  syntheticProbeImage,
  quantize,
} from "../../assets/embeddings/embedding-core.mjs";
import {
  SCHEMAS_DIR,
  fail,
  normalizeText,
  loadConfig,
  loadMetadata,
  resolveObjectFiles,
  readImageSafe,
} from "./lib/object_loader.mjs";

const CARD_FIELDS = ["title"];
const CALIBRATION_FLOOR_PERCENTILE = 0.05;
// Fixed probe string whose build-time embedding lets the browser verify its
// text backend: re-embedding it in the browser must land near the stored
// vector. The string itself is arbitrary — only build/browser agreement matters.
const TEXT_REFERENCE_QUERY = "a photograph";

// Site-relative CSV paths like "/objects/x.png" break when the page is
// hosted from a subpath (e.g. GitHub Pages project sites), so make them
// relative to the page. Full URLs pass through untouched.
function relativizePath(value) {
  const path = (value ?? "").trim();
  if (!path || /^[a-z]+:\/\//i.test(path)) {
    return path;
  }
  return path.replace(/^\/+/, "");
}

function encodePathPart(value) {
  return encodeURIComponent(normalizeText(value));
}

function collectionItemUrl(metadataRow) {
  const objectid = normalizeText(metadataRow.objectid);
  const parentid = normalizeText(metadataRow.parentid);
  const baseId = parentid || objectid;
  const itemPath = `/items/${encodePathPart(baseId)}.html`;
  if (parentid && parentid !== objectid) {
    return `${itemPath}#${encodePathPart(objectid)}`;
  }
  return itemPath;
}

function indexRecord(imageRow) {
  const { objectid, parentid, filename, row: metadataRow, parentRow } = imageRow;
  const record = {
    objectid,
    filename,
    image_path: relativizePath(metadataRow.object_location) || `objects/${filename}`,
    item_url: collectionItemUrl(metadataRow),
  };
  if (parentid) {
    record.parentid = parentid;
  }
  const thumb = relativizePath(metadataRow.image_thumb) || relativizePath(metadataRow.image_small);
  if (thumb) {
    record.thumb_path = thumb;
  }
  for (const field of CARD_FIELDS) {
    const value = normalizeText(metadataRow[field]) || normalizeText(parentRow?.[field]);
    if (value) {
      record[field] = value;
    }
  }
  return record;
}

/**
 * Floor for score display calibration: a low percentile of the collection's
 * pairwise cosine similarities, i.e. what "unrelated" looks like in this
 * embedding space. Computed on the quantized vectors the browser will score.
 */
function scoreCalibration(quantizedRows, dim) {
  const count = quantizedRows.length;
  if (count < 2) {
    return { floor: 0, ceiling: 1 };
  }
  const sims = [];
  const rescale = 1 / (QUANT_SCALE * QUANT_SCALE);
  for (let a = 0; a < count; a += 1) {
    for (let b = a + 1; b < count; b += 1) {
      let dot = 0;
      const rowA = quantizedRows[a];
      const rowB = quantizedRows[b];
      for (let i = 0; i < dim; i += 1) {
        dot += rowA[i] * rowB[i];
      }
      sims.push(dot * rescale);
    }
  }
  sims.sort((a, b) => a - b);
  const floor = sims[Math.floor(sims.length * CALIBRATION_FLOOR_PERCENTILE)];
  return { floor: Number(floor.toFixed(6)), ceiling: 1 };
}

/**
 * Manifest block for the browser's image-backend self-check: the quantized
 * embedding of the deterministic synthetic probe image, computed with the
 * same preprocessing profile as the collection. The browser regenerates the
 * identical pixels and requires near-perfect similarity — fetch-free and
 * independent of collection content.
 */
async function selfCheckBlock(embedder, config) {
  const probe = syntheticProbeImage(transformers.RawImage);
  const vector = await embedImage(embedder, probe, config.preprocessing);
  return { image_vector: Array.from(quantize(vector)) };
}

/**
 * Manifest block describing text-to-image search. When the model has a text
 * tower (and config allows it), embed the fixed probe string and store its
 * quantized vector so the browser can self-check its text backend the same
 * way the image backend is checked against the synthetic probe image.
 */
async function textSearchBlock(config, spec) {
  if (!spec.supports_text || !config.textSearch) {
    return { available: false };
  }
  console.log("Loading text tower for the text-search reference vector (downloaded once, then cached) ...");
  const textEmbedder = await loadTextEmbedder(transformers, spec.key);
  const vector = await embedText(textEmbedder, TEXT_REFERENCE_QUERY);
  return {
    available: true,
    approx_download_mb: spec.text_approx_download_mb,
    reference: { text: TEXT_REFERENCE_QUERY, vector: Array.from(quantize(vector)) },
  };
}

function validateArtifact(payload, schemaFile, label) {
  const schema = JSON.parse(readFileSync(join(SCHEMAS_DIR, schemaFile), "utf8"));
  const ajv = new Ajv2020({ allErrors: false, formats: { "date-time": true } });
  const validate = ajv.compile(schema);
  if (!validate(payload)) {
    const first = validate.errors?.[0];
    fail(`schema validation failed for ${label} at ${first?.instancePath || "<root>"}: ${first?.message}`);
  }
}

function writeJson(path, payload) {
  writeFileSync(path, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
}

async function main() {
  const config = loadConfig();
  const spec = getModelSpec(config.modelKey);

  mkdirSync(config.outputDir, { recursive: true });

  const { rows: metadataRows, imageRows, skippedRows, nonImageRows } = loadMetadata(
    config.metadataCsv,
    config.filenameField,
    config.objectsCacheDir,
  );

  if (!imageRows.length) {
    fail("no image rows were selected from metadata; check display_template and object_location values");
  }

  const remoteCount = imageRows.filter((entry) => entry.isRemote).length;
  console.log(`Model: ${spec.label} (${spec.hf_id}), preprocessing: ${config.preprocessing}`);
  console.log(
    `Metadata rows: ${metadataRows.length}; image rows selected: ${imageRows.length} ` +
      `(${remoteCount} remote, ${imageRows.length - remoteCount} local); non-image rows skipped by filter: ${nonImageRows}`,
  );

  let lastFetchLogged = 0;
  if (remoteCount > 0) {
    console.log(`Ensuring ${remoteCount} remote image(s) are cached in ${config.objectsCacheDir} ...`);
  }
  const { resolvedRows, failed: fetchFailed, stats: fetchStats } = await resolveObjectFiles(imageRows, {
    cacheDir: config.objectsCacheDir,
    concurrency: config.fetchConcurrency,
    onProgress({ completed, total }) {
      if (completed === total || completed - lastFetchLogged >= 25) {
        lastFetchLogged = completed;
        console.log(`  fetched ${completed}/${total}`);
      }
    },
  });
  if (remoteCount > 0) {
    console.log(
      `Remote objects ready: cached=${fetchStats.cached}, downloaded=${fetchStats.downloaded}, failed=${fetchStats.failed}`,
    );
  }

  if (!resolvedRows.length) {
    fail("no image files could be loaded for embedding; check object_location paths/URLs and network connectivity");
  }

  console.log("Loading model (first run downloads weights; they are cached for later runs) ...");
  const embedder = await loadEmbedder(transformers, config.modelKey);

  const generatedAt = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
  const skipped = [];
  const objectids = [];
  const filenames = [];
  const quantizedRows = [];
  const indexItems = [];

  for (const entry of skippedRows) {
    skipped.push(entry);
    console.warn(`Warning: skipped ${entry.filename} - ${entry.reason}`);
  }
  for (const entry of fetchFailed) {
    skipped.push({ filename: entry.objectid || entry.filename, reason: entry.reason });
    console.warn(`Warning: skipped ${entry.objectid || entry.filename} - ${entry.reason}`);
  }

  let done = 0;
  for (const imageRow of resolvedRows) {
    done += 1;
    const { objectid, filename, objectPath } = imageRow;
    try {
      const image = await readImageSafe(transformers, objectPath);
      const vector = await embedImage(embedder, image, config.preprocessing);
      objectids.push(objectid);
      filenames.push(filename);
      quantizedRows.push(quantize(vector));
      indexItems.push(indexRecord(imageRow));
    } catch (error) {
      skipped.push({ filename: objectid, reason: `embedding failed: ${error.message}` });
      console.warn(`Warning: skipped ${objectid} - embedding failed: ${error.message}`);
      continue;
    }
    if (done % 25 === 0 || done === resolvedRows.length) {
      console.log(`  embedded ${done}/${resolvedRows.length}`);
    }
  }

  const count = objectids.length;
  if (count === 0) {
    fail("no image embeddings could be produced; check the skipped-image warnings and input files");
  }
  const distinctRecords = new Set(indexItems.map((item) => item.parentid || item.objectid)).size;
  const blob = new Int8Array(count * spec.dim);
  quantizedRows.forEach((row, i) => blob.set(row, i * spec.dim));

  const unmatchedMetadata = [];

  const manifest = {
    version: 2,
    generated_at: generatedAt,
    library: { name: "@huggingface/transformers", version: transformers.env.version },
    model: {
      key: spec.key,
      hf_id: spec.hf_id,
      dim: spec.dim,
      dtype: spec.dtype,
      embedding_source: spec.embedding_source,
    },
    preprocessing: config.preprocessing,
    embeddings: {
      file: "embeddings.bin",
      count,
      dtype: "int8",
      scale: QUANT_SCALE,
      normalized: "l2",
    },
    objectids,
    filenames,
    score_calibration: scoreCalibration(quantizedRows, spec.dim),
    top_k: config.topK,
    self_check: await selfCheckBlock(embedder, config),
    text_search: await textSearchBlock(config, spec),
  };

  const index = { version: 2, generated_at: generatedAt, items: indexItems };

  const buildInfo = {
    version: 2,
    generated_at: generatedAt,
    config: { model: spec.key, preprocessing: config.preprocessing },
    source: {
      objects_cache_dir: config.objectsCacheDir,
      metadata_csv: config.metadataCsv,
    },
    counts: {
      images_found: imageRows.length,
      metadata_rows: metadataRows.length,
      embeddings_built: count,
      skipped_images: skipped.length,
      unmatched_metadata_rows: unmatchedMetadata.length,
    },
    unmatched_metadata_filenames: unmatchedMetadata,
    skipped,
  };

  validateArtifact(manifest, "manifest.schema.json", "manifest.json");
  validateArtifact(index, "index.schema.json", "index.json");
  validateArtifact(buildInfo, "build-info.schema.json", "build-info.json");

  const paths = {
    manifest: join(config.outputDir, "manifest.json"),
    embeddings: join(config.outputDir, "embeddings.bin"),
    index: join(config.outputDir, "index.json"),
    buildInfo: join(config.outputDir, "build-info.json"),
    log: join(config.outputDir, "preprocess.log"),
  };

  writeJson(paths.manifest, manifest);
  writeFileSync(paths.embeddings, Buffer.from(blob.buffer, blob.byteOffset, blob.byteLength));
  writeJson(paths.index, index);
  writeJson(paths.buildInfo, buildInfo);

  const logLines = [
    `generated_at=${generatedAt}`,
    `model=${spec.key} (${spec.hf_id})`,
    `preprocessing=${config.preprocessing}`,
    `images_found=${imageRows.length}`,
    `remote_images_cached=${fetchStats.cached}`,
    `remote_images_downloaded=${fetchStats.downloaded}`,
    `remote_images_failed=${fetchStats.failed}`,
    `metadata_rows=${metadataRows.length}`,
    `non_image_rows_filtered=${nonImageRows}`,
    `embeddings_built=${count}`,
    `distinct_records=${distinctRecords}`,
    `skipped_images=${skipped.length}`,
    `unmatched_metadata_rows=${unmatchedMetadata.length}`,
    "",
  ];
  if (skipped.length) {
    logLines.push("skipped_images_detail:");
    logLines.push(...skipped.map((entry) => `- ${entry.filename}: ${entry.reason}`));
    logLines.push("");
  }
  if (unmatchedMetadata.length) {
    logLines.push("unmatched_metadata_filenames:");
    logLines.push(...unmatchedMetadata.map((name) => `- ${name}`));
  }
  writeFileSync(paths.log, `${logLines.join("\n")}\n`, "utf8");

  for (const path of Object.values(paths)) {
    console.log(`Wrote ${path}`);
  }
  console.log(
    `Summary: images_found=${imageRows.length}, embeddings_built=${count}, distinct_records=${distinctRecords}, skipped_images=${skipped.length}`,
  );
}

main().catch((error) => {
  console.error(`Build failed: ${error.message}`);
  process.exit(1);
});
