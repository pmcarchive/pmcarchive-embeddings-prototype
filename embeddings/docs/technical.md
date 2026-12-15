# Technical reference

This document describes how the `image-embeddings-search` add-on is configured, built, and run in a CollectionBuilder site. For setup commands, see [get-started.md](get-started.md); for model trade-offs and tuning guidance, see [models-and-tuning.md](models-and-tuning.md).

## Architecture

The add-on is designed for static sites. A creator runs a Node.js preprocessing task before publishing; the task embeds collection images and writes a compact index. In the visitor's browser, a shared embedding module embeds the query and compares it with the precomputed vectors. There is no search API or server-side image-processing service.

```text
_config.yml + _data/<metadata>.csv + config-embeddings.yml
                         │
                         ▼
             rake build_embeddings
                         │
                         ├── fetch/cache remote images
                         ├── embed collection images
                         └── write assets/embeddings/data/
                                      │
                                      ▼
                   pages/embeddings.html + app.js
                         ├── load manifest/index/vectors
                         ├── optionally load a model tower
                         └── embed query → score → group/rank results
```

The build and browser both use `assets/embeddings/embedding-core.mjs` for image preprocessing, embedding extraction, quantization, and similarity scoring. The model library version used by the build is recorded in the manifest; the browser reports a console warning if its pinned Transformers.js version does not match.

## Configuration and collection metadata

`embeddings/config-embeddings.yml` contains add-on settings. `_config.yml` selects the active metadata file using `metadata: <name>`; the build reads `_data/<name>.csv`.

| Setting | Purpose |
|---|---|
| `model` | Registry key for the image model. |
| `preprocessing` | Profile applied to collection images and image queries. |
| `text_search` | Enables the description-search option when the selected model has a supported text tower. |
| `top_k` | Number of distinct records shown initially; visitors can request more. |
| `objects_cache_dir` | Local cache for remote source images. |
| `filename_field` | Metadata filename column used as a fallback display filename. |
| `output_dir` | Directory for generated browser artifacts. |
| `fetch_concurrency` | Maximum number of concurrent remote image downloads. |

The loader uses defaults for omitted settings. The model registry and preprocessing profile list in `embedding-core.mjs` are authoritative; do not assume a model supports text search just because its underlying architecture may have a text encoder.

The metadata CSV must include `objectid`, `display_template`, and `object_location`. `objectid` must be non-empty and unique across all rows. Only rows whose `display_template` is `image` are selected; other templates are counted as non-image rows. An image row without `object_location`, an unsupported file, or a missing local file is skipped with a warning and recorded in build diagnostics.

`object_location` must be either:

- A project-root path beginning with `/`, for example `/objects/example.jpg`. The leading slash represents the site's root and is removed when resolving the file on the build machine.
- A full `http://` or `https://` URL. Remote images are downloaded to the configured cache. The cache filename is derived from the URL so distinct URLs do not overwrite one another; force-fetching refreshes cached bytes.

For compound CollectionBuilder records, keep each embeddable image view on an `image` row with its own unique `objectid` and the shared record's `parentid`. A parent row can supply fallback card metadata, but its own image is not embedded unless it is an `image` row with an `object_location`.

## Model and preprocessing options

The current registry supports these keys:

| Key | Image tower | Text search |
|---|---|---|
| `siglip` | SigLIP Base Patch 16 | Yes |
| `clip-b16` | CLIP ViT-B/16 | Yes |
| `clip` | CLIP ViT-B/32 | Yes |
| `dinov2` | DINOv2-small | No |
| `mobilenet` | MobileCLIP-S0 image tower | No |

Description search is available only when both `text_search` is enabled and the selected registry entry supports text. The current supported text towers are `siglip`, `clip-b16`, and `clip`.

The supported preprocessing profiles are:

- `standard`: downscale large inputs, composite transparency onto white, and pad to a square.
- `lineart`: standard handling plus grayscale conversion and a 2nd–98th percentile contrast stretch.
- `adaptive`: grayscale conversion, local background/illumination flattening, contrast stretch, and square padding.
- `binary`: lineart steps followed by Otsu thresholding to black and white.

All profiles cap the longest image edge at 512 pixels before pixel-processing loops. Build-time and browser image paths use the same implementation, keeping vectors in the same model space. Profile choice still changes what visual information the model receives; compare profiles on representative queries before changing a deployed collection.

## Build outputs and data layout

Run `rake build_embeddings` from the CollectionBuilder project root. It reads configuration and metadata, resolves local and remote images, runs the configured model, validates the outputs against JSON Schemas, then writes to `output_dir` (by default `assets/embeddings/data/`):

- `manifest.json`: schema version, model and preprocessing settings, vector dimensions and quantization, row identifiers, display calibration, backend self-check vectors, and text-search availability/reference data.
- `embeddings.bin`: row-major signed int8 vectors. Row `i` corresponds to `objectids[i]` and `filenames[i]` in the manifest. Each vector is L2-normalized before quantization; the manifest records the quantization scale.
- `index.json`: one compact card/link record per embedded image view. The builder emits records in the same order as the manifest rows, but consumers should join by `objectid` (or the fallback filename key), not rely on array offsets.
- `build-info.json`: build source paths, counts, and skipped items.
- `preprocess.log`: readable build summary, including remote-fetch and score-calibration pair counts.

The index currently includes the image identifier, filename, image path, generated item URL, and optional `parentid`, thumbnail path, and title. Result cards use the best available title/filename/identifier and the thumbnail or image path. To expose additional card metadata, update `CARD_FIELDS`/`indexRecord()` in `scripts/build_embeddings.mjs` and the index schema together.

Local item links use `/items/<objectid>.html`. If a row has a distinct `parentid`, the link points to `/items/<parentid>.html#<objectid>`. The browser groups image views by `parentid || objectid` and ranks each record by its highest-scoring view, so compound records appear once.

The manifest's image score calibration is a display mapping, not a probability that a result is correct. The build computes the 5th-percentile pair similarity exactly up to 100,000 image pairs and uses a deterministic stratified sample above that size. `score_calibration.pairs_used` and `pairs_total` show whether the floor is approximate. Calibration is build-time only; it does not change browser retrieval.

## Browser page wiring and request flow

`pages/embeddings.html` loads `assets/embeddings/app.js` and provides a wrapper element with:

- `data-data-base`: URL for the generated data directory.
- `data-site-root`: site root used to resolve project-relative asset and item links, including when deployed with a Jekyll `baseurl`.

Use Liquid's `relative_url` filter when setting these values. The JavaScript reads data paths from the manifest, so changing the model or profile does not require editing the page.

The page fetches the manifest to configure itself. After a visitor selects a search mode, it loads the index and vector file, then loads that mode's model tower. Image and text towers are independent and lazy-loaded; enabling the second mode later asks before downloading it. The model library and model weights are fetched by the browser and normally cached by the browser for later visits.

For image search, the visitor may upload, paste, drop, or select an example image. The crop editor handles EXIF orientation where supported, lets the visitor rotate/crop, and caps the exported query image at 1,024 pixels on its longest edge. The shared preprocessing step then caps it at 512 pixels before embedding. The query image is processed in the browser; it is not uploaded to a search server.

For description search, the supported text tower embeds the entered text into the same vector space as the collection's image vectors. The query is scored against the existing image index; no separate text index is built. Text search is unavailable when the model has no registered text tower or `text_search` is disabled.

## Scoring and result display

The query vector is quantized using the manifest's scale. `scoreAll()` computes its dot product against each quantized collection vector, which approximates cosine similarity because both original vectors are L2-normalized. `topKGrouped()` sorts image-view scores and keeps the best-scoring view for each record.

Image-query badges use the build-time collection floor and a ceiling of 1 to map similarity to a 0–100 display value. Text-query scores have a different distribution, so the browser calculates a per-query floor (the 5th percentile of that query's scores) and ceiling (its best score), and labels those badges “relative match.” Neither percentage is a calibrated probability or proof of identity; text and image percentages are not directly comparable. “Show more” reuses the already computed scores rather than embedding or scoring the query again.

The browser scans the full vector array for each query, then ranks the scores. This is suitable for small-to-medium static indexes; vector download size and the full scan/ranking cost grow with the number of embedded images. The build-time calibration sample only bounds the separate calibration step.

## Browser backends and self-checks

Transformers.js uses WebGPU when the browser exposes a usable adapter; otherwise the app uses WASM. After loading a tower, the app embeds its deterministic reference input and compares the result with a quantized build-time vector in the manifest. The vision check uses a synthetic image; the text check uses a fixed string when text search is available. A similarity below 0.95, or a WebGPU initialization/inference failure, causes the app to dispose that tower and retry with WASM. If the WASM check also fails, search remains unavailable and the page reports the error.

These checks help detect runtime/backend disagreement before returning results. They verify the model path against the build's reference vector, not the semantic quality of collection matches.

## Operational checks

From the project root:

```sh
rake setup_embeddings
rake fetch_objects
rake build_embeddings
```

`setup_embeddings` checks for Node.js 18+ and installs the scripts' dependencies. `fetch_objects` is optional; the build fetches uncached remote images automatically. Use `rake fetch_objects[force]` to refresh the remote-image cache. After changing metadata, the model, or preprocessing, rebuild and publish the generated data together.

From `embeddings/scripts/`, `node eval_retrieval.mjs` evaluates query fixtures across its default matrix: `siglip`, `clip`, `dinov2`, and `mobilenet`, each with `standard`, `lineart`, `binary`, and `adaptive` preprocessing. These defaults are not read from the selected build configuration; pass `--models` and `--profiles` to explicitly include the model and profile you intend to deploy or to narrow/expand the matrix. The evaluation fixture files under `objects/test/` are project-specific and should be replaced or adapted for another collection. For a text-enabled model and a completed build, `node text_search_smoke.mjs "query terms"` checks sample text ranking against the generated vectors.

## Troubleshooting

- **Missing metadata pointer or columns:** Set `_config.yml`'s `metadata` value and ensure the selected CSV includes `objectid`, `display_template`, and `object_location`.
- **No images selected or local images skipped:** Check that rows use `display_template: image`, that local paths begin with `/` and point to files from the project root, and that the file extension is supported.
- **Remote image failures:** Check `preprocess.log` and `build-info.json`; verify URLs and run `rake fetch_objects[force]` after source files change.
- **Schema or row alignment errors:** Re-run `rake build_embeddings`. Keep the manifest, `embeddings.bin`, and `index.json` from the same build.
- **Model mismatch or unstable WebGPU:** Rebuild after dependency/model changes. Check the browser status and console; the app automatically retries the self-check on WASM.
- **Broken images or item links:** Inspect the generated `index.json` paths and URLs, and confirm the page's `data-data-base` and `data-site-root` values are baseurl-aware.
