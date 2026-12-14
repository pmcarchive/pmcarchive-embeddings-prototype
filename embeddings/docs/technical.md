# Technical docs

gathering some notes, but this is not up to date.

### configuration contract

- `embeddings/config-embeddings.yml` controls model, preprocessing, output directory, and top-k.
- `_config.yml` controls which metadata CSV is active via `metadata: <name>`.
- build reads metadata from `_data/<metadata>.csv` (derived from `_config.yml`).

### required metadata columns

The active metadata CSV must include these columns:

- `objectid`
- `display_template`
- `object_location`

Only rows where `display_template == image` are embedded. `object_location` must be a full `http(s)://` URL or a project-root path such as `/objects/example.jpg`; the leading slash is removed when resolving local files from the repository root.

### page/app wiring

- page route: `pages/embeddings.html`
- browser app: `assets/embeddings/app.js`
- shared embedding module: `assets/embeddings/embedding-core.mjs`
- generated artifacts: `assets/embeddings/data/{manifest.json, embeddings.bin, index.json, build-info.json}`

The page sets runtime path config with `data-data-base` and `data-site-root` attributes on `#reverse-lookup-app` so links and artifact fetches are baseurl-safe.

### runtime backend fallback

At startup, the browser app attempts to initialize each model tower with a WebGPU-capable backend when available, then runs a quick self-check before enabling search: it re-embeds a deterministic probe — a synthetic test image for the vision tower (generated from integer math, so Node and every browser produce identical pixels), a fixed probe string for the text tower — and requires near-perfect similarity (≥ 0.95) against the vector the build computed from the same input, which is stored in the manifest.

If the self-check fails — or WebGPU session creation throws outright — the app disposes the failed model, falls back to WASM, and re-verifies before enabling search.

This guard exists because some browser/driver combinations can initialize an execution provider but still silently produce unreliable inference. Because the probe inputs are regenerated locally and bit-identical to what the build embedded, the check involves no network fetch, no image decoding, and no dependence on collection content — the only variable it measures is the inference backend itself. The startup status message includes the active backend, e.g. `backend: wasm`.

Result cards use `title` from metadata via `index.json` plus the generated `item_url`; adapt `indexRecord()` in `embeddings/scripts/build_embeddings.mjs` if you want to expose additional fields.

### text-to-image search

When the model has a text tower (currently `clip`) and `text_search: true` in `embeddings/config-embeddings.yml` (the default), the page also offers free-text search: type a short description ("mine tunnel interior") and CLIP's text tower projects it into the same embedding space as the collection images, so it scores against the existing `embeddings.bin` with the same ranking path — no extra build artifacts.

- **Choose-what-you-load intro**: the intro card offers "Start image search" (~85 MB vision model) and "Start text search" (~65 MB language model) so a visitor only downloads the tower they use. After starting, a mode toggle switches between them; enabling the other mode later asks consent before its download.
- **Text backend self-check**: the build embeds a fixed probe string and stores its vector in the manifest (`text_search.reference`); at startup the browser re-embeds the same string and requires near-perfect similarity, falling back from WebGPU to WASM exactly like the image backend. This matters because a text-only visitor never loads the vision tower the image self-check uses.
- **Score display**: text-image cosine scores sit far below the image-image range, so text results show a per-query "relative match" percentage (floor = 5th percentile of that query's scores, ceiling = its best score) rather than reusing the image calibration.
- **Quality check**: `node embeddings/scripts/text_search_smoke.mjs "your query"` ranks text queries against the built data from Node — run it to gauge text-retrieval quality on your collection before enabling the feature. Text search works best with `standard` preprocessing; `binary`/`lineart` shift image embeddings away from CLIP's natural space and degrade text matching.


## Troubleshooting

- Missing metadata key in `_config.yml`:
    - error: `_config.yml is missing required "metadata" key`
    - fix: set `metadata: <your-csv-name-without-extension>`
- Missing required metadata columns:
    - error lists missing columns from `objectid`, `display_template`, `object_location`
    - fix: add columns to the active `_data/<metadata>.csv`
- Missing object files:
    - warning in build output: `missing object file: ...`
    - fix: correct `object_location` paths or add the files under `objects/`
- Search page loads but results do not link correctly:
    - verify `item_url` exists in `assets/embeddings/data/index.json`
    - verify page wrapper has `data-site-root="{{ '/' | relative_url }}"`
- Data/model mismatch after code changes:
    - rebuild artifacts with `rake build_embeddings` so `manifest.json`, `embeddings.bin`, and `index.json` are in sync
