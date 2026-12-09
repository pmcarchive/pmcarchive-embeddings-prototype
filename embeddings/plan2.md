# to do

The basics of embeddings search have been implemented (see embeddings/README.md).
We now need to better optimize this for users. 
The aim is to provide a useful alternative search for the Print Marks collection, including a "reverse image search" approach. 
The challenge is that users could upload a wide variety of images to reverse search

## Project metadata changes

- the metadata now contains full URLs to the image locations, rather than all examples being in local folder. Ensure the Rake processing tasks include ability to fetch the images for processing. 
- Items now also include compound objects where one record might have several related image versions. These might be vector, processed, or raw versions of the mark in different contexts. The search would still match at image level, but needs to be aware of the parent item to link to the correct record.

## Test objects

- the folder "objects/test/" contains some example images a user might upload to attempt reverse image searching. 
- The file "objects/test/test_chops.csv" contains a key that matches the test image file with the "objectid" value of the correct matching item in the project metadata "_data/cb-pmcarchive.csv". 
- Some of the test images introduce realistic challenges of the printer mark in context on the paper with other distractions or other marks. 

Let's use this test set to help evaluate approaches with different models and preprocessing possibilities.
Use the information to improve model choices, preprocessing, and refinements.
Document the limitations and opportunities of the different models and settings, and how the managers can change settings depending on the collection contents and aims.
Let's also create user focused tips and tricks to help users understand the best ways to search.

## User interface

The updated search function will live on its own page. 
Finish implementing UI for embeddings search, providing enough context and tips, while simplifying use.

For each row with "multiple
---

# Implementation Plan (Next Steps)

## Audit Summary & Why Testing Comes First

Reviewing the current prototype (`embeddings/scripts/build_embeddings.mjs`, `assets/embeddings/embedding-core.mjs`, `assets/embeddings/app.js`, `pages/embeddings.html`), the updated metadata (`_data/cb-pmcarchive.csv`), and the real user test images (`objects/test/`) surfaced several concrete blockers and design insights that shape the order of work:

1. **Current build script is incompatible with updated metadata**:
   - `_data/cb-pmcarchive.csv` now follows clean CollectionBuilder conventions: 219 rows with unique `objectid`s — **212 embeddable `image` rows** (197 standalone + 15 compound children, all with `https://` URLs in `object_location`) and **7 parent `multiple` rows** (no `object_location`; `image_small`/`image_thumb` repeat a representative child for browse cards).
   - `build_embeddings.mjs` currently rejects external `http(s)://` URLs (`external object_location not supported`), so `rake build_embeddings` fails immediately. Twenty-five of the 212 image rows (including `10091–10106` and `10217–10226`) are not in local `objects/`, and 5 of the 17 labeled queries in `objects/test/test_chops.csv` (`TestD`, `TestE`, `TestG`, `TestH`, `TestJ`) target those remote-only records.
   - `index.json` and `app.js` currently key items by `filename` and have no parent-level grouping, so multiple embedded views of a compound object (e.g., `10001-00`, `10001-01`, `10001-02`) can occupy multiple slots in the top-K results instead of deduplicating by parent record.
2. **Real test images expose major cross-domain and framing challenges**:
   - Inspecting `objects/test/` shows two very different query types: clean/tight crops (`TestF.png`, `TestG.png`, `TestH.jpeg`, `TestJ.png`, `test.jpg`, `test5–8.png`) and full-frame smartphone photos (`TestA–E.jpg`, `TestI.jpeg`, `test2.jpg`, `test4.jpg`) up to **4032×3024 / 3468×4624 (12–16 MP)**.
   - In several phone photos, the blind-embossed chop occupies **<5% of the frame** alongside print artwork, pencil signatures, mat frames, wooden tables, or multiple marks in one image (`TestA`, `TestC`, `TestD`, `TestI`), or is rotated 90° (`TestE`). Global preprocessing like Otsu binarization (`binary`) fails on uncropped contextual photos because it thresholds the table/ink instead of the subtle blind emboss.
   - Two files in `objects/test/` (`TestK.jpeg`, `test3.jpg`) are not listed in `test_chops.csv` — These are unknown items, NOT currently used at this time.
3. **Performance & preprocessing bugs in `embedding-core.mjs`**:
   - `applyProfile()` runs pixel-by-pixel JS loops at full source resolution before the model resizes to 224×224. On a 16 MP phone upload (`TestD.jpg`), `padToSquare` allocates a ~64 MB buffer and `binarizeOtsu` iterates over 21M+ pixels, risking mobile browser freezes/crashes.
   - `padToSquare()` currently runs *before* `binarizeOtsu()`, injecting up to 50%+ synthetic white pixels into Otsu's histogram on rectangular images and skewing the threshold.
   - `embeddings/config-embeddings.yml` is still set to the photo-demo default (`clip` + `standard`), `pages/embeddings.html` still has mining-demo placeholder text (`"e.g. mine tunnel interior"`), and `embeddings/scripts/eval_retrieval.mjs` still references pre-migration paths (`../docs/js/embedding-core.mjs`, `config.yml`).

**Recommendation — Evidence-Gated Plan**: Do **not** lock in the final model, preprocessing profile, or UI feature set (such as whether text-to-image search stays enabled) before benchmarking against the full collection and `objects/test/`. Execute Phases 1–3 first to unblock ingestion and gather empirical numbers, make configuration/model decisions at the Phase 3 Decision Gate, then complete Phases 4–6.

---

## Phase 1: Remote Image Fetching, Caching & Build Ingestion

- status: completed (2026-12-08)

**Goal**: Make `rake build_embeddings` work seamlessly with full URL `object_location` values while keeping the repository lightweight and rebuilds fast.

- **Row selection rule (clean CollectionBuilder contract)**:
  - Default to processing only rows where `display_template == "image"` **and** `object_location` is non-empty. Non-`image` rows (such as `multiple` / `compound_object` parents, PDFs, audio, video) are filtered out cleanly without error; any `image` row missing `object_location` is logged as a warning/skip rather than crashing the build.
- **Local image cache**:
  - Add a gitignored cache directory (e.g., `embeddings/scripts/.cache/images/`, configurable via `objects_cache_dir` in `embeddings/config-embeddings.yml`) so downloaded collection images are reused across rebuilds and evaluation runs without being committed to Git.
  - Key cached files deterministically from the `object_location` URL (or `objectid` + URL extension) rather than assuming `filename` matches the URL basename (e.g., child `10139-00` has `filename: 10139-00.png` while `object_location` points to `.../10139.png`).
- **Cross-platform fetching (Node native `fetch`, no `wget` dependency)**:
  - Add a shared fetch helper (used by both `build_embeddings.mjs` and `eval_retrieval.mjs`) that handles:
    - Local paths (resolved relative to repo root, preserving backward compatibility with local-only CollectionBuilder repos).
    - Remote `http(s)://` URLs: check cache first, fetch with bounded concurrency (e.g., 4–6 parallel requests), timeout + retry on transient errors, and record permanent HTTP failures in `skipped` rather than aborting the entire build.
  - Add Rake tasks in `rakelib/build_embeddings.rake`:
    - `rake fetch_objects` (explicit prefetch/sync of remote `object_location` files for `display_template == "image"` rows into the cache, with an optional refresh/force mode to re-download updated images).
    - `rake build_embeddings` automatically fetches any missing remote images on demand so the single-command workflow still works out of the box.
    - Update `rake clean_data` (and add `rake clean_cache`) with clear separation between clearing generated `assets/embeddings/data/` vs. clearing cached downloaded images.
- **Browser asset paths**:
  - Keep external `object_location` / `image_small` / `image_thumb` URLs untouched in `index.json` (existing `relativizePath()` already passes `http(s)://` through) so browser result cards load directly from the hosted image URLs.

---

## Phase 2: Compound Object Support & Parent-Aware Ranking

- status: completed (2026-12-08)

**Goal**: Embed every individual `image` child variant cleanly (relying on the simplified metadata contract), link directly to the parent item page, and deduplicate multi-view records in search results.

- **Simplified ingestion & unique `objectid` keying (`embeddings/scripts/build_embeddings.mjs`)**:
  - Because `multiple` parent rows have no `object_location` and `display_template != "image"`, and all embeddable standalone and child rows have `display_template == "image"`, non-empty `object_location`, and unique `objectid`s, **no special-case parent-skipping or blank-template workarounds are needed** — the standard `display_template == "image"` + non-empty `object_location` filter selects all 212 image records (197 standalone + 15 compound children) automatically.
  - Key embedded records by `objectid` (always unique in CollectionBuilder metadata) instead of relying solely on `filename`, and keep a lightweight `parentById` lookup only as a defensive fallback if a future child row ever omits `title`.
  - Keep `filename` optional/informational (derived from `filename_field` or URL basename) rather than rejecting rows on duplicate filenames across different items or URLs.
- **Schema & index updates (`embeddings/scripts/schemas/index.schema.json`, `manifest.schema.json`)**:
  - Include `objectid` (required) and `parentid` (optional, present on children) in `index.json` item records, plus optional compact card fields if helpful for PMC Archive (e.g., `display_location` or `active_years` — keep payload small).
  - Keep `item_url` generation aligned with CollectionBuilder layouts (already implemented in `collectionItemUrl()`):
    - Child item: `/items/<parentid>.html#<objectid>` (matches `<div id="{{ child.objectid }}">` in `_layouts/item/multiple.html` and modal hash routing in `_layouts/item/compound_object.html`).
    - Standalone item: `/items/<objectid>.html`.
- **Parent-grouped result ranking (`assets/embeddings/app.js` & `embedding-core.mjs`)**:
  - Keep similarity scoring at the **image vector level** (so a photo of a blind emboss can match a photographed child view like `10001-01.jpg`, while a clean mark matches `10001-00`).
  - Group ranked matches by `record_id = parentid || objectid`, keeping the highest-scoring image variant per parent item so multi-image records don't take multiple slots in the top-K grid. Display the matched child's thumbnail and link directly to its parent record anchor (`/items/<parentid>.html#<matched_child_id>`), with a subtle indicator when a record has multiple views.

---

## Phase 3: Empirical Evaluation Harness & Model/Preprocessing Benchmark (Decision Gate)

- status: completed (2026-12-08) — full results recorded in `embeddings/evaluation.md`

**Goal**: Quantitatively measure real-world reverse image search accuracy on `objects/test/` *before* finalizing models, preprocessing profiles, and UI defaults.

- **Repair & upgrade `embeddings/scripts/eval_retrieval.mjs`**:
  - Fix stale imports/paths (`../../assets/embeddings/embedding-core.mjs`, `_config.yml` + `embeddings/config-embeddings.yml`).
  - Share the Phase 1–2 metadata ingestion, remote image cache, and parent-grouped ranking logic so evaluation mirrors production behavior exactly.
  - Add real-query evaluation mode reading `objects/test/test_chops.csv`:
    - Handle semicolon-separated multi-target rows (e.g., `TestI.jpeg -> 10001;10060`) by reporting rank of each expected `objectid`.
    - Report per-query rank + score, **Top-1 / Top-5 / Top-12 hit rates**, and **MRR** (Mean Reciprocal Rank) overall and split by query category (clean/tight vs. in-context phone photos).
    - Ignore unlabeled files in `objects/test/` (`TestK.jpeg`, `test3.jpg`, which are unknown items not in `test_chops.csv`) during scored evaluation.
- **Measure the impact of cropping & orientation**:
  - Define a non-destructive JSON manifest of tight crop boxes (and 90° rotation for `TestE.jpg`) for the in-context test photos (`TestA–E`, `TestI`, `test2`, `test4`) without modifying the original files in `objects/test/`.
  - Run every model/profile configuration on **both** (a) raw uncropped queries and (b) tight-cropped/upright queries. This directly measures how much accuracy an in-browser crop/rotate UI unlocks.
- **Benchmark matrix**:
  - **Models** (all client-side Transformers.js ONNX; log download size in MB, average query latency, and retrieval metrics):
    - Current registry: `clip` (`Xenova/clip-vit-base-patch32`, ~85 MB), `dinov2` (`Xenova/dinov2-small`, ~24 MB), `mobilenet` (`Xenova/mobileclip_s0`, ~12 MB).
    - Candidates to evaluate:
      - `clip-b16` (`Xenova/clip-vit-base-patch16`, finer 16×16 patch grid — potentially stronger on fine line-art and small chops).
      - `dinov2-base` (`Xenova/dinov2-base`, stronger visual features, still no text tower).
      - `siglip` (e.g., `Xenova/siglip-base-patch16-224` or `Xenova/siglip-base-patch16-384`, if cleanly supported in Transformers.js v3.7.6).
      - DINOv2 mean-patch pooling vs. CLS token (building on `.diagnose-crossdomain.mjs`).
  - **Preprocessing profiles**:
    - Existing: `standard`, `lineart`, `binary`.
    - Candidate fixes & new profiles tailored to blind stamps / raking-light photos:
      - `binary` with `binarizeOtsu` executed **before** `padToSquare` (so white padding does not skew Otsu's histogram) and polarity checks on dark-ground marks like `TestJ.png`.
      - `edge` (Sobel/gradient magnitude, dark edges on white) — captures both bright highlight ridges and dark shadow ridges of blind embosses without assuming bimodal dark/light polarity.
      - `adaptive` / illumination-flattened normalization (subtracting a blurred local background before contrast stretch/thresholding) — removes uneven lighting gradients across textured paper (`TestB`, `TestD`, `TestE`).
  - **Optional query-time rotation test**:
    - Benchmark 4×90° rotation max-pooling at query time (helps sideways uploads like `TestE.jpg` automatically) vs. relying on manual 90° rotate buttons in the UI — weigh accuracy lift against 4× inference latency.
  - **Text-to-image evaluation**:
    - Update `embeddings/scripts/text_search_smoke.mjs` with Print Marks queries drawn from `visual_description` / `subject` fields (e.g., `"sunburst"`, `"shell"`, `"triangle"`, `"octopus"`, `"pinecone"`, `"wolf"`, `"anchor"`).
    - Test text retrieval quality under the winning visual preprocessing profile (remembering that `binary`/`edge` profiles shift image embeddings away from CLIP's natural text space).
- **Decision Gate (confirmed 2026-12-08 — `siglip` + `lineart` + `text_search: true`)**:
  - See `embeddings/evaluation.md` for full tables, per-query ranks, and failure analysis.
  - **1. Confirmed production default (`embeddings/config-embeddings.yml`)**: `model: siglip` (`Xenova/siglip-base-patch16-224`, ~100 MB vision / ~111 MB optional text) + `preprocessing: lineart` + `text_search: true`.
    - Reverse image search: **39% Top-1 / 50% Top-5 / 61% Top-12 / 0.457 MRR** cropped (up from current `clip/standard` `0.317` MRR, **+44%**), and the only viable model matching clean graphic → blind emboss (`TestG.png → 10218` at #3).
    - Text-to-image search: **70% Top-1 / 100% Top-5 / 100% Top-12 / 0.833 MRR** across 10 Print Marks description queries (even finding `"baseball cap"` #1 on faint white-on-white blind emboss `10219` and `"anchor"` #3 on `10222`), with zero degradation under `lineart`.
    - *Lighter alternatives documented for managers*: `clip-b16` (~88 MB vision / ~65 MB text; `standard` 0.446 MRR, `adaptive` 67% Top-12) and `dinov2` (~24 MB vision, no text; `adaptive` 0.404 MRR).
  - **2. Permanent additions to `embedding-core.mjs`**: Add `siglip` and `clip-b16` to `MODEL_REGISTRY`, and add `adaptive` (local illumination flattening) to `PREPROCESSING_PROFILES`. Do not add `edge`, `dinov2-base`, or `dinov2-mean`.
  - **3. Text search**: Keep **`text_search: true`** — under `siglip/lineart`, text search directly rescues visual domain mismatches (e.g., `"anchor"` → #3 `10222`).
  - **4. Orientation & cropping**: Confirm **optional in-browser Crop & Rotate UI** (cropping lifted MRR +35% to +99% across models); **reject** automatic 4×90° rotation max-scoring (degraded accuracy across all models and slowed queries 5–7×; EXIF auto-orientation + manual 90° rotate buttons are faster and more accurate).

---

## Phase 4: Core Pipeline & Performance Optimizations

- status: completed (2026-12-08)

**Goal**: Implement the winning model/preprocessing changes from Phase 3 and eliminate browser memory/speed bottlenecks on large user photos.

- **Pre-downscale large images in `embedding-core.mjs`**:
  - Inside `applyProfile()`, downscale oversized inputs (e.g., cap longest edge at 512 px before `flattenToWhite` / `contrastStretchGray` / `binarizeOtsu` / `padToSquare`) using a deterministic method shared identically by Node and browser.
  - This cuts memory allocation and preprocessing time on 12–16 MP phone uploads (`TestA–E`) by ~50–100×, preventing mobile tab freezes while keeping build/browser parity intact (verify via self-check + parity canary).
- **Fix preprocessing ordering & image-mode edge cases**:
  - Move `padToSquare()` after thresholding/contrast steps (if `binary` or similar profile is retained/updated) so aspect-ratio padding never biases pixel statistics.
  - Verify EXIF orientation consistency between browser `RawImage.fromBlob()` and Node `RawImage.read()` on rotated smartphone JPEGs (`TestA–E`), and test grayscale-alpha (`TestF.png`, mode `LA`) and paletted (`TestJ.png`, mode `P`) inputs.
- **Registry, schemas & artifact rebuild**:
  - Add any Phase 3 winning model(s)/profile(s) to `assets/embeddings/embedding-core.mjs` and update `manifest.schema.json` / `build-info.schema.json` accordingly.
  - Update `embeddings/config-embeddings.yml` with the winning settings and run `rake build_embeddings` to regenerate `assets/embeddings/data/` across the full 219-row collection.
- **UI responsiveness**:
  - Yield a paint frame (`requestAnimationFrame` / short async boundary) before preprocessing and model inference so status messages ("Analyzing image...") update immediately instead of stalling on the click event.
  - Add graceful `onerror` fallback styling on remote result thumbnails.
  - Only introduce a Web Worker if real-device WASM testing shows noticeable UI blocking (keep the static architecture minimal unless measured latency requires it).

---

## Phase 5: Dedicated Search Page UI, Interactive Crop/Rotate & User Tips

- status: completed (2026-12-08)

**Goal**: Finish `pages/embeddings.html` and `assets/embeddings/app.js` as a polished, approachable standalone reverse image search page tailored to Print Marks researchers, curators, and collectors.

- **Page framing & site navigation**:
  - Update `_data/config-nav.csv` and `pages/embeddings.html` title/headings to clear, user-friendly naming (e.g., **Visual Search** or **Image Search** instead of technical jargon like "Embeddings").
  - Tailor all copy, instructions, and placeholders to PMC Archive (removing leftover photo/mining-demo copy like `"mine tunnel interior"`).
  - If Phase 3 disables `text_search` for this collection, ensure the intro and search UI collapse cleanly into a single streamlined image-search flow with zero extraneous tabs/buttons.
- **Optional in-browser region selection (Crop & Rotate) — vanilla HTML5 Canvas, zero external dependencies**:
  - **Why it fits & helps**: Runs 100% client-side using `<canvas>` and Pointer Events (mouse + touch), adds no external libraries or backend requirements, shrinks 12–16 MP phone photos before inference, and directly solves full-frame distractions (`TestA`, `TestC`, `TestD`) and multi-mark photos (`TestC`, `TestI`).
  - **Upload inputs**: Support **file picker**, **drag-and-drop zone**, **clipboard paste** (`Ctrl+V` / `Cmd+V`), and mobile camera upload (`accept="image/*"`).
  - **Optional, zero-friction default**: Default to searching the **full uploaded image** immediately so already-cropped images (`TestF.png`, `test.jpg`) require no extra steps.
  - **Interactive region selection**:
    - Users can optionally click/touch-and-drag directly on the query preview to draw, move, or resize a selection rectangle tightly around a single mark (with a dimmed overlay outside the selection and a minimum-size guard so accidental taps don't create tiny crops).
    - Provide **Rotate 90° Left / Right** and **Reset selection (use full image)** buttons, plus a small thumbnail preview of the active crop when a sub-region is selected.
    - Prompt gently when a large or wide/tall image is uploaded (e.g., *"Tip: drag a box around just the print mark for better matches"*).
    - Allow users to move or redraw the selection box and click **Search** again *without re-uploading* — making it easy to test multiple marks in one photo (`TestA`, `TestC`, `TestI`).
  - **Pipeline integration**: Export the selected (and optionally rotated) canvas region via `canvas.toBlob()` → `RawImage.fromBlob()` (or `RawImage.fromCanvas()`) straight into `embedImage()`, preserving identical preprocessing parity and full client-side privacy.
- **One-click sample images (optional usability boost)**:
  - Offer 2–3 tiny sample mark buttons (e.g., an embossed photo and an inked chop) so visitors without a photo ready can test how visual search behaves in one click.
- **Contextual User Tips & Tricks (built directly into the page)**:
  - Add a scannable, non-technical **"Tips for better matches"** panel (compact card or collapsible accordion beside/below the uploader) informed by Phase 3 test findings:
    - **Crop tightly around one mark** — remove artwork, pencil signatures, deckled edges, tables, and adjacent chops.
    - **Search one chop at a time** — if two marks appear together, crop and search each separately.
    - **Photograph blind stamps with raking (angled) light** — side lighting casts shadows that make embossed shapes far easier to match.
    - **Orient the mark upright** — use the rotate buttons if a photo is sideways.
    - **How to read results** — explain that match percentages are *relative visual rankings* rather than proof of identity; check the top 10–12 results, especially for blind embosses matched against inked drawings.
    - **Didn't find your mark?** — link directly to `/browse.html` (filter by Mark Descriptor / Visual Description) and `/unknown.html` (including `info@printersmarks.org` to submit unidentified marks).
- **Result cards & exploration**:
  - Render parent-deduplicated matches with matched-variant thumbnail, title link, match badge, and optional brief metadata (e.g., location / active years if helpful without clutter).
  - Add a **"Show more results"** button (e.g., expand from top 12 to top 24 using the already-computed `scores` array — instant, zero extra inference).

---

## Phase 6: Documentation & End-to-End Verification

**Goal**: Leave clear guidance for both collection managers and end users, and verify the complete static build end-to-end.

- **Collection manager & technical documentation**:
  - Record the Phase 3 benchmark results (model × preprocessing × cropped/uncropped tables, download sizes, latency, and observed failure modes) in a dedicated evaluation note (e.g., `embeddings/evaluation.md`) linked from `embeddings/README.md`.
  - Update `embeddings/README.md` and `embeddings/get-started.md` to document:
    - Model and preprocessing trade-offs, limitations, and opportunities — and how managers should choose settings based on collection material (high-contrast chops/line-art vs. mixed vector+photo compound items vs. continuous-tone photographs).
    - Remote `object_location` fetching & cache management (`rake fetch_objects`, `rake build_embeddings`, `.cache/`).
    - Compound object (`multiple` / `compound_object`) metadata requirements and parent/child ranking behavior.
    - How to extend `objects/test/test_chops.csv` and re-run `eval_retrieval.mjs` as new marks are added to the archive.
- **End-to-end verification checklist**:
  - Run `rake build_embeddings` on the full `_data/cb-pmcarchive.csv` and confirm zero unexpected skips in `assets/embeddings/data/preprocess.log`.
  - Run `bundle exec jekyll build` and `bundle exec jekyll serve` to verify site compilation and baseurl-safe paths.
  - Browser verification (desktop + narrow/mobile viewport, testing both WebGPU and forced/fallback WASM):
    - Intro consent flow and one-time model download progress bar.
    - Parity canary: upload a collection image → returns as #1 near ~100%.
    - Crop + rotate workflow on real 12–16 MP test photos (`TestA–E`, `TestI`): verify fast client-side preprocessing (no tab freeze), accurate retrieval, and re-cropping a second mark without re-upload.
    - Compound object links: confirm matched child results open `/items/<parentid>.html#<objectid>` at the right child view and display the correct parent/child title.
    - Error & retry states (offline/CDN failure, invalid file, broken remote thumbnail fallback).

