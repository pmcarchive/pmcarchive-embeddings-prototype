# image-embeddings-search

`image-embeddings-search` adds client-side **reverse image search** (with optional in-browser crop & rotate) and **visual description search** (text-to-image) to a CollectionBuilder digital collection hosted on any static web server.

Everything runs locally in the visitor's browser — there is no backend server, and uploaded images never leave the user's device. Model weights are downloaded once only after the visitor reads a short explanation and opts in, then cached by their browser.

See [get-started.md](get-started.md) for setup and commands. For in-depth benchmarks, model trade-offs, and tuning details, see [docs/models-and-tuning.md](docs/models-and-tuning.md) and [docs/evaluation.md](docs/evaluation.md).

---

## Add-on contents

- `embeddings/` — build configuration (`config-embeddings.yml`), Node processing scripts (`scripts/`), and in-depth documentation (`docs/`).
- `assets/embeddings/` — browser app (`app.js`), optional Canvas crop/rotate tool (`crop-editor.mjs`), shared embedding core (`embedding-core.mjs`), and generated search data (`data/`).
- `pages/embeddings.html` — the standalone **Visual Search** page on the live site (linked in `_data/config-nav.csv`).
- `rakelib/build_embeddings.rake` — Rake tasks (`setup_embeddings`, `fetch_objects`, `build_embeddings`, `clean_data`, `clean_cache`).

> **Important (`_config.yml`)**: Make sure `embeddings/` is listed under `exclude:` in `_config.yml` so Jekyll ignores the scripts and local image cache:
>
> `exclude: [embeddings/, docs/, Rakefile, rakelib/, README.md, LICENSE, CITATION.cff, CODE_OF_CONDUCT.md, CONTRIBUTING.md, SECURITY.md]`

---

## How it works

```text
embeddings/config-embeddings.yml + _config.yml (metadata)
   └──▶ rake build_embeddings ──▶ assets/embeddings/data/
        (auto-fetches remote URLs  manifest.json    ── config, objectids, self-check vectors
         into gitignored cache)    embeddings.bin   ── int8 vectors (count × dim)
                                   index.json       ── card metadata + item_url + parentid
                                   build-info.json  ── build counts & skips

pages/embeddings.html + assets/embeddings/app.js + crop-editor.mjs
   └──▶ reads manifest.json, loads the SAME model & preprocessing profile in the browser
```

Both the build pipeline and the browser share `assets/embeddings/embedding-core.mjs`, guaranteeing identical preprocessing and embedding space. Switching models or preprocessing requires only editing `embeddings/config-embeddings.yml` and running `rake build_embeddings` — no page or JavaScript edits are needed.

---

## Metadata contract (remote URLs & compound objects)

The active metadata CSV is read automatically from `_data/<metadata>.csv` (using the `metadata:` key in `_config.yml`).

- **Required columns**: `objectid`, `display_template`, `object_location` (plus `parentid` for compound items, and `title`, `image_thumb`/`image_small` for result cards).
- **Unique `objectid`**: Every row must have a unique `objectid`, which serves as the primary index key.
- **Row selection**: Only rows with `display_template == image` **and** a non-empty `object_location` are embedded. Non-image records (`multiple` parents, PDFs, audio, video) are filtered out automatically.
- **Remote or local `object_location`**: Supports both full `http(s)://` URLs and local repo paths. Remote images are downloaded automatically into the gitignored local cache (`embeddings/scripts/.cache/images/`) and reused across rebuilds; full URLs are kept untouched in `index.json` so result cards load thumbnails straight from the hosted URLs.
- **Compound (`multiple` / `compound_object`) records**:
  - Parent rows (`display_template: multiple`) omit `object_location` and use `image_small` / `image_thumb` for CollectionBuilder browse cards.
  - Child rows (`display_template: image`, with `parentid` set) are each embedded individually so different renderings of a mark (e.g., inked vector + photographed blind emboss) can all be matched.
  - At search time, results are grouped by parent record (`parentid || objectid`) so each record appears once in the grid, displaying the best-matching child view and linking directly to `/items/<parentid>.html#<objectid>`.

---

## Choosing a model & preprocessing profile

Edit `embeddings/config-embeddings.yml` and re-run `rake build_embeddings`:

| Setting | PMC Archive default | Other supported options | Quick guidance |
|---|---|---|---|
| `model` | **`siglip`** (~100 MB vision, ~111 MB optional text) | `clip-b16` (~88 MB / ~65 MB), `dinov2` (~24 MB, no text), `clip` (~89 MB / ~65 MB), `mobilenet` (~12 MB) | Use `siglip` for best visual + text quality on print marks; `clip-b16` for slightly lighter downloads and faster CPU/WASM speed; `dinov2` for a compact image-only mobile download. |
| `preprocessing` | **`lineart`** | `standard`, `adaptive`, `binary` | Use `lineart` with `siglip` on print marks; `adaptive` with `dinov2` (or uneven lighting); `standard` for continuous-tone photographs; avoid `binary` on photos or patch-16 models. |
| `text_search` | **`true`** | `false` | Enables optional description search (only downloads the language tower if a visitor chooses description search). Set `false` to hide description search entirely. |

See [docs/models-and-tuning.md](docs/models-and-tuning.md) for full trade-offs, collection-type recipes, and curatorial tips, and [docs/evaluation.md](docs/evaluation.md) for PMC Archive benchmark results.

---

## Day-to-day commands

```sh
rake setup_embeddings         # one-time: check Node 18+ and install JS dependencies
rake fetch_objects            # prefetch/sync remote object_location images into local cache
rake fetch_objects[force]     # re-download all remote images (e.g. after replacing hosted files)
rake build_embeddings         # auto-fetch missing remote images + rebuild assets/embeddings/data/
rake clean_data               # remove generated artifacts in assets/embeddings/data/
rake clean_cache              # remove cached downloaded remote images
```

---

## Troubleshooting

- **Missing `metadata` key in `_config.yml`**: Add `metadata: <csv-name-without-extension>` to `_config.yml`.
- **Duplicate `objectid` error**: Ensure every row in `_data/<metadata>.csv` (including compound children) has a unique `objectid`.
- **Remote image fetch warnings**: Check `assets/embeddings/data/preprocess.log` and `build-info.json` for failed URLs or HTTP errors; run `rake fetch_objects[force]` after fixing broken URLs or updating hosted images.
- **Result links don't open the right item**: Verify `item_url` in `assets/embeddings/data/index.json` and confirm `pages/embeddings.html` sets `data-site-root="{{ '/' | relative_url }}"`.
- **Data/model mismatch after edits**: Re-run `rake build_embeddings` so `manifest.json`, `embeddings.bin`, and `index.json` stay in sync.
- **Browser WebGPU instability**: On startup, the page runs a deterministic self-check probe against build-time reference vectors and automatically falls back from WebGPU to WASM if needed (the active backend is shown in the status bar).
