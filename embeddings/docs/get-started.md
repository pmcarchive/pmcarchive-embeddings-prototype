# Get Started

## Prerequisites

- **Ruby + Rake** (already present if you build Jekyll / CollectionBuilder sites)
- **Node.js 18+** (runs the embedding pipeline and native remote image fetching; install the LTS release from <https://nodejs.org/>)

JavaScript dependencies are installed automatically via `pnpm` (preferred when `pnpm-lock.yaml` is present) or `npm`.
If you do not have a Node version installed, it is often easiest to install via [pnpm](https://pnpm.io). Install pnpm, then use it to install a Node version like `pnpm runtime set node lts -g`.

---

## Quickstart

1. Review `embeddings/config-embeddings.yml` and pick a `model` and `preprocessing` profile for your collection (PMC Archive defaults to `model: siglip`, `preprocessing: lineart`, `text_search: true`; see [docs/models-and-tuning.md](docs/models-and-tuning.md) for trade-offs).

2. Confirm `_config.yml` points to your active metadata CSV (`metadata: <name>`, without `.csv`) and that the CSV includes unique `objectid` values plus `display_template` and `object_location`. Image locations must follow the normal CB conventions with full `http(s)://` URLs or local project paths such as `/objects/example.jpg`. Only rows with `display_template == image` and non-empty `object_location` are embedded.

3. Install JavaScript dependencies (one-time):

```sh
rake setup_embeddings
```

4. *(Optional)* Prefetch remote `object_location` images into the gitignored cache (or pass `[force]` to refresh already-cached files):

```sh
rake fetch_objects
```

5. Build the search artifacts (automatically fetches any missing remote images and downloads model weights once into cache):

```sh
rake build_embeddings
```

6. Serve the site locally and open the Visual Search page:

```sh
bundle exec jekyll serve
```

Visit <http://localhost:4000/pmcarchive-embeddings-prototype/embeddings.html> (or `/embeddings.html` if `baseurl` is empty).

---

## Configuration (`embeddings/config-embeddings.yml`)

| Setting | Values | Notes |
|---|---|---|
| `model` | `siglip`, `clip-b16`, `clip`, `dinov2`, `mobilenet` | Vision/text model to use; see [docs/models-and-tuning.md](docs/models-and-tuning.md) |
| `preprocessing` | `standard`, `lineart`, `adaptive`, `binary` | Applied identically at build time and in the browser (oversized photos capped at 512 px) |
| `objects_cache_dir` | path | Gitignored cache for remote `http(s)://` `object_location` downloads (default `embeddings/scripts/.cache/images`) |
| `filename_field` | CSV column name | Informational filename column (defaults to `filename`; `objectid` is the primary key) |
| `output_dir` | path | Output folder for browser artifacts (`assets/embeddings/data`) |
| `top_k` | integer | Initial number of distinct records shown (users can click *Show more results* for additional matches) |
| `text_search` | `true` / `false` | Enables optional description search on vision-language models (`siglip`, `clip-b16`, `clip`); language tower downloads only if a visitor opts into description search |

The metadata CSV path is derived automatically from `_config.yml` (`_data/<metadata>.csv`). After changing `config-embeddings.yml`, simply re-run `rake build_embeddings` — the search page configures itself from `manifest.json` with no page edits.

---

## Generated artifacts

`rake build_embeddings` writes to `assets/embeddings/data/`:

- `manifest.json` — build config, `objectids` and `filenames` arrays, quantization params, score calibration (including pairs used/total), and backend self-check vectors
- `embeddings.bin` — `count × dim` int8 L2-normalized vectors (scale 127), row-major
- `index.json` — compact metadata records (`objectid`, optional `parentid`, `filename`, `title`, `image_path`, `thumb_path`, `item_url`)
- `build-info.json` — counts, cache/source paths, and per-item skip reasons
- `preprocess.log` — plain-text build summary

Clean up with `rake clean_data` (removes generated `assets/embeddings/data/` files) or `rake clean_cache` (removes cached downloaded remote images).

---

## Smoke test checklist

1. **Check build summary** after `rake build_embeddings`:
   ```text
   Summary: images_found=212, embeddings_built=212, distinct_records=204, skipped_images=0
   ```
2. **Verify site build**: Run `bundle exec jekyll serve`, open the **Visual Search** page, and confirm the intro note lists your configured model and approximate download size. Click **Start reverse image search** and wait for the green **Ready** status (showing `backend: webgpu` or `backend: wasm`).
3. **Try an example & parity check**: Click one of the built-in example buttons (or upload a known collection image). Confirm ranked results render with thumbnails, match percentages, and working links to item pages.
4. **Test optional crop & rotate**: Upload a full-frame phone photo with background distractions (e.g., `objects/test/TestA.jpg` or `TestD.jpg`), drag a tight box around a single mark, test **Rotate left / right**, and click **Search Similar Marks**. For multi-mark photos (`TestI.jpeg`), move the crop box onto the second mark and search again without re-uploading.
5. **Verify compound object links**: Confirm a matched compound record (e.g., Tamarind Institute `10001`) shows only one card with a multi-view badge (`3 views`) and links to `/items/10001.html#<matched-child-id>`.
6. **Verify description search** (`siglip` / `clip-b16` / `clip`): Switch to **Search by description**, approve the one-time language model download, and try a query such as `"sunburst"`, `"baseball cap"`, or `"anchor"`. You can also preview description search from Node without a browser:

```sh
cd embeddings/scripts
node text_search_smoke.mjs "sunburst" "baseball cap" "anchor"
```

---

## Evaluating models on your collection

Run the evaluation harness against labeled real test queries (`objects/test/test_chops.csv` + `objects/test/test_crops.json`) or synthetic perturbations:

```sh
cd embeddings/scripts
node eval_retrieval.mjs
node eval_retrieval.mjs --models siglip,clip-b16,dinov2 --profiles lineart,standard,adaptive
node eval_retrieval.mjs --models siglip --profiles lineart --verbose
node eval_retrieval.mjs --mode perturb --models siglip,clip-b16 --profiles lineart,standard
```

The no-argument run covers 16 model/profile combinations, including the configured `siglip`/`lineart` setup and `adaptive` preprocessing. Use `--models` and `--profiles` to reduce runtime when you only need selected comparisons.

See [docs/evaluation.md](docs/evaluation.md) for the full PMC Archive benchmark tables and [docs/models-and-tuning.md](docs/models-and-tuning.md) for guidance on tuning settings for different collections.
