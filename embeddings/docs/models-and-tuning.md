# Models, Preprocessing & Tuning Guide

In-depth reference on the limitations, opportunities, and trade-offs of each model and preprocessing profile in `image-embeddings-search`, and how collection managers can tune `embeddings/config-embeddings.yml` as their collection grows or changes.

For the empirical benchmark numbers behind these recommendations on PMC Archive, see [evaluation.md](evaluation.md).

---

## 1. Supported Models

All models run 100% client-side in the visitor's browser via Transformers.js ONNX (WebGPU with automatic verified fallback to WASM). Switching models requires only changing `model:` in `embeddings/config-embeddings.yml` and running `rake build_embeddings`.

| Config key | Hugging Face model | Dim | Vision download | Text download (optional) | Strengths & opportunities | Limitations |
|---|---|---:|---:|---:|---|---|
| `siglip` | `Xenova/siglip-base-patch16-224` | 768 | ~100 MB | ~111 MB | **Best overall for PMC Archive.** Patch-16 resolution reads fine embossed relief; strongest cross-domain retrieval (graphic ↔ blind emboss); exceptional text-to-image search (**100% Top-5** on Print Marks descriptions, zero loss under `lineart`). | Largest optional text-tower download (~111 MB, loaded only if visitor clicks description search); ~30% slower per query on CPU/WASM than `clip-b16`; `embeddings.bin` is 50% larger (768 vs 512 bytes/image — still ~163 KB for 212 images). |
| `clip-b16` | `Xenova/clip-vit-base-patch16` | 512 | ~88 MB | ~65 MB | **Best lighter vision-language alternative.** Close runner-up on cropped reverse image search, strongest raw uncropped MRR, ~25–30% faster on CPU/WASM, and smaller optional text tower (~65 MB). Reaches high Top-12 recall with `adaptive`. | Weaker than `siglip` on graphic ↔ blind-emboss queries and abstract/embossed text queries (`"baseball cap"`, `"anchor"`). |
| `clip` | `Xenova/clip-vit-base-patch32` | 512 | ~89 MB | ~65 MB | Legacy baseline; fastest CPU inference (~35 ms). | Coarse 32×32 patches miss fine chop details — dominated by `clip-b16` (similar download size, +41% MRR) and `siglip`. Retained for backward compatibility. |
| `dinov2` | `Xenova/dinov2-small` | 384 | ~24 MB | *none* | **Best low-bandwidth / mobile-first option.** One-fourth the download size of CLIP/SigLIP, fast inference (~53 ms), and strong cropped Top-1 accuracy (39% with `adaptive`). | No text-to-image search; weaker across severe domain gaps (e.g., inked vector vs. blind emboss) unless compound records include both views. |
| `mobilenet` | `Xenova/mobileclip_s0` | 512 | ~12 MB | *unused* | Tiny download (~12 MB) for matching near-identical copies of clean images. | Very weak on real cross-domain photos, crops, and embossed marks (0–6% Top-1 in PMC Archive benchmarks). Not recommended for print marks. |

---

## 2. Preprocessing Profiles

Preprocessing runs identically at build time (Node) and query time (browser) via `assets/embeddings/embedding-core.mjs`. Oversized inputs (such as 12–16 MP smartphone photos) are deterministically downscaled to a 512 px longest edge before pixel loops so mobile browsers never stall.

| Profile | Pipeline steps | Best suited for | Avoid / watch out for |
|---|---|---|---|
| `standard` | Downscale (≤512 px) → flatten alpha to white → pad to square | **Photographs & continuous-tone collections**, or `clip-b16` when users upload uncropped color photos. | Keeps paper tint and color differences, which can separate warm-paper photos from black-and-white scans. |
| `lineart` | Downscale → flatten → grayscale → 2–98% contrast stretch → pad to square | **Recommended default for Print Marks with `siglip`.** Removes paper color differences while preserving soft blind-emboss shading and keeping text-to-image accuracy intact. | Uneven dark-to-light lighting gradients across a photo remain visible unless cropped tightly. |
| `adaptive` | Downscale → flatten → grayscale → local box-blur background subtraction → 2–98% contrast stretch → pad to square | **Best profile for `dinov2`** and strong Top-12 recall on `clip-b16`; removes uneven raking-light paper gradients across wide photos. | Can amplify coarse paper-grain noise on very rough rag paper and slightly lower Top-1 precision compared to `lineart` on `siglip`. |
| `binary` | Downscale → flatten → grayscale → 2–98% contrast stretch → Otsu threshold (black mark on white) → pad to square | High-contrast monochrome marks under coarse `clip` (ViT-B/32) when queries are cleanly cropped. | **Hurts patch-16 models (`siglip`, `clip-b16`) and `dinov2`** by erasing subtle embossed shadows; **destroys continuous-tone photographs** (collapses embedding space); degrades text search. |

---

## 3. Choosing Settings by Collection Type & Goals

| Collection material & goal | Recommended `config-embeddings.yml` | Why |
|---|---|---|
| **Print marks / blind stamps / mixed graphic + photo archive** (PMC Archive default) | `model: siglip`<br>`preprocessing: lineart`<br>`text_search: true` | Highest overall reverse-image accuracy, best graphic ↔ emboss bridging, and 100% Top-5 description search to rescue visual mismatches. |
| **Print marks with tighter mobile bandwidth budget (still want text search)** | `model: clip-b16`<br>`preprocessing: standard` (or `adaptive`)<br>`text_search: true` | Saves ~12 MB on vision and ~46 MB on optional text download with faster WASM queries. |
| **Print marks or illustrations on low-bandwidth / mobile-first sites (image search only)** | `model: dinov2`<br>`preprocessing: adaptive`<br>`text_search: false` | ~24 MB total download, fast WASM inference, no mode-switching complexity. |
| **Historical photographs / continuous-tone archival images** | `model: siglip` (or `clip-b16`)<br>`preprocessing: standard`<br>`text_search: true` | Preserves color and tonal cues critical for photographs and enables natural-language scene search. |

---

## 4. Curatorial Ways to Improve Search Without Changing Code

Our error analysis in [evaluation.md](evaluation.md#3-per-query-ranks-cropped-queries-top-configurations) showed that collection curation has as much impact as model choice:

1. **Add multi-domain child views to `multiple` compound records**: When a mark exists both as a clean inked/vector drawing and as a photographed blind stamp, adding both as `image` child rows under the same `parentid` lets image-level scoring match whichever rendering a visitor uploads, while parent-grouped ranking still displays only one card per record.
2. **Avoid heavy artificial framing on reference graphics**: Reference images placed inside solid black squares or thick borders (e.g., white-on-black inverted emblems) look visually distant from unframed blind embosses. Cropping reference graphics cleanly to the mark itself improves cross-domain matches.
3. **Keep `objectid` unique and `object_location` on `image` rows only**: Parent `multiple` rows carry `image_small`/`image_thumb` for CollectionBuilder browse pages and omit `object_location`, while every child view has `display_template: image`, a unique `objectid`, its `parentid`, and its own `object_location`.

---

## 5. Re-Running Benchmarks as the Collection Grows

Whenever you add significant new material or new realistic test photos:

1. Add new test images to `objects/test/` and append `filename,match_title,objectid` rows to `objects/test/test_chops.csv` (use semicolons like `10001;10060` when two marks appear in one photo).
2. For full-frame phone photos with distractors, optionally add normalized `[0,1]` crop boxes to `objects/test/test_crops.json` so the harness evaluates both raw and tight-cropped performance.
3. Run the evaluation harness from `embeddings/scripts/`:

```sh
cd embeddings/scripts
node eval_retrieval.mjs                                              # defaults: 4 models × 4 profiles, including siglip/lineart
node eval_retrieval.mjs --models siglip,clip-b16,dinov2 --profiles lineart,standard,adaptive
node eval_retrieval.mjs --models siglip --profiles lineart --verbose   # per-query ranks
node eval_retrieval.mjs --mode both --models siglip --profiles lineart # include synthetic perturbations
node text_search_smoke.mjs "sunburst" "baseball cap" "anchor"          # preview text search on current build
```

The no-argument run now includes the configured PMC Archive model/profile (`siglip`/`lineart`) and the `adaptive` profile, alongside the existing baselines. It evaluates 16 combinations; pass `--models` and `--profiles` to shorten a run when comparing only selected options.

---

## 6. Runtime Verification & Architecture Notes

- **Build/browser parity**: Both Node (`build_embeddings.mjs`) and the browser (`app.js`) run `@huggingface/transformers@3.7.6` and the identical `assets/embeddings/embedding-core.mjs` preprocessing and scoring code.
- **Backend self-check & WASM fallback**: At build time, `build_embeddings.mjs` embeds a deterministic integer-math synthetic probe image (and a fixed probe string when `text_search` is enabled) and writes their quantized vectors to `manifest.json`. At browser startup, each tower tries WebGPU first, re-embeds the identical probe, and requires cosine similarity ≥ 0.95 — automatically disposing and falling back to WASM if a browser/driver produces unstable WebGPU inference.
- **Score calibration build cost**: The image-match display floor is computed from pairwise cosine similarities during artifact generation, not during visitors' searches. Builds calculate all pairs exactly up to 100,000 pairs, then use a deterministic stratified sample capped at 100,000 pairs; `score_calibration.pairs_used` and `pairs_total` in `manifest.json` show whether the floor is approximate. This bounds calibration work and memory without changing retrieval or ranking.
- **Scaling limits**: For 200–500 images, `embeddings.bin` is ~150–385 KB (SigLIP 768-dim int8) and brute-force int8 dot-product scoring takes <1 ms in JavaScript. Above ~5,000 images, download size of `embeddings.bin` (~3.8 MB) and `index.json` becomes the practical static-site ceiling.
