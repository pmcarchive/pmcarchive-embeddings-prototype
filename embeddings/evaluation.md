# PMC Archive Embeddings Evaluation Report

Empirical benchmark of client-side vision/text models, preprocessing profiles, cropping, and orientation strategies on the Print Marks & Chops Archive (`_data/cb-pmcarchive.csv`: **212 embedded images across 204 distinct records**, including 7 `multiple` compound records with 15 child views).

All evaluations were run with [`embeddings/scripts/eval_retrieval.mjs`](scripts/eval_retrieval.mjs) using parent-grouped ranking (`topKGrouped`) against the 17 labeled queries (18 target pairs, counting `TestI.jpeg`'s two marks `10001;10060`) in [`objects/test/test_chops.csv`](../objects/test/test_chops.csv) and non-destructive tight-crop boxes in [`objects/test/test_crops.json`](../objects/test/test_crops.json).

---

## 1. Test Query Breakdown

| Category | Count | Examples | Challenge |
|---|---:|---|---|
| **Clean graphics** (`clean`) | 3 | `TestF.png`, `TestG.png`, `TestJ.png` | Vector/raster logos queried against **blind-emboss photos** in the collection (`10015`, `10218`, `10224`) |
| **Tight blind-emboss photos** (`tight`) | 8 | `TestH.jpeg`, `test.jpg`, `test2.jpg`, `test4–8.png` | Cross-domain embossed photos matched against inked/vector drawings (and mixed compound records) |
| **In-context phone photos** (`context`) | 7 pairs (6 files) | `TestA–E.jpg`, `TestI.jpeg` (`10001` & `10060`) | 12–16 MP photos where the chop is <5% of the frame amid artwork, signatures, tables, or a second chop |

*(Unlabeled unknown images `TestK.jpeg` and `test3.jpg` are excluded from scored metrics.)*

---

## 2. Reverse Image Search Leaderboard (Top Configurations)

Full matrix tested **8 model variants × 4–6 preprocessing profiles** (38 configurations total, all q8 ONNX client-side models, longest edge capped at 512 px before preprocessing).

| Model | Vision Download | Profile | Raw T1 / T5 / T12 (MRR) | Cropped T1 / T5 / T12 (MRR) | Clean T5 | Tight T5 | Context Raw→Crop T5 | Node ms/q |
|---|---:|---|---|---|---|---|---|---:|
| **`siglip`** (`siglip-base-patch16-224`) | ~100 MB | **`lineart`** | 22% / 44% / 56% (0.338) | **39% / 50% / 61% (0.457)** | **33%** | **63%** | 29% → 43% | 115 |
| `siglip` (`siglip-base-patch16-224`) | ~100 MB | `adaptive` | 28% / 44% / 50% (0.349) | 39% / 50% / 56% (0.452) | 33% | 63% | 29% → 43% | 120 |
| **`clip-b16`** (`clip-vit-base-patch16`) | ~88 MB | **`standard`** | **33% / 39% / 50% (0.378)** | 39% / 50% / 56% (0.446) | 0% | 63% | 29% → 57% | 84 |
| `siglip` (`siglip-base-patch16-224`) | ~100 MB | `standard` | 28% / 44% / 50% (0.360) | 33% / 50% / 56% (0.416) | 33% | 63% | 29% → 43% | 99 |
| **`dinov2`** (`dinov2-small`) | **~24 MB** | **`adaptive`** | 17% / 22% / 28% (0.203) | 39% / 39% / 44% (0.404) | 0% | 38% | 14% → 57% | 53 |
| `dinov2-base` (`dinov2-base`) | ~91 MB | `adaptive` | 17% / 17% / 33% (0.192) | 39% / 39% / 44% (0.402) | 0% | 38% | 0% → 57% | 197 |
| `dinov2` (`dinov2-small`) | ~24 MB | `lineart` | 17% / 22% / 28% (0.199) | 33% / 39% / 44% (0.362) | 0% | 38% | 14% → 57% | 72 |
| `clip` (`clip-vit-base-patch32`, current) | ~89 MB | `binary` | 17% / 28% / 33% (0.212) | 28% / 50% / 50% (0.344) | 0% | 50% | 14% → **71%** | 52 |
| `clip-b16` (`clip-vit-base-patch16`) | ~88 MB | `adaptive` | 17% / 39% / 56% (0.281) | 22% / 50% / **67%** (0.335) | 0% | 50% | 43% → **71%** | 140 |
| `clip` (`clip-vit-base-patch32`, current) | ~89 MB | `standard` | 11% / 17% / 50% (0.169) | 28% / 28% / 50% (0.317) | 0% | 25% | 14% → 43% | 35 |
| `mobilenet` (`mobileclip_s0`) | ~12 MB | `adaptive` (best) | 0% / 6% / 22% (0.060) | 6% / 17% / 28% (0.136) | 0% | 13% | 0% → 29% | 120 |

### Key Takeaways from the Visual Matrix

- **Patch-16 models (`siglip`, `clip-b16`) decisively outperform ViT-B/32 (`clip`)**: Moving from 32×32 patches to 16×16 patches gives 4× finer spatial granularity for small chops and fine embossed ridges, boosting cropped MRR by **+41% to +44%** (`0.317` → `0.446`–`0.457`).
- **Global `binary` (Otsu) helps ViT-B/32 but *hurts* patch-16 models and DINOv2**: Patch-16 vision transformers read subtle blind-emboss shading directly; global Otsu thresholding destroys low-contrast relief (`siglip/binary` drops to `0.316`, `clip-b16/binary` to `0.156`). `lineart` and `adaptive` (local illumination flattening) preserve relief while normalizing paper tone and lighting gradients.
- **`edge` (Sobel) and DINOv2 mean-patch pooling underperformed** across all models (`0.189`–`0.195` MRR for `edge`; `dinov2-mean` trailed `dinov2` CLS token `0.351` vs `0.404`).
- **`mobilenet` (MobileCLIP-S0) is not viable for cross-domain print marks** (`0–6%` Top-1 across every profile) and ran slower per query on CPU than CLIP and DINOv2.
- **Tight cropping unlocks massive accuracy gains across every model**:
  - `siglip/lineart`: `TestA` #120→#27, `TestB` #3→#1, `TestC` #168→#42, `TestD` #10→#1, `TestE` #2→#1, `TestI#10001` #14→#10 (overall MRR `0.338` → `0.457`).
  - `clip-b16/standard`: `TestA` #69→#10, `TestD` #12→#1, `TestI#10001` #11→#4 (overall MRR `0.378` → `0.446`).
  - `dinov2/adaptive`: MRR nearly **doubled** (`0.203` → `0.404`), Top-1 `17%` → `39%`, `TestI#10001` #31→#1.

---

## 3. Per-Query Ranks (Cropped Queries, Top Configurations)

| Query | Cat | Target | `siglip/lineart` | `clip-b16/standard` | `clip-b16/adaptive` | `dinov2/adaptive` | `clip/binary` | `clip/standard` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `TestA.jpg#10003` | context | `10003` | #27 | **#10** | **#5** | #49 | #76 | #19 |
| `TestB.jpg#10015` | context | `10015` | **#1** | **#1** | **#3** | **#1** | **#1** | **#1** |
| `TestC.jpg#10003` | context | `10003` | #42 | #19 | **#7** | #59 | **#1** | #13 |
| `TestD.jpg#10219` | context | `10219` | **#1** | **#1** | **#1** | **#1** | **#4** | **#1** |
| `TestE.jpg#10218` | context | `10218` | **#1** | **#1** | **#1** | **#1** | **#3** | **#1** |
| `TestF.png` | clean | `10015` | #91 | #135 | #168 | #124 | #66 | #189 |
| `TestG.png` | clean | `10218` | **#3** | #102 | #96 | #113 | #146 | #46 |
| `TestH.jpeg` | tight | `10222` | #199 | #198 | #200 | #178 | #198 | #176 |
| `TestI.jpeg#10001` | context | `10001` | **#10** | **#4** | **#5** | **#1** | **#5** | #47 |
| `TestI.jpeg#10060` | context | `10060` | #45 | #90 | #68 | #74 | #38 | #97 |
| `TestJ.png` | clean | `10224` | #51 | #185 | #135 | #158 | #104 | #57 |
| `test.jpg` | tight | `10003` | #21 | #18 | **#7** | #57 | **#1** | **#9** |
| `test2.jpg` | tight | `10015` | **#8** | **#1** | **#3** | **#1** | **#1** | **#6** |
| `test4.jpg` | tight | `10004` | **#1** | **#1** | **#1** | **#1** | **#1** | **#1** |
| `test5.png` | tight | `10019` | **#1** | **#2** | **#1** | **#7** | **#4** | **#11** |
| `test6.png` | tight | `10087` | **#1** | #41 | **#9** | #55 | #78 | **#10** |
| `test7.png` | tight | `10001` | **#1** | **#1** | **#2** | **#1** | #49 | **#1** |
| `test8.png` | tight | `10006` | **#2** | **#1** | #32 | #152 | #22 | #46 |

### Failure Mode Analysis & Collection Management Opportunity

- Every persistent miss (`TestH.jpeg → 10222`, `TestF.png → 10015`, `TestJ.png → 10224`, `TestI#10060 → 10060`) stems from **severe domain or framing mismatch** between the single stored collection image and the query:
  - `10222.jpeg` is an inverted white-on-black logo inside a solid black square, while `TestH.jpeg` is an unframed blind emboss.
  - `10015.jpg` and `10224.jpg` are photographed blind embosses on textured paper, while `TestF.png` and `TestJ.png` are flat digital graphics (and `TestJ.png` adds a solid black circle absent from `10224.jpg`).
  - `TestI.jpeg` is embossed onto dark blue ink with very subtle relief.
- **Curatorial recommendation**: Compound (`multiple`) records that store **both** a clean black-and-white graphic/vector view **and** a photographed blind-emboss view (as `10001` Tamarind Institute already does) allow image-level scoring to match either query domain directly.
- **Technical bug caught during testing**: `TestF.png` is a 2-channel grayscale+alpha (`LA`) PNG, which triggers a channel-conversion bug in Node `RawImage.read()`. Decoding via Sharp to RGBA (matching browser `<canvas>`) resolves it cleanly and should be carried into `build_embeddings.mjs` in Phase 4.

---

## 4. Query-Time 4×90° Rotation Experiment

Comparing single-orientation scoring vs. taking the per-record max across all four 90° rotations:

| Model / Profile | Single-Orientation Cropped MRR (T1 / T5) | 4×90° Max-Scoring Cropped MRR (T1 / T5) | Latency Impact |
|---|---|---|---|
| `siglip / lineart` | **0.457** (39% / 50%) | 0.331 (22% / 44%) | 115 → 832 ms/q (~7×) |
| `clip-b16 / standard` | **0.446** (39% / 50%) | 0.408 (39% / 39%) | 84 → 402 ms/q (~5×) |
| `dinov2 / adaptive` | **0.404** (39% / 39%) | 0.313 (22% / 39%) | 53 → 248 ms/q (~5×) |

**Result**: Automatic 4×90° max-scoring **degraded accuracy on every model** (inflating false positives on unrelated marks that resemble the query when rotated) while increasing latency 5–7×. Note also that EXIF auto-orientation (confirmed in both Node `RawImage.read` and browser `createImageBitmap`) already straightens `TestE.jpg` automatically. **Use EXIF auto-orientation + manual 90° Rotate buttons in the UI instead.**

---

## 5. Text-to-Image Search Benchmark (10 Print Marks Queries)

Evaluated against 10 real `visual_description` queries from `_data/cb-pmcarchive.csv` (`"sunburst"`, `"octopus"`, `"pinecone"`, `"wolf howling at moon"`, `"fish skeleton"`, `"hand with an eye"`, `"lizard salamander"`, `"anchor"`, `"baseball cap"`, `"shell"`):

| Model / Profile | Text Download | Top-1 | Top-5 | Top-12 | MRR | Notable Hits |
|---|---:|---:|---:|---:|---:|---|
| **`siglip / lineart`** | ~111 MB | **70%** | **100%** | **100%** | **0.833** | `"baseball cap"` **#1** (faint blind emboss `10219`!), `"anchor"` **#3** (`10222`!) |
| `siglip / standard` | ~111 MB | 70% | 100% | 100% | 0.833 | Identical to `siglip/lineart` — zero degradation from `lineart` |
| `clip-b16 / lineart` | ~65 MB | 70% | 80% | 80% | 0.756 | `"anchor"` #22, `"baseball cap"` #68 |
| `clip-b32 / standard` | ~65 MB | 70% | 80% | 80% | 0.742 | `"anchor"` #13, `"baseball cap"` #138 |
| `clip-b16 / standard` | ~65 MB | 50% | 80% | 80% | 0.642 | `"anchor"` #16, `"baseball cap"` #43 |

**Result**: Text-to-image search under `siglip / lineart` is **remarkably effective (10/10 queries in Top 3!)** and directly complements reverse image search — for example, when `TestH.jpeg` (blind emboss of Anchor Graphics) fails visually against `10222.jpeg`'s black-square logo, searching `"anchor"` finds `10222` at **#3**, and `"baseball cap"` finds `10219` at **#1**.

---

## 6. Decision Gate Recommendations (for Phases 4–6)

1. **Recommended PMC Archive production config (`embeddings/config-embeddings.yml`)**:
   - `model: siglip` (`Xenova/siglip-base-patch16-224`, ~100 MB vision / ~111 MB optional text, 768-dim)
   - `preprocessing: lineart` (highest reverse-image MRR **0.457**, **61% Top-12**, only model matching clean-graphic → blind-emboss, and **100% Top-5 / 0.833 MRR** text search with zero degradation)
   - `text_search: true` (strongly validated as a complementary search mode!)
2. **Supported registry additions (`assets/embeddings/embedding-core.mjs`)**:
   - Add `siglip` (`Xenova/siglip-base-patch16-224`, vision + text towers) and `clip-b16` (`Xenova/clip-vit-base-patch16`, ~88 MB vision / ~65 MB text — strong lighter alternative) alongside existing `clip`, `dinov2`, `mobilenet`.
   - Add `adaptive` (local illumination flattening) to `PREPROCESSING_PROFILES` alongside `standard`, `lineart`, `binary` (makes 24 MB `dinov2` hit 0.404 MRR and `clip-b16` hit 67% Top-12).
   - Do **not** add `edge`, `dinov2-base`, or `dinov2-mean` (not worth the complexity).
3. **Orientation & cropping**:
   - Ship the **optional in-browser Crop & Rotate UI** in Phase 5 (quantified +35% to +99% MRR lift across models).
   - **Skip** automatic 4×90° query rotation max-scoring (hurt accuracy and slowed queries 5–7×).

## Summary

How to choose between siglip vs clip-b16 as default:

- Choose siglip + lineart if search quality (especially text search + 
  cross-domain marks) is the priority:
   - For only +12 MB on the vision download, you get the highest overall
      cropped MRR (0.457), the only model that crossed the clean-graphic →
      blind-emboss gap, and a dramatically better text search (10/10 queries
      in Top 3, including finding faint blind-embossed marks by plain-English
      description).
   - The main cost is the larger optional text-tower download (~111 MB vs
      ~65 MB) — which visitors only download if they click "Search by text" —
      and ~30% slower WASM inference (~115 ms vs ~84 ms on desktop CPU,
      likely ~0.5–1.5s vs ~0.4–1.0s on mobile WASM).
- Choose clip-b16 + standard (or adaptive) if faster mobile WASM speed and
  smaller downloads are the priority:
   - Image retrieval is very close on cropped photos (0.446 vs 0.457 MRR),
      slightly stronger if users forget to crop (0.378 vs 0.338 raw MRR),
      notably better on the Graphicstudio sunburst (TestA #10 vs #27), and
      keeps the optional text download at ~65 MB.
   - The trade-off is noticeably weaker text search on abstract/embossed
      marks ("baseball cap", "anchor") and no clean-graphic → blind-emboss
      hits.
