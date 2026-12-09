# PMC Archive Embeddings Evaluation Report

Empirical benchmark of client-side vision/text models, preprocessing profiles, cropping, and orientation strategies on the Print Marks & Chops Archive (`_data/cb-pmcarchive.csv`: **212 embedded images across 204 distinct records**, including 7 `multiple` compound records with 15 child views).

All evaluations were run with [`embeddings/scripts/eval_retrieval.mjs`](../scripts/eval_retrieval.mjs) using parent-grouped ranking (`topKGrouped`) against the 17 labeled queries (18 target pairs, counting `TestI.jpeg`'s two marks `10001;10060`) in [`objects/test/test_chops.csv`](../../objects/test/test_chops.csv) and non-destructive tight-crop boxes in [`objects/test/test_crops.json`](../../objects/test/test_crops.json).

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
| `clip` (`clip-vit-base-patch32`, legacy) | ~89 MB | `binary` | 17% / 28% / 33% (0.212) | 28% / 50% / 50% (0.344) | 0% | 50% | 14% → **71%** | 52 |
| `clip-b16` (`clip-vit-base-patch16`) | ~88 MB | `adaptive` | 17% / 39% / 56% (0.281) | 22% / 50% / **67%** (0.335) | 0% | 50% | 43% → **71%** | 140 |
| `clip` (`clip-vit-base-patch32`, legacy) | ~89 MB | `standard` | 11% / 17% / 50% (0.169) | 28% / 28% / 50% (0.317) | 0% | 25% | 14% → 43% | 35 |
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

### Failure Mode Analysis & Curatorial Opportunity
- Every persistent miss (`TestH.jpeg → 10222`, `TestF.png → 10015`, `TestJ.png → 10224`, `TestI#10060 → 10060`) stems from **severe domain or framing mismatch** between the single stored collection image and the query:
  - `10222.jpeg` is an inverted white-on-black logo inside a solid black square, while `TestH.jpeg` is an unframed blind emboss.
  - `10015.jpg` and `10224.jpg` are photographed blind embosses on textured paper, while `TestF.png` and `TestJ.png` are flat digital graphics (and `TestJ.png` adds a solid black circle absent from `10224.jpg`).
  - `TestI.jpeg` is embossed onto dark blue ink with very subtle relief.
- **Curatorial recommendation**: Compound (`multiple`) records that store **both** a clean black-and-white graphic/vector view **and** a photographed blind-emboss view (as `10001` Tamarind Institute already does) allow image-level scoring to match either query domain directly.
- **Technical edge case resolved**: `TestF.png` is a 2-channel grayscale+alpha (`LA`) PNG, which triggers a channel-conversion error in Node `RawImage.read()`. `readImageSafe()` in `embeddings/scripts/lib/object_loader.mjs` falls back to decoding RGBA via Sharp (matching browser `<canvas>`).

---

## 4. Query-Time 4×90° Rotation Experiment

Comparing single-orientation scoring vs. taking the per-record max across all four 90° rotations:

| Model / Profile | Single-Orientation Cropped MRR (T1 / T5) | 4×90° Max-Scoring Cropped MRR (T1 / T5) | Latency Impact |
|---|---|---|---|
| `siglip / lineart` | **0.457** (39% / 50%) | 0.331 (22% / 44%) | 115 → 832 ms/q (~7×) |
| `clip-b16 / standard` | **0.446** (39% / 50%) | 0.408 (39% / 39%) | 84 → 402 ms/q (~5×) |
| `dinov2 / adaptive` | **0.404** (39% / 39%) | 0.313 (22% / 39%) | 53 → 248 ms/q (~5×) |

**Result**: Automatic 4×90° max-scoring **degraded accuracy on every model** (inflating false positives on unrelated marks that resemble the query when rotated) while increasing latency 5–7×. EXIF auto-orientation (confirmed in both Node `RawImage.read` and browser `createImageBitmap`) already straightens rotated phone JPEGs like `TestE.jpg`, and manual 90° rotate buttons in the UI cover any remaining sideways scans.

---

## 5. Text-to-Image Search Benchmark (10 Print Marks Queries)

Evaluated against 10 real `visual_description` queries from `_data/cb-pmcarchive.csv` (`"sunburst"`, `"octopus"`, `"pinecone"`, `"wolf howling at moon"`, `"fish skeleton"`, `"hand with an eye"`, `"lizard salamander"`, `"anchor"`, `"baseball cap"`, `"shell"`):

| Model / Profile | Text Download | Top-1 | Top-5 | Top-12 | MRR | Notable Hits |
|---|---:|---:|---:|---:|---:|---|
| **`siglip / lineart`** | ~111 MB | **70%** | **100%** | **100%** | **0.833** | `"baseball cap"` **#1** (faint blind emboss `10219`), `"anchor"` **#3** (`10222`) |
| `siglip / standard` | ~111 MB | 70% | 100% | 100% | 0.833 | Identical to `siglip/lineart` — zero degradation from `lineart` |
| `clip-b16 / lineart` | ~65 MB | 70% | 80% | 80% | 0.756 | `"anchor"` #22, `"baseball cap"` #68 |
| `clip-b32 / standard` | ~65 MB | 70% | 80% | 80% | 0.742 | `"anchor"` #13, `"baseball cap"` #138 |
| `clip-b16 / standard` | ~65 MB | 50% | 80% | 80% | 0.642 | `"anchor"` #16, `"baseball cap"` #43 |

**Result**: Text-to-image search under `siglip / lineart` achieved **10/10 queries in the top 3** and directly rescues cases where reverse image search struggles due to domain mismatch (e.g., `"anchor"` → #3 `10222` Anchor Graphics, `"baseball cap"` → #1 `10219` Mad Cap Press).

---

## 6. Selected Production Configuration

- **Default config** (`embeddings/config-embeddings.yml`): `model: siglip`, `preprocessing: lineart`, `text_search: true`.
- **Supported registry**: `siglip`, `clip-b16`, `clip`, `dinov2`, `mobilenet` models; `standard`, `lineart`, `adaptive`, `binary` preprocessing profiles.
- **UI**: Optional in-browser vanilla-Canvas crop & 90° rotate (zero external dependencies) with full-image default, parent-grouped result ranking, and instant "Show more results".
