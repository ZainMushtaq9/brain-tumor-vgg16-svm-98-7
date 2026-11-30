# Brain Tumor Detection — VGG16+SVM (98.7% claimed) / HOG+SVM reproduction

## Complete Report — Repo 14 of the GitHub 200-Notebooks Project

**Notebook:** `brain-tumor-vgg16-svm-98-7.ipynb` (43 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**No-markdown rebuild (29 November 2026, user rule):** the notebook contains
**0 markdown cells — code cells only**. All 30 EDA cells are code cells, each
starting with a short `print("EDA N")` line. All explanation lives in this
report and in `README.md`.

> **⚠️ READ FIRST — WHAT WAS AND WAS NOT VERIFIED.** The source claims
> **98.70% test accuracy** for frozen-VGG16 features + a linear SVM. That
> number was measured by the source on **2,065 augmented images** held on
> the author's Google Drive (not downloadable — see §1). This reproduction
> runs on the **253 original images** of the attached Kaggle dataset
> (test n = 76) and **does not run VGG16 locally**: the environment has no
> TensorFlow/PyTorch, and installing `tensorflow-cpu` failed with
> "Disk quota exceeded" (see §4). The verified run is therefore
> **HOG + SVM on the same 70/30 split: RBF test accuracy 0.8289 (n = 76),
> 5-fold CV 0.8536 ± 0.0273**. The 98.7% claim is **not reproduced and not
> refuted** — the VGG16 pipeline itself was never executed here, and the
> HOG number must not be quoted as the VGG16 number. The notebook contains
> the VGG16 code path (frozen ImageNet backbone, flatten, linear SVM, as
> in the source) behind a `try/except` import check: on a machine with
> TensorFlow installed it runs the source pipeline; here it prints the
> skip message and the HOG run is the verified result.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/harshadasawant51/vgg16-svm-with-98-7-test-accuracy?scriptVersionId=65398192 |
| Source file (audit only, not in this folder) | Kept in `../_source-archive/14-brain-tumor-vgg16-svm-98-7/vgg16-svm-with-98-7-test-accuracy.ipynb` (13,810 bytes, as downloaded via `kaggle kernels pull`) |
| Author | harshada sawant51 (Kaggle username `harshadasawant51`) |
| Published | 2021-06-10 |
| License | Apache 2.0 |
| Dataset attached to the source | Brain MRI Images for Brain Tumor Detection |
| Models in the source | Frozen VGG16 (ImageNet, `include_top=False`) features + linear SVM |
| Claimed result | **98.70% test accuracy** (the source's own markdown cell reads "Testing accuracy is 98.70") |

**Attribution:** This repo is a reproduction of the Kaggle notebook above.
The original work is by harshada sawant51, licensed under Apache 2.0. The
new notebook, the 30-cell EDA, the HOG+SVM verified run, the validation
tables and this report are new work built on it. The source notebook is kept
unchanged in `_source-archive/14-brain-tumor-vgg16-svm-98-7/` for audit
only; it is not part of this repo folder.

**What the source code does (35 cells: 34 code, 1 markdown, 0 stored outputs):**

- **Cells 0–2:** imports; `crop_brain_contour` — grayscale, Gaussian blur,
  threshold at 45, erode/dilate ×2, largest contour, crop to its bounding
  box; `load_data` — read each image, crop, resize to 256×256, divide by
  255, label 1 if the folder name ends in `yes`, else 0, then shuffle.
- **Cells 3–5:** Google Colab drive mount; paths
  `/content/drive/My Drive/augmented_data/yes` and `.../no`; loads
  **2,065 images** (`X` shape 2065×256×256×3, `y` shape 2065×1) — these
  are the author's **augmented** copies on Google Drive, not the Kaggle
  dataset files.
- **Cells 6–7:** `train_test_split(X, y, test_size=0.3)` — **no
  `random_state` is set**, so the split is not reproducible.
- **Cells 8–11:** `VGG16(input_shape=(256,256,3), include_top=False,
  weights='imagenet')`, all layers frozen; model saved to Drive.
- **Cells 12–16:** `VGG_model.predict` on train and test, reshape to
  (n, 8×8×512 = 32,768).
- **Cells 18–19:** `svm.SVC(kernel='linear')`, fit on train features,
  predict test; `metrics.accuracy_score(y_test, y_pred)`.
- **Cell 20 (markdown):** "Testing accuracy is 98.70".
- **Cell 21:** accuracy / precision / recall / F1 printout.
- **Cells 22–24:** confusion-matrix plot + print.
- **Cells 25–34:** save the SVM with pickle; single-image demo (loads a
  `no` image, predicts "No tumor detected").

**Important note on the source file:** the downloaded `.ipynb` has **0
stored outputs**, so no accuracy can be read from the file itself — the
98.70% figure comes from the source's markdown cell (cell 20) and the
Kaggle page title, not from an executed output in the file. The Kaggle
page also records a 47.6-second successful run.

**The 2,065 vs 253 gap.** The source's 2,065 images are augmented versions
of the 253 originals, stored on the author's Google Drive
(`augmented_data/yes|no`) and not attached to the kernel. They cannot be
downloaded. This reproduction therefore uses the 253 original images from
the attached dataset. Any comparison with 98.7% must carry that caveat:
different data (originals vs augmented), different n (test 76 vs ~620),
different features (HOG vs VGG16).

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Brain MRI Images for Brain Tumor Detection |
| Kaggle slug used | `navoneel/brain-mri-images-for-brain-tumor-detection` |
| Local copy in this repo | `data/brain_tumor_dataset/` (253 images, 8.8 MB) |
| Images | **253** — yes (tumor) **155 (61.26%)**, no (no tumor) **98 (38.74%)** |
| Majority-class baseline | Always predicting "yes": **0.6126** |
| File formats | JPG 245, JPEG 6, PNG 2 |
| Unique images (md5) | **228 of 253** — 22 duplicate groups, 25 extra duplicate files (see EDA 20) |
| Distinct image sizes (h×w) | **184** — most common 225×225 (18 images), then 630×630 (10) |
| Height range | yes 173–1427 (mean 413.7); no 168–1080 (mean 342.2) |
| Width range | yes 178–1275 (mean 361.2); no 150–1920 (mean 343.2) |
| File size | yes mean 31.4 KB (max 298.0); no mean 36.7 KB (max 710.8) |
| Splits used in this repo (seed 42, stratified) | train **177** (yes 108, no 69) / test **76** (yes 47, no 29) — 70/30, matching the source's `test_size=0.3` |

**Zip layout quirk.** The downloaded zip contains the same 253 images
twice: once as top-level `yes/` + `no/` folders and once as
`brain_tumor_dataset/yes|no/`. The two copies are byte-identical (identical
md5 sets). The duplicate top-level copy was removed; this repo keeps only
`data/brain_tumor_dataset/` as the canonical copy, and every count in this
report is over those 253 files.

**Preprocessing (same as the source, renamed):** the source's
`crop_brain_contour` is reproduced as `brain_crop` — grayscale, Gaussian
blur (5×5), binary threshold at 45, erode/dilate ×2, largest contour,
crop to its bounding box. The crop keeps on average **78.5%** of the area
for yes images and **59.0%** for no images (EDA 14). Cropped images are
resized to 224×224 RGB for the (conditional) VGG16 path and to 128×128
grayscale for HOG.

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line. Every cell produces a real output
(table or chart). All EDA cells work on copies of the data (`inv_df`,
`dim_df`, `gray_df`, `crop_df`), so they cannot change the training data or
the results. Sample images are drawn with the fixed seed 42.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Inventory shape, columns, dtypes | Shape, columns, dtypes | (253, 8): file, label, code, ext, file_kb, md5, path |
| 2 | First 10 inventory rows | `head(10)` | First rows are `no` files (`1 no.jpeg`, `10 no.jpg`, …) |
| 3 | Last 10 inventory rows | `tail(10)` | Last rows are `yes` files (`Y91.jpg` … `Y96.jpg`) |
| 4 | File extensions | Extension counts | JPG 245, JPEG 6, PNG 2 |
| 5 | Class counts and % + bar chart | Counts, % | yes 155 (61.26%), no 98 (38.74%) |
| 6 | Binary balance | Counts, ratio, baseline | yes:no = 1.582; majority baseline 0.6126 |
| 7 | Sample image grid 4×4 | 8 yes + 8 no images | Real MRI slices; tumor images show bright masses, no-tumor slices are darker and emptier |
| 8 | Original image dimensions | Height × width counts | 184 distinct sizes; most common 225×225 (n=18) |
| 9 | Size stats per class | Min/max/mean height, width, KB | yes taller on average (413.7 vs 342.2 px) |
| 10 | File size (KB) per class + boxplot | Mean/std/min/max per class | no mean 36.7 KB (max 710.8 — one very large file); yes mean 31.4 KB |
| 11 | Mean intensity per class (all images, 128×128) | Bar chart | yes 70.46 vs no 52.06 |
| 12 | Intensity histograms per class | 2 histograms | yes distribution shifted right; heavy overlap |
| 13 | Crop before/after | Side-by-side images | Cropping removes black borders/scan text, keeps the brain |
| 14 | Crop coverage (kept fraction) | Mean ± std per class | yes 0.785 ± 0.152, no 0.590 ± 0.151; 32 images keep <50%, 13 keep 100% |
| 15 | Mean image per class | 2 mean images | Class means show the same head layout, yes brighter in the centre |
| 16 | Std image per class | 2 std images | Variation concentrates in the brain region, not the background |
| 17 | Intensity stats table per class | Mean/std/max/min | yes mean 70.46 ± 21.50, std 58.29; no mean 52.06 ± 20.91, std 52.41; pixels span 0–255 |
| 18 | RGB channel means per class | R/G/B means + chart | no R 52.05 G 52.06 B 52.10; yes R 70.39 G 70.48 B 70.49 — channels are nearly equal |
| 19 | Intensity percentiles per class | p5/p25/p50/p75/p95 | yes p50 66.57, no p50 49.29; yes p95 108.64, no p95 86.17 |
| 20 | Duplicates | Filename and md5 duplicates | **25 extra duplicate files** (228 unique md5 of 253); one group has 4 copies (`Y30/Y38/Y54/Y70.jpg`) |
| 21 | Yes sample grid | 8 tumor images | Bright masses visible in most; some slices look near-normal |
| 22 | No sample grid | 8 no-tumor images | Darker, sparser slices |
| 23 | Aspect ratio | Width/height per class | yes mean 0.868, no mean 0.999; 45 of 253 are square |
| 24 | Grayscale vs colour check | Mean abs channel differences | **235 of 253 images are effectively grayscale** (all channel diffs < 1.0) |
| 25 | Filename patterns | Prefix counts by class | yes: `Y` ×155; no: `no` ×72, `N` ×14, `No` ×12 |
| 26 | Pixel distribution of cropped images | Histograms, yes vs no | Cropped yes pixels mean 85.5 (std 59.6); no mean 78.0 (std 53.8) |
| 27 | Brightness by class + t-test | Boxplot, Welch t-test | yes 70.46 vs no 52.06, **t = 6.743, p < 0.0001** |
| 28 | Contrast by class + t-test | Boxplot, Welch t-test | yes std 58.29 vs no 52.41, **t = 3.670, p = 0.0003** |
| 29 | Class-signal summary | Means table + note | Brightness/contrast differ significantly but overlap heavily — no threshold separates the classes |
| 30 | EDA summary table | Totals, classes, duplicates, splits | 253 images, 228 unique, 184 sizes, train 177 / test 76 |

**Main EDA conclusions:** the classes are imbalanced toward tumor
(61.3% yes); images vary wildly in size (184 distinct dimensions, heights
168–1427 px), so resizing is mandatory; the brain-crop keeps far less of
no-tumor images (59% vs 79% of area), which is itself a weak signal; tumor
images are significantly brighter (mean 70.46 vs 52.06, p < 0.0001) and
slightly higher-contrast, but the distributions overlap so much that no
brightness threshold can classify them; 235 of 253 images are effectively
grayscale despite being stored as 3-channel files; and the dataset contains
25 byte-identical duplicate files, which were kept (as in the source) but
can leak across the split (see Limitations §8).

---

## 4. Models

### 4.1 What was attempted for VGG16 (and why it did not run)

The source pipeline is frozen-VGG16 (ImageNet) features + linear SVM.
This environment (`~/workspace/venv_nb`, Python 3.12.3) has **no
TensorFlow and no PyTorch**, and no VGG16 weights on disk. An install was
attempted (`pip install tensorflow-cpu` into `venv_nb`, ~14 min): it
failed with `OSError: [Errno 122] Disk quota exceeded`, and the partially
installed dependencies (protobuf, libclang, flatbuffers, termcolor, wrapt,
namex) were removed again afterwards. The 528 MB VGG16 weights file was
not downloaded (the proxy runs at ~500 KB/s, so the weights alone would
take ~18 minutes, on top of the failed install). `onnxruntime` is present
in the environment, but no VGG16 ONNX file exists locally either. The
notebook therefore contains the VGG16 path as conditional code: if
`tensorflow` imports, it builds the frozen backbone, extracts 32,768-dim
features and trains the source's linear SVM; in this environment it prints
the skip message and no VGG16 number is claimed anywhere.

### 4.2 The verified run: HOG + SVM (documented substitute)

Because VGG16 could not run locally, the verified model is a handcrafted
feature + SVM pipeline on the **same** 70/30 stratified split (seed 42),
using the source's own brain-crop preprocessing. It is a deliberately
documented substitute, not a claim about VGG16.

| Step | Detail |
|---|---|
| Preprocessing | Source's brain-crop (`brain_crop`), resize to 128×128 grayscale |
| Features | HOG — 9 orientations, 16×16 pixels per cell, 2×2 cells per block → **1,764 dims** per image |
| Scaling | `StandardScaler`, fit on train only |
| Classifiers | `SVC(kernel='linear', C=1.0)` and `SVC(kernel='rbf', C=1.0)`, seed 42 |
| Split | 70/30 stratified, seed 42 → train 177 (yes 108, no 69), test 76 (yes 47, no 29) |
| Validation | 5-fold CV (StratifiedKFold, shuffle, seed 42) for the RBF model |

Feature checks: HOG matrix (253, 1,764); no NaN/inf (the SVMs fit without
error). Full table: `outputs/tables/hog_feature_summary.csv`.

---

## 5. Results — claimed vs reproduced

> **⚠️ Read this table carefully.** The source claim (98.70%) and the
> reproduced numbers below were measured on **different data with
> different features**: the claim is VGG16 features on 2,065 augmented
> images (test n ≈ 620, no seed); the reproduction is HOG features on the
> 253 original images (test n = 76, seed 42). The gap below is therefore
> **not** evidence that the source's VGG16 number is wrong — it is
> evidence about what a handcrafted HOG+SVM achieves on the small original
> set. The VGG16 claim remains unverified either way.

| Model | Claimed accuracy (source) | Reproduced accuracy (this run) | Train accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| VGG16 frozen + linear SVM (source pipeline) | **0.9870** (test, n ≈ 620, augmented) | **not run locally** — no TensorFlow; no number claimed | — | — | — | — | — |
| HOG + RBF SVM (verified run) | — | **0.8289** (test, n = 76) | 0.9774 | 0.8269 | 0.9149 | 0.8687 | 0.8944 |
| HOG + linear SVM (verified run) | — | **0.7632** (test, n = 76) | 1.0000 | 0.8372 | 0.7660 | 0.8000 | 0.8070 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** the RBF SVM is the better verified model (test 0.8289
vs 0.7632, ROC-AUC 0.8944 vs 0.8070). The linear SVM fits the training set
perfectly (train 1.0000) yet tests worse — with 1,764 features and only 177
training images it memorises the training set. The RBF model also overfits
(train 0.9774 vs test 0.8289), but less badly. Both models beat the
majority-class baseline (0.6126) by a wide margin, and the 5-fold CV
accuracy (0.8536) agrees with the hold-out test (0.8289), so the test
number is not a lucky split. The honest summary is: on the 253 original
images, a handcrafted-feature SVM reaches the low-to-mid 80s; whether the
source's VGG16 features reach 98.7% on the augmented set could not be
checked here.

**Per-class test results (n = 76: yes 47, no 29)**

HOG + RBF SVM:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no | 0.8333 | 0.6897 | 0.7547 | 29 |
| yes | 0.8269 | 0.9149 | 0.8687 | 47 |

HOG + linear SVM:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no | 0.6667 | 0.7586 | 0.7097 | 29 |
| yes | 0.8372 | 0.7660 | 0.8000 | 47 |

Full tables: `outputs/tables/classification_report_hog_rbf.csv`,
`outputs/tables/classification_report_hog_linear.csv`.

---

## 6. Model validation

### 6.1 5-fold cross-validation (full data, n = 253)

StratifiedKFold, 5 splits, shuffle, seed 42, HOG + RBF SVM pipeline.
Full table: `outputs/tables/cv_table.csv`.

| Model | CV accuracy mean ± std | CV accuracy scores | CV F1 mean ± std |
|---|---|---|---|
| HOG + RBF SVM | **0.8536 ± 0.0273** | 0.8431, 0.8431, 0.9020, 0.8600, 0.8200 | 0.8843 ± 0.0229 |

**Reading:** CV accuracy (0.8536) is close to the hold-out test accuracy
(0.8289) and the fold spread is small (±0.0273), so the RBF result is
stable, not a lucky split. No CV was run for the linear SVM (it already
shows train 1.0000 — its problem is overfitting, not split luck).

### 6.2 Confusion matrices (test set, n = 76; rows = true, columns = predicted)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| HOG + RBF SVM | [[20, 9], [4, 43]] |
| HOG + linear SVM | [[22, 7], [11, 36]] |

Chart: `outputs/figures/confusion_matrices.png`.

**Error pattern:** the RBF model misses only 4 of 47 tumor cases (recall
0.9149) but calls 9 of 29 healthy scans tumors — it errs toward
over-diagnosis. The linear model is more balanced in its errors (7 false
positives, 11 false negatives) but worse overall. For a screening tool the
RBF model's high tumor recall is the better failure mode, though 9 false
positives out of 29 healthy scans is still far from clinical use.

### 6.3 ROC-AUC (test set, n = 76)

| Model | ROC-AUC |
|---|---|
| HOG + RBF SVM | **0.8944** |
| HOG + linear SVM | 0.8070 |

Chart: `outputs/figures/roc_curves.png`. Both models are clearly better
than chance (0.5); the RBF kernel dominates the ROC curve.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (17 files)

| File | Content |
|---|---|
| `eda05_class_balance.png` | Class counts bar chart (155 vs 98) |
| `eda07_sample_grid.png` | 4×4 sample images (8 yes, 8 no) |
| `eda10_filekb_boxplot.png` | File size (KB) boxplot per class |
| `eda11_intensity_by_class.png` | Mean intensity bar chart per class |
| `eda12_intensity_histograms.png` | Intensity histograms per class |
| `eda13_crop_before_after.png` | Brain-crop before/after (4 examples) |
| `eda15_mean_images.png` | Mean image per class |
| `eda16_std_images.png` | Std image per class |
| `eda18_rgb_channels.png` | RGB channel means per class |
| `eda21_yes_grid.png` | 8 tumor sample images |
| `eda22_no_grid.png` | 8 no-tumor sample images |
| `eda23_aspect_ratio.png` | Aspect-ratio distribution per class |
| `eda26_pixel_hist.png` | Cropped pixel-value histograms per class |
| `eda27_brightness_boxplot.png` | Brightness (mean intensity) boxplot per class |
| `eda28_contrast_boxplot.png` | Contrast (std intensity) boxplot per class |
| `confusion_matrices.png` | Confusion matrices, both HOG models |
| `roc_curves.png` | ROC curves, both HOG models |

### Tables — `outputs/tables/` (21 files)

| File | Content |
|---|---|
| `eda01_inventory.csv` | Inventory of all 253 files (label, ext, KB, md5) |
| `eda05_class_counts.csv` | Class counts and percentages |
| `eda08_image_dimensions.csv` | Original height × width counts (184 distinct sizes) |
| `eda09_size_by_class.csv` | Height/width/file-size describe() per class |
| `eda10_filekb_by_class.csv` | File-size (KB) descriptive statistics per class |
| `eda11_intensity_by_class.csv` | Mean/std intensity per class (128×128) |
| `eda14_crop_coverage.csv` | Brain-crop kept-fraction statistics per class |
| `eda17_intensity_stats.csv` | Intensity mean/std/max/min per class |
| `eda18_rgb_channel_means.csv` | R/G/B channel means per class |
| `eda19_intensity_percentiles.csv` | Intensity p5/p25/p50/p75/p95 per class |
| `eda20_duplicates.csv` | The 22 md5 duplicate groups (25 extra files) |
| `eda23_aspect_ratio.csv` | Aspect-ratio statistics per class |
| `eda24_channel_diffs.csv` | Mean abs RGB channel differences per class |
| `eda25_filename_prefixes.csv` | Filename prefix counts by class |
| `eda29_class_signal_summary.csv` | Mean intensity/contrast per class |
| `eda30_summary.csv` | EDA summary (totals, classes, duplicates, splits) |
| `hog_feature_summary.csv` | HOG dimensions and split sizes |
| `model_comparison.csv` | Train/test accuracy, precision, recall, F1, ROC-AUC — both models |
| `cv_table.csv` | 5-fold CV accuracy and F1 (HOG + RBF SVM) |
| `classification_report_hog_rbf.csv` | Per-class precision/recall/F1, HOG + RBF SVM (test n=76) |
| `classification_report_hog_linear.csv` | Per-class precision/recall/F1, HOG + linear SVM (test n=76) |

### Models — `outputs/models/` (4 files)

| File | Content |
|---|---|
| `hog_features.npz` | HOG features (train 177×1,764, test 76×1,764) |
| `scaler_hog.joblib` | StandardScaler fit on the HOG training set |
| `svm_hog_rbf.joblib` | HOG + RBF SVM (C=1.0) — the best verified model |
| `svm_hog_linear.joblib` | HOG + linear SVM (C=1.0) |

### Other files in this folder

| File | Content |
|---|---|
| `brain-tumor-vgg16-svm-98-7.ipynb` | **The new notebook** — 43 code cells, 0 markdown cells, executed, no errors |
| `vgg16-svm-with-98-7-test-accuracy.ipynb` | **Not in this folder** — the original Kaggle notebook is in `../_source-archive/14-brain-tumor-vgg16-svm-98-7/` for audit only |
| `data/brain_tumor_dataset/` | The dataset (253 JPG/JPEG/PNG images, 8.8 MB, yes/no folders) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The VGG16 claim was not reproduced.** No TensorFlow in the
   environment, and the `tensorflow-cpu` install failed on disk quota, so
   the source's frozen-VGG16 + linear SVM pipeline never ran here. The
   98.7% figure is neither confirmed nor refuted by this repo.
2. **Different data from the claim.** The source's 98.7% was measured on
   2,065 augmented images on Google Drive (unavailable); this run uses
   the 253 originals (test n = 76 vs ~620). A single test image is worth
   1.3 percentage points at n = 76, so small-n noise alone is large.
3. **Different features.** HOG is a handcrafted gradient histogram, not
   learned VGG16 features. The HOG numbers (82.9% RBF) say nothing about
   what VGG16 features would score on the same 253 images.
4. **Small dataset.** 253 images (177 train) with 1,764 HOG features:
   the linear SVM memorises the training set (train 1.0000). Results
   would move with a different split — see the CV in §6.1.
5. **Duplicate images.** 25 files are byte-identical duplicates of
   another file. They were kept (the source keeps them), but a duplicated
   pair can land on opposite sides of the split and inflate the score.
   Deduplication to 228 unique images would be the stricter rerun.
6. **No patient IDs.** The dataset carries no patient or scan-session
   information, so the split is by image, not by patient — near-identical
   slices from one patient can sit on both sides of the split.
7. **Source split is not reproducible.** The source sets no
   `random_state`, so even the source's own 98.7% cannot be re-run exactly
   from its code; this repo uses a seeded stratified 70/30 split instead.
8. **Single centre, no external test set.** All results are hold-outs
   from the same small collection; no separate hospital or population was
   used to check the model.
9. **Disk-quota environment.** Two notebook executions failed mid-run
   with "Disk quota exceeded" before the successful run; the TensorFlow
   install failed the same way. The home directory was at ~123 GB used
   at the time — freeing ~157 MB of download caches (`~/.cache/torch`,
   `~/.cache/huggingface`) let the final run complete. Anyone re-running
   this should check free quota first.
10. **Not a medical device.** This is a learning / portfolio notebook. It
    must not be used to diagnose brain tumors or to make treatment
    decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 14-brain-tumor-vgg16-svm-98-7

# 2. Download the dataset (about 15 MB) if data/ is empty
~/workspace/venv_nb/bin/kaggle datasets download \
  -d navoneel/brain-mri-images-for-brain-tumor-detection -p data --unzip
# NOTE: the zip contains the images twice (top-level yes/no AND
# brain_tumor_dataset/yes/no). Keep only data/brain_tumor_dataset/.

# 3. Use the project Python environment
#    (scikit-learn, pandas, scipy, scikit-image, opencv, matplotlib, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  brain-tumor-vgg16-svm-98-7.ipynb \
  --output brain-tumor-vgg16-svm-98-7.ipynb \
  --ExecutePreprocessor.timeout=1800
```

The notebook expects `data/brain_tumor_dataset/` with the two class
folders (`yes`, `no`). If TensorFlow is installed in the environment, the
VGG16 cells run the source pipeline (frozen ImageNet VGG16, 224×224,
linear SVM) in addition to HOG+SVM; without it, they print the skip
message and the HOG+SVM run is the verified result. Running it regenerates
all files under `outputs/figures/`, `outputs/tables/` and
`outputs/models/`. Runtime for the verified run was **11 minutes 21
seconds** (29 Nov 2026) — most of it is re-reading the 253 images across
the 30 EDA cells; the HOG extraction and both SVM fits take under a
minute combined.

Environment used for the verified run: Python 3.12.3; numpy 2.5.5;
scikit-learn 1.9.1; pandas 3.1.1; scipy 1.18.1; scikit-image 0.26.0;
opencv-python-headless 5.1.0; Pillow 13.0.0; matplotlib 3.11.2;
seaborn 0.13.2. **TensorFlow: not installed** (install failed on disk
quota — see §4.1).

**Run history (for reproducibility):** the first execution attempt failed
at EDA 14 and the second at EDA 17, both with `OSError: [Errno 122] Disk
quota exceeded` while writing small CSVs; ~157 MB of download caches were
then cleared and the third run completed cleanly (exit code 0, 43 cells,
0 errors, 0 cells without output).

---

## 10. License / attribution

- **Source notebook** (harshada sawant51 / harshadasawant51, Kaggle,
  published 2021-06-10): Apache License 2.0. Source:
  https://www.kaggle.com/code/harshadasawant51/vgg16-svm-with-98-7-test-accuracy?scriptVersionId=65398192
- **Dataset:** Brain MRI Images for Brain Tumor Detection, Kaggle
  `navoneel/brain-mri-images-for-brain-tumor-detection` (public dataset).
- **This reproduction, EDA, HOG+SVM verified run, validation and report:**
  new work for the GitHub 200-notebooks project, released under the same
  Apache 2.0 terms as the source notebook. If you reuse this notebook,
  please credit the original Kaggle author (harshada sawant51) and link
  the source notebook above.
