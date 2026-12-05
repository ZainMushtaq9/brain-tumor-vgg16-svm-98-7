# Brain Tumour Detection from MRI: Hand-Crafted HOG, DCT and LBP Features with SVM

## 1. Title

Brain Tumour Detection from MRI: Brain-Crop, 1,804 Hand-Crafted HOG, DCT and LBP Features, md5 Deduplication and an RBF-SVM

## 2. Abstract

This project detects brain tumours from MRI slices — 253 files in `yes/` (155) and `no/` (98) folders. Two facts shape the whole notebook. First, 25 of the 253 files are byte-duplicates of other files (22 duplicate groups, largest 4 copies), so a random split would put identical images on both sides; the files are deduplicated by md5 hash before splitting, leaving 228 unique images (141 tumour, 87 no tumour). Second, despite the folder name, the executed pipeline uses **no pretrained network**: each image is described by 1,804 hand-crafted features (HOG, DCT band energies, LBP texture, intensity, colour, a tumour-candidate mask fraction and a brain-crop coverage fraction), and seven models are compared on a stratified 70/30 split.

The best model by macro-F1 is the plain RBF-SVM: test accuracy **0.8406**, macro-F1 **0.8289**, tumour recall 0.8837, no-tumour recall 0.7692, CV accuracy 0.8492. The explicit leak check shows the duplicates did not inflate this result (same model: 0.8158 with duplicates kept, 0.8261 deduped) — but the check is run and reported either way, because duplicates straddling a split are exactly how inflated scores happen. The quality-gate verdict is ceiling-limited: train accuracy 0.9748 against test 0.8406 (gap 0.1343) on 69 test images, with HOG carrying 96.32% of the Random Forest importance.

## 3. Gap

Two problems sit in this dataset and in how it is usually handled. First, the duplicates: 25 of 253 files are exact copies, and a naive random split scatters them across train and test, so the model is partly tested on images it has already seen. Most notebooks never hash the files, so they never know. Second, the naming: the folder is labelled as a VGG16 project, but the executed notebook extracts hand-crafted features and never loads a pretrained network — a reader who trusts the label would misunderstand what was actually done and what the 0.8406 measures.

What was missing was a notebook that deduplicates by content hash before splitting, runs the with-duplicates vs deduped comparison explicitly, and reports the pipeline as it actually ran — hand-crafted features and SVM, no pretrained network — with the naming mismatch stated in the open.

## 4. Innovation

- **md5 deduplication before the split.** Every file is hashed; 253 files collapse to 228 unique images (25 extra copies removed, 22 duplicate groups, largest group 4 copies). The split is drawn on the deduplicated set, so no identical image can appear on both sides.
- **Explicit leak check.** The same model (SVM + PCA50) is scored with duplicates kept (test accuracy 0.8158, n=76) and deduped (0.8261, n=69). The difference is the size of the duplicate-leak inflation — here it is negative, and that null result is reported rather than dropped.
- **Brain-crop preprocessing.** Each slice is cropped to the largest contour (Gaussian blur, threshold 45, erode/dilate, bounding box) before features are extracted; the crop coverage itself becomes a feature — and it is the single most label-correlated interpretable feature (r = 0.5322), because tumours change the detected brain area.
- **1,804 hand-crafted features, honestly labelled.** HOG (1,764), DCT zigzag bands (17), LBP histogram (10), intensity (4), colour (7), tumour-candidate mask fraction and crop fraction (2). No pretrained network is used, and the report says so.
- **Feature-family importance.** Random Forest importance is summed by family: HOG 0.9632, intensity+colour 0.0168, DCT 0.0156, LBP 0.0044 — the shape features do essentially all the work.

## 5. Methodology

1. **Locate** the local folder `data/brain_tumor_dataset` with `yes/` and `no/` subfolders.
2. **Load the feature cache** `features.csv` (253 rows × 1,807 columns: file, md5, label + 1,804 features) when present; otherwise extract features from the images with checkpointing.
3. **Explore:** class counts (yes 155, no 98), majority baseline 0.6126, md5 duplicate analysis (228 unique of 253), mean intensity and crop coverage per class, class-count/intensity/crop panels, intensity histograms, sample images.
4. **Check correlations** of the 13 interpretable features with the tumour label (crop_frac 0.5322 highest).
5. **Deduplicate** by md5, keeping the first copy: 228 images (yes 141, no 87); feature matrix 228 × 1,804, 0 NaN, 0 infinite.
6. **Split** stratified 70/30 with `random_state=42`: train 159 images (98 tumour), test 69 images (43 tumour).
7. **Train** seven models: RBF-SVM, RBF-SVM + PCA50, linear SVM, logistic regression + PCA50, Random Forest (300 trees), XGBoost (300 trees, depth 3); plus a grid-searched RBF-SVM + PCA50 (C 0.1/1/10 × gamma scale/0.01, best C=1, gamma=scale, inner CV macro-F1 0.8297).
8. **Validate** with 5-fold stratified cross-validation on the training images only, scoring accuracy and macro-F1.
9. **Run the leak check:** the same SVM + PCA50 pipeline on the with-duplicates split (253 files) vs the deduped split (228 images).
10. **Evaluate** on the 69 held-out test images: accuracy, precision, tumour/no-tumour recall, macro-F1, ROC-AUC where the model gives probabilities, classification report, ROC curves, confusion matrix and feature importance. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the brain MRI tumour-detection image set (`brain_tumor_dataset`, `yes/` and `no/` folders) — factual provenance only; no external notebook or author is referenced here. The image files are **not** shipped in the repository; the figures in this report are the notebook's own plots.

| Item | Value |
|---|---|
| Files total | 253 (yes 155, no 98) |
| Unique images by md5 | 228 of 253 (25 extra duplicate files) |
| Duplicate groups | 22, largest group 4 copies |
| Images after md5 dedupe | 228 (yes 141, no 87) |
| Majority baseline (always yes) | 0.6126 |
| Features per image | 1,804 (HOG 1,764, DCT 17, LBP 10, intensity 4, colour 7, mask + crop 2) |
| Feature cache | `features.csv`, 253 rows × 1,807 columns |
| NaN / infinite values | 0 / 0 |
| Train images | 159 (98 tumour) |
| Test images | 69 (43 tumour) |

Mean intensity (128×128 cropped): no tumour 77.96 ± 47.87, tumour 85.47 ± 54.55. Brain-crop coverage: no tumour 0.590 ± 0.151, tumour 0.785 ± 0.152. Overall feature means: intensity 82.56 ± 18.72, mask fraction 0.343 ± 0.079, crop fraction 0.710 ± 0.179.

![Class counts, mean intensity and brain-crop coverage by class](figures/eda-panels.png)

![Mean intensity histograms by class](figures/mean-intensity-histograms.png)

![Sample images, 4 tumour + 4 no tumour](figures/sample-images.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (5-fold, training images only)

| Model | CV accuracy | CV F1 (macro) | CV F1 std |
|---|---|---|---|
| SVM (RBF) | 0.8492 | 0.8341 | 0.0456 |
| SVM (RBF) + PCA50 | 0.8367 | 0.8297 | 0.0540 |
| SVM (RBF) + PCA50, tuned | 0.8367 | 0.8297 | 0.0540 |
| SVM (linear) | 0.8115 | 0.8026 | 0.0703 |
| Logistic Regression + PCA50 | 0.7988 | 0.7908 | 0.0425 |
| Random Forest | 0.8046 | 0.7767 | 0.0429 |
| XGBoost | 0.7734 | 0.7471 | 0.0420 |

Tuned SVM grid search: best params C=1, gamma=scale; inner CV macro-F1 0.8297 (identical to the untuned PCA50 model — the grid found the defaults).

### Test set (n = 69; 43 tumour)

| Model | Train accuracy | CV accuracy | Test accuracy | Precision | Recall (tumour) | Recall (no tumour) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| SVM (RBF) | 0.9748 | 0.8492 | 0.8406 | 0.8636 | 0.8837 | 0.7692 | 0.8289 | — |
| SVM (RBF) + PCA50 | 0.9434 | 0.8367 | 0.8261 | 0.8780 | 0.8372 | 0.8077 | 0.8175 | — |
| SVM (RBF) + PCA50, tuned | 0.9434 | 0.8367 | 0.8261 | 0.8780 | 0.8372 | 0.8077 | 0.8175 | — |
| Random Forest | 1.0000 | 0.8046 | 0.8116 | 0.8125 | 0.9070 | 0.6538 | 0.7903 | 0.8877 |
| XGBoost | 1.0000 | 0.7734 | 0.7971 | 0.8222 | 0.8605 | 0.6923 | 0.7805 | 0.8998 |
| SVM (linear) | 1.0000 | 0.8115 | 0.7391 | 0.8205 | 0.7442 | 0.7308 | 0.7295 | — |
| Logistic Regression + PCA50 | 0.9748 | 0.7988 | 0.7101 | 0.7674 | 0.7674 | 0.6154 | 0.6914 | 0.8095 |

Best model on macro-F1: **SVM (RBF)**. ROC-AUC is blank for the SVM and linear models because plain SVC gives no probabilities. XGBoost has the best ROC-AUC (0.8998) but a lower macro-F1 (0.7805) than the SVM.

### Classification report — SVM (RBF), test set (n = 69)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| no tumour | 0.8000 | 0.7692 | 0.7843 | 26 |
| tumour | 0.8636 | 0.8837 | 0.8736 | 43 |
| **Accuracy** | | | **0.8406** | **69** |
| Macro avg | 0.8318 | 0.8265 | 0.8289 | 69 |
| Weighted avg | 0.8397 | 0.8406 | 0.8399 | 69 |

### Duplicate-leak check (same model: SVM + PCA50)

| Split | Test accuracy | Test n |
|---|---|---|
| With duplicates kept (253 files) | 0.8158 | 76 |
| Deduped (228 images) | 0.8261 | 69 |

The duplicates did not inflate the score here — the with-duplicates accuracy is lower — but the check is the point: without it, there is no way to know.

![ROC curves and confusion matrix — SVM (RBF)](figures/roc-confusion.png)

### Feature importance (Random Forest, top 15)

hog_593 0.0102, crop_frac 0.0079, hog_607 0.0077, hog_868 0.0065, hog_841 0.0059, hog_603 0.0056, hog_635 0.0056, hog_634 0.0054, hog_739 0.0052, hog_592 0.0051, hog_633 0.0049, hog_924 0.0048, hog_1072 0.0046, hog_712 0.0046, dct_band_0 0.0044.

Importance by feature family: HOG 0.9632, intensity+colour 0.0168, DCT 0.0156, LBP 0.0044.

![Random Forest feature importance (top 15)](figures/feature-importance-rf.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 159 training images. SVM (RBF) leads on CV accuracy (0.8492) and CV macro-F1 (0.8341); its test accuracy (0.8406) sits within 0.01 of CV, so the test result is not a lucky split.
- **Train/test gap:** SVM (RBF) train 0.9748 vs test 0.8406 (gap 0.1343); Random Forest 1.0000 vs 0.8116 (gap 0.1884); XGBoost 1.0000 vs 0.7971 (gap 0.2029); linear SVM 1.0000 vs 0.7391 (gap 0.2609). The trees and the linear SVM memorise the training images; the RBF-SVM's gap is the smallest.
- **Overfit / underfit verdict:** ceiling-limited for the best model, with an overfitting warning attached: the 0.1343 train–test gap and the 1.0000 train accuracy of the tree models show the 159-image training set is small enough to memorise, and the 69-image test set is small enough that one image is 1.45 points of accuracy. The models are limited by the data, not by the training — but the gap is large enough that the 0.8406 should be read with its confidence interval in mind.
- **Naming correction:** the working folder is labelled as a VGG16 project, but the executed notebook extracts hand-crafted features and never loads a pretrained network. The 0.8406 in this report is a hand-crafted-feature result, and the title above says so. A VGG16-embedding comparison is listed in the future plan as work not yet done.
- **Data quality:** 0 missing and 0 infinite feature values; 25 byte-duplicate files found by md5 and removed before the split.

## 9. Final prediction demo

The last notebook cell runs the best model (SVM, RBF) live on the first 3 held-out test images:

| Test image | File | True | Predicted | Verdict |
|---|---|---|---|---|
| 1 | 23 no.jpg | no tumour | no tumour | CORRECT |
| 2 | no 3.jpg | no tumour | no tumour | CORRECT |
| 3 | No18.jpg | no tumour | no tumour | CORRECT |

**Correct: 3 / 3.** (All three of the first test images in split order are no-tumour cases, so this demo checks the model on three consecutive no-tumour images — it does not test a tumour case.)

## 10. Future plan

1. **More images:** 228 unique images is the binding limit — a larger set would shrink the train–test gap and tighten every metric.
2. **VGG16 comparison, actually run:** extract VGG16 embeddings for the same 228 images and compare against the hand-crafted features on the same split, so the folder's label becomes a result instead of a mismatch.
3. **Probability estimates:** use a calibrated SVM or Platt scaling so ROC-AUC can be reported for the best model, not only for the trees.
4. **Cross-validation on the deduped set:** the CV folds already use deduped training images; repeat the leak check under CV to confirm the finding.
5. **Feature pruning:** drop the low-importance HOG components (HOG carries 96.32% of importance, spread over 1,764 features) and re-check CV and test accuracy.
6. **External check:** validate the same pipeline on a second brain-MRI set before any screening claim.

## 11. References

- Brain MRI tumour-detection image set (`brain_tumor_dataset`, `yes/` and `no/` folders, 253 files, 228 unique images). (Data provenance; the image files are not shipped in this repository.)
- Scikit-learn — SVC with grid search, StandardScaler, PCA, StratifiedKFold cross-validation, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- OpenCV, scikit-image, SciPy — brain-crop, HOG, LBP, DCT and adaptive histogram equalisation.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `14-brain-tumor-vgg16-svm-github.ipynb` — 31 code cells, all executed with stored outputs (execution counts 1–31, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed:** the image folder `data/brain_tumor_dataset` (yes/ + no/) — **not shipped in the repository**; place it under `data/` next to the notebook to rerun the image-loading cells. The cached feature table `features.csv` (253 rows × 1,807 columns) is in the working folder and is loaded directly when present.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, Pillow, OpenCV, scikit-image, SciPy, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, PCA, the models and the CV folds, so a rerun gives the same numbers.
- **Split rule (exact):** md5 dedupe first (253 → 228 unique images), then a stratified 70/30 split, `random_state=42`. Train 159 images (98 tumour), test 69 images (43 tumour).
- **Expected outputs:** SVM (RBF) test accuracy 0.8406, macro-F1 0.8289, CV accuracy 0.8492; leak check 0.8158 with duplicates vs 0.8261 deduped; quality-gate verdict `ceiling-limited`; final demo 3/3 CORRECT (all three no-tumour).
- **Naming note:** the notebook file keeps the working folder's name (`14-brain-tumor-vgg16-svm`), but the executed pipeline uses hand-crafted features only — no pretrained network is loaded anywhere in the notebook.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
