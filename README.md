# Brain Tumour Detection from MRI: Hand-Crafted HOG, DCT and LBP Features with SVM

Detect brain tumours from MRI slices (228 unique images after md5 dedupe) with brain-crop preprocessing, 1,804 hand-crafted features per image and an RBF-SVM — reported as it actually ran: no pretrained network is used, despite the folder name.

## Results

| Model | Train accuracy | CV accuracy | Test accuracy | Precision | Recall (tumour) | Recall (no tumour) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| SVM (RBF) | 0.9748 | 0.8492 | 0.8406 | 0.8636 | 0.8837 | 0.7692 | 0.8289 | — |
| SVM (RBF) + PCA50 | 0.9434 | 0.8367 | 0.8261 | 0.8780 | 0.8372 | 0.8077 | 0.8175 | — |
| Random Forest | 1.0000 | 0.8046 | 0.8116 | 0.8125 | 0.9070 | 0.6538 | 0.7903 | 0.8877 |
| XGBoost | 1.0000 | 0.7734 | 0.7971 | 0.8222 | 0.8605 | 0.6923 | 0.7805 | 0.8998 |
| SVM (linear) | 1.0000 | 0.8115 | 0.7391 | 0.8205 | 0.7442 | 0.7308 | 0.7295 | — |
| Logistic Regression + PCA50 | 0.9748 | 0.7988 | 0.7101 | 0.7674 | 0.7674 | 0.6154 | 0.6914 | 0.8095 |

- Test set: **69 held-out images** (43 tumour, 26 no tumour).
- 25 of 253 files are byte-duplicates (22 groups, largest 4 copies) — removed by md5 before the split. Leak check, same model: **0.8158 with duplicates vs 0.8261 deduped** — the duplicates did not inflate the score here, and the check is reported either way.
- Train–test gap for the best model: **0.1343**; quality-gate verdict **ceiling-limited**.
- HOG carries **96.32%** of the Random Forest importance; crop coverage is the most label-correlated interpretable feature (r = 0.5322).
- Final live demo in the notebook: **3/3 CORRECT** — all three demo images are no-tumour cases, stated plainly.

## Data

Brain MRI tumour-detection set: 253 files (yes 155, no 98), 228 unique images after md5 dedupe. 1,804 features per image: HOG 1,764, DCT 17, LBP 10, intensity 4, colour 7, mask + crop fraction 2. Mean intensity: no tumour 77.96, tumour 85.47. Brain-crop coverage: no tumour 0.590, tumour 0.785. The image files are **not** shipped in the repository; the figures below are the notebook's own plots.

![Class counts, mean intensity and brain-crop coverage by class](figures/eda-panels.png)

![Sample images, 4 tumour + 4 no tumour](figures/sample-images.png)

![ROC curves and confusion matrix — SVM (RBF)](figures/roc-confusion.png)

## Files

- `14-brain-tumor-vgg16-svm-github.ipynb` — the full analysis, 31 code cells, executed with stored outputs (0 errors). Loads the cached feature table, deduplicates by md5, trains seven models, runs the leak check, and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: EDA panels, intensity histograms, sample images, ROC/confusion, and Random Forest feature importance.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, Pillow, OpenCV, scikit-image, SciPy, scikit-learn and XGBoost. Place the image folder under `data/brain_tumor_dataset` next to the notebook (not shipped in the repo); the cached `features.csv` (253 rows) in the working folder is loaded directly when present. Run top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
