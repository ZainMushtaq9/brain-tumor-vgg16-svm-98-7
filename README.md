# Brain Tumor Detection — VGG16+SVM (98.7% claimed) / HOG+SVM reproduction

Repo 14 of the GitHub 200-notebooks project.

A reproduction of a Kaggle notebook claiming 98.7% test accuracy with
frozen-VGG16 features + a linear SVM, with a full 30-cell EDA and a
verified HOG+SVM run on the same split. Full detail: [`REPORT.md`](REPORT.md).

> **⚠️ WHAT WAS VERIFIED.** The source's 98.7% was measured on **2,065
> augmented images** on the author's Google Drive (not downloadable).
> This repo runs on the **253 original images** (test n = 76), and
> **VGG16 did not run locally** — no TensorFlow in the environment, and
> the `tensorflow-cpu` install failed with "Disk quota exceeded". The
> verified run is **HOG + SVM: RBF test accuracy 0.8289 (n = 76)**,
> 5-fold CV 0.8536 ± 0.0273. The 98.7% claim is **not reproduced and not
> refuted** — the VGG16 pipeline itself never executed here. The notebook
> contains the VGG16 code path behind an import check, so it runs the
> source pipeline on a machine with TensorFlow installed.

- **Source notebook:** https://www.kaggle.com/code/harshadasawant51/vgg16-svm-with-98-7-test-accuracy?scriptVersionId=65398192
- **Source author:** harshada sawant51 — published 2021-06-10 — License: Apache 2.0
- **Dataset:** Brain MRI Images for Brain Tumor Detection (`navoneel/brain-mri-images-for-brain-tumor-detection`) — 253 images, yes (tumor) 155, no 98; 228 unique md5 (25 duplicate files)
- **Notebook:** `brain-tumor-vgg16-svm-98-7.ipynb` (43 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results — claimed vs reproduced

| Model | Claimed (source) | Reproduced test accuracy | Train accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| VGG16 frozen + linear SVM | **0.9870** (test, n ≈ 620, 2,065 augmented images) | **not run locally** (no TensorFlow) | — | — | — | — | — |
| HOG + RBF SVM | — | **0.8289** (test, n = 76) | 0.9774 | 0.8269 | 0.9149 | 0.8687 | 0.8944 |
| HOG + linear SVM | — | **0.7632** (test, n = 76) | 1.0000 | 0.8372 | 0.7660 | 0.8000 | 0.8070 |

Split: 70/30 stratified, seed 42 (train 177, test 76). Majority-class
baseline: 0.6126. HOG features: 1,764 dims (128×128 gray, 9 orientations,
16×16 cells). The linear SVM memorises the training set (train 1.0000);
the RBF model is the better verified model.

## Sample images

![Sample grid](outputs/figures/eda07_sample_grid.png)

## Class balance

![Class balance](outputs/figures/eda05_class_balance.png)

yes (tumor) 155 (61.26%), no 98 (38.74%). Tumor images are significantly
brighter (mean intensity 70.46 vs 52.06, Welch t = 6.743, p < 0.0001), but
the distributions overlap heavily — no brightness threshold separates them.

## Confusion matrices (test n = 76)

![Confusion matrices](outputs/figures/confusion_matrices.png)

HOG + RBF SVM: [[20, 9], [4, 43]] — misses only 4 of 47 tumor cases.
HOG + linear SVM: [[22, 7], [11, 36]].

## ROC curves

![ROC curves](outputs/figures/roc_curves.png)

## Dataset

Brain MRI Images for Brain Tumor Detection — 253 original MRI slices in
`yes` / `no` folders. 245 JPG, 6 JPEG, 2 PNG; 184 distinct image sizes
(most common 225×225); 235 of 253 images are effectively grayscale. The
downloaded zip contains the images twice (top-level `yes/no` and
`brain_tumor_dataset/yes/no`, byte-identical); only
`data/brain_tumor_dataset/` is kept. Local copy: `data/brain_tumor_dataset/`
(8.8 MB).

## What's inside

- `brain-tumor-vgg16-svm-98-7.ipynb` — clean notebook: 43 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
  source brain-crop preprocessing, conditional VGG16 path + verified HOG+SVM run, validation (CV, confusion matrices, ROC, classification reports)
- `data/brain_tumor_dataset/` — dataset (253 images)
- `outputs/figures/` — 17 PNG charts
- `outputs/tables/` — 21 CSV tables (model comparison, CV, classification reports, EDA summaries, …)
- `outputs/models/` — HOG features + scaler + both SVMs (joblib)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 14-brain-tumor-vgg16-svm-98-7
# download the dataset first if data/ is empty (~15 MB):
~/workspace/venv_nb/bin/kaggle datasets download \
  -d navoneel/brain-mri-images-for-brain-tumor-detection -p data --unzip
# keep only data/brain_tumor_dataset/ (the zip duplicates the images)
# execute (about 11 minutes):
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  brain-tumor-vgg16-svm-98-7.ipynb \
  --output brain-tumor-vgg16-svm-98-7.ipynb \
  --ExecutePreprocessor.timeout=1800
```

With TensorFlow installed, the notebook also runs the source VGG16
pipeline; without it, the VGG16 cells print a skip message and HOG+SVM is
the verified result. Check free disk quota before running — two executions
in this build failed on "Disk quota exceeded" before caches were cleared.

## License / attribution

Source notebook by harshada sawant51, Apache 2.0:
https://www.kaggle.com/code/harshadasawant51/vgg16-svm-with-98-7-test-accuracy?scriptVersionId=65398192

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a medical
diagnosis tool.
