# Chest X-ray classification with LBP and KNN

A C++/OpenCV classifier that sorts chest X-rays into normal and abnormal (COVID-19 or lung opacity). It uses no neural network. Each image goes through a classic image-processing pipeline, the lung region is described with a Local Binary Pattern histogram, and a k-nearest-neighbours vote decides the label.

![Dashboard](plots/dashboard.png)

## Pipeline

1. Median filter (3×3) to remove noise.
2. CLAHE (clip limit 2.0, 8×8 tiles) to bring out contrast inside the lungs.
3. Otsu thresholding followed by a morphological opening to get a rough lung mask.
4. AND of that mask with the lung mask that ships with the dataset, so only lung tissue is kept.
5. Uniform LBP over the masked region: the 58 patterns with at most two bit transitions get their own bin, and everything else shares bin 59. The histogram is normalized.
6. KNN with K = 7 and chi-square distance between histograms.

Each step on one image:

| Original | Median filter | CLAHE |
|---|---|---|
| ![](plots/original_image.png) | ![](plots/median_filter_image.png) | ![](plots/clache_image.png) |
| Otsu | Opening | AND with dataset mask |
| ![](plots/otsu_image.png) | ![](plots/opening_image.png) | ![](plots/bitwise_and_image.png) |

Confusion matrix on the test set:

<img src="plots/confusion_matrix.png" width="420" alt="Confusion matrix">

## Data

The sample is taken from the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database), which provides lung masks with each image:

| Split | Images | Normal (0) | Abnormal (1) |
|---|---|---|---|
| Train | 4000 | 1981 | 2019 (755 COVID, 1264 lung opacity) |
| Test | 1000 | | |

`notebooks/data_format.ipynb` builds the CSVs, and `notebooks/plots.ipynb` makes the figures.

## Running it

Built with Visual Studio and OpenCV on Windows. Open `OpenCVApplication.sln`, make sure OpenCV is on the include and library paths, and run. The program asks for one of two options:

1. Train: extracts LBP features for every training image and writes them to `sample/trained_labels_3.csv`.
2. Evaluate: classifies the test set, prints the confusion matrix and the accuracy.

## References

`paper.pdf` is the paper that inspired the LBP + KNN approach. The slides from the project presentation are in `CHEST X-RAY classification.pptx`.
