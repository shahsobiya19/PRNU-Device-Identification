# PRNU-Based Device Identification

A Python image-forensics and machine-learning project that extracts PRNU-related noise residuals and statistical/GLCM texture features from grayscale images, then evaluates machine-learning classifiers using the supplied merged feature dataset.

## Project contents

- `src/feature_extraction.py` — loads grayscale images, resizes them to 512 × 512, estimates a noise residual using wavelet denoising, extracts six statistical/GLCM features, and writes a feature CSV.
- `src/merge_features.py` — combines CSV feature files from a folder into `merged_output.csv`.
- `src/model_evaluation.py` — evaluates KNN, SVM, Gaussian Naive Bayes, Decision Tree, Random Forest, AdaBoost, and optional XGBoost using stratified five-fold cross-validation.
- `data/merged_output.csv` — the merged feature dataset supplied with this project (3,883 rows and 13 columns).

## Extracted features

Mean, standard deviation, energy, GLCM contrast, GLCM homogeneity, and GLCM correlation.

## Requirements

Install the Python packages listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Important setup notes

The supplied scripts originally contain absolute Windows paths. Before running them, edit the folder and CSV paths near the top or inside the `main()` function to match your computer. The feature-extraction script expects a folder of JPG, JPEG, or PNG images. Those original image files were not present in the ZIP supplied for packaging, so they are not included here.

The model-evaluation script currently uses `Manufacturer` as its target label. The supplied CSV contains missing values in some label columns. Clean/filter rows with missing target labels before running model evaluation. The original script scales the full dataset before cross-validation; for a rigorous evaluation, move scaling into a scikit-learn Pipeline so scaling is fitted separately inside each fold.

## Results

No model output/results report was included in the supplied files. This repository therefore does not claim a specific accuracy or best-performing model. Run the evaluation script on a cleaned dataset to generate current results.

## Reproducibility and attribution

This package preserves the supplied Python implementation and merged CSV dataset. Review dataset provenance and image permissions before redistributing any additional images. Add any missing original image collection, screenshots, or reports only if you have those files and permission to share them.
