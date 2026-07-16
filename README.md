# Star Catalog EDA & Classification

Exploratory data analysis and multi-target classification on a Hipparcos-style star catalog. The notebook attempts to pull the real HYG star database and falls back to a structurally identical synthetic catalog (10,000 stars) if the download fails, so the pipeline always runs end-to-end.

## Dataset

Each star record includes:
- `RA` / `DE` — right ascension and declination (degrees)
- `Vmag` — apparent magnitude
- `AbsMag` — absolute magnitude
- `B-V` — color index
- `Plx` — parallax (mas)
- `Dist_pc` — distance in parsecs
- `pmRA` / `pmDE` — proper motion
- `SpType` — spectral type
- `Lum` — luminosity relative to the Sun

## Workflow

1. **Data loading** — tries the HYG database (astronexus/HYG-Database) from GitHub, falls back to a synthetic catalog generated from realistic spectral-class distributions.
2. **Cleaning** — null checks, dtype fixes, derived columns (e.g. parallax from distance).
3. **EDA** — distribution histograms, a Hertzsprung-Russell diagram (B-V vs. absolute magnitude) colored by spectral class, a pairplot of key features, and a Spearman correlation matrix.
4. **Target engineering** — three classification targets are built:
   - **Spectral Class** (8 classes: O, B, A, F, G, K, M, +other)
   - **Star Type** (3 classes: Giant, Main Sequence, White Dwarf/Supergiant — derived from absolute magnitude)
   - **Distance Class** (2 classes: Near vs. Far — binary)
5. **Modeling** — each target is trained with Logistic Regression, SVM (RBF), K-Nearest Neighbors, Random Forest, and XGBoost, evaluated with train/test accuracy and 5-fold cross-validation.
6. **Evaluation** — confusion matrices per model/target, a full accuracy heatmap (5 models x 3 targets), Random Forest feature importances, and ROC/AUC curves for the binary distance task.

## Results

Best model per target (test accuracy):

| Target | Best Model | Test Accuracy |
|---|---|---|
| Spectral Class (8 cls) | Logistic Regression | 0.8755 |
| Star Type (3 cls) | Random Forest | 0.9995 |
| Distance Class (2 cls) | Random Forest | 1.0000 |

## Requirements

```
pip install xgboost scikit-learn pandas numpy matplotlib seaborn astropy scipy
```

## Usage

Open `Star_Catalog_EDA_Classification.ipynb` in Jupyter or Google Colab and run all cells in order. Generated plots (HR diagram, pairplot, accuracy heatmap, ROC curves, etc.) are saved as PNG files alongside the notebook.
