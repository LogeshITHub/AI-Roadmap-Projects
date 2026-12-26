# Project 03 - End-to-End Machine Learning Pipeline

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** One script that covers the *entire* classical ML workflow on three real datasets
(diabetes = regression, breast cancer = classification, wine = clustering).

## Concepts covered
- **ML types:** supervised (regression, classification) vs unsupervised (clustering)
- **Regression:** Linear Regression, Decision Tree, Random Forest; metrics MAE, MSE, RMSE, R2
- **Classification:** Logistic Regression, KNN, SVM, Random Forest; metrics accuracy, precision, recall, F1, confusion matrix, classification report, ROC-AUC
- **Preprocessing:** `train_test_split`, `StandardScaler`, `Pipeline`/`make_pipeline`
- **Model evaluation:** `cross_val_score` (k-fold CV), `GridSearchCV` (hyperparameter tuning)
- **Overfitting / underfitting:** shallow tree vs unlimited-depth tree (train vs test accuracy)
- **Clustering:** KMeans, elbow method (inertia), silhouette score, choosing k
- **Dimensionality reduction:** PCA (2D visualization of clusters)
- **Model persistence:** `joblib.dump` -> `models/model.joblib`

## Files
- `ml_pipeline.py` - the complete project
- `requirements.txt`
- `models/`, `outputs/` - created after running

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python ml_pipeline.py
```

## What the output shows
1. Regression table: each model's MAE / RMSE / R2 + 5-fold CV R2
2. Classification table: accuracy / precision / recall / F1 / ROC-AUC
3. Confusion matrix + classification report for the best classifier
4. Cross-validation score + best params from GridSearchCV
5. Overfitting demo: train vs test accuracy of depth=1 vs unlimited tree
6. Clustering: inertia + silhouette for k=2..6, best k, PCA plot saved
7. Best classifier saved to `models/model.joblib`

## Your Turn
1. Add `GradientBoostingRegressor` / `GradientBoostingClassifier` and compare.
2. Run the same pipeline on a dataset you download (Titanic / Iris) - write a new `load_*`.
3. Add feature importance chart for the Random Forest classifier.
4. Try `SimpleImputer` on a dataset with missing values (add a synthetic NaN column).
5. Explain in 3 lines: why is R2 better than MAE for comparing models across datasets? (Hint: it isn't always - think!)

## Interview questions
- Precision vs recall: when do you optimize which? (fraud detection vs spam filter)
- Why scale features for KNN and SVM but not for trees?
- What does cross-validation give you that a single train/test split does not?
- How do you detect overfitting from train/test metrics?
