# Project 03 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### Machine Learning (Supervised + Unsupervised + Evaluation + Tuning)

> Companions: `README.md`, `REFERENCES.md`, `ml_pipeline.py`.

---

## 1. CONCEPT MAP
```
Machine Learning
 ├── Framing: supervised / unsupervised / semi-supervised / self-supervised / reinforcement
 ├── Data prep: split, scaling, encoding, imputation, feature selection, pipelines
 ├── Supervised - Regression: Linear, Ridge, Lasso, ElasticNet, KNN, Tree, Random Forest, GBM, SVR
 ├── Supervised - Classification: Logistic, KNN, Naive Bayes, Decision Tree, RF, GBM, SVM, NN
 ├── Unsupervised: KMeans, Hierarchical, DBSCAN, GMM, PCA, t-SNE, anomaly detection
 ├── Evaluation: metrics, CV, learning curves, overfitting/underfitting, imbalance
 └── Tuning + Deployment: GridSearch, RandomSearch, Bayesian (Optuna), pipelines, joblib
```

---

## 2. CORE CONCEPTS
| Concept | Meaning |
|---|---|
| Features (X) / target (y) | inputs / what to predict |
| Training vs inference | fitting parameters vs predicting on new data |
| Generalization | performance on unseen data (the real goal) |
| **Overfitting** | low train error, high test error (memorizes noise) |
| **Underfitting** | high train and test error (too simple) |
| **Bias–variance tradeoff** | bias = systematic error; variance = sensitivity to training data |
| Regularization | penalize complexity to reduce variance (L1/L2, pruning, early stopping, dropout) |
| Parametric vs non-parametric | fixed parameter count (linear) vs grows with data (KNN, trees) |
| Batch vs online learning | train on all data once vs update incrementally |
| Data leakage | test/validation info sneaks into training (wrong scaling order, target encoding) |
| Curse of dimensionality | distance loses meaning as dimensions grow |
| No free lunch | no single model is best for every problem |

---

## 3. PREPROCESSING TECHNIQUES
| Technique | Formula / rule | Use |
|---|---|---|
| Train / val / test split | 60–20–20 or 80–20 | unbiased evaluation; **stratify** for classification |
| Standardization | `z = (x − μ)/σ` | linear models, SVM, KNN, PCA, NN |
| Min-Max scaling | `(x − min)/(max − min)` | bounded inputs, images |
| Robust scaling | uses median & IQR | data with outliers |
| One-hot encoding | `pd.get_dummies` / `OneHotEncoder` | nominal categories |
| Ordinal encoding | map order (`small<med<large`) | ordered categories |
| Label encoding | 0..K-1 per class (for **targets**) | classification targets |
| Missing numeric | mean / median / KNNImputer | `SimpleImputer` inside Pipeline |
| Missing categorical | mode / "Missing" category | |
| Feature selection | variance threshold, `SelectKBest`, L1, RFE, tree importance | remove noise, speed up |
| Pipeline | `make_pipeline(StandardScaler(), model)` | prevents leakage, cleaner code |

**Scaler rule:** fit on train only, then `transform` test (or use a Pipeline with CV).

---

## 4. SUPERVISED ALGORITHMS

### 4.1 Regression
| Algorithm | Idea / formula | Key hyperparameters | Notes |
|---|---|---|---|
| **Linear Regression** | `ŷ = Xw + b`; minimize MSE; closed form `w = (XᵀX)⁻¹Xᵀy` | fit_intercept | linear, interpretable; assumes linearity & no multicollinearity |
| **Ridge (L2)** | loss + `α‖w‖²` | `alpha` | shrinks weights, handles multicollinearity |
| **Lasso (L1)** | loss + `α‖w‖₁` | `alpha` | drives weights to 0 (feature selection) |
| **ElasticNet** | L1 + L2 | `alpha`, `l1_ratio` | correlated features group |
| **KNN Regressor** | average of k nearest neighbors | `n_neighbors`, distance metric | needs scaling; slow prediction |
| **Decision Tree Regressor** | split to reduce variance (MSE) | `max_depth`, `min_samples_leaf` | interpretable, overfits easily |
| **Random Forest Regressor** | bagging of many trees + average | `n_estimators`, `max_features`, `max_depth` | strong default, robust |
| **Gradient Boosting** | fit trees sequentially on residuals | `learning_rate`, `n_estimators`, `max_depth` | often best on tabular (XGBoost/LightGBM/CatBoost) |
| **SVR** | ε-insensitive tube + kernel | `C`, `epsilon`, `kernel` | scaling required |

**Regression metrics**
| Metric | Formula | Notes |
|---|---|---|
| MAE | `mean(\|y − ŷ\|)` | same unit, robust to outliers |
| MSE | `mean((y − ŷ)²)` | penalizes large errors |
| RMSE | `√MSE` | same unit as target |
| MAPE | `mean(\|(y−ŷ)/y\|)·100` | percentage; fails near y=0 |
| R² | `1 − SS_res/SS_tot` | fraction of variance explained (can be negative) |
| Adjusted R² | penalizes extra features | compare models with different feature counts |

### 4.2 Classification
| Algorithm | Idea / formula | Key hyperparameters | Notes |
|---|---|---|---|
| **Logistic Regression** | `p = σ(w·x + b)`, `σ(z)=1/(1+e⁻ᶻ)`; loss = log loss (BCE) | `C` (inverse reg strength) | linear boundary; interpretable probabilities |
| **KNN Classifier** | majority vote of k nearest neighbors | `n_neighbors`, weights, metric | needs scaling; k odd avoids ties |
| **Naive Bayes** | `P(y|x) ∝ P(y)ΠP(xᵢ|y)` (conditional independence) | `var_smoothing` | fast, great for text (Multinomial/Bernoulli/Gaussian) |
| **Decision Tree** | Gini `1−Σpᵢ²` or entropy `−Σpᵢlog pᵢ`; info gain | `max_depth`, `min_samples_split/leaf`, `criterion` | interpretable, high variance |
| **Random Forest** | bagging (bootstrap samples + random feature subsets) + vote | `n_estimators`, `max_features` | decreases variance; OOB score |
| **Boosting** | AdaBoost (reweight mistakes), GBM (fit residuals), XGBoost/LightGBM/CatBoost | `learning_rate`, `n_estimators` | great tabular accuracy; tune carefully |
| **SVM** | maximize margin `2/‖w‖` with slack `C`; kernel trick (RBF, poly) | `C`, `kernel`, `gamma` | strong on small/medium data; scaling required |
| **Neural Network** | layers of non-linear functions (see Project 04) | — | large data, complex patterns |

**Classification metrics**
| Metric | Formula | When it matters |
|---|---|---|
| Accuracy | `(TP+TN)/N` | balanced classes |
| Precision | `TP/(TP+FP)` | false positives expensive (spam filter) |
| Recall (Sensitivity) | `TP/(TP+FN)` | false negatives expensive (cancer, fraud) |
| F1 | `2PR/(P+R)` | balance precision & recall |
| Specificity | `TN/(TN+FP)` | true negative rate |
| ROC-AUC | area under TPR vs FPR | threshold-independent ranking quality |
| PR-AUC | area under precision vs recall | better for **imbalanced** data |
| Log loss | `−mean[y log p + (1−y) log(1−p)]` | calibrated probabilities |
| Confusion matrix | `[[TN, FP], [FN, TP]]` | inspect error types |

**Class imbalance techniques:** class weights, oversampling (SMOTE), undersampling, threshold moving, PR-AUC / F1 instead of accuracy.

---

## 5. UNSUPERVISED ALGORITHMS
| Algorithm | Idea | Key hyperparameters | Evaluation |
|---|---|---|---|
| **K-Means** | assign to nearest centroid, recompute centroids until stable | `n_clusters`, `n_init`, `init="k-means++"` | inertia (elbow), silhouette |
| **Hierarchical (Agglomerative)** | merge closest clusters (single/complete/average/ward linkage) -> dendrogram | `n_clusters`, `linkage` | dendrogram, silhouette |
| **DBSCAN** | density-based clusters + noise points | `eps`, `min_samples` | finds arbitrary shapes, no need k |
| **GMM (EM)** | soft probabilistic clusters (Gaussian components) | `n_components`, `covariance_type` | BIC/AIC, log-likelihood |
| **PCA** | orthogonal directions of max variance; `X → XW` (top components) | `n_components` | explained variance ratio |
| **t-SNE / UMAP** | non-linear 2D visualization (local structure) | `perplexity`, `n_neighbors` | visual only (not for distance claims) |
| **Anomaly detection** | Isolation Forest, One-Class SVM, LOF, autoencoder recon error | contamination, `nu` | domain validation |

**Clustering metrics:** inertia (lower = compact, always drops with k), silhouette `s = (b−a)/max(a,b)` in [−1,1] (higher better), Davies–Bouldin (lower better).

---

## 6. MODEL SELECTION & TUNING
| Technique | What it does |
|---|---|
| Train/test split | single holdout estimate |
| **k-fold cross-validation** | train/test on k folds, average score (k=5 or 10) |
| Stratified k-fold | keeps class proportions per fold |
| Leave-one-out (LOO) | n folds; expensive |
| TimeSeriesSplit | forward-chaining for temporal data |
| GroupKFold | same group (patient/user) never in both train & test |
| `cross_val_score` / `cross_validate` | quick CV evaluation (multiple metrics, timing) |
| **GridSearchCV** | exhaustive search over param grid |
| RandomizedSearchCV | random samples from distributions; faster for big grids |
| Bayesian optimization (Optuna) | smarter sampling with pruning |
| Learning curve | train vs val score as training set grows -> bias/variance diagnosis |
| Validation curve | score vs one hyperparameter |
| Overfitting demo | shallow tree (underfit) vs unlimited tree (overfit) |

**Tuning order (practical):** data quality → features → model family → rough hyperparams → finer tuning → threshold calibration.

---

## 7. FEATURE IMPORTANCE & INTERPRETABILITY
- Linear models: coefficients (after scaling).
- Trees: `feature_importances_` (impurity-based).
- **Permutation importance:** shuffle a feature, watch score drop (model-agnostic).
- **SHAP:** per-prediction feature contributions.
- Partial dependence plots (concept).

---

## 8. KEY FORMULAS CHEAT SHEET
- Linear regression: `ŷ = Xw + b`, MSE `(1/n)Σ(y−ŷ)²`
- Ridge: `MSE + αΣwⱼ²`; Lasso: `MSE + αΣ|wⱼ|`
- Logistic: `p = 1/(1+e^{-(w·x+b)})`, BCE loss
- Gini `1 − Σpᵢ²`; Entropy `−Σpᵢ log₂pᵢ`; Info gain = parent entropy − weighted child entropy
- KMeans objective (inertia): `Σₖ Σ_{x∈Cₖ} ‖x − μₖ‖²`
- Silhouette: `(b − a) / max(a,b)`
- Z-score: `(x−μ)/σ`
- Standard error of mean: `s/√n`

---

## 9. COMMON MISTAKES
1. Scaling before train/test split (leakage).
2. Tuning hyperparameters on the test set (use CV on train; test once at the end).
3. Using accuracy on imbalanced data.
4. Comparing models with different data splits.
5. Forgetting `stratify=y` / `random_state`.
6. Using KNN/SVM without scaling.
7. Trees with unlimited depth -> overfitting (check train vs test).
8. Choosing k in clustering by inertia alone (it always decreases).
9. One-hot encoding very high-cardinality features blindly.

---

## 10. "WHICH ALGORITHM?" QUICK GUIDE
| Situation | Start with |
|---|---|
| Small tabular, need interpretability | Logistic / Linear Regression |
| Tabular baseline | Random Forest / LightGBM |
| High accuracy tabular | Gradient Boosting (XGBoost/LightGBM/CatBoost) + tuning |
| Text classification | TF-IDF + Logistic Regression / Naive Bayes -> then transformers |
| Many features, noisy | Lasso/L1, feature selection, PCA |
| Few samples, many features | SVM (linear/RBF), regularized linear, Naive Bayes |
| Need probabilities | Logistic Regression, Random Forest, calibrated models |
| Unlabeled groups | KMeans (spherical), DBSCAN (arbitrary shapes/noise), GMM (soft) |
| Visualization of high-dim data | PCA -> t-SNE/UMAP |

---

## 11. SELF-TEST
1. Explain bias–variance tradeoff with overfitting/underfitting examples.
2. When would you prefer F1 over accuracy? Precision over recall?
3. Why does KNN need feature scaling but Decision Trees don't?
4. What is the difference between bagging and boosting?
5. Derive the KMeans objective and explain the two update steps.
6. What does silhouette score measure? What is a good value?
7. Why is GridSearchCV on the test set wrong? What is the correct protocol?
8. What is the difference between PCA and t-SNE? When do you use each?
9. How do you handle 95:5 class imbalance?
10. Interpret precision=0.9, recall=0.4 in a fraud model.

## 12. MASTERY CHECKLIST
- [ ] I can build a Pipeline with scaling + model and evaluate with CV
- [ ] I can explain and compute regression + classification metrics
- [ ] I can explain at least 6 supervised algorithms + their pros/cons
- [ ] I can explain 4 clustering algorithms + how to choose k
- [ ] I can use PCA and interpret explained variance
- [ ] I can tune hyperparameters correctly (GridSearchCV / RandomizedSearchCV / Optuna)
- [ ] I can detect overfitting from train/val/test scores
- [ ] I completed all "Your Turn" tasks in `ml_pipeline.py`
