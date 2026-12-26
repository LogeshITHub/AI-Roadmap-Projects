# Project 03 - REFERENCES: Concept-by-Concept (Machine Learning)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked docs/notebook-ல example பாருங்க -> `ml_pipeline.py`-ல apply பண்ணுங்க (அல்லது Kaggle dataset-ல try பண்ணுங்க) -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Core ML Concepts (Study Guide section 2)

| Concept | Code / GitHub | Docs / course / book |
|---|---|---|
| Features/target, training vs inference, generalization | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners), [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html), [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) |
| Overfitting, underfitting, **bias-variance tradeoff**, regularization, parametric vs non-parametric | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book), [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [An Introduction to Statistical Learning](https://www.statlearning.com), [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) |
| Batch vs online learning, data leakage, curse of dimensionality, no free lunch | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html), [StatQuest (YouTube)](https://www.youtube.com/@statquest) |

### 1.2 Preprocessing Techniques (Study Guide section 3)

| Technique | Code / GitHub | Docs / course |
|---|---|---|
| Train/val/test split, **stratify**, random_state | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [Kaggle Learn - Intro to ML](https://www.kaggle.com/learn/intro-to-machine-learning) |
| Standardization, Min-Max, Robust scaling (fit train only!) | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) |
| One-hot, ordinal, label encoding | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html), [scikit-learn Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) |
| Missing values: `SimpleImputer`, `KNNImputer` | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [scikit-learn Imputation](https://scikit-learn.org/stable/modules/impute.html), [Kaggle Learn - Data Cleaning](https://www.kaggle.com/learn/data-cleaning) |
| Feature selection: variance threshold, `SelectKBest`, L1, RFE, tree importance | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html) |
| **Pipeline** / `ColumnTransformer` (prevents leakage) | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn Pipelines & composite estimators](https://scikit-learn.org/stable/modules/compose.html), [scikit-learn examples](https://scikit-learn.org/stable/auto_examples/index.html) |

### 1.3 Regression Algorithms + Metrics (Study Guide section 4.1)

| Algorithm / Metric | Code / GitHub | Docs / paper / notebook |
|---|---|---|
| **Linear Regression** (OLS, closed form `w = (XᵀX)⁻¹Xᵀy`) | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Linear models](https://scikit-learn.org/stable/modules/linear_model.html) |
| **Ridge (L2), Lasso (L1), ElasticNet** | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Linear models](https://scikit-learn.org/stable/modules/linear_model.html) |
| **KNN Regressor** | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [scikit-learn Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html) |
| **Decision Tree Regressor** | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Trees](https://scikit-learn.org/stable/modules/tree.html) |
| **Random Forest Regressor** | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) |
| **Gradient Boosting** (GBM, XGBoost, LightGBM, CatBoost) | [dmlc/xgboost](https://github.com/dmlc/xgboost), [lightgbm-org/LightGBM](https://github.com/lightgbm-org/LightGBM), [catboost/catboost](https://github.com/catboost/catboost) | [XGBoost docs](https://xgboost.readthedocs.io/en/stable/), [LightGBM docs](https://lightgbm.readthedocs.io/en/latest/), [CatBoost docs](https://catboost.ai/docs/), [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) |
| **SVR** (epsilon-insensitive tube, kernel) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html) |
| Metrics: MAE, MSE, RMSE, MAPE, R², Adjusted R² | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | [scikit-learn Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html), [Hands-On ML notebooks](https://github.com/ageron/handson-ml3) |

### 1.4 Classification Algorithms + Metrics (Study Guide section 4.2)

| Algorithm / Metric | Code / GitHub | Docs / paper / notebook |
|---|---|---|
| **Logistic Regression** (sigmoid, log loss, `C`) | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Linear models](https://scikit-learn.org/stable/modules/linear_model.html) |
| **KNN Classifier** (majority vote, scaling needed) | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [scikit-learn Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html) |
| **Naive Bayes** (Multinomial / Bernoulli / Gaussian) | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) |
| **Decision Tree** (Gini, Entropy, information gain) | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Trees](https://scikit-learn.org/stable/modules/tree.html) |
| **Random Forest** (bagging, OOB) | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) |
| **Boosting** (AdaBoost, GBM, XGBoost, LightGBM, CatBoost) | [dmlc/xgboost](https://github.com/dmlc/xgboost), [lightgbm-org/LightGBM](https://github.com/lightgbm-org/LightGBM), [catboost/catboost](https://github.com/catboost/catboost) | [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html), [XGBoost docs](https://xgboost.readthedocs.io/en/stable/), [LightGBM docs](https://lightgbm.readthedocs.io/en/latest/) |
| **SVM** (margin, C, kernel trick, RBF, gamma) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html) |
| Neural Network classifier | See **Project 04** (`pytorch_mnist_cnn.py`) | [Dive into Deep Learning](https://d2l.ai) |
| Metrics: accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, log loss, confusion matrix | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html), [StatQuest (YouTube)](https://www.youtube.com/@statquest) |
| Class imbalance: class weights, SMOTE/oversampling, undersampling, threshold moving, PR-AUC/F1 | [scikit-learn-contrib/imbalanced-learn](https://github.com/scikit-learn-contrib/imbalanced-learn), [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [imbalanced-learn docs](https://imbalanced-learn.org/stable/), [scikit-learn Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) |

### 1.5 Unsupervised Algorithms (Study Guide section 5)

| Algorithm | Code / GitHub | Docs / notebook |
|---|---|---|
| **K-Means** (`n_clusters`, k-means++, inertia, elbow, silhouette) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Clustering](https://scikit-learn.org/stable/modules/clustering.html) |
| **Hierarchical / Agglomerative** (linkage, dendrogram) | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [scikit-learn Clustering](https://scikit-learn.org/stable/modules/clustering.html) |
| **DBSCAN** (`eps`, `min_samples`, noise, arbitrary shapes) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Clustering](https://scikit-learn.org/stable/modules/clustering.html) |
| **GMM / EM** (soft clusters, covariance types, BIC/AIC) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html) |
| **PCA** (orthogonal components, explained variance) | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn Decomposition](https://scikit-learn.org/stable/modules/decomposition.html) |
| **t-SNE / UMAP** (visualization only) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Manifold learning](https://scikit-learn.org/stable/modules/manifold.html) |
| **Anomaly detection** (Isolation Forest, One-Class SVM, LOF) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html) |
| Clustering metrics: inertia, silhouette, Davies-Bouldin | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Clustering performance](https://scikit-learn.org/stable/modules/clustering.html) |

### 1.6 Model Selection & Tuning (Study Guide section 6)

| Technique | Code / GitHub | Docs / tutorial |
|---|---|---|
| Train/test split, **k-fold CV**, stratified k-fold, LOO, TimeSeriesSplit, GroupKFold, `cross_val_score`/`cross_validate` | [ageron/handson-ml3](https://github.com/ageron/handson-ml3), [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [scikit-learn Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) |
| **GridSearchCV**, RandomizedSearchCV | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Tuning hyperparameters](https://scikit-learn.org/stable/modules/grid_search.html) |
| **Bayesian optimization / Optuna** (TPE, pruning) | [optuna/optuna](https://github.com/optuna/optuna) | [Optuna docs](https://optuna.readthedocs.io/en/stable/) |
| Learning curve, validation curve, overfitting demo (shallow vs unlimited tree) | [ageron/handson-ml3](https://github.com/ageron/handson-ml3), [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn Examples](https://scikit-learn.org/stable/auto_examples/index.html), [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) |
| Tuning order (data -> features -> model -> rough params -> fine tune -> threshold) | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html), [Hands-On ML code](https://github.com/ageron/handson-ml3) |

### 1.7 Feature Importance & Interpretability (Study Guide section 7)

| Technique | Code / GitHub | Docs / book |
|---|---|---|
| Linear coefficients, tree `feature_importances_` | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) |
| **Permutation importance** (model-agnostic) | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) |
| **SHAP** (per-prediction contributions) | [shap/shap](https://github.com/shap/shap) | [SHAP docs](https://shap.readthedocs.io/en/latest/) |
| Partial dependence plots & model-agnostic interpretation | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [Interpretable Machine Learning book](https://christophm.github.io/interpretable-ml-book/) |

### 1.8 Formulas, Quick "Which Algorithm?" Guide, Mistakes, Self-test (Study Guide sections 8-11)

| Need | Reference |
|---|---|
| "Which estimator should I use?" decision map | [scikit-learn ML map](https://scikit-learn.org/stable/machine_learning_map.html) |
| Formula derivations (linear/ridge/lasso, logistic, Gini/entropy, KMeans objective, silhouette) | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) + [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) + [StatQuest](https://www.youtube.com/@statquest) |
| Common mistakes (leakage, scaling before split, tuning on test, accuracy on imbalanced data) | [Hands-On ML notebooks](https://github.com/ageron/handson-ml3) + [scikit-learn Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) + [scikit-learn Pipelines](https://scikit-learn.org/stable/modules/compose.html) |
| Practice datasets (Titanic, breast cancer) | [Kaggle Titanic](https://www.kaggle.com/competitions/titanic), [Kaggle Breast Cancer Wisconsin](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | 12-week ML course: regression, classification, clustering with sklearn + real projects |
| Beginner | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | Ch.1-3 (end-to-end project, classification), Ch.6-9 (trees, ensembles, unsupervised) |
| Beginner | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | sklearn workflow: train/test split, pipelines, evaluation metrics |
| Intermediate | [rasbt/machine-learning-book](https://github.com/rasbt/machine-learning-book) | Classical ML algorithms explained in detail with code |
| Intermediate | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | Many algorithms implemented from scratch in PyTorch/sklearn |
| Advanced | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | Official repo: `examples/` for `ColumnTransformer`, pipelines, model selection |
| Advanced | [optuna/optuna](https://github.com/optuna/optuna) | Hyperparameter tuning beyond GridSearch (TPE, pruning) |
| Advanced | [dmlc/xgboost](https://github.com/dmlc/xgboost) | Gradient boosting at scale (with [LightGBM](https://github.com/lightgbm-org/LightGBM), [CatBoost](https://github.com/catboost/catboost)) |
| Advanced | [shap/shap](https://github.com/shap/shap) | Model interpretability (SHAP values) |
| Advanced | [scikit-learn-contrib/imbalanced-learn](https://github.com/scikit-learn-contrib/imbalanced-learn) | Handling imbalanced datasets (SMOTE, undersampling, etc.) |

---

## 3. OTHER SOURCES

- **scikit-learn User Guide (must read):** https://scikit-learn.org/stable/user_guide.html | Examples: https://scikit-learn.org/stable/auto_examples/index.html | ML map: https://scikit-learn.org/stable/machine_learning_map.html
- **Kaggle Learn:** [Intro to ML](https://www.kaggle.com/learn/intro-to-machine-learning) | [Intermediate ML](https://www.kaggle.com/learn/intermediate-machine-learning) | [Feature Engineering](https://www.kaggle.com/learn/feature-engineering)
- **Book (free):** *An Introduction to Statistical Learning* - https://www.statlearning.com
- **Book:** *Hands-On Machine Learning with Scikit-Learn, Keras & PyTorch* (Aurélien Géron) - code: https://github.com/ageron/handson-ml3
- **Google ML Crash Course:** https://developers.google.com/machine-learning/crash-course
- **Docs:** [XGBoost](https://xgboost.readthedocs.io/en/stable/) | [LightGBM](https://lightgbm.readthedocs.io/en/latest/) | [CatBoost](https://catboost.ai/docs/) | [imbalanced-learn](https://imbalanced-learn.org/stable/) | [SHAP](https://shap.readthedocs.io/en/latest/) | [Optuna](https://optuna.readthedocs.io/en/stable/)
- **Interpretable ML book (free):** https://christophm.github.io/interpretable-ml-book/
- **YouTube:** StatQuest - https://www.youtube.com/@statquest
- **Practice:** Kaggle Playground competitions - https://www.kaggle.com/competitions

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. `Pipeline` + `ColumnTransformer` usage (no data leakage).
2. Cross-validation + model comparison tables.
3. `classification_report` / confusion matrix interpretation (which error costs more?).
4. Overfitting check: train vs validation vs test scores.
5. Clustering: elbow curve + silhouette score to choose k.
6. Hyperparameter search space design (what ranges make sense and why).

## 5. FIND MORE YOURSELF
- GitHub search: `end to end machine learning project sklearn`, `house price prediction sklearn pipeline`, `customer churn prediction sklearn`, `xgboost optuna example`
- Kaggle datasets: Titanic, House Prices, Playground tabular datasets
