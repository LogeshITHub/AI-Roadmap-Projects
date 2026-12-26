"""Project 03 - End-to-End Machine Learning Pipeline
===================================================
Covers:
  A. Regression     : Linear Regression, Decision Tree, Random Forest (MAE, MSE, RMSE, R2)
  B. Classification : Logistic Regression, KNN, SVM, Random Forest
                      (accuracy, precision, recall, F1, confusion matrix, ROC-AUC)
  C. Preprocessing  : train/test split, StandardScaler, Pipeline
  D. Evaluation     : k-fold cross-validation, GridSearchCV
  E. Overfitting    : shallow vs unlimited decision tree
  F. Clustering     : KMeans, elbow method, silhouette score, PCA visualization
  G. Persistence    : save best model with joblib

Run: python ml_pipeline.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42


def section(title: str):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


# ============================================================
# A. REGRESSION
# ============================================================
def regression_demo():
    section("A. REGRESSION - Diabetes dataset (predict disease progression)")
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"train: {X_train.shape[0]} rows | test: {X_test.shape[0]} rows | features: {X.shape[1]}")

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
    }

    print(f"\n{'Model':<26}{'MAE':>8}{'MSE':>10}{'RMSE':>8}{'R2':>8}{'CV R2 (5-fold)':>16}")
    print("-" * 76)
    best_name, best_r2, best_pipe = None, -np.inf, None
    for name, model in models.items():
        pipe = make_pipeline(StandardScaler(), model)   # preprocessing + model together
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, pred)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
        print(f"{name:<26}{mae:>8.2f}{mse:>10.1f}{rmse:>8.2f}{r2:>8.3f}{cv_r2:>16.3f}")
        if r2 > best_r2:
            best_name, best_r2, best_pipe = name, r2, pipe

    print(f"\nBest regressor: {best_name} (test R2 = {best_r2:.3f})")
    return best_pipe


# ============================================================
# B + C. CLASSIFICATION
# ============================================================
def classification_demo():
    section("B. CLASSIFICATION - Breast Cancer dataset (malignant vs benign)")
    data = load_breast_cancer()
    X, y = data.data, data.target
    print(f"samples: {X.shape[0]} | features: {X.shape[1]} | classes: {list(data.target_names)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"train: {X_train.shape[0]} | test: {X_test.shape[0]}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }

    print(f"\n{'Model':<22}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'ROC-AUC':>9}{'CV Acc':>9}")
    print("-" * 68)
    fitted, best_name, best_f1 = {}, None, -np.inf
    for name, model in models.items():
        # Pipeline = StandardScaler + classifier (prevents data leakage)
        pipe = make_pipeline(StandardScaler(), model)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred)
        rec = recall_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        if hasattr(pipe, "predict_proba"):
            scores = pipe.predict_proba(X_test)[:, 1]
        else:
            scores = pipe.decision_function(X_test)
        auc = roc_auc_score(y_test, scores)
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy").mean()
        print(f"{name:<22}{acc:>7.3f}{prec:>7.3f}{rec:>7.3f}{f1:>7.3f}{auc:>9.3f}{cv_acc:>9.3f}")
        fitted[name] = (pipe, pred)
        if f1 > best_f1:
            best_name, best_f1 = name, f1

    # Confusion matrix + report for the best classifier
    best_pipe, best_pred = fitted[best_name]
    cm = confusion_matrix(y_test, best_pred)
    print(f"\nBest classifier: {best_name}")
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, best_pred, target_names=list(data.target_names)))

    return best_pipe, X_train, y_train, data


# ============================================================
# D. CROSS-VALIDATION + GRID SEARCH
# ============================================================
def tuning_demo(X_train, y_train):
    section("D. HYPERPARAMETER TUNING - GridSearchCV on SVM")
    pipe = make_pipeline(StandardScaler(), SVC())
    param_grid = {
        "svc__C": [0.1, 1.0, 10.0],
        "svc__kernel": ["linear", "rbf"],
        "svc__gamma": ["scale", 0.01],
    }
    grid = GridSearchCV(pipe, param_grid, cv=3, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("best params:", grid.best_params_)
    print(f"best CV F1: {grid.best_score_:.4f}")
    print("(GridSearchCV tries every combination and keeps the best cross-validated score)")
    return grid.best_estimator_


# ============================================================
# E. OVERFITTING DEMO
# ============================================================
def overfitting_demo(X_train, X_test, y_train, y_test):
    section("E. OVERFITTING - shallow tree vs unlimited-depth tree")
    for depth in [1, 3, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        tree.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, tree.predict(X_train))
        test_acc = accuracy_score(y_test, tree.predict(X_test))
        label = "unlimited" if depth is None else str(depth)
        gap = train_acc - test_acc
        print(f"max_depth={label:<10} train_acc={train_acc:.3f}  test_acc={test_acc:.3f}  gap={gap:.3f}")
    print("-> unlimited depth memorizes training data (train ~1.0) => overfitting.")
    print("-> depth 1 is too simple => underfitting.")


# ============================================================
# F. CLUSTERING (unsupervised)
# ============================================================
def clustering_demo():
    section("F. CLUSTERING - Wine dataset with KMeans (unsupervised)")
    X, y = load_wine(return_X_y=True)
    X_scaled = StandardScaler().fit_transform(X)
    print(f"samples: {X.shape[0]} | features: {X.shape[1]} | true classes (not used in training): {len(set(y))}")

    print(f"\n{'k':>3}{'inertia (lower=compact)':>26}{'silhouette (higher=better)':>30}")
    print("-" * 59)
    best_k, best_sil, best_labels = None, -1, None
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"{k:>3}{km.inertia_:>26.1f}{sil:>30.4f}")
        if sil > best_sil:
            best_k, best_sil, best_labels = k, sil, labels

    print(f"\nBest k by silhouette: {best_k} (score={best_sil:.4f})")
    print("Elbow method = look for the k where inertia stops dropping sharply.")

    # PCA: reduce 13 features -> 2 components so we can plot clusters
    OUT_DIR.mkdir(exist_ok=True)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca.fit_transform(X_scaled)
    print(f"PCA captured {pca.explained_variance_ratio_.sum() * 100:.1f}% variance in 2 components")

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=best_labels, cmap="viridis", alpha=0.8)
    ax.set_title(f"KMeans clusters (k={best_k}) visualized with PCA")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    fig.colorbar(scatter, ax=ax, label="cluster")
    fig.tight_layout()
    path = OUT_DIR / "clusters_pca.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved", path.name)


# ============================================================
# MAIN
# ============================================================
def main():
    best_reg = regression_demo()
    best_clf, X_train, y_train, data = classification_demo()

    # rebuild test split for overfitting demo (same random_state => same split)
    X_full, y_full = data.data, data.target
    _, X_test, _, y_test = train_test_split(
        X_full, y_full, test_size=0.2, random_state=RANDOM_STATE, stratify=y_full
    )
    X_tr, _, y_tr, _ = train_test_split(
        X_full, y_full, test_size=0.2, random_state=RANDOM_STATE, stratify=y_full
    )
    overfitting_demo(X_tr, X_test, y_tr, y_test)

    tuned = tuning_demo(X_tr, y_tr)
    clustering_demo()

    # G. SAVE MODELS
    section("G. SAVE MODELS (joblib)")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_reg, MODEL_DIR / "regressor.joblib")
    joblib.dump(best_clf, MODEL_DIR / "classifier.joblib")
    joblib.dump(tuned, MODEL_DIR / "tuned_svm.joblib")
    print("saved regressor.joblib, classifier.joblib, tuned_svm.joblib to models/")
    print("Reload example: model = joblib.load('models/classifier.joblib'); model.predict(X_new)")
    print("\nDone. Next: Project 04 - Deep Learning.")


if __name__ == "__main__":
    main()
