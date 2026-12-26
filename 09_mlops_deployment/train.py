"""Project 09 (Part 1) - Train + save model artifact
=================================================
Creates:
  models/model.joblib   -> trained RandomForestClassifier
  models/metadata.json  -> feature names, target names, test metrics, sample input

Run: python train.py
"""

import json
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    }
    print("test metrics:", metrics)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")

    metadata = {
        "model_type": "RandomForestClassifier",
        "feature_names": [str(f) for f in data.feature_names],
        "target_names": [str(t) for t in data.target_names],   # [malignant, benign]
        "metrics": metrics,
        "sample_input": [float(v) for v in X_test[0]],
        "sample_expected": int(y_test[0]),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("saved:", MODEL_DIR / "model.joblib")
    print("saved:", MODEL_DIR / "metadata.json")
    print(f"features: {len(metadata['feature_names'])} | targets: {metadata['target_names']}")
    print("\nNext: python test_api.py  or  uvicorn app:app --reload --port 8000")


if __name__ == "__main__":
    main()
