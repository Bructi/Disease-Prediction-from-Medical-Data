"""Train and benchmark SVM, Logistic Regression, Random Forest, and XGBoost on UCI datasets."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ml.datasets import DISEASE_IDS, DatasetBundle, load_dataset

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
RANDOM_STATE = 42

ALGORITHMS = ("svm", "logistic_regression", "random_forest", "xgboost")

ALGORITHM_META: dict[str, dict[str, str]] = {
    "svm": {
        "name": "Support Vector Machine (RBF)",
        "short_name": "SVM",
        "family": "Kernel Margin Classifier",
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "short_name": "Logistic Regression",
        "family": "Linear Probabilistic Model",
    },
    "random_forest": {
        "name": "Random Forest",
        "short_name": "Random Forest",
        "family": "Bagged Decision Trees",
    },
    "xgboost": {
        "name": "XGBoost",
        "short_name": "XGBoost",
        "family": "Gradient Boosted Trees",
    },
}


def _build_estimator(algorithm: str) -> Any:
    if algorithm == "svm":
        return SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)
    if algorithm == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
        )
    if algorithm == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported algorithm '{algorithm}'")


def _build_pipeline(algorithm: str) -> Pipeline:
    """Create a leakage-free pipeline: median imputation -> standard scaling -> classifier."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", _build_estimator(algorithm)),
        ]
    )


def _compute_presets(bundle: DatasetBundle, X_train: Any, y_train: Any) -> dict[str, dict[str, float]]:
    """Derive realistic Normal and High-Risk patient presets from training-split class medians."""
    presets: dict[str, dict[str, float]] = {"normal": {}, "high_risk": {}}
    neg_mask = y_train == 0
    pos_mask = y_train == 1

    for spec in bundle.feature_specs:
        col = spec["name"]
        neg_val = float(X_train.loc[neg_mask, col].median())
        pos_val = float(X_train.loc[pos_mask, col].median())

        if spec["type"] == "select" or spec["step"] >= 1:
            presets["normal"][col] = round(neg_val)
            presets["high_risk"][col] = round(pos_val)
        else:
            decimals = 3 if spec["step"] <= 0.001 else 2 if spec["step"] <= 0.01 else 1
            presets["normal"][col] = round(neg_val, decimals)
            presets["high_risk"][col] = round(pos_val, decimals)

    return presets


def _compute_feature_stats(X_train: Any) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for col in X_train.columns:
        series = X_train[col].dropna()
        std_val = float(series.std()) if len(series) > 1 else 1.0
        stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(std_val if std_val > 1e-6 else 1.0, 4),
            "median": round(float(series.median()), 4),
        }
    return stats


def train_all(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Train all 4 algorithms on all 3 UCI datasets and export models + metrics.json."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    models_root = out_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "cv_folds": 5,
        "algorithms": ALGORITHM_META,
        "diseases": {},
    }

    for disease_id in DISEASE_IDS:
        bundle = load_dataset(disease_id)
        X_train, X_test, y_train, y_test = train_test_split(
            bundle.X,
            bundle.y,
            test_size=0.2,
            stratify=bundle.y,
            random_state=RANDOM_STATE,
        )

        disease_models_dir = models_root / disease_id
        disease_models_dir.mkdir(parents=True, exist_ok=True)

        model_results: dict[str, Any] = {}
        best_algo = ""
        best_auc = -1.0

        for algo in ALGORITHMS:
            pipe = _build_pipeline(algo)
            cv_scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring={"roc_auc": "roc_auc", "f1": "f1"},
                n_jobs=1,
            )

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            roc_auc = float(roc_auc_score(y_test, y_prob))
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

            model_results[algo] = {
                "algorithm": algo,
                "name": ALGORITHM_META[algo]["name"],
                "short_name": ALGORITHM_META[algo]["short_name"],
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(roc_auc, 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
                "cv_f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
                "confusion_matrix": cm,
            }

            if roc_auc > best_auc:
                best_auc = roc_auc
                best_algo = algo

            joblib.dump(pipe, disease_models_dir / f"{algo}.joblib")

        report["diseases"][disease_id] = {
            "id": bundle.id,
            "name": bundle.name,
            "source": bundle.source,
            "description": bundle.description,
            "positive_label": bundle.positive_label,
            "negative_label": bundle.negative_label,
            "sample_count": int(len(bundle.X)),
            "train_count": int(len(X_train)),
            "test_count": int(len(X_test)),
            "feature_count": int(bundle.X.shape[1]),
            "positive_rate": round(float(bundle.y.mean()), 4),
            "best_algorithm": best_algo,
            "feature_specs": bundle.feature_specs,
            "feature_stats": _compute_feature_stats(X_train),
            "presets": _compute_presets(bundle, X_train, y_train),
            "models": model_results,
        }

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = train_all()
    for did, ddata in result["diseases"].items():
        print(f"\n=== {ddata['name']} (n={ddata['sample_count']}, best={ddata['best_algorithm']}) ===")
        for algo, m in ddata["models"].items():
            print(
                f"  {algo:20s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} "
                f"| Rec={m['recall']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} "
                f"| CV-AUC={m['cv_roc_auc_mean']:.4f}±{m['cv_roc_auc_std']:.4f}"
            )
