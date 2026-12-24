"""Tests for the leakage-free multi-disease ML training pipeline."""

import json

import joblib
import numpy as np
import pandas as pd

from ml.datasets import DISEASE_IDS, load_dataset
from ml.train import ALGORITHMS, train_all


def test_train_all_generates_models_and_metrics(tmp_path):
    summary = train_all(artifacts_dir=tmp_path)

    assert set(summary["diseases"].keys()) == set(DISEASE_IDS)
    metrics_file = tmp_path / "metrics.json"
    assert metrics_file.exists()

    loaded_json = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert set(loaded_json["diseases"].keys()) == set(DISEASE_IDS)

    for disease_id in DISEASE_IDS:
        disease_entry = loaded_json["diseases"][disease_id]
        assert set(disease_entry["models"].keys()) == set(ALGORITHMS)
        assert "normal" in disease_entry["presets"]
        assert "high_risk" in disease_entry["presets"]

        for algo in ALGORITHMS:
            model_path = tmp_path / "models" / disease_id / f"{algo}.joblib"
            assert model_path.exists()
            m = disease_entry["models"][algo]
            for key in (
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "confusion_matrix",
                "cv_roc_auc_mean",
                "cv_roc_auc_std",
            ):
                assert key in m
            assert 0.5 <= m["roc_auc"] <= 1.0


def test_saved_pipeline_handles_nan_inputs(tmp_path):
    train_all(artifacts_dir=tmp_path)
    bundle = load_dataset("diabetes")
    pipe = joblib.load(tmp_path / "models" / "diabetes" / "svm.joblib")

    sample = bundle.X.iloc[[0]].copy()
    sample.iloc[0, sample.columns.get_loc("insulin")] = np.nan
    probs = pipe.predict_proba(sample)
    assert probs.shape == (1, 2)
    assert np.isclose(probs.sum(), 1.0)
