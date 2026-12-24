"""Tests for UCI medical dataset loading and preprocessing preparation."""

import numpy as np
import pytest

from ml.datasets import DISEASE_IDS, load_dataset


def test_supported_disease_ids():
    assert DISEASE_IDS == ("heart", "diabetes", "breast_cancer")


def test_load_heart_dataset():
    bundle = load_dataset("heart")
    assert bundle.id == "heart"
    assert bundle.X.shape == (303, 13)
    assert bundle.y.shape == (303,)
    assert set(np.unique(bundle.y)) == {0, 1}
    assert len(bundle.feature_specs) == 13


def test_load_diabetes_dataset_replaces_physiological_zeros():
    bundle = load_dataset("diabetes")
    assert bundle.id == "diabetes"
    assert bundle.X.shape == (768, 8)
    assert bundle.y.shape == (768,)
    assert set(np.unique(bundle.y)) == {0, 1}
    for col in ("glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"):
        assert (bundle.X[col] == 0).sum() == 0
        assert bundle.X[col].isna().sum() > 0


def test_load_breast_cancer_dataset_malignant_is_one():
    bundle = load_dataset("breast_cancer")
    assert bundle.id == "breast_cancer"
    assert bundle.X.shape == (569, 30)
    assert bundle.y.shape == (569,)
    assert set(np.unique(bundle.y)) == {0, 1}
    # In UCI Wisconsin Diagnostic, 212 samples are malignant and 357 are benign.
    assert int(bundle.y.sum()) == 212


def test_load_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unsupported disease"):
        load_dataset("unknown_disease")
