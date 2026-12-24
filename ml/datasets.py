"""Dataset loaders and clinical feature specifications for UCI medical datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

DATA_DIR = Path(__file__).resolve().parent / "data"
DISEASE_IDS = ("heart", "diabetes", "breast_cancer")

HEART_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
DIABETES_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)


@dataclass(frozen=True)
class DatasetBundle:
    """Structured dataset container returned by `load_dataset`."""

    id: str
    name: str
    source: str
    description: str
    positive_label: str
    negative_label: str
    X: pd.DataFrame
    y: pd.Series
    feature_specs: list[dict[str, Any]]


def _spec(
    name: str,
    label: str,
    unit: str,
    group: str,
    description: str,
    min_val: float,
    max_val: float,
    step: float = 1.0,
    input_type: str = "number",
    options: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "label": label,
        "unit": unit,
        "group": group,
        "description": description,
        "min": min_val,
        "max": max_val,
        "step": step,
        "type": input_type,
        "options": options or [],
    }


HEART_FEATURE_SPECS: list[dict[str, Any]] = [
    _spec("age", "Age", "years", "Demographics", "Patient age in years", 18, 100, 1),
    _spec(
        "sex",
        "Biological Sex",
        "",
        "Demographics",
        "0 = Female, 1 = Male",
        0,
        1,
        1,
        "select",
        [{"value": 0, "label": "Female (0)"}, {"value": 1, "label": "Male (1)"}],
    ),
    _spec(
        "cp",
        "Chest Pain Type",
        "",
        "Symptoms",
        "1: Typical angina, 2: Atypical angina, 3: Non-anginal, 4: Asymptomatic",
        1,
        4,
        1,
        "select",
        [
            {"value": 1, "label": "Typical angina (1)"},
            {"value": 2, "label": "Atypical angina (2)"},
            {"value": 3, "label": "Non-anginal pain (3)"},
            {"value": 4, "label": "Asymptomatic (4)"},
        ],
    ),
    _spec("trestbps", "Resting Blood Pressure", "mm Hg", "Vitals", "Resting systolic blood pressure on admission", 70, 240, 1),
    _spec("chol", "Serum Cholesterol", "mg/dL", "Blood Tests", "Total serum cholesterol", 100, 600, 1),
    _spec(
        "fbs",
        "Fasting Blood Sugar > 120 mg/dL",
        "",
        "Blood Tests",
        "1 if fasting blood sugar > 120 mg/dL else 0",
        0,
        1,
        1,
        "select",
        [{"value": 0, "label": "<= 120 mg/dL (0)"}, {"value": 1, "label": "> 120 mg/dL (1)"}],
    ),
    _spec(
        "restecg",
        "Resting ECG",
        "",
        "Diagnostics",
        "0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy",
        0,
        2,
        1,
        "select",
        [
            {"value": 0, "label": "Normal (0)"},
            {"value": 1, "label": "ST-T abnormality (1)"},
            {"value": 2, "label": "LV hypertrophy (2)"},
        ],
    ),
    _spec("thalach", "Max Heart Rate Achieved", "bpm", "Vitals", "Maximum heart rate during exercise stress test", 60, 220, 1),
    _spec(
        "exang",
        "Exercise-Induced Angina",
        "",
        "Symptoms",
        "1 = Yes, 0 = No",
        0,
        1,
        1,
        "select",
        [{"value": 0, "label": "No (0)"}, {"value": 1, "label": "Yes (1)"}],
    ),
    _spec("oldpeak", "ST Depression (Oldpeak)", "mm", "Diagnostics", "ST depression induced by exercise relative to rest", 0.0, 7.0, 0.1),
    _spec(
        "slope",
        "Peak Exercise ST Slope",
        "",
        "Diagnostics",
        "1: Upsloping, 2: Flat, 3: Downsloping",
        1,
        3,
        1,
        "select",
        [
            {"value": 1, "label": "Upsloping (1)"},
            {"value": 2, "label": "Flat (2)"},
            {"value": 3, "label": "Downsloping (3)"},
        ],
    ),
    _spec("ca", "Major Vessels Colored (Fluoroscopy)", "count", "Diagnostics", "Number of major vessels (0–3) colored by fluoroscopy", 0, 3, 1),
    _spec(
        "thal",
        "Thalassemia",
        "",
        "Diagnostics",
        "3: Normal, 6: Fixed defect, 7: Reversible defect",
        3,
        7,
        1,
        "select",
        [
            {"value": 3, "label": "Normal (3)"},
            {"value": 6, "label": "Fixed defect (6)"},
            {"value": 7, "label": "Reversible defect (7)"},
        ],
    ),
]

DIABETES_FEATURE_SPECS: list[dict[str, Any]] = [
    _spec("pregnancies", "Pregnancies", "count", "History", "Number of times pregnant", 0, 20, 1),
    _spec("glucose", "Plasma Glucose (2h OGTT)", "mg/dL", "Blood Tests", "Plasma glucose concentration at 2 hours in oral glucose tolerance test", 40, 250, 1),
    _spec("blood_pressure", "Diastolic Blood Pressure", "mm Hg", "Vitals", "Diastolic blood pressure", 24, 140, 1),
    _spec("skin_thickness", "Triceps Skinfold Thickness", "mm", "Anthropometrics", "Triceps skinfold thickness", 5, 100, 1),
    _spec("insulin", "2-Hour Serum Insulin", "mu U/ml", "Blood Tests", "2-hour serum insulin level", 10, 900, 1),
    _spec("bmi", "Body Mass Index (BMI)", "kg/m²", "Anthropometrics", "Weight in kg / (height in m)²", 12.0, 70.0, 0.1),
    _spec("diabetes_pedigree_function", "Diabetes Pedigree Function", "score", "History", "Genetic/familial diabetes likelihood score", 0.05, 2.5, 0.01),
    _spec("age", "Age", "years", "Demographics", "Patient age in years", 18, 100, 1),
]

DIABETES_ZERO_AS_NAN_COLS = (
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
)


def _ensure_downloaded(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urlretrieve(url, dest)
    return dest


def _load_heart() -> DatasetBundle:
    cols = [s["name"] for s in HEART_FEATURE_SPECS] + ["target"]
    csv_path = _ensure_downloaded(HEART_URL, DATA_DIR / "heart.csv")
    df = pd.read_csv(csv_path, header=None, names=cols, na_values="?")
    for col in cols[:-1]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    y = (pd.to_numeric(df["target"], errors="coerce").fillna(0) > 0).astype(int)
    X = df.drop(columns=["target"])
    return DatasetBundle(
        id="heart",
        name="Heart Disease (UCI Cleveland)",
        source="UCI Machine Learning Repository — Heart Disease",
        description="Predicts presence of coronary heart disease from 13 clinical, symptom, ECG, and blood test features.",
        positive_label="Heart Disease Risk Detected",
        negative_label="No Heart Disease Indicated",
        X=X,
        y=y,
        feature_specs=HEART_FEATURE_SPECS,
    )


def _load_diabetes() -> DatasetBundle:
    cols = [s["name"] for s in DIABETES_FEATURE_SPECS] + ["target"]
    csv_path = _ensure_downloaded(DIABETES_URL, DATA_DIR / "diabetes.csv")
    df = pd.read_csv(csv_path, header=None, names=cols)
    X = df.drop(columns=["target"]).astype(float)
    for col in DIABETES_ZERO_AS_NAN_COLS:
        X.loc[X[col] == 0, col] = np.nan
    y = df["target"].astype(int)
    return DatasetBundle(
        id="diabetes",
        name="Diabetes (Pima Indians / UCI)",
        source="UCI / NIDDK Pima Indians Diabetes Dataset",
        description="Predicts Type 2 diabetes onset from 8 diagnostic measurements including glucose, insulin, BMI, and age.",
        positive_label="Diabetes Risk Detected",
        negative_label="No Diabetes Indicated",
        X=X,
        y=y,
        feature_specs=DIABETES_FEATURE_SPECS,
    )


def _load_breast_cancer() -> DatasetBundle:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_breast_cancer(as_frame=True)
    X = raw.data.copy()
    X.columns = [c.replace(" ", "_") for c in X.columns]
    # In sklearn's Wisconsin dataset, 0 = malignant and 1 = benign.
    # Normalize so 1 = malignant (positive disease risk) and 0 = benign.
    y = (raw.target == 0).astype(int)

    cache_path = DATA_DIR / "breast_cancer.csv"
    if not cache_path.exists():
        cached = X.copy()
        cached["target"] = y
        cached.to_csv(cache_path, index=False)

    specs: list[dict[str, Any]] = []
    for col in X.columns:
        parts = col.split("_", 1)
        group = parts[0].capitalize() if parts[0] in {"mean", "worst"} else "Standard Error"
        label = col.replace("_", " ").title()
        col_min = float(X[col].min())
        col_max = float(X[col].max())
        margin = (col_max - col_min) * 0.2
        specs.append(
            _spec(
                name=col,
                label=label,
                unit="",
                group=group,
                description=f"FNA cell nuclei measurement: {label.lower()}",
                min_val=round(max(0.0, col_min - margin), 4),
                max_val=round(col_max + margin, 4),
                step=0.001 if col_max < 2 else 0.01 if col_max < 20 else 0.1,
            )
        )

    return DatasetBundle(
        id="breast_cancer",
        name="Breast Cancer (UCI Wisconsin Diagnostic)",
        source="UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic)",
        description="Predicts malignancy from 30 digitized fine-needle aspirate (FNA) cell nucleus measurements.",
        positive_label="Malignant Tumor Risk",
        negative_label="Benign Profile",
        X=X,
        y=y,
        feature_specs=specs,
    )


def load_dataset(disease_id: str) -> DatasetBundle:
    """Load a supported UCI medical dataset by ID."""
    if disease_id == "heart":
        return _load_heart()
    if disease_id == "diabetes":
        return _load_diabetes()
    if disease_id == "breast_cancer":
        return _load_breast_cancer()
    raise ValueError(f"Unsupported disease '{disease_id}'. Expected one of {DISEASE_IDS}.")
