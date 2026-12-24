# Why We Made These Choices (`DECISIONS.md`)

A quick, plain-English guide to the key decisions behind **Clinical Risk Workbench**.

---

## 1. Python 3.12.10 with `uv`
- **Choice:** Pin Python `3.12.10` in a local `.venv` using `uv`.
- **Why:** Bleeding-edge Python versions (like 3.15) often lack prebuilt Windows wheels for ML packages. Python `3.12.10` installs `scikit-learn`, `xgboost`, `seaborn`, and `FastAPI` cleanly in seconds.

## 2. Honest Testing (No Data Leakage)
- **Choice:** Split patients into 80% training and 20% testing *first*, then fill missing values and scale numbers strictly inside `scikit-learn` `Pipeline`s.
- **Why:** If you compute averages or scaling across the whole dataset before splitting, the model gets a hidden peek at test patients and scores higher than it should.

## 3. Fixing Quirks in the Medical Datasets
- **Impossible zeros in Diabetes:** Zeros in glucose, blood pressure, skin thickness, insulin, or BMI aren't real—they mean "not recorded." We convert them to blank (`NaN`) so the pipeline fills them with the training median.
- **Consistent risk labels:** In the Breast Cancer dataset, `0` originally meant cancer and `1` meant healthy—the reverse of Heart Disease and Diabetes. We flipped it so **`1` always means disease risk** across all three datasets.

## 4. Comparing 4 Different Algorithms
- **Choice:** Train **SVM**, **Logistic Regression**, **Random Forest**, and **XGBoost** on the exact same splits.
- **Why:** Each model thinks differently—straight lines (Logistic Regression), smooth curved boundaries (SVM), and decision-tree ensembles (Random Forest & XGBoost). Running all four proves which one fits each disease best.

## 5. Fast, Safe `/api/v1` Backend
- **Choice:** Preload all 12 trained models when FastAPI starts, and validate every input against realistic clinical ranges.
- **Why:** Preloading makes predictions instant, and clear `422` validation errors catch typos or missing fields before they ever reach a model.

## 6. Single Model or 4-Model Consensus
- **Choice:** Let users run one model or compare all 4 at once (`"algorithm": "all"`).
- **Why:** Seeing whether all four models agree on a patient's risk (e.g., `4/4 models positive`) is far more informative than a single black-box number.

## 7. Effortless Input & Frosted Glassmorphic Apple-Style UI
- **Choice:** Frosted glass cards (`.glass-card` with `backdrop-filter: blur`), custom medical pulse favicon, **1-click sample profiles** (*Healthy / Borderline / High-Risk*), and **interactive sliders** showing only the 5–6 key features up front (with remaining lab fields pre-filled in an expandable drawer).
- **Why:** Entering 13 to 30 clinical numbers by hand is tedious. Sliders, smart defaults, and calm visual hierarchy let anyone test a patient profile in seconds while keeping every number readable.

## 8. Interactive Trends + Click-to-Zoom Diagnostics
- **Choice:** Combine live interactive charts (*What-If Risk Curve*, *Model Comparison*, *Agreement Spread*, *Error Breakdown*, *CV vs. Test Stability*, *Single-Feature Density*, *2D Patient Scatter*, and *Risk Drivers*) with 6 static statistical plots that expand in a **full-resolution lightbox** on click.
- **Why:** Multi-panel plots lose text clarity when shrunk into small cards. Single-focus interactive charts stay razor-sharp at card size, while click-to-zoom lets users inspect dense statistical plots at full detail without cluttering the page.

## 9. Built-In Keyless Glossary
- **Choice:** Add a **Glossary** tab powered by Wikipedia's free, keyless REST Summary & OpenSearch APIs, paired with quick chips for terms used in the app.
- **Why:** Patients and learners shouldn't have to leave the app to understand terms like *Thalassemia*, *ST Depression*, or *ROC-AUC*.

---

## Verified Scoreboard (Actual Numbers)

| Dataset | Samples | Features | Best Test ROC-AUC | Best Accuracy |
|---|---:|---:|---|---|
| **Heart Disease** | 303 | 13 | Random Forest (`0.9524`) | Random Forest / XGBoost (`0.8852`) |
| **Diabetes** | 768 | 8 | XGBoost (`0.8302`) | XGBoost (`0.7597`) |
| **Breast Cancer** | 569 | 30 | Logistic Regression (`0.9960`) | SVM (`0.9737`) |
