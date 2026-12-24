<div align="center">

# 🩺 Clinical Risk Workbench
### Disease Prediction & Interactive Clinical Analytics

![Python](https://img.shields.io/badge/Python-3.12.10-0066cc?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20v1-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19%20%2B%20Tailwind%20v4-333333?style=flat-square&logo=react&logoColor=61dafb)
![Models](https://img.shields.io/badge/Models-SVM%20·%20LogReg%20·%20RF%20·%20XGBoost-5856d6?style=flat-square)
![Datasets](https://img.shields.io/badge/UCI%20Datasets-Heart%20·%20Diabetes%20·%20Breast%20Cancer-ea2261?style=flat-square)

> Predict disease risk from structured patient data, screen entire cohorts via CSV, compare 4 ML models side by side, explore live clinical trends, and look up medical terms without leaving the app.

</div>

---

## ✨ 1. What We Built

- **🧠 Reproducible ML Pipeline (`ml/`):**
  - Loads & caches **Heart Disease** (`n=303`, 13 features), **Diabetes** (`n=768`, 8 features), and **Breast Cancer** (`n=569`, 30 features) from the UCI ML Repository.
  - Trains **SVM (RBF)**, **Logistic Regression**, **Random Forest**, and **XGBoost** inside leakage-free `scikit-learn` `Pipeline`s (`SimpleImputer` + `StandardScaler`), evaluated via stratified 80/20 split and 5-fold cross-validation.
- **⚡ FastAPI Backend (`backend/`, `/api/v1`):**
  - Preloads all 12 trained models at startup for instant single-patient (`/predictions`), cohort CSV (`/predictions/batch`), live feature sweep (`/sensitivity`), dataset distribution/scatter (`/analytics`), and benchmark (`/benchmarks`) endpoints.
- **🪟 Frosted Glassmorphic Workbench (`client/`):**
  - **🎯 Risk Assessment:** 1-click **Healthy / Borderline / High-Risk** presets, interactive sliders for key features, inline **`?` Glossary Popovers**, **Batch CSV Screening** (upload & download scored CSV), **Print / Save PDF** clinical report, and **Scenario A vs. B** comparison history.
  - **📊 Model Benchmarks:** Held-out test metrics, 5-fold CV ROC-AUC, and interactive confusion matrices.
  - **📈 Visual Trends:** Live **What-If Risk Curve**, **Model Score Comparison**, **Agreement Spread**, **Error Breakdown**, **CV vs. Test Stability**, **Single-Feature Density**, **2D Patient Scatter**, **Risk Drivers**, plus 6 **Click-to-Zoom** statistical diagnostic plots per disease.
  - **📖 Medical & Risk Glossary:** Built-in search powered by Wikipedia's free keyless API + 1-click term chips.

---

## 🏗️ 2. Architecture Diagram

```mermaid
flowchart LR
    subgraph ML["🧠 ML Pipeline (Python 3.12.10)"]
        D["UCI Datasets\nHeart · Diabetes · Breast Cancer"] --> P["Stratified 80/20 Split\nMedian Imputer + Scaler"]
        P --> M["Train & 5-Fold CV\nSVM · LogReg · RF · XGBoost"]
        M --> A["Artifacts\n12 .joblib Models + metrics.json"]
    end

    subgraph API["⚡ FastAPI Backend (/api/v1)"]
        A --> R["ModelRepository\nCached Startup Loader"]
        R --> S["Prediction, Batch, Sensitivity\n& Analytics Services"]
        S --> E["REST Endpoints\n/predictions · /batch · /sensitivity · /analytics"]
    end

    subgraph UI["🪟 Clinical Risk Workbench (client/)"]
        E <-->|"JSON over /api proxy"| C["4-Tab Glassmorphic UI\nAssess · Benchmarks · Trends · Glossary"]
        W["Free Keyless Wikipedia API"] <-->|"Term Lookup"| C
    end
```

---

## 📊 3. Results with Actual Numbers

Every metric below is measured directly from `.venv\Scripts\python.exe -m ml.train` (`random_state=42`, stratified 80/20 held-out test split, 5-fold `StratifiedKFold` CV):

### ❤️ Heart Disease (UCI Cleveland — 303 patients, 13 features)
> **Top Model (Test ROC-AUC):** Random Forest (`0.9524`)

| Algorithm | Accuracy | Precision | Recall | F1 | Test ROC-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.8525 | 0.8065 | 0.8929 | 0.8475 | 0.9437 | 0.8832 ± 0.0244 |
| Logistic Regression | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9513 | 0.8960 ± 0.0148 |
| **Random Forest** | **0.8852** | **0.8387** | **0.9286** | **0.8814** | **0.9524** | 0.8860 ± 0.0302 |
| XGBoost | 0.8852 | 0.8182 | 0.9643 | 0.8852 | 0.9448 | 0.8651 ± 0.0213 |

### 🩸 Diabetes (Pima Indians / UCI — 768 patients, 8 features)
> **Top Model (Test ROC-AUC):** XGBoost (`0.8302`)

| Algorithm | Accuracy | Precision | Recall | F1 | Test ROC-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.7403 | 0.6522 | 0.5556 | 0.6000 | 0.7964 | 0.8333 ± 0.0228 |
| Logistic Regression | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 | 0.8434 ± 0.0185 |
| Random Forest | 0.7468 | 0.6744 | 0.5370 | 0.5979 | 0.8139 | 0.8282 ± 0.0240 |
| **XGBoost** | **0.7597** | **0.6604** | **0.6481** | **0.6542** | **0.8302** | 0.8101 ± 0.0270 |

### 🔬 Breast Cancer (UCI Wisconsin Diagnostic — 569 patients, 30 features)
> **Top Model (Test ROC-AUC):** Logistic Regression (`0.9960`) · **Top Accuracy:** SVM (`0.9737`)

| Algorithm | Accuracy | Precision | Recall | F1 | Test ROC-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9947 | 0.9949 ± 0.0050 |
| **Logistic Regression** | **0.9649** | **0.9750** | **0.9286** | **0.9512** | **0.9960** | 0.9958 ± 0.0047 |
| Random Forest | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9940 | 0.9891 ± 0.0067 |
| XGBoost | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9940 | 0.9926 ± 0.0048 |

---

## 📈 4. Visual Trends & Diagnostics

Generated via `.venv\Scripts\python.exe -m ml.visualize` (18 diagnostic plots in `client/public/charts/`) and paired with live interactive charts in the **Visual Trends** tab:

- **⚡ Live Interactive Charts:** What-If Risk Curve, Model Score Comparison, Agreement Spread, Error Breakdown, CV vs. Test Stability, Single-Feature Density, 2D Patient Scatter, and Top Risk Drivers.
- **🔍 Click-to-Zoom Statistical Plots:** Density Overlap, Box + Strip Outliers, Violin Quartiles, 2D Risk Contours, Correlation Matrix, and ROC & Precision-Recall Curves.

![Heart Disease ROC & PR Curves](client/public/charts/heart_roc_pr_curves.png)
![Diabetes 2D Risk Contours](client/public/charts/diabetes_2d_contour.png)

---

## 💡 5. Why Those Choices?

See **[DECISIONS.md](DECISIONS.md)** for the plain-English reasoning behind Python 3.12.10, data cleaning, model selection, API structure, interactive analytics, glossary lookup, and the glassmorphic UI.

---

## 🚀 Quickstart

```powershell
# 1. Train & export all 12 models (Python 3.12.10 .venv)
.venv\Scripts\python.exe -m ml.train

# 2. Generate all 18 diagnostic plots
.venv\Scripts\python.exe -m ml.visualize

# 3. Run the test suite (16 tests)
.venv\Scripts\python.exe -m pytest -v

# 4. Start the FastAPI backend
.venv\Scripts\uvicorn.exe backend.app.main:app --port 8000 --reload

# 5. Start the React frontend (in a second terminal)
cd client
npm run dev
```
