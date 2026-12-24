# Disease Prediction from Medical Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible multi-disease ML prediction and benchmarking system (Heart Disease, Diabetes, Breast Cancer x SVM, Logistic Regression, Random Forest, XGBoost) with a versioned FastAPI backend, a Stripe-styled React clinical workbench, and `README.md` + `DECISIONS.md`.

**Architecture:** `ml/` handles dataset acquisition, leakage-free `Pipeline` training, and artifact export (`*.joblib` + `metrics.json`). `backend/` serves `/api/v1` REST endpoints via repository/service layers with Pydantic v2 validation and `{ data }` / `{ error }` envelopes. `client/` is a React 19 + Vite + Tailwind v4 UI proxying `/api` to FastAPI.

**Tech Stack:** Python 3.12.10 (`uv`), scikit-learn, XGBoost, pandas, numpy, joblib, FastAPI, Uvicorn, Pydantic v2, pytest, React 19, Vite 8, Tailwind CSS v4.

**Spec:** `docs/superpowers/specs/2026-12-24-disease-prediction-design.md`

## Global Constraints

- Python runtime MUST be `3.12.10` in `.venv` managed by `uv`.
- Preprocessing (median imputation + standard scaling) MUST fit strictly inside `sklearn.pipeline.Pipeline` on training folds only.
- Breast Cancer target MUST be mapped so `1` = malignant (positive disease risk) and `0` = benign.
- Diabetes physiologically impossible `0`s (`glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`) MUST be converted to `NaN` before pipeline imputation.
- All benchmark numbers in `README.md` and UI MUST come directly from `ml/artifacts/metrics.json`.
- `code.bat` MUST remain in the project root.

## Review Focus

- Missing or out-of-range clinical feature values in `POST /api/v1/predictions` -> return HTTP `422` with `{ error: { code, message, details } }`.
- Unknown `disease` or `algorithm` in API requests -> return HTTP `404` or `422` with structured error envelope, never HTTP `500`.
- Diabetes `0` values in `glucose`/`bmi`/`insulin`/`blood_pressure`/`skin_thickness` during training -> treated as `NaN` and imputed inside training fold, not leaked.
- Breast Cancer label inversion -> verify `load_breast_cancer()` `0` (malignant) is mapped to `1` so higher probability means higher malignancy risk.
- Backend startup when `ml/artifacts/` is missing -> fail fast with a clear actionable error message rather than silently serving broken predictions.

---

### Task 1: Python 3.12.10 Environment & Dataset Loader (`ml/datasets.py`)

**Files:**
- Create: `requirements.txt`
- Create: `ml/__init__.py`
- Create: `ml/datasets.py`
- Test: `tests/test_datasets.py`

**Interfaces:**
- Produces: `DISEASE_IDS`, `DatasetBundle` (dataclass with `id`, `name`, `description`, `features`, `X`, `y`, `feature_specs`), `load_dataset(disease_id: str) -> DatasetBundle`

- [ ] **Step 1: Set up Python 3.12.10 `.venv` with `uv` and install dependencies**
  Run `uv python install 3.12.10`, `uv venv --python 3.12.10 .venv`, and install `scikit-learn xgboost pandas numpy joblib fastapi uvicorn[standard] pydantic httpx pytest`.
  Verify: `.venv\Scripts\python.exe --version` outputs `Python 3.12.10`.

- [ ] **Step 2: Write failing tests in `tests/test_datasets.py`**
  Test that `load_dataset("heart")`, `load_dataset("diabetes")`, and `load_dataset("breast_cancer")` return expected shapes `(303, 13)`, `(768, 8)`, `(569, 30)`, binary `{0, 1}` targets, `NaN`s in Diabetes zero-replaced columns, and `ValueError` for unknown dataset IDs.

- [ ] **Step 3: Run tests to verify they fail**
  Run: `.venv\Scripts\pytest.exe tests/test_datasets.py -v`

- [ ] **Step 4: Implement `ml/datasets.py`**
  Load/cache UCI Heart Disease (Cleveland), Pima Indians Diabetes, and `load_breast_cancer()` (inverting target so `1` = malignant) into `ml/data/*.csv`, with full feature metadata (label, unit, type, min, max, step, description, group).

- [ ] **Step 5: Run tests to verify they pass**
  Run: `.venv\Scripts\pytest.exe tests/test_datasets.py -v`
  Expected: All PASS.

---

### Task 2: Leakage-Free ML Training & Artifact Export (`ml/train.py`)

**Files:**
- Create: `ml/train.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `load_dataset`, `DISEASE_IDS` from `ml.datasets`
- Produces: `ALGORITHMS`, `train_all(artifacts_dir: Path | None = None) -> dict`, `ml/artifacts/models/<disease>/<algorithm>.joblib`, `ml/artifacts/metrics.json`

- [ ] **Step 1: Write failing tests in `tests/test_training.py`**
  Test `train_all` on a temporary directory (or verify artifact schema): confirms all 3 diseases x 4 algorithms (`svm`, `logistic_regression`, `random_forest`, `xgboost`) produce `.joblib` files, `metrics.json` contains `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `confusion_matrix`, `cv_roc_auc_mean`, `cv_roc_auc_std`, `feature_specs`, and `presets` (`normal`, `high_risk`), and loaded `.joblib` pipelines accept raw DataFrames with `NaN`s.

- [ ] **Step 2: Run tests to verify they fail**
  Run: `.venv\Scripts\pytest.exe tests/test_training.py -v`

- [ ] **Step 3: Implement `ml/train.py`**
  Use `StratifiedShuffleSplit` / `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`, 5-fold `StratifiedKFold` CV, `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", estimator)])`, and export `.joblib` + `metrics.json`.

- [ ] **Step 4: Run `ml/train.py` and `tests/test_training.py`**
  Run: `.venv\Scripts\python.exe -m ml.train` and `.venv\Scripts\pytest.exe tests/test_training.py -v`
  Expected: Artifacts generated in `ml/artifacts/` and all tests PASS.

---

### Task 3: Versioned FastAPI Backend (`backend/`)

**Files:**
- Create: `backend/__init__.py`
- Create: `backend/app/__init__.py`
- Create: `backend/app/core/config.py`
- Create: `backend/app/schemas/prediction.py`
- Create: `backend/app/repositories/model_repository.py`
- Create: `backend/app/services/benchmark_service.py`
- Create: `backend/app/services/prediction_service.py`
- Create: `backend/app/api/v1/router.py`
- Create: `backend/app/main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `ml/artifacts/metrics.json` and `ml/artifacts/models/<disease>/<algorithm>.joblib`
- Produces: HTTP endpoints `/api/v1/health`, `/api/v1/diseases`, `/api/v1/benchmarks`, `/api/v1/predictions`

- [ ] **Step 1: Write failing API tests in `tests/test_api.py`**
  Test `GET /api/v1/health` (200), `GET /api/v1/diseases` (200, 3 diseases with presets), `GET /api/v1/benchmarks?disease=heart` (200, 4 models), `GET /api/v1/benchmarks?disease=unknown` (404 error envelope), `POST /api/v1/predictions` with valid `heart` features + `algorithm="all"` (200, 4 model results + consensus), and invalid/missing features (422 error envelope).

- [ ] **Step 2: Run tests to verify they fail**
  Run: `.venv\Scripts\pytest.exe tests/test_api.py -v`

- [ ] **Step 3: Implement `backend/app/` layers**
  Implement repository (cached artifact loader), benchmark service, prediction service (single model & `"all"` consensus + risk tier + notable feature z-score deltas), Pydantic schemas, and versioned router with `{ data }` / `{ error }` envelopes.

- [ ] **Step 4: Run tests to verify they pass**
  Run: `.venv\Scripts\pytest.exe tests/test_api.py -v`
  Expected: All PASS.

---

### Task 4: Stripe-Styled React Clinical Workbench (`client/`)

**Files:**
- Modify: `client/vite.config.js`
- Modify: `client/index.html`
- Modify: `client/src/index.css`
- Create: `client/src/api/client.js`
- Create: `client/src/components/RiskAssessment.jsx`
- Create: `client/src/components/ModelBenchmarks.jsx`
- Modify: `client/src/App.jsx`

**Interfaces:**
- Consumes: `/api/v1/diseases`, `/api/v1/benchmarks`, `/api/v1/predictions` via Vite `/api` proxy

- [ ] **Step 1: Configure Vite `/api` proxy and `stripe` design tokens**
  Update `client/vite.config.js` to proxy `/api` to `http://127.0.0.1:8000`, set page title in `client/index.html`, and configure `stripe` palette & `tabular-nums` utilities in `client/src/index.css`.

- [ ] **Step 2: Implement API client and UI components**
  Build `client/src/api/client.js`, `RiskAssessment.jsx` (disease selector, Normal/High-Risk preset buttons, grouped clinical inputs with units/ranges, single vs 4-model consensus prediction panel, educational disclaimer), `ModelBenchmarks.jsx` (comparison table + confusion matrix + dataset stats), and `App.jsx` header/navigation.

- [ ] **Step 3: Verify frontend lint and production build**
  Run: `npm run lint` and `npm run build` inside `client/`.
  Expected: Zero lint errors, clean Vite production build.

- [ ] **Step 4: Verify end-to-end integration**
  Start `uvicorn` and probe `/api/v1/health`, `/api/v1/diseases`, `/api/v1/benchmarks`, `/api/v1/predictions`, and verify Vite build/preview.

---

### Task 5: Documentation (`README.md`, `DECISIONS.md`) & Graphify Memory

**Files:**
- Create: `DECISIONS.md`
- Create: `README.md`

- [ ] **Step 1: Write `DECISIONS.md`**
  Document architectural and ML decisions: Python 3.12.10 + `uv`, `Pipeline` leakage prevention, Diabetes zero-to-NaN imputation, Breast Cancer label normalization, 4-algorithm selection & hyperparameters, `/api/v1` REST envelopes, and `stripe` clinical UI.

- [ ] **Step 2: Write `README.md`**
  Include the 4 required sections:
  1. **What We Built**
  2. **Architecture Diagram** (Mermaid)
  3. **Results with Actual Numbers** (exact metrics read from `ml/artifacts/metrics.json`)
  4. **Design Decisions** (summary + link to `DECISIONS.md`)
  Plus quickstart instructions for ML training, backend, and frontend.

- [ ] **Step 3: Save project context to Graphify memory and run final full test suite**
  Run `.venv\Scripts\pytest.exe -v` and `npm run build` in `client/`, then persist architecture & results summary via Graphify `remember`.
