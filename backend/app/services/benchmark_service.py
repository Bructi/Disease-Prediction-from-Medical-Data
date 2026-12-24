"""Service layer for disease metadata, model benchmarks, and cached analytics."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from backend.app.repositories.model_repository import ModelRepository
from ml.datasets import DatasetBundle, load_dataset
from ml.train import RANDOM_STATE


@lru_cache(maxsize=4)
def _cached_dataset(disease_id: str) -> DatasetBundle:
    return load_dataset(disease_id)


@lru_cache(maxsize=4)
def _cached_correlations(disease_id: str) -> tuple[dict[str, float], list[str]]:
    """Precompute O(F * N) feature-target correlations once per dataset."""
    bundle = _cached_dataset(disease_id)
    corrs = bundle.X.apply(lambda col: float(col.corr(bundle.y))).fillna(0.0)
    corr_dict = {col: round(float(val), 3) for col, val in corrs.items()}
    sorted_cols = list(corrs.abs().sort_values(ascending=False).index)
    return corr_dict, sorted_cols


def _grid_downsample(
    points: list[tuple[float, float]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    grid_size: int = 16,
    max_points: int = 80,
) -> list[dict[str, float]]:
    """O(N) 2D spatial grid bucketing to preserve distribution shape with minimal DOM nodes."""
    if len(points) <= max_points:
        return [{"x": round(px, 3), "y": round(py, 3)} for px, py in points]

    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0
    seen_buckets: set[tuple[int, int]] = set()
    sampled: list[dict[str, float]] = []

    for px, py in points:
        bx = min(grid_size - 1, max(0, int(((px - x_min) / x_span) * grid_size)))
        by = min(grid_size - 1, max(0, int(((py - y_min) / y_span) * grid_size)))
        bucket = (bx, by)
        if bucket not in seen_buckets:
            seen_buckets.add(bucket)
            sampled.append({"x": round(px, 3), "y": round(py, 3)})
            if len(sampled) >= max_points:
                break

    return sampled


class BenchmarkService:
    """Provides dataset schemas, presets, evaluation benchmarks, and cached analytics."""

    def __init__(self, repo: ModelRepository) -> None:
        self._repo = repo
        self._analytics_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._threshold_cache: dict[str, dict[str, Any]] = {}

    def get_health(self) -> dict[str, Any]:
        metrics = self._repo.metrics
        return {
            "status": "ok",
            "generated_at": metrics.get("generated_at"),
            "cv_folds": metrics.get("cv_folds"),
            "diseases_loaded": list(metrics.get("diseases", {}).keys()),
        }

    def list_diseases(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for d in self._repo.list_diseases():
            results.append(
                {
                    "id": d["id"],
                    "name": d["name"],
                    "source": d["source"],
                    "description": d["description"],
                    "positive_label": d["positive_label"],
                    "negative_label": d["negative_label"],
                    "sample_count": d["sample_count"],
                    "feature_count": d["feature_count"],
                    "positive_rate": d["positive_rate"],
                    "best_algorithm": d["best_algorithm"],
                    "feature_specs": d["feature_specs"],
                    "presets": d["presets"],
                }
            )
        return results

    def get_benchmarks(self, disease_id: str | None = None) -> dict[str, Any]:
        if disease_id:
            d = self._repo.get_disease(disease_id)
            return {
                "id": d["id"],
                "name": d["name"],
                "sample_count": d["sample_count"],
                "train_count": d["train_count"],
                "test_count": d["test_count"],
                "feature_count": d["feature_count"],
                "positive_rate": d["positive_rate"],
                "best_algorithm": d["best_algorithm"],
                "models": d["models"],
            }

        return {
            "generated_at": self._repo.metrics.get("generated_at"),
            "cv_folds": self._repo.metrics.get("cv_folds"),
            "algorithms": self._repo.metrics.get("algorithms"),
            "diseases": {
                did: self.get_benchmarks(did)
                for did in self._repo.metrics.get("diseases", {})
            },
        }

    def get_analytics(
        self,
        disease_id: str,
        feature: str | None = None,
        y_feature: str | None = None,
    ) -> dict[str, Any]:
        d = self._repo.get_disease(disease_id)
        corr_dict, sorted_cols = _cached_correlations(disease_id)
        spec_map = {s["name"]: s for s in d["feature_specs"]}

        x_col = feature if feature in spec_map else sorted_cols[0]
        y_col = (
            y_feature
            if y_feature in spec_map
            else (sorted_cols[1] if len(sorted_cols) > 1 else sorted_cols[0])
        )

        cache_key = (disease_id, x_col, y_col)
        if cache_key in self._analytics_cache:
            return self._analytics_cache[cache_key]

        bundle = _cached_dataset(disease_id)
        X, y = bundle.X, bundle.y

        x_vals = X[x_col].dropna()
        x_min, x_max = float(x_vals.min()), float(x_vals.max())
        pad = (x_max - x_min) * 0.08 if x_max > x_min else 1.0
        grid = np.linspace(x_min - pad, x_max + pad, 24)

        healthy_x = X.loc[y == 0, x_col].dropna().to_numpy(dtype=float)
        risk_x = X.loc[y == 1, x_col].dropna().to_numpy(dtype=float)

        def _safe_kde(arr: np.ndarray) -> np.ndarray:
            if len(arr) < 3 or np.std(arr) < 1e-8:
                return np.zeros_like(grid)
            return gaussian_kde(arr)(grid)

        h_dens = _safe_kde(healthy_x)
        r_dens = _safe_kde(risk_x)
        kde_series = [
            {
                "x": round(float(gx), 3),
                "healthy": round(float(hd), 5),
                "risk": round(float(rd), 5),
            }
            for gx, hd, rd in zip(grid, h_dens, r_dens)
        ]

        def _box_stats(arr: np.ndarray) -> dict[str, float]:
            if len(arr) == 0:
                return {"min": 0, "q1": 0, "median": 0, "q3": 0, "max": 0, "mean": 0}
            return {
                "min": round(float(np.min(arr)), 3),
                "q1": round(float(np.percentile(arr, 25)), 3),
                "median": round(float(np.median(arr)), 3),
                "q3": round(float(np.percentile(arr, 75)), 3),
                "max": round(float(np.max(arr)), 3),
                "mean": round(float(np.mean(arr)), 3),
            }

        cols_to_select = [x_col] if x_col == y_col else [x_col, y_col]
        pair_df = X[cols_to_select].dropna()
        y_aligned = y.loc[pair_df.index]
        x_series = pair_df[x_col]
        y_series = x_series if x_col == y_col else pair_df[y_col]
        y_min_val, y_max_val = float(y_series.min()), float(y_series.max())

        healthy_pts = list(
            zip(
                x_series.loc[y_aligned == 0].to_numpy(dtype=float),
                y_series.loc[y_aligned == 0].to_numpy(dtype=float),
            )
        )
        risk_pts = list(
            zip(
                x_series.loc[y_aligned == 1].to_numpy(dtype=float),
                y_series.loc[y_aligned == 1].to_numpy(dtype=float),
            )
        )

        top_corrs = [
            {
                "name": col,
                "label": spec_map[col]["label"],
                "correlation": corr_dict[col],
            }
            for col in sorted_cols[:8]
        ]

        payload = {
            "disease": disease_id,
            "feature": x_col,
            "feature_label": spec_map[x_col]["label"],
            "feature_unit": spec_map[x_col]["unit"],
            "y_feature": y_col,
            "y_feature_label": spec_map[y_col]["label"],
            "y_feature_unit": spec_map[y_col]["unit"],
            "kde_series": kde_series,
            "summary_stats": {
                "healthy": _box_stats(healthy_x),
                "risk": _box_stats(risk_x),
            },
            "scatter": {
                "healthy": _grid_downsample(healthy_pts, x_min, x_max, y_min_val, y_max_val),
                "risk": _grid_downsample(risk_pts, x_min, x_max, y_min_val, y_max_val),
            },
            "correlations": top_corrs,
        }

        if len(self._analytics_cache) >= 128:
            self._analytics_cache.pop(next(iter(self._analytics_cache)))
        self._analytics_cache[cache_key] = payload
        return payload

    def get_thresholds(self, disease_id: str) -> dict[str, Any]:
        if disease_id in self._threshold_cache:
            return self._threshold_cache[disease_id]

        d = self._repo.get_disease(disease_id)
        bundle = _cached_dataset(disease_id)
        _, X_test, _, y_test = train_test_split(
            bundle.X,
            bundle.y,
            test_size=0.2,
            stratify=bundle.y,
            random_state=RANDOM_STATE,
        )

        thresholds = [round(0.20 + i * 0.05, 2) for i in range(13)]
        algos = list(d["models"].keys())
        by_algo: dict[str, list[dict[str, Any]]] = {}

        for algo in algos:
            pipe = self._repo.get_model(disease_id, algo)
            probs = pipe.predict_proba(X_test)[:, 1]
            rows = []
            for th in thresholds:
                preds = (probs >= th).astype(int)
                rows.append(
                    {
                        "threshold": th,
                        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                        "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1]).tolist(),
                    }
                )
            by_algo[algo] = rows

        result = {
            "disease": disease_id,
            "thresholds": thresholds,
            "models": by_algo,
        }
        self._threshold_cache[disease_id] = result
        return result
