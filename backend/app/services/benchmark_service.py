"""Service layer for disease metadata and model benchmark queries."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy.stats import gaussian_kde

from backend.app.repositories.model_repository import ModelRepository
from ml.datasets import DatasetBundle, load_dataset


@lru_cache(maxsize=4)
def _cached_dataset(disease_id: str) -> DatasetBundle:
    return load_dataset(disease_id)


class BenchmarkService:
    """Provides dataset schemas, presets, and evaluation benchmarks."""

    def __init__(self, repo: ModelRepository) -> None:
        self._repo = repo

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
        bundle = _cached_dataset(disease_id)
        X, y = bundle.X, bundle.y

        corrs = X.apply(lambda col: float(col.corr(y))).fillna(0.0)
        sorted_cols = list(corrs.abs().sort_values(ascending=False).index)

        spec_map = {s["name"]: s for s in d["feature_specs"]}
        x_col = feature if feature in spec_map else sorted_cols[0]
        y_col = y_feature if y_feature in spec_map else (sorted_cols[1] if len(sorted_cols) > 1 else sorted_cols[0])

        # 1. KDE density curve for x_col (Healthy vs Disease Risk)
        x_vals = X[x_col].dropna()
        x_min, x_max = float(x_vals.min()), float(x_vals.max())
        pad = (x_max - x_min) * 0.08 if x_max > x_min else 1.0
        grid = np.linspace(x_min - pad, x_max + pad, 28)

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

        # 2. Scatter sample for (x_col, y_col)
        pair_df = X[[x_col, y_col]].dropna().copy()
        pair_df["_y"] = y.loc[pair_df.index]

        def _sample_points(label_val: int) -> list[dict[str, float]]:
            sub = pair_df[pair_df["_y"] == label_val]
            if len(sub) > 140:
                sub = sub.sample(n=140, random_state=42)
            return [
                {"x": round(float(r[x_col]), 3), "y": round(float(r[y_col]), 3)}
                for _, r in sub.iterrows()
            ]

        # 3. Top correlations with risk target
        top_corrs = [
            {
                "name": col,
                "label": spec_map[col]["label"],
                "correlation": round(float(corrs[col]), 3),
            }
            for col in sorted_cols[:8]
        ]

        return {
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
                "healthy": _sample_points(0),
                "risk": _sample_points(1),
            },
            "correlations": top_corrs,
        }
