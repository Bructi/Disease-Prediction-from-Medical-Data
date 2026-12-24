"""Repository layer for loading and caching trained ML artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


class ResourceNotFoundError(Exception):
    """Raised when a requested disease or model resource does not exist."""


class ModelRepository:
    """Loads and caches `metrics.json` and serialized `.joblib` pipelines."""

    def __init__(self, artifacts_dir: Path) -> None:
        self._artifacts_dir = artifacts_dir
        self._metrics: dict[str, Any] | None = None
        self._models: dict[tuple[str, str], Any] = {}

    def load(self) -> None:
        """Eagerly load metrics.json and all serialized model pipelines."""
        metrics_path = self._artifacts_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Missing ML artifacts at '{metrics_path}'. Run `python -m ml.train` first."
            )

        self._metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for disease_id, disease_data in self._metrics.get("diseases", {}).items():
            for algo in disease_data.get("models", {}):
                model_path = (
                    self._artifacts_dir / "models" / disease_id / f"{algo}.joblib"
                )
                if not model_path.exists():
                    raise FileNotFoundError(f"Missing model artifact: '{model_path}'")
                self._models[(disease_id, algo)] = joblib.load(model_path)

    @property
    def metrics(self) -> dict[str, Any]:
        if self._metrics is None:
            self.load()
        assert self._metrics is not None
        return self._metrics

    def list_diseases(self) -> list[dict[str, Any]]:
        return list(self.metrics["diseases"].values())

    def get_disease(self, disease_id: str) -> dict[str, Any]:
        diseases = self.metrics["diseases"]
        if disease_id not in diseases:
            raise ResourceNotFoundError(f"Disease '{disease_id}' not found.")
        return diseases[disease_id]

    def get_model(self, disease_id: str, algorithm: str) -> Any:
        self.get_disease(disease_id)
        key = (disease_id, algorithm)
        if key not in self._models:
            raise ResourceNotFoundError(
                f"Algorithm '{algorithm}' not found for disease '{disease_id}'."
            )
        return self._models[key]
