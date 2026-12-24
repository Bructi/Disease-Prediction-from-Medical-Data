"""Service layer for validating patient features and running risk predictions."""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any

import pandas as pd

from backend.app.repositories.model_repository import ModelRepository, ResourceNotFoundError
from backend.app.schemas.prediction import (
    BatchPredictionRequest,
    ConsensusResult,
    CounterfactualRequest,
    FeatureContribution,
    FieldError,
    ModelPrediction,
    NotableFeature,
    PredictionRequest,
    PredictionResponseData,
    SensitivityRequest,
)

MODIFIABLE_FEATURES: dict[str, tuple[str, ...]] = {
    "heart": ("trestbps", "chol", "thalach", "oldpeak", "fbs"),
    "diabetes": ("glucose", "bmi", "blood_pressure", "insulin"),
    "breast_cancer": (
        "mean_radius",
        "mean_perimeter",
        "mean_area",
        "mean_concavity",
        "worst_radius",
    ),
}


class FeatureValidationError(Exception):
    """Raised when clinical input features are missing, non-finite, or out of bounds."""

    def __init__(self, message: str, details: list[FieldError]) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


def _risk_tier(probability: float) -> str:
    if probability < 0.35:
        return "low"
    if probability < 0.65:
        return "moderate"
    return "high"


class PredictionService:
    """Validates patient data and runs single-model or 4-model consensus inference."""

    def __init__(self, repo: ModelRepository) -> None:
        self._repo = repo
        self._sensitivity_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def predict(self, payload: PredictionRequest) -> PredictionResponseData:
        disease_meta = self._repo.get_disease(payload.disease)
        specs = disease_meta["feature_specs"]
        spec_map = {s["name"]: s for s in specs}

        errors: list[FieldError] = []
        ordered_row: dict[str, float] = {}

        for spec in specs:
            fname = spec["name"]
            if fname not in payload.features:
                errors.append(
                    FieldError(
                        field=f"features.{fname}",
                        message=f"Missing required feature '{spec['label']}'",
                        code="missing_field",
                    )
                )
                continue

            val = float(payload.features[fname])
            if not math.isfinite(val):
                errors.append(
                    FieldError(
                        field=f"features.{fname}",
                        message=f"Feature '{spec['label']}' must be a finite number",
                        code="invalid_number",
                    )
                )
                continue

            if val < spec["min"] or val > spec["max"]:
                errors.append(
                    FieldError(
                        field=f"features.{fname}",
                        message=f"Must be between {spec['min']} and {spec['max']}",
                        code="out_of_range",
                    )
                )
                continue

            ordered_row[fname] = val

        if errors:
            raise FeatureValidationError("Request feature validation failed", errors)

        available_algos = list(disease_meta["models"].keys())
        if payload.algorithm == "all":
            target_algos = available_algos
        elif payload.algorithm in available_algos:
            target_algos = [payload.algorithm]
        else:
            raise ResourceNotFoundError(
                f"Algorithm '{payload.algorithm}' is not available. Choose 'all' or one of {available_algos}."
            )

        input_df = pd.DataFrame([ordered_row], columns=[s["name"] for s in specs])
        predictions: list[ModelPrediction] = []
        algo_meta = self._repo.metrics["algorithms"]

        for algo in target_algos:
            pipeline = self._repo.get_model(payload.disease, algo)
            prob = float(pipeline.predict_proba(input_df)[0][1])
            pred_cls = int(prob >= 0.5)
            predictions.append(
                ModelPrediction(
                    algorithm=algo,
                    name=algo_meta[algo]["name"],
                    short_name=algo_meta[algo]["short_name"],
                    predicted_class=pred_cls,
                    label=disease_meta["positive_label"] if pred_cls == 1 else disease_meta["negative_label"],
                    probability=round(prob, 4),
                    risk_tier=_risk_tier(prob),
                )
            )

        avg_prob = sum(p.probability for p in predictions) / len(predictions)
        consensus_cls = int(avg_prob >= 0.5)
        positive_votes = sum(p.predicted_class for p in predictions)

        consensus = ConsensusResult(
            probability=round(avg_prob, 4),
            predicted_class=consensus_cls,
            label=disease_meta["positive_label"] if consensus_cls == 1 else disease_meta["negative_label"],
            risk_tier=_risk_tier(avg_prob),
            positive_votes=positive_votes,
            total_models=len(predictions),
        )

        stats = disease_meta["feature_stats"]
        notable: list[NotableFeature] = []
        for fname, val in ordered_row.items():
            fstat = stats[fname]
            z = (val - fstat["mean"]) / fstat["std"]
            spec = spec_map[fname]
            notable.append(
                NotableFeature(
                    name=fname,
                    label=spec["label"],
                    value=round(val, 4),
                    unit=spec["unit"],
                    training_median=fstat["median"],
                    z_score=round(z, 2),
                )
            )

        notable.sort(key=lambda item: abs(item.z_score), reverse=True)

        # Model-agnostic per-patient feature contribution (batched perturbation vs training median)
        cols = [s["name"] for s in specs]
        perturbed_rows = []
        for s in specs:
            p_row = dict(ordered_row)
            p_row[s["name"]] = stats[s["name"]]["median"]
            perturbed_rows.append(p_row)
        pert_df = pd.DataFrame(perturbed_rows, columns=cols)
        pert_totals = [0.0] * len(specs)
        for algo in target_algos:
            pipe = self._repo.get_model(payload.disease, algo)
            probs = pipe.predict_proba(pert_df)[:, 1]
            for idx, pr in enumerate(probs):
                pert_totals[idx] += float(pr)

        contributions: list[FeatureContribution] = []
        for idx, s in enumerate(specs):
            fname = s["name"]
            baseline_prob = pert_totals[idx] / len(target_algos)
            impact = round(avg_prob - baseline_prob, 4)
            contributions.append(
                FeatureContribution(
                    name=fname,
                    label=s["label"],
                    value=round(ordered_row[fname], 4),
                    unit=s["unit"],
                    impact=impact,
                )
            )
        contributions.sort(key=lambda c: abs(c.impact), reverse=True)

        return PredictionResponseData(
            disease=payload.disease,
            disease_name=disease_meta["name"],
            consensus=consensus,
            predictions=predictions,
            notable_features=notable[:5],
            feature_contributions=contributions[:6],
        )

    def sensitivity(self, payload: SensitivityRequest) -> dict[str, Any]:
        disease_meta = self._repo.get_disease(payload.disease)
        specs = disease_meta["feature_specs"]
        spec_map = {s["name"]: s for s in specs}

        if payload.feature not in spec_map:
            raise ResourceNotFoundError(
                f"Feature '{payload.feature}' not found for disease '{payload.disease}'."
            )

        target_spec = spec_map[payload.feature]
        ordered_base: dict[str, float] = {}
        errors: list[FieldError] = []
        for spec in specs:
            fname = spec["name"]
            if fname not in payload.base_features:
                errors.append(
                    FieldError(
                        field=f"base_features.{fname}",
                        message=f"Missing required feature '{spec['label']}'",
                        code="missing_field",
                    )
                )
                continue
            val = float(payload.base_features[fname])
            if not math.isfinite(val):
                errors.append(
                    FieldError(
                        field=f"base_features.{fname}",
                        message=f"Feature '{spec['label']}' must be finite",
                        code="invalid_number",
                    )
                )
                continue
            ordered_base[fname] = val

        if errors:
            raise FeatureValidationError("Sensitivity base feature validation failed", errors)

        cache_key = (
            payload.disease,
            payload.feature,
            payload.steps,
            tuple(sorted(ordered_base.items())),
        )
        if cache_key in self._sensitivity_cache:
            self._sensitivity_cache.move_to_end(cache_key)
            return self._sensitivity_cache[cache_key]

        min_v = float(target_spec["min"])
        max_v = float(target_spec["max"])
        if target_spec["type"] == "select" and target_spec.get("options"):
            sweep_values = [float(opt["value"]) for opt in target_spec["options"]]
        else:
            step_size = (max_v - min_v) / (payload.steps - 1)
            sweep_values = [round(min_v + i * step_size, 4) for i in range(payload.steps)]

        rows = []
        for sv in sweep_values:
            row = dict(ordered_base)
            row[payload.feature] = sv
            rows.append(row)

        cols = [s["name"] for s in specs]
        batch_df = pd.DataFrame(rows, columns=cols)
        algos = list(disease_meta["models"].keys())
        algo_probs: dict[str, list[float]] = {}
        for algo in algos:
            pipe = self._repo.get_model(payload.disease, algo)
            algo_probs[algo] = [round(float(p), 4) for p in pipe.predict_proba(batch_df)[:, 1]]

        points = []
        for idx, sv in enumerate(sweep_values):
            point: dict[str, float] = {"value": sv}
            total = 0.0
            for algo in algos:
                prob = algo_probs[algo][idx]
                point[algo] = prob
                total += prob
            point["consensus"] = round(total / len(algos), 4)
            points.append(point)

        result = {
            "disease": payload.disease,
            "feature": payload.feature,
            "label": target_spec["label"],
            "unit": target_spec["unit"],
            "min": min_v,
            "max": max_v,
            "points": points,
        }
        self._sensitivity_cache[cache_key] = result
        if len(self._sensitivity_cache) > 64:
            self._sensitivity_cache.popitem(last=False)
        return result

    def predict_batch(self, payload: BatchPredictionRequest) -> dict[str, Any]:
        disease_meta = self._repo.get_disease(payload.disease)
        specs = disease_meta["feature_specs"]
        available_algos = list(disease_meta["models"].keys())

        if payload.algorithm == "all":
            target_algos = available_algos
        elif payload.algorithm in available_algos:
            target_algos = [payload.algorithm]
        else:
            raise ResourceNotFoundError(
                f"Algorithm '{payload.algorithm}' is not available. Choose 'all' or one of {available_algos}."
            )

        ordered_rows: list[dict[str, float]] = []
        errors: list[FieldError] = []
        for idx, row in enumerate(payload.rows):
            ordered: dict[str, float] = {}
            for spec in specs:
                fname = spec["name"]
                if fname not in row:
                    errors.append(
                        FieldError(
                            field=f"rows[{idx}].{fname}",
                            message=f"Row {idx + 1} missing '{spec['label']}'",
                            code="missing_field",
                        )
                    )
                    continue
                val = float(row[fname])
                if not math.isfinite(val) or val < spec["min"] or val > spec["max"]:
                    errors.append(
                        FieldError(
                            field=f"rows[{idx}].{fname}",
                            message=f"Row {idx + 1} '{spec['label']}' must be between {spec['min']} and {spec['max']}",
                            code="out_of_range",
                        )
                    )
                    continue
                ordered[fname] = val
            ordered_rows.append(ordered)

        if errors:
            raise FeatureValidationError("Batch validation failed", errors[:10])

        cols = [s["name"] for s in specs]
        batch_df = pd.DataFrame(ordered_rows, columns=cols)
        algo_probs: dict[str, list[float]] = {}
        for algo in target_algos:
            pipe = self._repo.get_model(payload.disease, algo)
            algo_probs[algo] = [round(float(p), 4) for p in pipe.predict_proba(batch_df)[:, 1]]

        results = []
        counts = {"low": 0, "moderate": 0, "high": 0}
        for idx in range(len(ordered_rows)):
            per_model = {algo: algo_probs[algo][idx] for algo in target_algos}
            avg_prob = round(sum(per_model.values()) / len(target_algos), 4)
            tier = _risk_tier(avg_prob)
            counts[tier] += 1
            pred_cls = int(avg_prob >= 0.5)
            results.append(
                {
                    "row_index": idx + 1,
                    "consensus_probability": avg_prob,
                    "predicted_class": pred_cls,
                    "label": disease_meta["positive_label"] if pred_cls == 1 else disease_meta["negative_label"],
                    "risk_tier": tier,
                    "model_probabilities": per_model,
                }
            )

        return {
            "disease": payload.disease,
            "disease_name": disease_meta["name"],
            "total_rows": len(results),
            "tier_counts": counts,
            "results": results,
        }

    def counterfactual(self, payload: CounterfactualRequest) -> dict[str, Any]:
        disease_meta = self._repo.get_disease(payload.disease)
        specs = disease_meta["feature_specs"]
        spec_map = {s["name"]: s for s in specs}
        cols = [s["name"] for s in specs]
        algos = list(disease_meta["models"].keys())
        normal_preset = disease_meta["presets"]["normal"]

        base_row = {c: float(payload.features[c]) for c in cols if c in payload.features}
        if len(base_row) != len(cols):
            missing = [c for c in cols if c not in base_row]
            raise FeatureValidationError(
                "Missing required features for counterfactual analysis",
                [FieldError(field=f"features.{c}", message="Missing field", code="missing_field") for c in missing[:5]],
            )

        def _consensus_batch(rows_list: list[dict[str, float]]) -> list[float]:
            df = pd.DataFrame(rows_list, columns=cols)
            totals = [0.0] * len(rows_list)
            for algo in algos:
                pipe = self._repo.get_model(payload.disease, algo)
                probs = pipe.predict_proba(df)[:, 1]
                for idx, p in enumerate(probs):
                    totals[idx] += float(p)
            return [round(t / len(algos), 4) for t in totals]

        current_prob = _consensus_batch([base_row])[0]
        modifiable = [f for f in MODIFIABLE_FEATURES.get(payload.disease, ()) if f in spec_map]

        candidate_rows: list[dict[str, float]] = []
        candidate_meta: list[tuple[str, float]] = []

        for fname in modifiable:
            cur_val = base_row[fname]
            norm_val = float(normal_preset[fname])
            if abs(cur_val - norm_val) < 1e-6:
                continue
            spec = spec_map[fname]
            target_val = norm_val
            if spec["type"] == "select" or spec["step"] >= 1:
                target_val = round(target_val)
            else:
                decimals = 3 if spec["step"] <= 0.001 else 2 if spec["step"] <= 0.01 else 1
                target_val = round(target_val, decimals)

            # Only suggest moving toward the healthy baseline if it actually changes the value
            if target_val == cur_val:
                continue
            mod_row = dict(base_row)
            mod_row[fname] = target_val
            candidate_rows.append(mod_row)
            candidate_meta.append((fname, target_val))

        suggestions: list[dict[str, Any]] = []
        if candidate_rows:
            probs = _consensus_batch(candidate_rows)
            for (fname, target_val), new_prob in zip(candidate_meta, probs):
                reduction = round(current_prob - new_prob, 4)
                if reduction > 0.005:
                    spec = spec_map[fname]
                    suggestions.append(
                        {
                            "feature": fname,
                            "label": spec["label"],
                            "unit": spec["unit"],
                            "current_value": base_row[fname],
                            "target_value": target_val,
                            "new_probability": new_prob,
                            "risk_reduction": reduction,
                        }
                    )

        suggestions.sort(key=lambda s: s["risk_reduction"], reverse=True)
        top_suggestions = suggestions[:3]

        combined_row = dict(base_row)
        for s in top_suggestions:
            combined_row[s["feature"]] = s["target_value"]
        combined_prob = _consensus_batch([combined_row])[0] if top_suggestions else current_prob

        return {
            "disease": payload.disease,
            "current_probability": current_prob,
            "combined_probability": combined_prob,
            "combined_features": combined_row,
            "suggestions": top_suggestions,
        }
