"""Pydantic v2 request and response schemas for /api/v1."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Patient feature payload for disease risk prediction."""

    disease: str = Field(..., min_length=1, description="Disease identifier: heart, diabetes, or breast_cancer")
    algorithm: str = Field(default="all", description="Model identifier or 'all' for 4-model consensus")
    features: dict[str, float] = Field(..., description="Map of clinical feature names to numeric values")


class SensitivityRequest(BaseModel):
    """Request payload for sweeping a single feature across its clinical range."""

    disease: str = Field(..., min_length=1)
    feature: str = Field(..., min_length=1)
    base_features: dict[str, float] = Field(...)
    steps: int = Field(default=17, ge=5, le=41)


class BatchPredictionRequest(BaseModel):
    """Batch patient rows for cohort screening."""

    disease: str = Field(..., min_length=1)
    algorithm: str = Field(default="all")
    rows: list[dict[str, float]] = Field(..., min_length=1, max_length=500)


class CounterfactualRequest(BaseModel):
    """Patient features for finding actionable risk-reduction changes."""

    disease: str = Field(..., min_length=1)
    features: dict[str, float] = Field(...)


class ModelPrediction(BaseModel):
    """Single model prediction output."""

    algorithm: str
    name: str
    short_name: str
    predicted_class: int
    label: str
    probability: float
    risk_tier: str


class ConsensusResult(BaseModel):
    """Aggregated prediction across evaluated models."""

    probability: float
    predicted_class: int
    label: str
    risk_tier: str
    positive_votes: int
    total_models: int


class NotableFeature(BaseModel):
    """Feature with largest standardized deviation from training distribution."""

    name: str
    label: str
    value: float
    unit: str
    training_median: float
    z_score: float


class FeatureContribution(BaseModel):
    """Model-agnostic per-patient risk contribution (delta vs. training median)."""

    name: str
    label: str
    value: float
    unit: str
    impact: float


class PredictionResponseData(BaseModel):
    """Structured prediction payload returned inside `{ data }`."""

    disease: str
    disease_name: str
    consensus: ConsensusResult
    predictions: list[ModelPrediction]
    notable_features: list[NotableFeature]
    feature_contributions: list[FeatureContribution] = Field(default_factory=list)


class FieldError(BaseModel):
    """Field-level validation error detail."""

    field: str
    message: str
    code: str


class ErrorBody(BaseModel):
    """Standardized error envelope body."""

    code: str
    message: str
    details: list[FieldError] = Field(default_factory=list)


class ErrorEnvelope(BaseModel):
    """Top-level error response."""

    error: ErrorBody


class DataEnvelope(BaseModel):
    """Top-level success response."""

    data: Any
    meta: dict[str, Any] | None = None
