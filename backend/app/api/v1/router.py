"""Versioned REST API router (/api/v1)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from backend.app.repositories.model_repository import ModelRepository
from backend.app.schemas.prediction import (
    BatchPredictionRequest,
    CounterfactualRequest,
    DataEnvelope,
    PredictionRequest,
    SensitivityRequest,
)
from backend.app.services.benchmark_service import BenchmarkService
from backend.app.services.prediction_service import PredictionService

router = APIRouter(prefix="/api/v1", tags=["v1"])


def get_repo(request: Request) -> ModelRepository:
    return request.app.state.model_repo


def get_benchmark_service(request: Request) -> BenchmarkService:
    return request.app.state.benchmark_service


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


@router.get("/health", response_model=DataEnvelope)
def health(service: BenchmarkService = Depends(get_benchmark_service)) -> DataEnvelope:
    return DataEnvelope(data=service.get_health())


@router.get("/diseases", response_model=DataEnvelope)
def list_diseases(
    service: BenchmarkService = Depends(get_benchmark_service),
) -> DataEnvelope:
    diseases = service.list_diseases()
    return DataEnvelope(data=diseases, meta={"total": len(diseases)})


@router.get("/benchmarks", response_model=DataEnvelope)
def get_benchmarks(
    disease: str | None = Query(
        default=None,
        description="Optional disease filter: heart, diabetes, or breast_cancer",
    ),
    service: BenchmarkService = Depends(get_benchmark_service),
) -> DataEnvelope:
    return DataEnvelope(data=service.get_benchmarks(disease))


@router.get("/analytics", response_model=DataEnvelope)
def get_analytics(
    disease: str = Query(..., description="Disease ID: heart, diabetes, or breast_cancer"),
    feature: str | None = Query(default=None, description="Primary feature name"),
    y_feature: str | None = Query(default=None, description="Secondary feature name for 2D scatter"),
    service: BenchmarkService = Depends(get_benchmark_service),
) -> DataEnvelope:
    return DataEnvelope(data=service.get_analytics(disease, feature, y_feature))


@router.get("/thresholds", response_model=DataEnvelope)
def get_thresholds(
    disease: str = Query(..., description="Disease ID: heart, diabetes, or breast_cancer"),
    service: BenchmarkService = Depends(get_benchmark_service),
) -> DataEnvelope:
    return DataEnvelope(data=service.get_thresholds(disease))


@router.post("/predictions", response_model=DataEnvelope)
def create_prediction(
    payload: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> DataEnvelope:
    result = service.predict(payload)
    return DataEnvelope(data=result.model_dump())


@router.post("/sensitivity", response_model=DataEnvelope)
def create_sensitivity_curve(
    payload: SensitivityRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> DataEnvelope:
    return DataEnvelope(data=service.sensitivity(payload))


@router.post("/predictions/batch", response_model=DataEnvelope)
def create_batch_prediction(
    payload: BatchPredictionRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> DataEnvelope:
    return DataEnvelope(data=service.predict_batch(payload))


@router.post("/counterfactual", response_model=DataEnvelope)
def create_counterfactual(
    payload: CounterfactualRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> DataEnvelope:
    return DataEnvelope(data=service.counterfactual(payload))
