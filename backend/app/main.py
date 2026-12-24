"""FastAPI application entrypoint and error envelope handlers."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1.router import router as v1_router
from backend.app.core.config import settings
from backend.app.repositories.model_repository import ModelRepository, ResourceNotFoundError
from backend.app.schemas.prediction import ErrorBody, ErrorEnvelope, FieldError
from backend.app.services.benchmark_service import BenchmarkService
from backend.app.services.prediction_service import FeatureValidationError, PredictionService


def create_app(artifacts_dir: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    target_dir = artifacts_dir or settings.artifacts_dir

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repo = ModelRepository(target_dir)
        repo.load()
        app.state.model_repo = repo
        app.state.benchmark_service = BenchmarkService(repo)
        app.state.prediction_service = PredictionService(repo)
        yield

    app = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ResourceNotFoundError)
    async def handle_not_found(_request: Request, exc: ResourceNotFoundError) -> JSONResponse:
        body = ErrorEnvelope(
            error=ErrorBody(code="not_found", message=str(exc))
        )
        return JSONResponse(status_code=404, content=body.model_dump())

    @app.exception_handler(FeatureValidationError)
    async def handle_feature_validation(
        _request: Request, exc: FeatureValidationError
    ) -> JSONResponse:
        body = ErrorEnvelope(
            error=ErrorBody(
                code="validation_error",
                message=exc.message,
                details=exc.details,
            )
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_pydantic_validation(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            FieldError(
                field=".".join(str(part) for part in err.get("loc", [])),
                message=err.get("msg", "Invalid value"),
                code=err.get("type", "validation_error"),
            )
            for err in exc.errors()
        ]
        body = ErrorEnvelope(
            error=ErrorBody(
                code="validation_error",
                message="Request validation failed",
                details=details,
            )
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    app.include_router(v1_router)
    return app


app = create_app()
