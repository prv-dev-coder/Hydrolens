"""FastAPI backend for HydroLens spatial groundwater coordinate forecasting."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from .db import DEFAULT_MAX_PRECOMPUTED_TARGET_MONTH, ForecastRepository
from .spatial_estimator import (
    UNVERIFIED_UNITS,
    _resolve_dates,
    estimate_groundwater_at_coordinate,
)


SYNTHETIC_UNITS = "synthetic arbitrary index units"


def _configured_units() -> str:
    data_mode = os.getenv("HYDROLENS_DATA_MODE", "production").strip().lower()
    if data_mode == "synthetic":
        return SYNTHETIC_UNITS
    if data_mode == "production":
        return UNVERIFIED_UNITS
    raise ValueError("HYDROLENS_DATA_MODE must be 'production' or 'synthetic'.")


class CoordinateForecastRequest(BaseModel):
    """Request payload for POST /forecast/coordinate."""

    latitude: Any = Field(..., description="Query WGS84 latitude in [-90, 90].")
    longitude: Any = Field(..., description="Query WGS84 longitude in [-180, 180].")
    forecast_origin: Any = Field(
        default=None,
        description="Forecast origin month (YYYY-MM). Optional if target_month is supplied.",
    )
    target_month: Any = Field(
        default=None,
        description="Target month (YYYY-MM, 1 month after forecast_origin).",
    )
    allow_fallback: bool = Field(
        default=False,
        description="Optional 20 km fallback (Low reliability). Defaults to False.",
    )


def _get_cors_origins() -> list[str]:
    """Read allowed CORS origins from HYDROLENS_CORS_ORIGINS env var."""
    raw = os.getenv(
        "HYDROLENS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(repository: ForecastRepository | None = None) -> FastAPI:
    """Create and configure the HydroLens FastAPI application."""
    response_units = _configured_units()
    app = FastAPI(
        title="HydroLens Spatial Groundwater Forecast API",
        version="0.1.0",
        description=(
            "Prototype API serving coordinate-based next-month groundwater estimates "
            "from prepared station-level Ridge(alpha=10) forecasts and spatial IDW. "
            "Production units remain unverified; synthetic mode uses explicitly arbitrary units."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    # Lazily resolve the repository on first real request; never connect at construction time.
    _resolved: list[ForecastRepository] = []  # single-element cache

    def get_repo() -> ForecastRepository:
        if not _resolved:
            if repository is not None:
                _resolved.append(repository)
            else:
                _resolved.append(ForecastRepository.from_env())
        return _resolved[0]

    app.state.repo = repository  # expose for tests that inspect app.state

    @app.get("/health")
    def health_check() -> JSONResponse:
        """Check backend and MySQL database connectivity."""
        repo = get_repo()
        db_ok, db_detail = repo.check_health()
        max_target_month = None
        if db_ok:
            try:
                max_target_month = (
                    repo.get_max_target_month() or DEFAULT_MAX_PRECOMPUTED_TARGET_MONTH
                )
            except SQLAlchemyError as exc:
                db_ok = False
                db_detail = f"database_error: {exc.__class__.__name__}"
        payload = {
            "status": "ok" if db_ok else "degraded",
            "database": db_detail,
            "units": response_units,
            "max_precomputed_target_month": max_target_month or DEFAULT_MAX_PRECOMPUTED_TARGET_MONTH,
        }
        return JSONResponse(status_code=200 if db_ok else 503, content=payload)

    @app.get("/forecast/months")
    def list_forecast_months() -> JSONResponse:
        """List available forecast origins and target months stored in the database."""
        repo = get_repo()
        try:
            months = repo.list_available_months()
        except SQLAlchemyError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "database_unavailable",
                    "detail": f"Failed to query forecast months: {exc.__class__.__name__}",
                    "units": response_units,
                },
            )
        max_target_month = max(
            (str(month["target_month"]) for month in months),
            default=DEFAULT_MAX_PRECOMPUTED_TARGET_MONTH,
        )
        horizon_note = (
            f"Available stored forecasts end at target month {max_target_month}."
            if months
            else "No stored forecast months are currently available."
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "available_months": months,
                "max_precomputed_target_month": max_target_month,
                "units": response_units,
                "horizon_note": horizon_note,
            },
        )

    @app.post("/forecast/coordinate")
    def forecast_at_coordinate(req: CoordinateForecastRequest) -> JSONResponse:
        """Estimate next-month groundwater level at a coordinate using spatial IDW."""
        origin_ym, target_ym, date_err = _resolve_dates(req.forecast_origin, req.target_month)
        empty_df = pd.DataFrame(
            columns=[
                "station_code",
                "latitude",
                "longitude",
                "forecast_origin",
                "predicted_groundwater_value",
            ]
        )

        # Let the validated estimator handle invalid coordinate/date validation uniformly
        if date_err is not None:
            invalid_res = estimate_groundwater_at_coordinate(
                latitude=req.latitude,
                longitude=req.longitude,
                station_forecasts=empty_df,
                forecast_origin=req.forecast_origin,
                target_month=req.target_month,
                allow_fallback=req.allow_fallback,
            )
            invalid_res["units"] = response_units
            return JSONResponse(status_code=400, content=invalid_res)

        repo = get_repo()
        try:
            station_forecasts = repo.get_forecasts_for_origin(origin_ym)
        except SQLAlchemyError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "database_unavailable",
                    "detail": f"Failed to load station forecasts: {exc.__class__.__name__}",
                    "units": response_units,
                },
            )

        result = estimate_groundwater_at_coordinate(
            latitude=req.latitude,
            longitude=req.longitude,
            station_forecasts=station_forecasts,
            forecast_origin=req.forecast_origin,
            target_month=req.target_month,
            allow_fallback=req.allow_fallback,
        )
        result["units"] = response_units

        if result["status"] == "invalid_input":
            return JSONResponse(status_code=400, content=result)

        if result["status"] == "no_forecast_for_month":
            try:
                max_target_month = repo.get_max_target_month()
            except SQLAlchemyError as exc:
                return JSONResponse(
                    status_code=503,
                    content={
                        "status": "database_unavailable",
                        "detail": f"Failed to query forecast horizon: {exc.__class__.__name__}",
                        "units": response_units,
                    },
                )
            if (
                target_ym is not None
                and target_ym > max_target_month
            ):
                result["limitations"] = (
                    f"Requested target_month {target_ym} is beyond the available precomputed "
                    f"horizon (ends at {max_target_month}). " + result["limitations"]
                )
            return JSONResponse(status_code=404, content=result)

        return JSONResponse(status_code=200, content=result)

    return app


app = create_app()
